from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

_DATASET_KEYS = (
    "clinc_in_scope",
    "clinc_oos",
    "slurp_train",
    "hint3_train",
)
_DIALOGUE_PATH = re.compile(r"^train/dialogues_(\d{3})\.json$")
_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")


class FingerprintAuditError(ValueError):
    """Raised when the hash-only source fingerprint manifest is malformed."""


def _require_unique_strings(value: Any, label: str) -> list[str]:
    if not isinstance(value, list) or not value:
        raise FingerprintAuditError(f"{label} must be a non-empty list.")
    if any(not isinstance(item, str) or not item.strip() for item in value):
        raise FingerprintAuditError(f"{label} must contain only non-empty strings.")
    if len(value) != len(set(value)):
        raise FingerprintAuditError(f"{label} contains duplicate values.")
    return value


def _load_hash_set(datasets: dict[str, Any], key: str) -> set[str]:
    values = datasets.get(key)
    if not isinstance(values, list) or not values:
        raise FingerprintAuditError(f"datasets.{key} must be a non-empty list.")
    if any(not isinstance(value, str) or not _SHA256.fullmatch(value) for value in values):
        raise FingerprintAuditError(f"datasets.{key} contains an invalid SHA-256 fingerprint.")
    if values != sorted(values):
        raise FingerprintAuditError(f"datasets.{key} must be sorted lexicographically.")
    if len(values) != len(set(values)):
        raise FingerprintAuditError(f"datasets.{key} contains duplicate fingerprints.")
    return set(values)


def audit_fingerprint_manifest(
    manifest_path: str | Path,
    source_registry_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a hash-only cross-source manifest and calculate exact set overlaps.

    The report intentionally excludes individual fingerprints. It contains only
    counts and intersection cardinalities; no utterance text is present in the
    input manifest.
    """
    try:
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FingerprintAuditError(f"Cannot read fingerprint manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise FingerprintAuditError("Fingerprint manifest root must be a JSON object.")

    sgd_commit = manifest.get("sgd_commit")
    train_tree = manifest.get("sgd_train_tree_sha")
    if not isinstance(sgd_commit, str) or not _SHA1.fullmatch(sgd_commit):
        raise FingerprintAuditError("sgd_commit must be a 40-character lowercase Git SHA.")
    if not isinstance(train_tree, str) or not _SHA1.fullmatch(train_tree):
        raise FingerprintAuditError("sgd_train_tree_sha must be a 40-character lowercase Git SHA.")

    train_files = manifest.get("sgd_train_files")
    if not isinstance(train_files, list) or len(train_files) != 127:
        raise FingerprintAuditError("sgd_train_files must contain exactly 127 dialogue-shard pins.")
    paths: list[str] = []
    sizes: list[int] = []
    for item in train_files:
        if not isinstance(item, dict):
            raise FingerprintAuditError("Each sgd_train_files entry must be an object.")
        path = item.get("path")
        blob = item.get("git_blob_sha")
        size = item.get("size_bytes")
        if not isinstance(path, str) or not _DIALOGUE_PATH.fullmatch(path):
            raise FingerprintAuditError(f"Invalid SGD train dialogue path: {path!r}.")
        if not isinstance(blob, str) or not _SHA1.fullmatch(blob):
            raise FingerprintAuditError(f"Invalid Git blob SHA for {path}.")
        if type(size) is not int or size <= 0:
            raise FingerprintAuditError(f"Invalid byte size for {path}.")
        paths.append(path)
        sizes.append(size)
    expected_paths = [f"train/dialogues_{index:03d}.json" for index in range(1, 128)]
    if paths != expected_paths:
        raise FingerprintAuditError(
            "SGD train dialogue paths must be ordered and contiguous from 001 through 127."
        )

    registry_audit: dict[str, Any] | None = None
    if source_registry_path is not None:
        try:
            registry = json.loads(
                Path(source_registry_path).read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise FingerprintAuditError(f"Cannot read source registry: {exc}") from exc
        if not isinstance(registry, dict) or not isinstance(registry.get("source_records"), list):
            raise FingerprintAuditError("Source registry must contain a source_records list.")
        sgd_records = [
            item for item in registry["source_records"]
            if isinstance(item, dict) and item.get("id") == "sgd"
        ]
        if len(sgd_records) != 1:
            raise FingerprintAuditError(
                f"Expected exactly one SGD source record, found {len(sgd_records)}."
            )
        sgd_record = sgd_records[0]
        if sgd_record.get("commit") != sgd_commit:
            raise FingerprintAuditError("SGD commit differs between the two manifests.")
        if sgd_record.get("train_dialogue_tree_sha") != train_tree:
            raise FingerprintAuditError("SGD train dialogue tree SHA differs between the two manifests.")
        registry_files = sgd_record.get("files")
        if not isinstance(registry_files, list):
            raise FingerprintAuditError("Source registry SGD files must be a list.")
        registry_dialogues = {
            item.get("path"): item for item in registry_files
            if isinstance(item, dict) and isinstance(item.get("path"), str)
            and _DIALOGUE_PATH.fullmatch(item["path"])
        }
        if set(registry_dialogues) != set(paths):
            raise FingerprintAuditError(
                "SGD dialogue shard file set differs between fingerprint manifest and source registry."
            )
        for item in train_files:
            registered = registry_dialogues[item["path"]]
            registered_blob = registered.get("git_blob_sha") or registered.get("blob_sha") or registered.get("blob")
            registered_size = registered.get("size_bytes", registered.get("size"))
            if registered_blob != item["git_blob_sha"] or registered_size != item["size_bytes"]:
                raise FingerprintAuditError(
                    f"SGD pin mismatch between manifests for {item['path']}."
                )
        registry_audit = {
            "cross_checked": True,
            "sgd_dialogue_shards_matched": len(paths),
            "sgd_commit_matched": True,
            "sgd_train_tree_sha_matched": True,
        }

    schema = manifest.get("schema")
    if not isinstance(schema, dict):
        raise FingerprintAuditError("schema must be an object.")
    services = _require_unique_strings(schema.get("services"), "schema.services")
    domains = _require_unique_strings(schema.get("domains"), "schema.domains")
    service_intents = _require_unique_strings(
        schema.get("service_intent_pairs"), "schema.service_intent_pairs"
    )
    service_set = set(services)
    domain_set = set(domains)
    for service in services:
        domain = service.rsplit("_", 1)[0] if "_" in service else service
        if domain not in domain_set:
            raise FingerprintAuditError(
                f"schema.services contains {service!r} but its domain {domain!r} is absent."
            )
    for pair in service_intents:
        if "::" not in pair:
            raise FingerprintAuditError(f"Invalid service-intent pair: {pair!r}.")
        service, intent = pair.split("::", 1)
        if service not in service_set or not intent.strip():
            raise FingerprintAuditError(f"Invalid service-intent pair: {pair!r}.")

    datasets = manifest.get("datasets")
    if not isinstance(datasets, dict):
        raise FingerprintAuditError("datasets must be an object.")
    if set(datasets) != set(_DATASET_KEYS):
        raise FingerprintAuditError(
            f"datasets keys must be exactly {list(_DATASET_KEYS)}."
        )
    sets = {key: _load_hash_set(datasets, key) for key in _DATASET_KEYS}

    def overlap(left: str, right: str) -> int:
        return len(sets[left] & sets[right])

    triple = len(
        sets["clinc_in_scope"] & sets["slurp_train"] & sets["hint3_train"]
    )
    hint_union = len(
        sets["hint3_train"] & (sets["clinc_in_scope"] | sets["slurp_train"])
    )
    intersections = {
        "clinc_in_scope_vs_clinc_oos": overlap("clinc_in_scope", "clinc_oos"),
        "clinc_in_scope_vs_slurp_train": overlap("clinc_in_scope", "slurp_train"),
        "clinc_in_scope_vs_hint3_train": overlap("clinc_in_scope", "hint3_train"),
        "clinc_oos_vs_slurp_train": overlap("clinc_oos", "slurp_train"),
        "clinc_oos_vs_hint3_train": overlap("clinc_oos", "hint3_train"),
        "slurp_train_vs_hint3_train": overlap("slurp_train", "hint3_train"),
        "clinc_in_scope_slurp_hint3_triple_intersection": triple,
        "hint3_unique_texts_matching_clinc_or_slurp": hint_union,
    }

    return {
        "schema_version": "1.0",
        "audit_status": "complete",
        "source_registry_cross_check": registry_audit,
        "source_revision": {
            "sgd_commit": sgd_commit,
            "sgd_train_tree_sha": train_tree,
            "sgd_train_dialogue_shards": len(train_files),
            "sgd_train_dialogue_shard_bytes": sum(sizes),
        },
        "schema_counts": {
            "services": len(services),
            "domains": len(domains),
            "service_intent_pairs": len(service_intents),
        },
        "fingerprint_counts": {
            key: len(sets[key]) for key in _DATASET_KEYS
        },
        "exact_set_intersections": intersections,
        "normalization": manifest.get("normalization"),
        "individual_fingerprints_emitted": False,
        "raw_utterances_present": False,
        "semantic_similarity_performed": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate hash-only source fingerprints and compute exact set intersections."
    )
    parser.add_argument(
        "--manifest",
        default="data/manifests/sgd_train_comparison_hashes.v0.1.json",
        help="Hash-only source fingerprint manifest.",
    )
    parser.add_argument(
        "--source-registry",
        default="data/manifests/oos_source_registry.v0.1.json",
        help="Authoritative pinned source registry used to cross-check SGD shard pins.",
    )
    parser.add_argument("--report", help="Optional JSON report path.")
    args = parser.parse_args(argv)
    try:
        report = audit_fingerprint_manifest(args.manifest, args.source_registry)
    except FingerprintAuditError as exc:
        print(json.dumps({"audit_status": "invalid_input", "error": str(exc)}, indent=2))
        return 2

    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        target = Path(args.report)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
