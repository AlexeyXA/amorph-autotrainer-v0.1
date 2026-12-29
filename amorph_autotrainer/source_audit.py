from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_ALLOWED_EXPERIMENT_SPLITS = {
    "train", "training", "fit", "validation", "valid", "dev", "devel",
    "acceptance_gate", "gate", "confirmatory", "holdout", "reserved",
    "source_test", "official_test", "test", "internal_test",
}
_REQUIRED = (
    "source_id", "repository", "commit", "file_path", "raw_file_sha256",
    "license", "original_split", "domain", "intent", "row_id", "group_id",
    "lineage_id", "text",
)


class SourceAuditError(ValueError):
    """Raised when source rows cannot be tied to the pinned manifest."""


def normalize_primary(text: str) -> str:
    """Match AMORPH's whitespace-collapse, strip and casefold normalization."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def normalize_nfkc(text: str) -> str:
    """Secondary key: Unicode NFKC followed by the primary normalization."""
    return normalize_primary(unicodedata.normalize("NFKC", text))


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _load_pins(path: Path) -> dict[tuple[str, str, str, str], dict[str, str]]:
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceAuditError(f"Cannot read source manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise SourceAuditError("Source manifest root must be a JSON object.")
    sources = manifest.get("source_records")
    if not isinstance(sources, list):
        raise SourceAuditError("Manifest must contain source_records.")

    pins: dict[tuple[str, str, str, str], dict[str, str]] = {}
    seen_source_ids: set[str] = set()
    for source_index, source in enumerate(sources):
        if not isinstance(source, dict):
            raise SourceAuditError(
                f"Manifest source_records[{source_index}] must be an object."
            )
        source_id = source.get("id")
        repository = source.get("repo")
        commit = source.get("commit")
        license_text = source.get("license")
        if not all(isinstance(value, str) and value.strip() for value in
                   (source_id, repository, commit, license_text)):
            raise SourceAuditError(
                f"Manifest source_records[{source_index}] has invalid id/repo/commit/license fields."
            )
        if source_id in seen_source_ids:
            raise SourceAuditError(f"Duplicate source record id: {source_id!r}.")
        seen_source_ids.add(source_id)
        if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository):
            raise SourceAuditError(f"Source {source_id!r} has an invalid repository name.")
        if not re.fullmatch(r"[0-9a-f]{40}", commit):
            raise SourceAuditError(f"Source {source_id!r} has an invalid immutable commit SHA.")

        file_records = source.get("files")
        if file_records is None and source.get("role") == "lineage_index_only_not_independent":
            # Bavard is an attribution/lineage index, not an exportable raw source.
            # It intentionally has no file pins and must not block auditing other pinned corpora.
            continue
        if not isinstance(file_records, list):
            raise SourceAuditError(f"Source {source_id!r} files must be a list.")
        for file_index, file_record in enumerate(file_records):
            if not isinstance(file_record, dict):
                raise SourceAuditError(
                    f"Source {source_id!r} files[{file_index}] must be an object."
                )
            file_path = file_record.get("path")
            if not isinstance(file_path, str) or not file_path.strip():
                raise SourceAuditError(
                    f"Source {source_id!r} files[{file_index}] has an invalid path."
                )
            if file_path.startswith("/") or ".." in Path(file_path).parts:
                raise SourceAuditError(
                    f"Source {source_id!r} has a non-relative or traversing file path."
                )
            raw_sha = file_record.get("raw_sha256") or file_record.get("sha256")
            # An intentionally unhashed archive is not a usable pin and cannot
            # be referenced by a canonical row.
            if not isinstance(raw_sha, str) or not _SHA256_RE.fullmatch(raw_sha):
                continue
            key = (source_id, repository, commit, file_path)
            if key in pins:
                raise SourceAuditError(f"Duplicate manifest pin: {key!r}")
            pins[key] = {"raw_file_sha256": raw_sha, "license": license_text}
    if not pins:
        raise SourceAuditError("Manifest has no completed raw SHA-256 pins.")
    return pins


def _validate_adapter_group_contract(row: dict[str, Any], line_no: int) -> None:
    """Reconstruct stable row/group identity for the canonical exporter adapters."""
    source_id = row["source_id"]
    file_path = row["file_path"]
    original_split = row["original_split"]
    row_id = row["row_id"]
    group_id = row["group_id"]
    lineage_id = row["lineage_id"]

    def fail(reason: str) -> None:
        raise SourceAuditError(
            f"Line {line_no} violates {source_id} source/group contract: {reason}"
        )

    if source_id == "clinc150_data_full":
        if file_path != "data/data_full.json" or original_split not in {"train", "oos_train"}:
            fail("only data_full.json train/oos_train rows are permitted")
        if not re.fullmatch(r"(?:train|oos_train):\d+", row_id):
            fail("row_id must encode the original CLINC partition and row index")
        if lineage_id != "clinc150" or group_id != f"clinc150:{row_id}":
            fail("lineage_id/group_id do not preserve the CLINC row-level group")

    elif source_id == "banking77":
        if file_path != "banking_data/train.csv" or original_split != "train":
            fail("only the pinned Banking77 train.csv partition is permitted")
        if not re.fullmatch(r"train:\d+", row_id):
            fail("row_id must encode the Banking77 train row index")
        if lineage_id != "banking77" or group_id != f"banking77:{row_id}":
            fail("lineage_id/group_id do not preserve the Banking77 row-level group")

    elif source_id == "slurp_text":
        if file_path != "dataset/slurp/train.jsonl" or original_split != "train":
            fail("only the pinned SLURP train partition is permitted")
        if lineage_id != "slurp_hwu_text_family" or group_id != f"slurp_hwu_family:{row_id}":
            fail("lineage_id/group_id do not preserve the SLURP/HWU shared lineage")

    elif source_id == "hint3_v1":
        if (
            not file_path.startswith("dataset/v1/train/")
            or not file_path.endswith("_train.csv")
            or original_split != "train"
        ):
            fail("only HINT3 v1 bot-scoped train CSV files are permitted")
        bot = Path(file_path).stem.removesuffix("_train")
        if not re.fullmatch(re.escape(bot) + r":\d+", row_id):
            fail("row_id must retain the HINT3 bot and row index")
        if row.get("domain") != bot:
            fail("domain must equal the source bot identity")
        if lineage_id != "hint3_v1" or group_id != f"hint3_v1:bot:{bot}":
            fail("lineage_id/group_id must retain bot-level parent grouping")

    elif source_id == "sgd":
        if not re.fullmatch(r"train/dialogues_\d{3}\.json", file_path) or original_split != "train":
            fail("only pinned SGD train dialogue shards are permitted")
        marker = ":turn:"
        if marker not in row_id:
            fail("row_id must contain a parent dialogue_id and turn index")
        dialogue_id, turn_ref = row_id.rsplit(marker, 1)
        if not dialogue_id or not re.match(r"\d+:", turn_ref):
            fail("row_id has an invalid SGD dialogue/turn structure")
        if lineage_id != "sgd" or group_id != f"sgd:{dialogue_id}":
            fail("group_id must reconstruct the indivisible SGD dialogue_id")

    elif source_id == "taskmaster2":
        allowed_paths = {
            "TM-2-2020/data/flights.json",
            "TM-2-2020/data/food-ordering.json",
            "TM-2-2020/data/hotels.json",
            "TM-2-2020/data/movies.json",
            "TM-2-2020/data/music.json",
            "TM-2-2020/data/restaurant-search.json",
            "TM-2-2020/data/sports.json",
        }
        if file_path not in allowed_paths or original_split != "full":
            fail("only the seven pinned Taskmaster-2 domain files are permitted")
        marker = ":turn:"
        if marker not in row_id:
            fail("row_id must contain a parent conversation_id and turn index")
        conversation_id, turn_ref = row_id.rsplit(marker, 1)
        if not conversation_id or not turn_ref.isdigit():
            fail("row_id has an invalid Taskmaster-2 conversation/turn structure")
        if lineage_id != "taskmaster2" or group_id != f"taskmaster2:{conversation_id}":
            fail("group_id must reconstruct the indivisible Taskmaster-2 conversation_id")


def _bucket() -> dict[str, Any]:
    return {
        "count": 0, "source_ids": set(), "lineage_ids": set(),
        "source_splits": set(), "experiment_splits": set(), "primary_hashes": set(),
        "samples": [], "intents_by_source": {},
    }


def _add(bucket: dict[str, Any], row: dict[str, Any]) -> None:
    bucket["count"] += 1
    bucket["source_ids"].add(row["source_id"])
    bucket["lineage_ids"].add(row["lineage_id"])
    bucket["source_splits"].add(row["original_split"])
    if row["experiment_split"]:
        bucket["experiment_splits"].add(row["experiment_split"])
    if row["intent"]:
        bucket["intents_by_source"].setdefault(row["source_id"], set()).add(row["intent"])
    if len(bucket["samples"]) < 10:
        bucket["samples"].append({
            key: row[key] for key in (
                "source_id", "file_path", "original_split", "domain", "intent",
                "row_id", "group_id", "lineage_id",
            )
        } | {"experiment_split": row["experiment_split"] or None})


def _serialize(key: str, bucket: dict[str, Any]) -> dict[str, Any]:
    intents = {
        source: sorted(values)
        for source, values in sorted(bucket["intents_by_source"].items())
    }
    return {
        "normalized_text_sha256": key,
        "row_count": bucket["count"],
        "duplicate_excess_rows": bucket["count"] - 1,
        "source_ids": sorted(bucket["source_ids"]),
        "lineage_ids": sorted(bucket["lineage_ids"]),
        "original_splits": sorted(bucket["source_splits"]),
        "experiment_splits": sorted(bucket["experiment_splits"]),
        "cross_source": len(bucket["source_ids"]) > 1,
        "cross_lineage": len(bucket["lineage_ids"]) > 1,
        "cross_original_split": len(bucket["source_splits"]) > 1,
        "cross_experiment_split": len(bucket["experiment_splits"]) > 1,
        "within_source_intent_conflict": any(len(v) > 1 for v in intents.values()),
        "intents_by_source": intents,
        "samples": bucket["samples"],
    }


def audit_source_duplicates(
    manifest_path: str | Path,
    rows_path: str | Path,
) -> dict[str, Any]:
    """Read-only audit of canonical JSONL rows; no text is copied to the report.

    Every row must be tied to a pinned source file, license statement and original
    dataset split. experiment_split is optional until a new split is frozen.
    """
    pins = _load_pins(Path(manifest_path))
    try:
        manifest_document = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SourceAuditError(f"Cannot read manifest authorization state: {exc}") from exc
    if not isinstance(manifest_document, dict):
        raise SourceAuditError("Manifest root must be a JSON object.")
    ingestion_authorized = manifest_document.get("ingestion_authorized") is True
    training_started = manifest_document.get("training_started") is True
    primary: dict[str, dict[str, Any]] = {}
    nfkc: dict[str, dict[str, Any]] = {}
    row_ids: set[tuple[str, str, str, str, str]] = set()
    group_splits: dict[tuple[str, str], dict[str, Any]] = {}
    rows_by_source: Counter[str] = Counter()
    rows_by_original_split: Counter[str] = Counter()
    rows_with_experiment_split = 0
    source_partition_violations: list[dict[str, Any]] = []
    total = 0

    try:
        handle = Path(rows_path).open("r", encoding="utf-8")
    except OSError as exc:
        raise SourceAuditError(f"Cannot open canonical JSONL: {exc}") from exc

    with handle:
        for line_no, line in enumerate(handle, 1):
            if not line.strip():
                continue
            total += 1
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise SourceAuditError(f"Invalid JSON at line {line_no}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise SourceAuditError(f"Line {line_no} must be a JSON object.")

            missing = [field for field in _REQUIRED if field not in row]
            if missing:
                raise SourceAuditError(f"Line {line_no} missing provenance fields: {missing}")
            for field in (
                "source_id", "repository", "commit", "file_path", "raw_file_sha256",
                "license", "original_split", "row_id", "group_id", "lineage_id", "text",
            ):
                if not isinstance(row[field], str) or not row[field].strip():
                    raise SourceAuditError(f"Line {line_no} requires non-empty {field}.")
            if not isinstance(row["domain"], str) or not isinstance(row["intent"], str):
                raise SourceAuditError(f"Line {line_no}: domain and intent must be strings.")
            if not _SHA256_RE.fullmatch(row["raw_file_sha256"]):
                raise SourceAuditError(f"Line {line_no} has an invalid raw_file_sha256.")

            pin_key = (
                row["source_id"], row["repository"], row["commit"], row["file_path"]
            )
            pin = pins.get(pin_key)
            if pin is None:
                raise SourceAuditError(
                    f"Line {line_no} references an unpinned file or a file without raw SHA-256."
                )
            if row["raw_file_sha256"] != pin["raw_file_sha256"]:
                raise SourceAuditError(f"Line {line_no} raw SHA-256 differs from manifest.")
            if row["license"] != pin["license"]:
                raise SourceAuditError(f"Line {line_no} license differs from manifest.")

            _validate_adapter_group_contract(row, line_no)

            experiment_split = row.get("experiment_split") or ""
            if not isinstance(experiment_split, str):
                raise SourceAuditError(f"Line {line_no}: experiment_split must be a string.")
            experiment_split = experiment_split.strip()
            if experiment_split and experiment_split.casefold() not in _ALLOWED_EXPERIMENT_SPLITS:
                raise SourceAuditError(
                    f"Line {line_no} has an unknown experiment_split: {experiment_split!r}"
                )
            source_tokens = set(re.split(r"[^a-z0-9]+", row["original_split"].casefold()))
            experiment_key = experiment_split.casefold()
            test_holdout_targets = {
                "confirmatory", "holdout", "reserved", "source_test",
                "official_test", "test",
            }
            development_tokens = {
                "dev", "devel", "validation", "valid", "eval", "evaluation",
                "holdout", "heldout",
            }
            if experiment_key and "test" in source_tokens and experiment_key not in test_holdout_targets:
                source_partition_violations.append({
                    "line": line_no,
                    "source_id": row["source_id"],
                    "file_path": row["file_path"],
                    "original_split": row["original_split"],
                    "experiment_split": experiment_split,
                    "reason": "official_source_test_must_remain_confirmatory_or_reserved",
                    "row_id": row["row_id"],
                })
            elif experiment_key in {"train", "training", "fit"} and source_tokens & development_tokens:
                source_partition_violations.append({
                    "line": line_no,
                    "source_id": row["source_id"],
                    "file_path": row["file_path"],
                    "original_split": row["original_split"],
                    "experiment_split": experiment_split,
                    "reason": "source_development_or_holdout_partition_cannot_enter_fit",
                    "row_id": row["row_id"],
                })

            identity = (
                row["source_id"], row["repository"], row["commit"],
                row["file_path"], row["row_id"],
            )
            if identity in row_ids:
                raise SourceAuditError(f"Duplicate row_id at line {line_no}: {row['row_id']!r}")
            row_ids.add(identity)

            if not row["text"].strip():
                raise SourceAuditError(f"Line {line_no} contains empty text.")
            primary_text = normalize_primary(row["text"])
            nfkc_text = normalize_nfkc(row["text"])
            if not primary_text or not nfkc_text:
                raise SourceAuditError(f"Line {line_no} normalizes to empty text.")

            meta = {
                "source_id": row["source_id"],
                "file_path": row["file_path"],
                "original_split": row["original_split"],
                "domain": row["domain"],
                "intent": row["intent"],
                "row_id": row["row_id"],
                "group_id": row["group_id"],
                "lineage_id": row["lineage_id"],
                "experiment_split": experiment_split,
            }
            primary_hash = _digest(primary_text)
            nfkc_hash = _digest(nfkc_text)
            primary_bucket = primary.setdefault(primary_hash, _bucket())
            nfkc_bucket = nfkc.setdefault(nfkc_hash, _bucket())
            primary_bucket["primary_hashes"].add(primary_hash)
            nfkc_bucket["primary_hashes"].add(primary_hash)
            _add(primary_bucket, meta)
            _add(nfkc_bucket, meta)

            rows_by_source[row["source_id"]] += 1
            rows_by_original_split[row["original_split"]] += 1
            group_key = (row["lineage_id"], row["group_id"])
            entry = group_splits.setdefault(group_key, {
                "experiment_splits": set(), "source_splits": set(),
                "source_ids": set(), "rows": [],
            })
            entry["source_splits"].add(row["original_split"])
            entry["source_ids"].add(row["source_id"])
            if experiment_split:
                rows_with_experiment_split += 1
                entry["experiment_splits"].add(experiment_split)
            if len(entry["rows"]) < 10:
                entry["rows"].append({
                    "source_id": row["source_id"],
                    "row_id": row["row_id"],
                    "file_path": row["file_path"],
                    "original_split": row["original_split"],
                    "experiment_split": experiment_split or None,
                })

    primary_dups = {k: v for k, v in primary.items() if v["count"] > 1}
    nfkc_dups = {k: v for k, v in nfkc.items() if v["count"] > 1}
    nfkc_only_dups = {
        k: v for k, v in nfkc_dups.items() if len(v["primary_hashes"]) > 1
    }
    ordered_primary = sorted(primary_dups.items(), key=lambda x: (-x[1]["count"], x[0]))
    ordered_nfkc = sorted(nfkc_dups.items(), key=lambda x: (-x[1]["count"], x[0]))

    group_conflicts = []
    original_group_conflicts = []
    for (lineage_id, group_id), entry in sorted(group_splits.items()):
        if len(entry["experiment_splits"]) > 1:
            group_conflicts.append({
                "lineage_id": lineage_id,
                "group_id": group_id,
                "experiment_splits": sorted(entry["experiment_splits"]),
                "original_splits": sorted(entry["source_splits"]),
                "rows": entry["rows"],
            })
        if len(entry["source_splits"]) > 1:
            original_group_conflicts.append({
                "lineage_id": lineage_id,
                "group_id": group_id,
                "source_ids": sorted(entry["source_ids"]),
                "original_splits": sorted(entry["source_splits"]),
                "experiment_splits": sorted(entry["experiment_splits"]),
                "rows": entry["rows"],
            })

    cross_source = sum(len(v["source_ids"]) > 1 for v in primary_dups.values())
    cross_lineage = sum(len(v["lineage_ids"]) > 1 for v in primary_dups.values())
    cross_original = sum(len(v["source_splits"]) > 1 for v in primary_dups.values())
    cross_experiment = sum(len(v["experiment_splits"]) > 1 for v in primary_dups.values())
    intent_conflicts = sum(
        any(len(values) > 1 for values in v["intents_by_source"].values())
        for v in primary_dups.values()
    )

    if rows_with_experiment_split == 0:
        experiment_status = "not_assigned"
    elif rows_with_experiment_split != total:
        experiment_status = "partial"
    elif group_conflicts or original_group_conflicts:
        experiment_status = "leakage_detected"
    else:
        experiment_status = "group_isolation_pass"

    blockers = []
    if not ingestion_authorized:
        blockers.append("source_manifest_ingestion_not_authorized")
    if primary_dups:
        blockers.append("exact_duplicates_require_quarantine_or_adjudication")
    if nfkc_only_dups:
        blockers.append("unicode_nfkc_compatibility_collisions_require_review")
    if cross_original:
        blockers.append("exact_duplicates_cross_original_source_splits")
    if group_conflicts:
        blockers.append("same_lineage_group_assigned_to_multiple_experiment_splits")
    if original_group_conflicts:
        blockers.append("same_lineage_group_spans_multiple_original_source_splits")
    if source_partition_violations:
        blockers.append("source_test_or_development_partition_policy_violation")
    if experiment_status != "group_isolation_pass":
        blockers.append("experiment_group_isolation_not_proven")

    return {
        "schema_version": "1.0",
        "audit_status": "complete",
        "gate_status": "BLOCKED" if blockers else "PASS",
        "gate_blockers": blockers,
        "audit_scope": "exact_normalized_text_duplicates_and_group_split_integrity_only",
        "normalization": {
            "primary": "whitespace-collapse + strip + casefold (AMORPH-compatible)",
            "secondary": "Unicode NFKC + primary normalization",
            "hash": "SHA-256 of normalized UTF-8 bytes",
            "raw_texts_stored_in_report": False,
            "near_duplicate_detection": "not_performed",
        },
        "rows_total": total,
        "unique_primary_text_hashes": len(primary),
        "primary_duplicate_groups": len(primary_dups),
        "primary_duplicate_excess_rows": sum(v["count"] - 1 for v in primary_dups.values()),
        "cross_source_duplicate_groups": cross_source,
        "cross_lineage_duplicate_groups": cross_lineage,
        "cross_original_split_duplicate_groups": cross_original,
        "cross_experiment_split_duplicate_groups": cross_experiment,
        "within_source_intent_conflict_groups": intent_conflicts,
        "unique_nfkc_text_hashes": len(nfkc),
        "nfkc_duplicate_groups": len(nfkc_dups),
        "nfkc_duplicate_excess_rows": sum(v["count"] - 1 for v in nfkc_dups.values()),
        "nfkc_compatibility_collision_groups": len(nfkc_only_dups),
        "experiment_split_status": experiment_status,
        "rows_with_experiment_split": rows_with_experiment_split,
        "group_split_conflict_groups": len(group_conflicts),
        "original_group_split_conflict_groups": len(original_group_conflicts),
        "source_partition_policy_violation_rows": len(source_partition_violations),
        "source_partition_policy_violation_preview": source_partition_violations[:100],
        "original_group_split_conflict_preview": original_group_conflicts[:100],
        "rows_by_source": dict(sorted(rows_by_source.items())),
        "rows_by_original_split": dict(sorted(rows_by_original_split.items())),
        "primary_duplicate_group_preview": [
            _serialize(k, v) for k, v in ordered_primary[:100]
        ],
        "nfkc_duplicate_group_preview": [
            _serialize(k, v) for k, v in ordered_nfkc[:100]
        ],
        "nfkc_compatibility_collision_preview": [
            _serialize(k, v) for k, v in sorted(
                nfkc_only_dups.items(), key=lambda item: (-item[1]["count"], item[0])
            )[:100]
        ],
        "group_split_conflict_preview": group_conflicts[:100],
        "previews_truncated": {
            "primary_duplicate_groups": len(primary_dups) > 100,
            "nfkc_duplicate_groups": len(nfkc_dups) > 100,
            "nfkc_compatibility_collision_groups": len(nfkc_only_dups) > 100,
            "group_split_conflict_groups": len(group_conflicts) > 100,
            "original_group_split_conflict_groups": len(original_group_conflicts) > 100,
            "source_partition_policy_violation_rows": len(source_partition_violations) > 100,
        },
        "source_manifest_authorization": {
            "ingestion_authorized": ingestion_authorized,
            "training_started": training_started,
            "manifest_status": manifest_document.get("status"),
            "note": "A duplicate/group audit PASS is not ingestion authorization; the manifest must explicitly authorize ingestion.",
        },
        "no_training_or_mutation_performed": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only exact-duplicate and group-leakage audit for pinned source rows."
    )
    parser.add_argument("--manifest", required=True, help="Pinned source registry JSON.")
    parser.add_argument("--rows", required=True, help="Canonical source rows in JSONL format.")
    parser.add_argument("--report", help="Optional path for the JSON report.")
    args = parser.parse_args(argv)
    try:
        report = audit_source_duplicates(args.manifest, args.rows)
    except SourceAuditError as exc:
        print(json.dumps({"audit_status": "invalid_input", "error": str(exc)}, indent=2))
        return 2

    rendered = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        report_path = Path(args.report)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0 if report["gate_status"] == "PASS" else 3


if __name__ == "__main__":
    raise SystemExit(main())
