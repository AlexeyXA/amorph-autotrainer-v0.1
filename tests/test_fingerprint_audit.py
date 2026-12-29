from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from amorph_autotrainer.fingerprint_audit import (
    FingerprintAuditError,
    audit_fingerprint_manifest,
    main,
)


def _sha(index: int) -> str:
    return f"{index:064x}"


def _blob(index: int) -> str:
    return f"{index:040x}"


def _pin(path: str, index: int, *, source_id: str | None = None) -> dict:
    return {
        "path": path,
        "git_blob_sha": _blob(index),
        "raw_sha256": _sha(index),
        "size_bytes": 1000 + index,
    }


def make_manifest() -> dict:
    train_files = [
        {
            "path": f"train/dialogues_{index:03d}.json",
            "git_blob_sha": f"{index:040x}",
            "raw_sha256": _sha(900 + index),
            "size_bytes": 100 + index,
        }
        for index in range(1, 128)
    ]

    clinc_pin = _pin("data/data_full.json", 501)
    slurp_pin = _pin("dataset/slurp/train.jsonl", 502)
    hint_pins = [
        _pin("dataset/v1/train/curekart_train.csv", 503),
        _pin("dataset/v1/train/powerplay11_train.csv", 504),
        _pin("dataset/v1/train/sofmattress_train.csv", 505),
    ]
    sgd_schema_pin = _pin("train/schema.json", 506)

    return {
        "sgd_commit": "a" * 40,
        "sgd_train_tree_sha": "b" * 40,
        "sgd_train_files": train_files,
        "sgd_schema_file": {
            "source_id": "sgd",
            "repository": "google-research-datasets/dstc8-schema-guided-dialogue",
            "commit": "a" * 40,
            "license": "CC BY-SA 4.0",
            **sgd_schema_pin,
        },
        "schema": {
            "services": ["Banks_1", "Hotels_1"],
            "domains": ["Banks", "Hotels"],
            "service_intent_pairs": [
                "Banks_1::TransferMoney",
                "Hotels_1::BookHotel",
            ],
        },
        "normalization": (
            "Unicode NFKC + lowercase + whitespace-collapse + trim; punctuation retained."
        ),
        "datasets": {
            "clinc_in_scope": sorted([_sha(1), _sha(2), _sha(3)]),
            "clinc_oos": [_sha(4)],
            "slurp_train": sorted([_sha(2), _sha(5)]),
            "hint3_train": sorted([_sha(1), _sha(2), _sha(6)]),
        },
        "dataset_sources": {
            "clinc_in_scope": {
                "source_id": "clinc150_data_full",
                "repository": "clinc/oos-eval",
                "commit": "c" * 40,
                "license": "CC BY 3.0",
                "partition": "train",
                "files": [clinc_pin],
            },
            "clinc_oos": {
                "source_id": "clinc150_data_full",
                "repository": "clinc/oos-eval",
                "commit": "c" * 40,
                "license": "CC BY 3.0",
                "partition": "oos_train",
                "files": [copy.deepcopy(clinc_pin)],
            },
            "slurp_train": {
                "source_id": "slurp_text",
                "repository": "pswietojanski/slurp",
                "commit": "d" * 40,
                "license": "CC BY 4.0",
                "partition": "train",
                "files": [slurp_pin],
            },
            "hint3_train": {
                "source_id": "hint3_v1",
                "repository": "hellohaptik/HINT3",
                "commit": "e" * 40,
                "license": "ODbL 1.0 database; DBCL 1.0 contents",
                "partition": "train",
                "files": hint_pins,
            },
        },
    }


def make_source_registry(manifest: dict) -> dict:
    """Return an independent copy of the authoritative source registry fixture."""
    source_records = [
        {
            "id": "sgd",
            "repo": "google-research-datasets/dstc8-schema-guided-dialogue",
            "commit": manifest["sgd_commit"],
            "license": "CC BY-SA 4.0",
            "train_dialogue_tree_sha": manifest["sgd_train_tree_sha"],
            "files": copy.deepcopy(manifest["sgd_train_files"])
            + [copy.deepcopy(manifest["sgd_schema_file"])],
        }
    ]

    for source_id in ("clinc150_data_full", "slurp_text", "hint3_v1"):
        descriptor = next(
            item
            for item in manifest["dataset_sources"].values()
            if item["source_id"] == source_id
        )
        source_records.append(
            {
                "id": source_id,
                "repo": descriptor["repository"],
                "commit": descriptor["commit"],
                "license": descriptor["license"],
                "files": copy.deepcopy(descriptor["files"]),
            }
        )
    return {"source_records": source_records}


def write_manifest(path: Path, manifest: dict) -> None:
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_hash_only_fingerprint_audit_computes_exact_set_intersections(tmp_path):
    path = tmp_path / "manifest.json"
    write_manifest(path, make_manifest())

    report = audit_fingerprint_manifest(path)

    assert report["audit_status"] == "complete"
    assert report["source_revision"]["sgd_train_dialogue_shards"] == 127
    assert report["source_revision"]["sgd_train_dialogue_shard_bytes"] == sum(
        100 + index for index in range(1, 128)
    )
    assert report["schema_counts"] == {
        "services": 2,
        "domains": 2,
        "service_intent_pairs": 2,
    }
    assert report["fingerprint_counts"] == {
        "clinc_in_scope": 3,
        "clinc_oos": 1,
        "slurp_train": 2,
        "hint3_train": 3,
    }
    assert report["exact_set_intersections"] == {
        "clinc_in_scope_vs_clinc_oos": 0,
        "clinc_in_scope_vs_slurp_train": 1,
        "clinc_in_scope_vs_hint3_train": 2,
        "clinc_oos_vs_slurp_train": 0,
        "clinc_oos_vs_hint3_train": 0,
        "slurp_train_vs_hint3_train": 1,
        "clinc_in_scope_slurp_hint3_triple_intersection": 1,
        "hint3_unique_texts_matching_clinc_or_slurp": 2,
    }
    assert report["individual_fingerprints_emitted"] is False
    assert report["raw_utterances_present"] is False


def test_rejects_missing_or_non_contiguous_sgd_shard(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()
    manifest["sgd_train_files"].pop(40)
    write_manifest(path, manifest)

    with pytest.raises(FingerprintAuditError, match="exactly 127"):
        audit_fingerprint_manifest(path)


def test_rejects_invalid_or_unsorted_fingerprint(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()
    manifest["datasets"]["slurp_train"] = [_sha(6), _sha(1)]
    write_manifest(path, manifest)

    with pytest.raises(FingerprintAuditError, match="sorted lexicographically"):
        audit_fingerprint_manifest(path)


def test_rejects_duplicate_fingerprints(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()
    manifest["datasets"]["hint3_train"] = [_sha(1), _sha(1)]
    write_manifest(path, manifest)

    with pytest.raises(FingerprintAuditError, match="sorted|duplicate"):
        audit_fingerprint_manifest(path)


def test_rejects_bad_schema_service_domain_relationship(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()
    manifest["schema"]["domains"] = ["Banks"]
    write_manifest(path, manifest)

    with pytest.raises(FingerprintAuditError, match="domain"):
        audit_fingerprint_manifest(path)


def test_fingerprint_manifest_cross_checks_all_authoritative_source_pins(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    registry_path = tmp_path / "source_registry.json"
    manifest = make_manifest()
    write_manifest(manifest_path, manifest)
    write_manifest(registry_path, make_source_registry(manifest))

    report = audit_fingerprint_manifest(manifest_path, registry_path)

    assert report["source_registry_cross_check"] == {
        "cross_checked": True,
        "sgd_dialogue_shards_matched": 127,
        "sgd_commit_matched": True,
        "sgd_train_tree_sha_matched": True,
        "sgd_dialogue_raw_sha256_pins_matched": 127,
        "sgd_schema_file_matched": True,
        "dataset_file_references_matched": 6,
        "dataset_unique_source_files_matched": 5,
    }


@pytest.mark.parametrize(
    ("source_id", "file_path"),
    [
        ("sgd", "train/dialogues_001.json"),
        ("sgd", "train/schema.json"),
        ("clinc150_data_full", "data/data_full.json"),
        ("slurp_text", "dataset/slurp/train.jsonl"),
        ("hint3_v1", "dataset/v1/train/curekart_train.csv"),
    ],
)
def test_fingerprint_manifest_rejects_source_registry_pin_mismatch(
    tmp_path, source_id, file_path
):
    manifest_path = tmp_path / "manifest.json"
    registry_path = tmp_path / "source_registry.json"
    manifest = make_manifest()
    registry = make_source_registry(manifest)
    record = next(item for item in registry["source_records"] if item["id"] == source_id)
    pin = next(item for item in record["files"] if item["path"] == file_path)
    pin["git_blob_sha"] = "0" * 40
    write_manifest(manifest_path, manifest)
    write_manifest(registry_path, registry)

    with pytest.raises(FingerprintAuditError, match="pin mismatch"):
        audit_fingerprint_manifest(manifest_path, registry_path)


def test_fingerprint_manifest_rejects_wrong_partition_or_source_mapping(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()
    manifest["dataset_sources"]["clinc_oos"]["partition"] = "test"
    write_manifest(path, manifest)

    with pytest.raises(FingerprintAuditError, match="partition"):
        audit_fingerprint_manifest(path)


def test_cli_writes_machine_readable_summary(tmp_path, capsys):
    manifest_path = tmp_path / "manifest.json"
    registry_path = tmp_path / "source_registry.json"
    report_path = tmp_path / "report.json"
    manifest = make_manifest()
    write_manifest(manifest_path, manifest)
    write_manifest(registry_path, make_source_registry(manifest))

    exit_code = main([
        "--manifest", str(manifest_path),
        "--source-registry", str(registry_path),
        "--report", str(report_path),
    ])

    captured = capsys.readouterr()
    assert exit_code == 0
    assert '"audit_status": "complete"' in captured.out
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["exact_set_intersections"]["clinc_in_scope_vs_slurp_train"] == 1
    assert saved["source_registry_cross_check"]["sgd_dialogue_shards_matched"] == 127


def test_fingerprint_manifest_rejects_missing_sgd_raw_sha256_pin(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()
    del manifest["sgd_train_files"][0]["raw_sha256"]
    write_manifest(path, manifest)

    with pytest.raises(FingerprintAuditError, match="raw SHA-256 pin"):
        audit_fingerprint_manifest(path)


def test_fingerprint_manifest_rejects_registry_sgd_raw_sha256_mismatch(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    registry_path = tmp_path / "source_registry.json"
    manifest = make_manifest()
    registry = make_source_registry(manifest)
    registry["source_records"][0]["files"][1]["raw_sha256"] = "0" * 64
    write_manifest(manifest_path, manifest)
    write_manifest(registry_path, registry)

    with pytest.raises(FingerprintAuditError, match="pin mismatch"):
        audit_fingerprint_manifest(manifest_path, registry_path)
