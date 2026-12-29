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


def make_manifest() -> dict:
    a, b, c, d, e, f = [char * 64 for char in "123456"]
    return {
        "sgd_commit": "a" * 40,
        "sgd_train_tree_sha": "b" * 40,
        "sgd_train_files": [
            {
                "path": f"train/dialogues_{index:03d}.json",
                "git_blob_sha": f"{index:040x}",
                "size_bytes": 100 + index,
            }
            for index in range(1, 128)
        ],
        "schema": {
            "services": ["Banks_1", "Hotels_1"],
            "domains": ["Banks", "Hotels"],
            "service_intent_pairs": [
                "Banks_1::TransferMoney",
                "Hotels_1::BookHotel",
            ],
        },
        "normalization": "Unicode NFKC + lowercase + whitespace collapse + trim.",
        "datasets": {
            "clinc_in_scope": sorted([a, b, c]),
            "clinc_oos": [d],
            "slurp_train": sorted([b, e]),
            "hint3_train": sorted([a, b, f]),
        },
    }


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
    manifest["datasets"]["slurp_train"] = ["f" * 64, "1" * 64]
    write_manifest(path, manifest)

    with pytest.raises(FingerprintAuditError, match="sorted lexicographically"):
        audit_fingerprint_manifest(path)


def test_rejects_duplicate_fingerprints(tmp_path):
    path = tmp_path / "manifest.json"
    manifest = make_manifest()
    manifest["datasets"]["hint3_train"] = ["1" * 64, "1" * 64]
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


def make_source_registry(manifest: dict) -> dict:
    return {
        "source_records": [
            {
                "id": "sgd",
                "repo": "google-research-datasets/dstc8-schema-guided-dialogue",
                "commit": manifest["sgd_commit"],
                "train_dialogue_tree_sha": manifest["sgd_train_tree_sha"],
                "files": copy.deepcopy(manifest["sgd_train_files"]),
            }
        ]
    }


def test_fingerprint_manifest_cross_checks_authoritative_source_registry(tmp_path):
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
    }


def test_fingerprint_manifest_rejects_source_registry_pin_mismatch(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    registry_path = tmp_path / "source_registry.json"
    manifest = make_manifest()
    registry = make_source_registry(manifest)
    registry["source_records"][0]["files"][0]["git_blob_sha"] = "0" * 40
    write_manifest(manifest_path, manifest)
    write_manifest(registry_path, registry)

    with pytest.raises(FingerprintAuditError, match="pin mismatch"):
        audit_fingerprint_manifest(manifest_path, registry_path)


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
