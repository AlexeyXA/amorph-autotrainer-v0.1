import json
from pathlib import Path

import pytest

from amorph_autotrainer.source_audit import (
    SourceAuditError,
    audit_source_duplicates,
    main,
)


def make_manifest(path: Path) -> dict:
    manifest = {
        "ingestion_authorized": True,
        "training_started": False,
        "source_records": [
            {
                "id": "source_a",
                "repo": "owner/source-a",
                "commit": "a" * 40,
                "license": "CC BY 4.0",
                "files": [
                    {
                        "path": "data/a.csv",
                        "raw_sha256": "1" * 64,
                        "size_bytes": 100,
                    }
                ],
            },
            {
                "id": "source_b",
                "repo": "owner/source-b",
                "commit": "b" * 40,
                "license": "CC BY 4.0",
                "files": [
                    {
                        "path": "data/b.csv",
                        "raw_sha256": "2" * 64,
                        "size_bytes": 200,
                    }
                ],
            },
        ]
    }
    path.write_text(json.dumps(manifest), encoding="utf-8")
    return manifest


def row(
    *,
    source_id: str = "source_a",
    repository: str = "owner/source-a",
    commit: str = "a" * 40,
    file_path: str = "data/a.csv",
    raw_file_sha256: str = "1" * 64,
    text: str = "Example text",
    row_id: str = "row-1",
    group_id: str = "conversation-1",
    lineage_id: str = "root-a",
    intent: str = "example",
    original_split: str = "train",
    experiment_split: str = "train",
) -> dict:
    return {
        "source_id": source_id,
        "repository": repository,
        "commit": commit,
        "file_path": file_path,
        "raw_file_sha256": raw_file_sha256,
        "license": "CC BY 4.0",
        "original_split": original_split,
        "domain": "demo",
        "intent": intent,
        "row_id": row_id,
        "group_id": group_id,
        "lineage_id": lineage_id,
        "experiment_split": experiment_split,
        "text": text,
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows),
        encoding="utf-8",
    )


def test_detects_cross_source_exact_duplicates_and_group_leakage(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(text="Hello   World", row_id="a-1", group_id="dialogue-42",
            lineage_id="dialogue-family", experiment_split="train"),
        row(
            source_id="source_b",
            repository="owner/source-b",
            commit="b" * 40,
            file_path="data/b.csv",
            raw_file_sha256="2" * 64,
            text=" hello world ",
            row_id="b-1",
            group_id="dialogue-42",
            lineage_id="dialogue-family",
            intent="salutation",
            experiment_split="confirmatory",
        ),
    ])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["audit_status"] == "complete"
    assert report["gate_status"] == "BLOCKED"
    assert report["primary_duplicate_groups"] == 1
    assert report["primary_duplicate_excess_rows"] == 1
    assert report["cross_source_duplicate_groups"] == 1
    assert report["cross_lineage_duplicate_groups"] == 0
    assert report["group_split_conflict_groups"] == 1
    assert report["experiment_split_status"] == "leakage_detected"
    assert "exact_duplicates_require_quarantine_or_adjudication" in report["gate_blockers"]
    preview = report["primary_duplicate_group_preview"][0]
    assert preview["within_source_intent_conflict"] is False
    assert preview["cross_experiment_split"] is True
    assert "Hello" not in json.dumps(report)


def test_secondary_nfkc_audit_finds_compatibility_text_collision(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(text="ＡＢＣ", row_id="a-1", experiment_split="train"),
        row(text="ABC", row_id="a-2", group_id="conversation-2",
            experiment_split="train"),
    ])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["primary_duplicate_groups"] == 0
    assert report["nfkc_duplicate_groups"] == 1
    assert report["nfkc_duplicate_excess_rows"] == 1
    assert report["nfkc_compatibility_collision_groups"] == 1
    assert report["gate_status"] == "BLOCKED"
    assert "unicode_nfkc_compatibility_collisions_require_review" in report["gate_blockers"]


def test_manifest_file_hash_mismatch_fails_closed(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    bad = row(raw_file_sha256="f" * 64)
    write_jsonl(rows_path, [bad])

    with pytest.raises(SourceAuditError, match="raw SHA-256 differs"):
        audit_source_duplicates(manifest_path, rows_path)


def test_missing_required_provenance_field_fails_closed(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    bad = row()
    del bad["original_split"]
    write_jsonl(rows_path, [bad])

    with pytest.raises(SourceAuditError, match="missing provenance fields"):
        audit_source_duplicates(manifest_path, rows_path)


def test_group_reused_within_one_experiment_split_is_not_leakage(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(text="first turn", row_id="turn-1", group_id="dialogue-9"),
        row(text="second turn", row_id="turn-2", group_id="dialogue-9"),
    ])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["experiment_split_status"] == "group_isolation_pass"
    assert report["group_split_conflict_groups"] == 0
    assert report["gate_status"] == "PASS"


def test_duplicate_row_id_fails_closed(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(text="one", row_id="same-id"),
        row(text="two", row_id="same-id"),
    ])

    with pytest.raises(SourceAuditError, match="Duplicate row_id"):
        audit_source_duplicates(manifest_path, rows_path)


def test_official_source_test_partition_cannot_be_used_for_training(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(
            text="official test example",
            row_id="official-test-1",
            original_split="dataset/v1/test",
            experiment_split="train",
        ),
    ])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["source_partition_policy_violation_rows"] == 1
    assert report["gate_status"] == "BLOCKED"
    assert "source_test_or_development_partition_policy_violation" in report["gate_blockers"]
    assert report["source_partition_policy_violation_preview"][0]["reason"] == (
        "official_source_test_must_remain_confirmatory_or_reserved"
    )


def test_source_group_cannot_span_original_train_and_test_partitions(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(
            text="original train turn",
            row_id="train-turn",
            group_id="dialogue-shared",
            lineage_id="dialogue-lineage",
            original_split="train",
            experiment_split="confirmatory",
        ),
        row(
            text="original test turn",
            row_id="test-turn",
            group_id="dialogue-shared",
            lineage_id="dialogue-lineage",
            original_split="test",
            experiment_split="confirmatory",
        ),
    ])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["group_split_conflict_groups"] == 0
    assert report["original_group_split_conflict_groups"] == 1
    assert report["experiment_split_status"] == "leakage_detected"
    assert report["gate_status"] == "BLOCKED"
    assert "same_lineage_group_spans_multiple_original_source_splits" in report["gate_blockers"]


def test_source_dev_partition_cannot_be_mapped_to_fit(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(
            text="dev example",
            row_id="dev-1",
            original_split="dev",
            experiment_split="train",
        ),
    ])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["source_partition_policy_violation_rows"] == 1
    assert report["gate_status"] == "BLOCKED"



def test_manifest_ingestion_not_authorized_keeps_gate_blocked(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = make_manifest(manifest_path)
    manifest["ingestion_authorized"] = False
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_jsonl(rows_path, [
        row(text="single row", row_id="one", experiment_split="train"),
    ])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["source_manifest_authorization"]["ingestion_authorized"] is False
    assert report["gate_status"] == "BLOCKED"
    assert "source_manifest_ingestion_not_authorized" in report["gate_blockers"]


def test_unknown_experiment_split_fails_closed(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(text="single row", row_id="one", experiment_split="confrimatory"),
    ])

    with pytest.raises(SourceAuditError, match="unknown experiment_split"):
        audit_source_duplicates(manifest_path, rows_path)



def test_cli_returns_blocked_exit_code_when_gate_is_blocked(tmp_path, capsys):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    make_manifest(manifest_path)
    write_jsonl(rows_path, [
        row(text="single row", row_id="one", experiment_split=""),
    ])

    exit_code = main([
        "--manifest", str(manifest_path),
        "--rows", str(rows_path),
    ])

    captured = capsys.readouterr()
    assert exit_code == 3
    assert '"gate_status": "BLOCKED"' in captured.out


@pytest.mark.parametrize("bad_manifest", [
    [],
    {"source_records": ["not-an-object"]},
])
def test_malformed_manifest_root_or_source_entry_returns_typed_error(tmp_path, bad_manifest):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest_path.write_text(json.dumps(bad_manifest), encoding="utf-8")
    write_jsonl(rows_path, [])

    with pytest.raises(SourceAuditError):
        audit_source_duplicates(manifest_path, rows_path)


def test_manifest_file_entry_must_be_an_object(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = make_manifest(manifest_path)
    manifest["source_records"][0]["files"].append("not-an-object")
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_jsonl(rows_path, [])

    with pytest.raises(SourceAuditError, match="files\\[1\\] must be an object"):
        audit_source_duplicates(manifest_path, rows_path)


def test_manifest_rejects_duplicate_source_ids_even_with_different_pins(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = make_manifest(manifest_path)
    duplicate = dict(manifest["source_records"][0])
    duplicate["repo"] = "owner/another-source"
    duplicate["commit"] = "c" * 40
    duplicate["files"] = []
    manifest["source_records"].append(duplicate)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_jsonl(rows_path, [])

    with pytest.raises(SourceAuditError, match="Duplicate source record id"):
        audit_source_duplicates(manifest_path, rows_path)


def test_sgd_group_identity_cannot_be_forged_to_hide_dialogue_leakage(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = {
        "ingestion_authorized": True,
        "training_started": False,
        "source_records": [{
            "id": "sgd",
            "repo": "google-research-datasets/dstc8-schema-guided-dialogue",
            "commit": "c" * 40,
            "license": "CC BY-SA 4.0",
            "files": [{
                "path": "train/dialogues_001.json",
                "raw_sha256": "3" * 64,
                "size_bytes": 100,
            }],
        }],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    forged = {
        "source_id": "sgd",
        "repository": "google-research-datasets/dstc8-schema-guided-dialogue",
        "commit": "c" * 40,
        "file_path": "train/dialogues_001.json",
        "raw_file_sha256": "3" * 64,
        "license": "CC BY-SA 4.0",
        "original_split": "train",
        "domain": "Calendar",
        "intent": "GetEvents",
        "row_id": "dialogue-001:turn:0:service:Calendar_1:intent:GetEvents",
        "group_id": "sgd:forged-independent-row",
        "lineage_id": "sgd",
        "experiment_split": "train",
        "text": "find my events",
    }
    write_jsonl(rows_path, [forged])

    with pytest.raises(SourceAuditError, match="group_id must reconstruct the indivisible SGD dialogue_id"):
        audit_source_duplicates(manifest_path, rows_path)


def test_taskmaster_group_identity_must_follow_conversation_id(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = {
        "ingestion_authorized": True,
        "training_started": False,
        "source_records": [{
            "id": "taskmaster2",
            "repo": "google-research-datasets/Taskmaster",
            "commit": "d" * 40,
            "license": "CC BY 4.0",
            "files": [{
                "path": "TM-2-2020/data/movies.json",
                "raw_sha256": "4" * 64,
                "size_bytes": 100,
            }],
        }],
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    forged = {
        "source_id": "taskmaster2",
        "repository": "google-research-datasets/Taskmaster",
        "commit": "d" * 40,
        "file_path": "TM-2-2020/data/movies.json",
        "raw_file_sha256": "4" * 64,
        "license": "CC BY 4.0",
        "original_split": "full",
        "domain": "movies",
        "intent": "instruction-1",
        "row_id": "conversation-001:turn:0",
        "group_id": "taskmaster2:forged-row",
        "lineage_id": "taskmaster2",
        "experiment_split": "train",
        "text": "find a movie",
    }
    write_jsonl(rows_path, [forged])

    with pytest.raises(SourceAuditError, match="group_id must reconstruct the indivisible Taskmaster-2 conversation_id"):
        audit_source_duplicates(manifest_path, rows_path)


def test_explicit_lineage_only_source_without_files_does_not_block_audit(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = make_manifest(manifest_path)
    manifest["source_records"].append({
        "id": "bavard_meta",
        "repo": "bavard-ai/nlu-meta-dataset",
        "commit": "d" * 40,
        "license": "mixed; inspect upstream source-specific licenses",
        "role": "lineage_index_only_not_independent",
    })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_jsonl(rows_path, [row()])

    report = audit_source_duplicates(manifest_path, rows_path)

    assert report["audit_status"] == "complete"
    assert report["rows_by_source"] == {"source_a": 1}


def test_non_lineage_source_without_files_still_fails_closed(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = make_manifest(manifest_path)
    manifest["source_records"].append({
        "id": "missing_payload",
        "repo": "owner/missing-payload",
        "commit": "d" * 40,
        "license": "CC BY 4.0",
    })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_jsonl(rows_path, [row()])

    with pytest.raises(SourceAuditError, match="files must be a list"):
        audit_source_duplicates(manifest_path, rows_path)


def test_lineage_only_bavard_record_cannot_authorize_a_canonical_row(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    rows_path = tmp_path / "rows.jsonl"
    manifest = make_manifest(manifest_path)
    manifest["source_records"].append({
        "id": "bavard_meta",
        "repo": "bavard-ai/nlu-meta-dataset",
        "commit": "d" * 40,
        "license": "mixed; inspect upstream source-specific licenses",
        "role": "lineage_index_only_not_independent",
    })
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    write_jsonl(rows_path, [row(
        source_id="bavard_meta",
        repository="bavard-ai/nlu-meta-dataset",
        commit="d" * 40,
        file_path="data/derived.jsonl",
        raw_file_sha256="d" * 64,
        row_id="derived-row-1",
        group_id="bavard:derived-row-1",
        lineage_id="bavard_meta",
    )])

    with pytest.raises(SourceAuditError, match="un-pinned file"):
        audit_source_duplicates(manifest_path, rows_path)
