from __future__ import annotations

import csv
import hashlib
import io
import json
from pathlib import Path

import pytest

import amorph_autotrainer.canonical_export as canonical_export
from amorph_autotrainer.canonical_export import (
    CanonicalExportError,
    ExportAuthorizationError,
    export_canonical_rows,
    preflight_export_authorization,
)


def git_blob_sha(raw: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(raw)).encode("ascii") + b"\0" + raw).hexdigest()


def source_record(source_id: str, repo: str, commit: str, files: list[dict]) -> dict:
    return {
        "id": source_id,
        "repo": repo,
        "commit": commit,
        "license": "CC BY 4.0",
        "export_authorized": True,
        "license_review_status": "approved",
        "files": files,
    }


def write_pin(
    root: Path,
    source_id: str,
    repo_path: str,
    relative_path: str,
    raw: bytes,
) -> dict:
    target = root / source_id / relative_path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(raw)
    return {
        "path": relative_path,
        "git_blob_sha": git_blob_sha(raw),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }


def make_manifest(path: Path, sources: list[dict], *, authorized: bool) -> None:
    path.write_text(
        json.dumps(
            {
                "ingestion_authorized": authorized,
                "training_started": False,
                "source_records": sources,
            }
        ),
        encoding="utf-8",
    )


def csv_bytes(headers: list[str], rows: list[list[str]]) -> bytes:
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(headers)
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8")


def test_global_ingestion_gate_blocks_before_source_or_output_access(tmp_path):
    manifest = tmp_path / "manifest.json"
    make_manifest(
        manifest,
        [
            source_record(
                "clinc150_data_full",
                "clinc/oos-eval",
                "a" * 40,
                [{"path": "data/data_full.json"}],
            )
        ],
        authorized=False,
    )
    source_root = tmp_path / "missing-sources"
    output = tmp_path / "not-created" / "rows.jsonl"

    with pytest.raises(ExportAuthorizationError, match="ingestion_authorized"):
        export_canonical_rows(
            manifest, source_root, ["clinc150_data_full"], output
        )

    assert not source_root.exists()
    assert not output.parent.exists()
    assert not output.exists()


@pytest.mark.parametrize(
    ("export_authorized", "license_status", "expected_message"),
    [
        (False, "approved", "export_authorized"),
        (True, "pending", "license_review_status"),
        (True, None, "license_review_status"),
    ],
)
def test_per_source_approval_is_required(
    tmp_path, export_authorized, license_status, expected_message
):
    manifest = tmp_path / "manifest.json"
    source = source_record(
        "banking77",
        "PolyAI-LDN/task-specific-datasets",
        "b" * 40,
        [],
    )
    source["export_authorized"] = export_authorized
    source["license_review_status"] = license_status
    make_manifest(manifest, [source], authorized=True)

    with pytest.raises(ExportAuthorizationError, match=expected_message):
        export_canonical_rows(
            manifest, tmp_path / "sources", ["banking77"], tmp_path / "rows.jsonl"
        )


def test_clinc_and_banking_export_preserves_original_train_partitions_and_pins(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "canonical" / "rows.jsonl"

    clinc_raw = json.dumps(
        {
            "train": [
                [" transfer money now ", "transfer_money"],
                ["check the current balance", "balance"],
            ],
            "oos_train": [["find a taxi in town", "oos"]],
            "val": [["ignored validation row", "ignored"]],
            "test": [["ignored test row", "ignored"]],
        }
    ).encode("utf-8")
    clinc_pin = write_pin(
        root, "clinc150_data_full", "clinc/oos-eval",
        "data/data_full.json", clinc_raw,
    )
    # Current registry uses the historical `sha256` key for CLINC/Banking77.
    clinc_pin["sha256"] = clinc_pin.pop("raw_sha256")
    clinc = source_record(
        "clinc150_data_full",
        "clinc/oos-eval",
        "a" * 40,
        [clinc_pin],
    )

    banking_raw = csv_bytes(
        ["text", "category"],
        [
            ["my card was swallowed, at the ATM", "cash_withdrawal"],
            ["I want to change my pin", "cash_withdrawal"],
        ],
    )
    banking_pin = write_pin(
        root, "banking77", "PolyAI-LDN/task-specific-datasets",
        "banking_data/train.csv", banking_raw,
    )
    banking_pin["sha256"] = banking_pin.pop("raw_sha256")
    banking = source_record(
        "banking77",
        "PolyAI-LDN/task-specific-datasets",
        "b" * 40,
        [banking_pin],
    )
    make_manifest(manifest_path, [clinc, banking], authorized=True)

    report = export_canonical_rows(
        manifest_path,
        root,
        ["clinc150_data_full", "banking77"],
        output,
    )
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert report["export_status"] == "complete"
    assert report["rows_written"] == 5
    assert report["rows_by_source"] == {
        "banking77": 2,
        "clinc150_data_full": 3,
    }
    assert len(rows) == 5
    clinc_transfer = next(
        row for row in rows
        if row["source_id"] == "clinc150_data_full" and row["intent"] == "transfer_money"
    )
    assert clinc_transfer["text"] == " transfer money now "
    assert {row["original_split"] for row in rows if row["source_id"] == "clinc150_data_full"} == {
        "train", "oos_train"
    }
    assert all(row["raw_file_sha256"] for row in rows)
    assert all(row["group_id"] for row in rows)
    assert all(row["lineage_id"] for row in rows)
    assert report["no_training_performed"] is True

    with pytest.raises(CanonicalExportError, match="refusing overwrite"):
        export_canonical_rows(
            manifest_path,
            root,
            ["clinc150_data_full", "banking77"],
            output,
        )


def test_slurp_export_uses_slurp_id_and_shared_hwu_lineage(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    raw = (
        json.dumps({"slurp_id": 41, "sentence": "check my calendar", "intent": "calendar_query", "scenario": "calendar"})
        + "\n"
        + json.dumps({"slurp_id": 42, "sentence": "book a table", "intent": "restaurant_reservation", "scenario": "restaurant"})
        + "\n"
    ).encode("utf-8")
    pin = write_pin(root, "slurp_text", "pswietojanski/slurp", "dataset/slurp/train.jsonl", raw)
    source = source_record("slurp_text", "pswietojanski/slurp", "c" * 40, [pin])
    make_manifest(manifest_path, [source], authorized=True)

    report = export_canonical_rows(manifest_path, root, ["slurp_text"], output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert report["rows_written"] == 2
    assert {row["row_id"] for row in rows} == {"41", "42"}
    assert {row["lineage_id"] for row in rows} == {"slurp_hwu_text_family"}
    assert {row["domain"] for row in rows} == {"calendar", "restaurant"}


def test_hint3_export_keeps_bot_as_parent_group(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    paths = [
        "dataset/v1/train/curekart_train.csv",
        "dataset/v1/train/powerplay11_train.csv",
        "dataset/v1/train/sofmattress_train.csv",
    ]
    files = []
    for index, path in enumerate(paths):
        bot = Path(path).stem.removesuffix("_train")
        raw = csv_bytes(["sentence", "label"], [[f"sample question {index}", f"intent_{index}"]])
        files.append(write_pin(root, "hint3_v1", "hellohaptik/HINT3", path, raw))
    source = source_record("hint3_v1", "hellohaptik/HINT3", "d" * 40, files)
    make_manifest(manifest_path, [source], authorized=True)

    report = export_canonical_rows(manifest_path, root, ["hint3_v1"], output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert report["rows_written"] == 3
    assert {row["group_id"] for row in rows} == {
        "hint3_v1:bot:curekart",
        "hint3_v1:bot:powerplay11",
        "hint3_v1:bot:sofmattress",
    }
    assert {row["domain"] for row in rows} == {"curekart", "powerplay11", "sofmattress"}


def test_taskmaster_export_keeps_conversation_id_indivisible(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    domains = [
        "flights", "food-ordering", "hotels", "movies", "music",
        "restaurant-search", "sports",
    ]
    files = []
    for index, domain in enumerate(domains):
        conversation_id = "shared-conversation" if index < 2 else f"conversation-{index}"
        raw = json.dumps(
            [
                {
                    "conversation_id": conversation_id,
                    "instruction_id": f"instruction-{domain}",
                    "utterances": [
                        {"index": 0, "speaker": "USER", "text": f"user asks about {domain}"},
                        {"index": 1, "speaker": "ASSISTANT", "text": "system response"},
                    ],
                }
            ]
        ).encode("utf-8")
        files.append(
            write_pin(
                root,
                "taskmaster2",
                "google-research-datasets/Taskmaster",
                f"TM-2-2020/data/{'food-ordering' if domain == 'food-ordering' else domain}.json",
                raw,
            )
        )
    source = source_record(
        "taskmaster2",
        "google-research-datasets/Taskmaster",
        "e" * 40,
        files,
    )
    make_manifest(manifest_path, [source], authorized=True)

    report = export_canonical_rows(manifest_path, root, ["taskmaster2"], output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert report["rows_written"] == 7
    assert len(rows) == 7
    assert sum(row["group_id"] == "taskmaster2:shared-conversation" for row in rows) == 2
    assert all(row["original_split"] == "full" for row in rows)
    assert all(row["intent"] == "" for row in rows)
    assert {
        row["instruction_id"] for row in rows
    } == {f"instruction-{domain}" for domain in domains}


def test_sgd_export_keeps_dialogue_group_and_only_user_turns(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    files = []

    schema_raw = json.dumps([{"service_name": "Calendar_1", "intents": [{"name": "GetEvents"}]}]).encode()
    files.append(write_pin(root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue", "train/schema.json", schema_raw))

    first_shard = [
        {
            "dialogue_id": "dialogue-001",
            "services": ["Calendar_1"],
            "turns": [
                {"speaker": "USER", "utterance": "find my events", "frames": [{"service": "Calendar_1", "actions": [{"act": "INFORM_INTENT", "canonical_values": ["GetEvents"]}]}]},
                {"speaker": "SYSTEM", "utterance": "system text must be excluded", "frames": []},
                {"speaker": "USER", "utterance": "show next week", "frames": [{"service": "Calendar_1", "actions": [{"act": "INFORM", "canonical_values": []}]}]},
            ],
        }
    ]
    for index in range(1, 128):
        relative = f"train/dialogues_{index:03d}.json"
        raw = json.dumps(first_shard if index == 1 else []).encode("utf-8")
        files.append(write_pin(root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue", relative, raw))
    source = source_record(
        "sgd",
        "google-research-datasets/dstc8-schema-guided-dialogue",
        "f" * 40,
        files,
    )
    make_manifest(manifest_path, [source], authorized=True)

    report = export_canonical_rows(manifest_path, root, ["sgd"], output)
    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]

    assert report["rows_written"] == 2
    assert len(rows) == 2
    assert {row["group_id"] for row in rows} == {"sgd:dialogue-001"}
    assert {row["intent"] for row in rows} == {"GetEvents", ""}
    assert not any("system text" in row["text"] for row in rows)
    assert {row["domain"] for row in rows} == {"Calendar"}


def test_export_rejects_file_hash_mismatch_without_leaving_partial_jsonl(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    raw = json.dumps({"train": [["hello", "greeting"]], "oos_train": []}).encode()
    pin = write_pin(root, "clinc150_data_full", "clinc/oos-eval", "data/data_full.json", raw)
    source = source_record("clinc150_data_full", "clinc/oos-eval", "a" * 40, [pin])
    make_manifest(manifest_path, [source], authorized=True)
    (root / "clinc150_data_full" / "data/data_full.json").write_bytes(raw + b"tampered")

    with pytest.raises(CanonicalExportError, match="Byte-size mismatch"):
        export_canonical_rows(manifest_path, root, ["clinc150_data_full"], output)

    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()


def test_export_rejects_unreviewed_or_unknown_source_ids(tmp_path):
    manifest = tmp_path / "manifest.json"
    source = source_record("hwu_annotated", "xliuhw/NLU-Evaluation-Data", "a" * 40, [])
    make_manifest(manifest, [source], authorized=True)

    with pytest.raises(CanonicalExportError, match="no approved canonical adapter"):
        export_canonical_rows(
            manifest, tmp_path / "sources", ["hwu_annotated"], tmp_path / "rows.jsonl"
        )


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ("[]", "CLINC data_full root"),
        ('{"train": [{"text": "hello", "label": "greeting"}], "oos_train": []}', "Malformed CLINC row"),
    ],
)
def test_clinc_malformed_payload_fails_as_controlled_export_error(tmp_path, payload, message):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    raw = payload.encode("utf-8")
    pin = write_pin(root, "clinc150_data_full", "clinc/oos-eval", "data/data_full.json", raw)
    source = source_record("clinc150_data_full", "clinc/oos-eval", "a" * 40, [pin])
    make_manifest(manifest_path, [source], authorized=True)

    with pytest.raises(CanonicalExportError, match=message):
        export_canonical_rows(manifest_path, root, ["clinc150_data_full"], output)

    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()


@pytest.mark.parametrize(
    ("record", "message"),
    [
        ('["not-an-object"]', "must be an object"),
        ('{"slurp_id": [], "sentence": "hello", "intent": "greeting"}', "invalid slurp_id"),
        ('{"slurp_id": 1, "sentence": 17, "intent": "greeting"}', "invalid sentence"),
        ('{"slurp_id": 1, "sentence": "hello", "intent": ["bad"]}', "invalid intent"),
    ],
)
def test_slurp_malformed_jsonl_records_fail_as_controlled_export_error(
    tmp_path, record, message
):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    raw = (record + "\n").encode("utf-8")
    pin = write_pin(root, "slurp_text", "pswietojanski/slurp", "dataset/slurp/train.jsonl", raw)
    source = source_record("slurp_text", "pswietojanski/slurp", "b" * 40, [pin])
    make_manifest(manifest_path, [source], authorized=True)

    with pytest.raises(CanonicalExportError, match=message):
        export_canonical_rows(manifest_path, root, ["slurp_text"], output)

    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()


def test_sgd_malformed_frame_action_structure_fails_closed(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    files = []
    schema_raw = json.dumps([{"service_name": "Calendar_1", "intents": [{"name": "GetEvents"}]}]).encode()
    files.append(write_pin(root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue", "train/schema.json", schema_raw))
    bad_shard = [
        {
            "dialogue_id": "dialogue-bad",
            "services": ["Calendar_1"],
            "turns": [
                {
                    "speaker": "USER",
                    "utterance": "find my events",
                    "frames": [{"service": "Calendar_1", "actions": None}],
                }
            ],
        }
    ]
    for index in range(1, 128):
        relative = f"train/dialogues_{index:03d}.json"
        raw = json.dumps(bad_shard if index == 1 else []).encode("utf-8")
        files.append(write_pin(root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue", relative, raw))
    source = source_record(
        "sgd",
        "google-research-datasets/dstc8-schema-guided-dialogue",
        "f" * 40,
        files,
    )
    make_manifest(manifest_path, [source], authorized=True)

    with pytest.raises(CanonicalExportError, match="actions must be a list"):
        export_canonical_rows(manifest_path, root, ["sgd"], output)

    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()


def test_preflight_reports_all_authorization_blockers_without_reading_source_files(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "not-created" / "rows.jsonl"
    raw = json.dumps({"train": [["hello", "greeting"]], "oos_train": []}).encode()
    pin = {
        "path": "data/data_full.json",
        "git_blob_sha": git_blob_sha(raw),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }
    source = source_record("clinc150_data_full", "clinc/oos-eval", "a" * 40, [pin])
    source["export_authorized"] = False
    source["license_review_status"] = "pending"
    make_manifest(manifest_path, [source], authorized=False)

    report = preflight_export_authorization(manifest_path, ["clinc150_data_full"])

    assert report["preflight_status"] == "blocked"
    assert report["can_export"] is False
    assert "ingestion_authorized is not explicitly true" in report["global_authorization"]["blockers"]
    assert report["sources"][0]["blockers"] == [
        "export_authorized is not explicitly true",
        "license_review_status is not 'approved'",
    ]
    assert report["source_payloads_read"] is False
    assert report["canonical_rows_written"] is False
    assert not root.exists()
    assert not output.parent.exists()


def test_preflight_is_ready_only_when_global_and_source_approvals_and_pins_pass(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    raw = json.dumps({"train": [["hello", "greeting"]], "oos_train": []}).encode()
    pin = {
        "path": "data/data_full.json",
        "git_blob_sha": git_blob_sha(raw),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }
    source = source_record("clinc150_data_full", "clinc/oos-eval", "a" * 40, [pin])
    make_manifest(manifest_path, [source], authorized=True)

    report = preflight_export_authorization(manifest_path, ["clinc150_data_full"])

    assert report["preflight_status"] == "ready"
    assert report["can_export"] is True
    assert report["sources"][0]["file_pin_status"] == "complete"
    assert report["source_payloads_read"] is False


def test_preflight_lists_missing_source_and_unsupported_adapter(tmp_path):
    manifest_path = tmp_path / "manifest.json"
    source = source_record("hwu_annotated", "xliuhw/NLU-Evaluation-Data", "b" * 40, [])
    make_manifest(manifest_path, [source], authorized=True)

    report = preflight_export_authorization(
        manifest_path, ["hwu_annotated", "not_in_registry"]
    )

    assert report["can_export"] is False
    assert "no approved canonical adapter" in report["sources"][0]["blockers"]
    assert "source record is missing" in report["sources"][1]["blockers"]


@pytest.mark.parametrize(
    ("dialogue_services", "frame_service", "intent", "expected_error"),
    [
        (["Weather_1"], "Weather_1", "GetWeather", "absent from pinned train schema"),
        (["Calendar_1"], "Calendar_1", "UnlistedIntent", "absent from pinned train schema"),
    ],
)
def test_sgd_export_rejects_service_or_intent_not_in_train_schema(
    tmp_path, dialogue_services, frame_service, intent, expected_error
):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    files = []
    schema_raw = json.dumps([
        {"service_name": "Calendar_1", "intents": [{"name": "GetEvents"}]}
    ]).encode("utf-8")
    files.append(write_pin(
        root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
        "train/schema.json", schema_raw,
    ))
    shard = [{
        "dialogue_id": "dialogue-invalid",
        "services": dialogue_services,
        "turns": [{
            "speaker": "USER",
            "utterance": "a valid non-empty utterance",
            "frames": [{
                "service": frame_service,
                "actions": [{
                    "act": "INFORM_INTENT",
                    "canonical_values": [intent],
                }],
            }],
        }],
    }]
    for index in range(1, 128):
        relative = f"train/dialogues_{index:03d}.json"
        raw = json.dumps(shard if index == 1 else []).encode("utf-8")
        files.append(write_pin(
            root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
            relative, raw,
        ))
    source = source_record(
        "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
        "f" * 40, files,
    )
    make_manifest(manifest_path, [source], authorized=True)

    with pytest.raises(CanonicalExportError, match=expected_error):
        export_canonical_rows(manifest_path, root, ["sgd"], output)

    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()


def test_sgd_export_rejects_malformed_train_schema_root(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    files = []
    schema_raw = json.dumps({"Calendar_1": ["GetEvents"]}).encode("utf-8")
    files.append(write_pin(
        root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
        "train/schema.json", schema_raw,
    ))
    for index in range(1, 128):
        relative = f"train/dialogues_{index:03d}.json"
        files.append(write_pin(
            root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
            relative, b"[]",
        ))
    source = source_record(
        "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
        "f" * 40, files,
    )
    make_manifest(manifest_path, [source], authorized=True)

    with pytest.raises(CanonicalExportError, match="schema root must be a non-empty list"):
        export_canonical_rows(manifest_path, root, ["sgd"], output)

    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()


def test_sgd_export_rejects_duplicate_dialogue_id_across_shards(tmp_path):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    files = []
    schema_raw = json.dumps([
        {"service_name": "Calendar_1", "intents": [{"name": "GetEvents"}]}
    ]).encode("utf-8")
    files.append(write_pin(
        root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
        "train/schema.json", schema_raw,
    ))
    dialogue = {
        "dialogue_id": "repeated-dialogue",
        "services": ["Calendar_1"],
        "turns": [{
            "speaker": "USER",
            "utterance": "find events",
            "frames": [{
                "service": "Calendar_1",
                "actions": [{
                    "act": "INFORM_INTENT",
                    "canonical_values": ["GetEvents"],
                }],
            }],
        }],
    }
    for index in range(1, 128):
        relative = f"train/dialogues_{index:03d}.json"
        raw = json.dumps([dialogue] if index in (1, 2) else []).encode("utf-8")
        files.append(write_pin(
            root, "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
            relative, raw,
        ))
    source = source_record(
        "sgd", "google-research-datasets/dstc8-schema-guided-dialogue",
        "f" * 40, files,
    )
    make_manifest(manifest_path, [source], authorized=True)

    with pytest.raises(CanonicalExportError, match="Duplicate SGD dialogue_id"):
        export_canonical_rows(manifest_path, root, ["sgd"], output)

    assert not output.exists()
    assert not output.with_name(output.name + ".tmp").exists()


def test_export_never_overwrites_output_created_during_export(tmp_path, monkeypatch):
    root = tmp_path / "sources"
    manifest_path = tmp_path / "manifest.json"
    output = tmp_path / "rows.jsonl"
    raw = json.dumps({"train": [["hello", "greeting"]], "oos_train": []}).encode()
    pin = {
        "path": "data/data_full.json",
        "git_blob_sha": git_blob_sha(raw),
        "raw_sha256": hashlib.sha256(raw).hexdigest(),
        "size_bytes": len(raw),
    }
    source = source_record("clinc150_data_full", "clinc/oos-eval", "a" * 40, [pin])
    make_manifest(manifest_path, [source], authorized=True)

    def concurrent_writer(_manifest, _source_root, _source_ids):
        output.write_text("created by another process\n", encoding="utf-8")
        yield {
            "source_id": "clinc150_data_full",
            "repository": "clinc/oos-eval",
            "commit": "a" * 40,
            "file_path": "data/data_full.json",
            "raw_file_sha256": hashlib.sha256(raw).hexdigest(),
            "license": "CC BY 4.0",
            "original_split": "train",
            "domain": "",
            "intent": "greeting",
            "row_id": "train:00000",
            "group_id": "clinc150:train:00000",
            "lineage_id": "clinc150",
            "text": "hello",
        }

    monkeypatch.setattr(canonical_export, "iter_canonical_rows", concurrent_writer)
    with pytest.raises(CanonicalExportError, match="Output appeared while export was running"):
        export_canonical_rows(manifest_path, root, ["clinc150_data_full"], output)

    assert output.read_text(encoding="utf-8") == "created by another process\n"
    assert not output.with_name(output.name + ".tmp").exists()
