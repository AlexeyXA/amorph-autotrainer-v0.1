from __future__ import annotations

import csv
import hashlib
import json
import unicodedata
from pathlib import Path

import pytest

from amorph_autotrainer.sgd_audit import SGDAuditError, audit_sgd_train


def _git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def _write_pinned(root: Path, relative: str, data: bytes) -> dict[str, object]:
    target = root / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    return {
        "path": relative,
        "git_blob_sha": _git_blob_sha(data),
        "size_bytes": len(data),
        "raw_sha256": hashlib.sha256(data).hexdigest(),
    }


def _frame(service: str, intent: str) -> dict[str, object]:
    return {
        "service": service,
        "actions": [{
            "act": "INFORM_INTENT",
            "canonical_values": [intent],
            "slot": "intent",
            "values": [intent],
        }],
        "slots": [],
    }


def _dialogue(dialogue_id: str, services: list[str], turns: list[dict[str, object]]) -> dict[str, object]:
    return {"dialogue_id": dialogue_id, "services": services, "turns": turns}


@pytest.fixture
def sgd_fixture(tmp_path: Path) -> dict[str, Path]:
    root = tmp_path / "sgd"
    manifest_path = tmp_path / "manifest.json"
    files: list[dict[str, object]] = []

    schema = [
        {
            "service_name": "Banks_1",
            "intents": [{"name": "CheckBalance"}, {"name": "TransferMoney"}],
        },
        {
            "service_name": "Hotels_1",
            "intents": [{"name": "ReserveHotel"}],
        },
    ]
    files.append(_write_pinned(root, "train/schema.json", json.dumps(schema).encode("utf-8")))

    dialogues = [
        _dialogue("d1", ["Banks_1"], [
            {"speaker": "USER", "utterance": "Hello World", "frames": [_frame("Banks_1", "CheckBalance")]},
            {"speaker": "USER", "utterance": "Thanks", "frames": []},
        ]),
        _dialogue("d2", ["Banks_1", "Hotels_1"], [
            {"speaker": "USER", "utterance": " hello   WORLD ", "frames": [_frame("Banks_1", "TransferMoney")]},
            {"speaker": "SYSTEM", "utterance": "Thanks", "frames": []},
            {"speaker": "USER", "utterance": "Please reserve a specific hotel near downtown", "frames": [_frame("Hotels_1", "ReserveHotel")]},
        ]),
    ]
    dialogue_bytes = json.dumps(dialogues, ensure_ascii=False).encode("utf-8")
    files.append(_write_pinned(root, "train/dialogues_001.json", dialogue_bytes))

    clinc_path = tmp_path / "data_full.json"
    clinc_bytes = json.dumps({
        "train": [["Hello World", "greeting"]],
        "oos_train": [["Please reserve a specific hotel near downtown", "hotel_oos"]],
    }).encode("utf-8")
    clinc_pin = _write_pinned(
        tmp_path / "clinc-source", "data/data_full.json", clinc_bytes
    )
    clinc_path.write_bytes(clinc_bytes)

    slurp_path = tmp_path / "slurp_train.jsonl"
    slurp_bytes = (json.dumps({"sentence": "Thanks"}) + "\n").encode("utf-8")
    slurp_pin = _write_pinned(
        tmp_path / "slurp-source", "dataset/slurp/train.jsonl", slurp_bytes
    )
    slurp_path.write_bytes(slurp_bytes)

    hint_dir = tmp_path / "hint3"
    hint_dir.mkdir()
    hint_path = hint_dir / "curekart_train.csv"
    with hint_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sentence", "label"])
        writer.writeheader()
        writer.writerow({"sentence": "Thanks", "label": "THANKS"})
    hint_bytes = hint_path.read_bytes()
    hint_pin = _write_pinned(
        tmp_path / "hint3-source",
        "dataset/v1/train/curekart_train.csv",
        hint_bytes,
    )

    banking_path = tmp_path / "banking_train.csv"
    banking_bytes = (
        b"text,category" + bytes((10,))
        + b"Hello World,custom_label" + bytes((10,))
        + b"Unique Bank text,other_label" + bytes((10,))
    )
    banking_pin = _write_pinned(
        tmp_path / "banking-source", "banking_data/train.csv", banking_bytes
    )
    banking_path.write_bytes(banking_bytes)

    taskmaster_root = tmp_path / "taskmaster-source"
    taskmaster_paths = [
        "TM-2-2020/data/flights.json",
        "TM-2-2020/data/food-ordering.json",
        "TM-2-2020/data/hotels.json",
        "TM-2-2020/data/movies.json",
        "TM-2-2020/data/music.json",
        "TM-2-2020/data/restaurant-search.json",
        "TM-2-2020/data/sports.json",
    ]
    taskmaster_pins = []
    for relative in taskmaster_paths:
        if relative.endswith("food-ordering.json"):
            dialogues_for_file = [{
                "conversation_id": "taskmaster-shared",
                "instruction_id": "food-ordering-1",
                "utterances": [{"index": 1, "speaker": "USER", "text": "Thanks"}],
            }]
        elif relative.endswith("movies.json"):
            dialogues_for_file = [{
                "conversation_id": "taskmaster-shared",
                "instruction_id": "movies-1",
                "utterances": [{"index": 1, "speaker": "USER", "text": "Find a movie"}],
            }]
        else:
            dialogues_for_file = []
        raw = json.dumps(dialogues_for_file, ensure_ascii=False).encode("utf-8")
        taskmaster_pins.append(_write_pinned(taskmaster_root, relative, raw))

    manifest = {
        "source_records": [
            {
                "id": "sgd",
                "repo": "google-research-datasets/dstc8-schema-guided-dialogue",
                "commit": "e852981ae34990f4358979625854259302feaa78",
                "license": "CC BY-SA 4.0",
                "train_dialogue_tree_sha": "test-tree-sha",
                "files": files,
                "statistics": {"train_dialogues": 2},
            },
            {
                "id": "clinc150_data_full",
                "repo": "clinc/oos-eval",
                "commit": "828f8093932c8fe6ca7936c3d2e52903b1c523de",
                "license": "CC BY 3.0",
                "files": [clinc_pin],
            },
            {
                "id": "slurp_text",
                "repo": "pswietojanski/slurp",
                "commit": "8eb16545762be97ace75334109d73824217311f1",
                "license": "CC BY 4.0",
                "files": [slurp_pin],
            },
            {
                "id": "hint3_v1",
                "repo": "hellohaptik/HINT3",
                "commit": "99965c892ea9a6801a87083d3861b0b04c91a4e7",
                "license": "ODbL 1.0 / DBCL 1.0",
                "files": [hint_pin],
            },
            {
                "id": "banking77",
                "repo": "PolyAI-LDN/task-specific-datasets",
                "commit": "57ec275d8078af65b7731c2a98be812d844a6d6b",
                "license": "CC BY 4.0",
                "files": [banking_pin],
            },
            {
                "id": "taskmaster2",
                "repo": "google-research-datasets/Taskmaster",
                "commit": "d92cb6af3005f1dc09c39e75e7daf4a04905e00b",
                "license": "CC BY 4.0",
                "files": taskmaster_pins,
            },
        ]
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    return {
        "manifest": manifest_path,
        "root": root,
        "clinc": clinc_path,
        "slurp": slurp_path,
        "hint_dir": hint_dir,
        "dialogue_file": root / "train/dialogues_001.json",
        "banking_path": banking_path,
        "taskmaster_data_dir": taskmaster_root / "TM-2-2020" / "data",
    }


def test_sgd_audit_preserves_dialogue_groups_and_counts_multi_service(sgd_fixture):
    report = audit_sgd_train(
        sgd_fixture["manifest"],
        sgd_fixture["root"],
        clinc_full_path=sgd_fixture["clinc"],
        slurp_train_path=sgd_fixture["slurp"],
        hint3_train_dir=sgd_fixture["hint_dir"],
    )

    counts = report["counts"]
    assert counts["dialogues_total"] == 2
    assert counts["dialogue_ids_unique"] == 2
    assert counts["user_turns_total"] == 4
    assert counts["unique_normalized_user_texts"] == 3
    assert counts["duplicate_text_groups"] == 1
    assert counts["cross_dialogue_duplicate_text_groups"] == 1
    assert counts["cross_dialogue_excess_dialogues"] == 1
    assert counts["within_dialogue_repeat_rows"] == 0
    assert counts["multi_service_dialogues"] == 1
    assert counts["services_observed"] == 2
    assert counts["domains_observed"] == 2
    assert report["split_policy"]["official_dev_test_payloads_read"] is False
    assert report["source"]["raw_utterances_stored_in_report"] is False


def test_sgd_cross_source_overlap_counts_and_generic_phrase_split(sgd_fixture):
    report = audit_sgd_train(
        sgd_fixture["manifest"],
        sgd_fixture["root"],
        clinc_full_path=sgd_fixture["clinc"],
        slurp_train_path=sgd_fixture["slurp"],
        hint3_train_dir=sgd_fixture["hint_dir"],
    )
    overlap = report["cross_source_exact_matches"]

    assert overlap["clinc_in_scope_train"]["matching_user_turn_rows"] == 2
    assert overlap["clinc_in_scope_train"]["unique_matching_normalized_texts"] == 1
    assert overlap["clinc_in_scope_train"]["affected_dialogue_ids"] == 2
    assert overlap["clinc_in_scope_train"]["by_service_rows"] == {"Banks_1": 2}
    assert overlap["clinc_oos_train"]["matching_user_turn_rows"] == 1
    assert overlap["clinc_oos_train"]["non_generic_phrase_rows"] == 1
    assert overlap["clinc_oos_train"]["by_service_rows"] == {"Hotels_1": 1}
    assert overlap["slurp_train"]["matching_user_turn_rows"] == 1
    assert overlap["slurp_train"]["unattributed_service_rows"] == 1
    assert overlap["slurp_train"]["by_service_rows"] == {}
    assert overlap["hint3_train"]["matching_user_turn_rows"] == 1
    assert overlap["hint3_train"]["unattributed_service_rows"] == 1
    assert overlap["hint3_train"]["by_service_rows"] == {}


def test_sgd_file_hashes_are_recorded_and_pins_enforced(sgd_fixture):
    report = audit_sgd_train(sgd_fixture["manifest"], sgd_fixture["root"])
    hashes = {item["path"]: item for item in report["file_hashes"]}

    assert len(hashes) == 2
    assert hashes["train/dialogues_001.json"]["raw_sha256"] == hashlib.sha256(
        sgd_fixture["dialogue_file"].read_bytes()
    ).hexdigest()
    assert hashes["train/dialogues_001.json"]["git_blob_sha"] == _git_blob_sha(
        sgd_fixture["dialogue_file"].read_bytes()
    )


def test_sgd_rejects_mutated_pinned_file(sgd_fixture):
    path = sgd_fixture["dialogue_file"]
    path.write_text("[]", encoding="utf-8")

    with pytest.raises(SGDAuditError, match="Byte-size mismatch|Git blob SHA mismatch"):
        audit_sgd_train(sgd_fixture["manifest"], sgd_fixture["root"])


def test_sgd_rejects_missing_pinned_train_shard(sgd_fixture):
    sgd_fixture["dialogue_file"].unlink()

    with pytest.raises(SGDAuditError, match="Cannot read pinned SGD file"):
        audit_sgd_train(sgd_fixture["manifest"], sgd_fixture["root"])


def test_sgd_audit_can_run_without_external_comparison_files(sgd_fixture):
    report = audit_sgd_train(sgd_fixture["manifest"], sgd_fixture["root"])

    assert report["cross_source_exact_matches"]["status"] == "not_run"
    assert report["counts"]["dialogues_total"] == 2


def test_sgd_audit_rejects_missing_raw_sha256_pin(sgd_fixture):
    manifest = json.loads(sgd_fixture["manifest"].read_text(encoding="utf-8"))
    source = next(item for item in manifest["source_records"] if item["id"] == "sgd")
    shard = next(item for item in source["files"] if item["path"] == "train/dialogues_001.json")
    del shard["raw_sha256"]
    sgd_fixture["manifest"].write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(SGDAuditError, match="raw SHA-256"):
        audit_sgd_train(sgd_fixture["manifest"], sgd_fixture["root"])


def _fingerprint(value: str) -> str:
    normalized = " ".join(unicodedata.normalize("NFKC", value).lower().split()).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def test_sgd_recomputes_all_comparison_fingerprints_and_intersections(sgd_fixture, tmp_path):
    fingerprint_path = tmp_path / "fingerprints.json"
    payload = {
        "datasets": {
            "clinc_in_scope": [_fingerprint("Hello World")],
            "clinc_oos": [_fingerprint("Please reserve a specific hotel near downtown")],
            "slurp_train": [_fingerprint("Thanks")],
            "hint3_train": [_fingerprint("Thanks")],
        }
    }
    fingerprint_path.write_text(json.dumps(payload), encoding="utf-8")

    report = audit_sgd_train(
        sgd_fixture["manifest"],
        sgd_fixture["root"],
        clinc_full_path=sgd_fixture["clinc"],
        slurp_train_path=sgd_fixture["slurp"],
        hint3_train_dir=sgd_fixture["hint_dir"],
        fingerprint_manifest_path=fingerprint_path,
    )

    verification = report["source_fingerprint_recomputation"]
    assert verification["status"] == "verified_exact_set_match"
    assert {
        key: value["unique_normalized_texts"]
        for key, value in verification["datasets"].items()
    } == {
        "clinc_in_scope": 1,
        "clinc_oos": 1,
        "slurp_train": 1,
        "hint3_train": 1,
    }
    assert verification["exact_set_intersections"]["slurp_train_vs_hint3_train"] == 1
    assert verification["exact_set_intersections"]["clinc_in_scope_vs_slurp_train"] == 0
    assert verification["exact_set_intersections"]["clinc_in_scope_slurp_hint3_triple_intersection"] == 0
    assert verification["individual_fingerprints_emitted"] is False
    assert verification["raw_utterances_emitted"] is False


def test_sgd_rejects_hash_only_manifest_that_does_not_match_raw_source_sets(sgd_fixture, tmp_path):
    fingerprint_path = tmp_path / "fingerprints.json"
    payload = {
        "datasets": {
            "clinc_in_scope": [_fingerprint("different phrase")],
            "clinc_oos": [_fingerprint("Please reserve a specific hotel near downtown")],
            "slurp_train": [_fingerprint("Thanks")],
            "hint3_train": [_fingerprint("Thanks")],
        }
    }
    fingerprint_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SGDAuditError, match="Raw-source fingerprints differ"):
        audit_sgd_train(
            sgd_fixture["manifest"],
            sgd_fixture["root"],
            clinc_full_path=sgd_fixture["clinc"],
            slurp_train_path=sgd_fixture["slurp"],
            hint3_train_dir=sgd_fixture["hint_dir"],
            fingerprint_manifest_path=fingerprint_path,
        )


def test_sgd_fingerprint_check_requires_all_raw_comparison_sources(sgd_fixture, tmp_path):
    fingerprint_path = tmp_path / "fingerprints.json"
    payload = {
        "datasets": {
            "clinc_in_scope": [_fingerprint("Hello World")],
            "clinc_oos": [_fingerprint("Please reserve a specific hotel near downtown")],
            "slurp_train": [_fingerprint("Thanks")],
            "hint3_train": [_fingerprint("Thanks")],
        }
    }
    fingerprint_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(SGDAuditError, match="missing pinned comparison inputs"):
        audit_sgd_train(
            sgd_fixture["manifest"],
            sgd_fixture["root"],
            clinc_full_path=sgd_fixture["clinc"],
            fingerprint_manifest_path=fingerprint_path,
        )


def test_banking_and_taskmaster_exact_overlaps_keep_parent_metrics(sgd_fixture):
    report = audit_sgd_train(
        sgd_fixture["manifest"],
        sgd_fixture["root"],
        clinc_full_path=sgd_fixture["clinc"],
        slurp_train_path=sgd_fixture["slurp"],
        hint3_train_dir=sgd_fixture["hint_dir"],
        banking_train_path=sgd_fixture["banking_path"],
        taskmaster_data_dir=sgd_fixture["taskmaster_data_dir"],
    )

    banking = report["additional_source_inventory"]["banking77_train"]
    assert banking["partition"] == "train"
    assert banking["official_test_read"] is False
    assert banking["rows_total"] == 2
    assert banking["unique_normalized_texts"] == 2
    assert banking["categories_observed"] == 2

    taskmaster = report["additional_source_inventory"]["taskmaster2_user_turns"]
    assert taskmaster["files_verified"] == 7
    assert taskmaster["conversation_records_total"] == 2
    assert taskmaster["unique_conversation_ids"] == 1
    assert taskmaster["repeated_conversation_id_groups"] == 1
    assert taskmaster["repeated_conversation_id_excess_records"] == 1
    assert taskmaster["user_turns_total"] == 2
    assert taskmaster["unique_normalized_user_texts"] == 2
    assert taskmaster["parent_group"] == "conversation_id; duplicate IDs across domain files remain one parent identity and require adjudication"
    assert taskmaster["unique_texts_shared_with_sgd_train"] == 1
    assert taskmaster["taskmaster_user_turn_rows_shared_with_sgd"] == 1
    assert taskmaster["taskmaster_conversations_affected_by_sgd_overlap"] == 1
    assert taskmaster["shared_unique_texts_short_generic_heuristic"] == 1
    assert taskmaster["taskmaster_user_turn_rows_shared_with_sgd_short_generic"] == 1
    assert taskmaster["taskmaster_user_turn_rows_shared_with_sgd_non_generic"] == 0

    # Banking "Hello World" appears as one unique hash in two SGD USER turns.
    assert report["cross_source_exact_matches"]["banking77_train"]["matching_user_turn_rows"] == 2
    # Taskmaster "Thanks" overlaps one SGD USER turn; the SYSTEM turn is not included.
    assert report["cross_source_exact_matches"]["taskmaster2_user"]["matching_user_turn_rows"] == 1

    pairwise = report["all_source_pairwise_exact_intersections"]["pairwise_shared_unique_texts"]
    assert pairwise["banking77_train_vs_sgd_user_turns"] == 1
    assert pairwise["slurp_train_vs_taskmaster2_user"] == 1
    assert pairwise["hint3_train_vs_taskmaster2_user"] == 1
    assert pairwise["sgd_user_turns_vs_taskmaster2_user"] == 1

    by_domain = report["additional_source_inventory"]["taskmaster2_by_domain_file"]
    food = by_domain["TM-2-2020/data/food-ordering.json"]
    assert food["unique_texts_shared_with_sgd_train"] == 1
    assert food["taskmaster_user_turn_rows_shared_with_sgd"] == 1
    assert food["taskmaster_conversations_affected_by_sgd_overlap"] == 1
    assert food["sgd_dialogues_affected_by_taskmaster_overlap"] == 1
    assert food["taskmaster_user_turn_rows_shared_with_sgd_short_generic"] == 1
    assert food["taskmaster_user_turn_rows_shared_with_sgd_non_generic"] == 0


def test_taskmaster_audit_rejects_a_missing_pinned_domain_file(sgd_fixture, tmp_path):
    taskmaster_dir = sgd_fixture["taskmaster_data_dir"]
    (taskmaster_dir / "sports.json").unlink()

    with pytest.raises(SGDAuditError, match="Taskmaster-2 file set mismatch"):
        audit_sgd_train(
            sgd_fixture["manifest"],
            sgd_fixture["root"],
            taskmaster_data_dir=taskmaster_dir,
        )
