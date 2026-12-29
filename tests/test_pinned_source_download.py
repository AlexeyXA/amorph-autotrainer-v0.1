from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pytest

import amorph_autotrainer.pinned_source_download as pinned_source_download
from amorph_autotrainer.pinned_source_download import (
    PinnedSourceDownloadError,
    build_sgd_download_plan,
    download_pinned_file,
    materialize_sgd_audit_inputs,
)


def git_blob_sha(data: bytes) -> str:
    return hashlib.sha1(
        b"blob " + str(len(data)).encode("ascii") + b"\0" + data
    ).hexdigest()


def pin(path: str, data: bytes = b"fixture-data") -> dict[str, object]:
    return {
        "path": path,
        "git_blob_sha": git_blob_sha(data),
        "size_bytes": len(data),
        "raw_sha256": hashlib.sha256(data).hexdigest(),
    }


def manifest_fixture() -> dict[str, object]:
    schema = pin("train/schema.json", b"sgd-schema")
    shard_1 = pin("train/dialogues_001.json", b"sgd-shard-1")
    shard_2 = pin("train/dialogues_002.json", b"sgd-shard-2")
    dev_dialogue = pin("dev/dialogues_001.json", b"do-not-download-dev")
    test_dialogue = pin("test/dialogues_001.json", b"do-not-download-test")
    clinc = pin("data/data_full.json", b"clinc-train-and-oos")
    slurp = pin("dataset/slurp/train.jsonl", b"slurp-train")
    hint = [
        pin("dataset/v1/train/curekart_train.csv", b"hint-curekart"),
        pin("dataset/v1/train/powerplay11_train.csv", b"hint-powerplay"),
        pin("dataset/v1/train/sofmattress_train.csv", b"hint-sofmattress"),
    ]
    banking_train = pin("banking_data/train.csv", b"text,category\\nhello,greeting\\n")
    banking_test = pin("banking_data/test.csv", b"text,category\\nheld out,held_out\\n")
    taskmaster_paths = [
        "TM-2-2020/data/flights.json",
        "TM-2-2020/data/food-ordering.json",
        "TM-2-2020/data/hotels.json",
        "TM-2-2020/data/movies.json",
        "TM-2-2020/data/music.json",
        "TM-2-2020/data/restaurant-search.json",
        "TM-2-2020/data/sports.json",
    ]
    taskmaster_files = [
        pin(path, ("taskmaster:" + path).encode("utf-8"))
        for path in taskmaster_paths
    ]
    total_bytes = len(b"sgd-shard-1") + len(b"sgd-shard-2")
    return {
        "ingestion_authorized": False,
        "training_started": False,
        "source_records": [
            {
                "id": "sgd",
                "repo": "google-research-datasets/dstc8-schema-guided-dialogue",
                "commit": "e" * 40,
                "license": "CC BY-SA 4.0",
                "statistics": {
                    "train_dialogue_files": 2,
                    "train_dialogue_files_total_bytes": total_bytes,
                },
                "train_dialogue_tree_sha": "f" * 40,
                "files": [schema, shard_1, shard_2, dev_dialogue, test_dialogue],
            },
            {
                "id": "clinc150_data_full",
                "repo": "clinc/oos-eval",
                "commit": "a" * 40,
                "license": "CC BY 3.0",
                "files": [clinc],
            },
            {
                "id": "slurp_text",
                "repo": "pswietojanski/slurp",
                "commit": "b" * 40,
                "license": "CC BY 4.0",
                "files": [slurp],
            },
            {
                "id": "hint3_v1",
                "repo": "hellohaptik/HINT3",
                "commit": "c" * 40,
                "license": "ODbL 1.0 / DBCL 1.0",
                "files": hint,
            },
            {
                "id": "banking77",
                "repo": "PolyAI-LDN/task-specific-datasets",
                "commit": "b" * 40,
                "license": "CC BY 4.0",
                "files": [banking_train, banking_test],
            },
            {
                "id": "taskmaster2",
                "repo": "google-research-datasets/Taskmaster",
                "commit": "d" * 40,
                "license": "CC BY 4.0",
                "files": taskmaster_files,
            },
        ],
    }


def test_download_plan_selects_train_only_and_all_comparison_train_files():
    manifest = manifest_fixture()

    plan = build_sgd_download_plan(manifest)
    sgd_paths = [item["path"] for item in plan if item["source_id"] == "sgd"]

    assert sgd_paths == [
        "train/dialogues_001.json",
        "train/dialogues_002.json",
        "train/schema.json",
    ] or sgd_paths == [
        "train/schema.json",
        "train/dialogues_001.json",
        "train/dialogues_002.json",
    ]
    assert len([item for item in plan if item["source_id"] == "sgd"]) == 3
    assert len([item for item in plan if item["source_id"] == "hint3_v1"]) == 3
    assert len([item for item in plan if item["source_id"] == "banking77"]) == 1
    assert len([item for item in plan if item["source_id"] == "taskmaster2"]) == 7
    assert {item["source_id"] for item in plan} == {
        "sgd", "clinc150_data_full", "slurp_text", "hint3_v1", "banking77", "taskmaster2"
    }
    assert not any(
        item["source_id"] == "banking77" and item["path"] == "banking_data/test.csv"
        for item in plan
    )
    assert all(item["required_raw_sha256"] for item in plan)
    assert not any(
        item["source_id"] == "sgd"
        and (item["path"].startswith("dev/") or item["path"].startswith("test/"))
        for item in plan
    )
    assert all(item["required_raw_sha256"] for item in plan)


def test_plan_fails_if_any_taskmaster_domain_pin_is_missing():
    manifest = manifest_fixture()
    taskmaster = next(item for item in manifest["source_records"] if item["id"] == "taskmaster2")
    taskmaster["files"] = [
        item for item in taskmaster["files"]
        if item["path"] != "TM-2-2020/data/movies.json"
    ]

    with pytest.raises(PinnedSourceDownloadError, match="Expected exactly 7 pinned Taskmaster-2 domain files"):
        build_sgd_download_plan(manifest)


def test_plan_fails_if_a_train_shard_is_missing():
    manifest = manifest_fixture()
    sgd = next(item for item in manifest["source_records"] if item["id"] == "sgd")
    sgd["files"] = [
        item for item in sgd["files"]
        if item["path"] != "train/dialogues_002.json"
    ]

    with pytest.raises(PinnedSourceDownloadError, match="shard count mismatch"):
        build_sgd_download_plan(manifest)


def test_plan_fails_if_train_shard_numbering_is_not_contiguous():
    manifest = manifest_fixture()
    sgd = next(item for item in manifest["source_records"] if item["id"] == "sgd")
    sgd["files"] = [
        item for item in sgd["files"]
        if item["path"] != "train/dialogues_002.json"
    ]
    sgd["files"].append(pin("train/dialogues_003.json", b"sgd-shard-3"))
    sgd["statistics"]["train_dialogue_files_total_bytes"] += len(b"sgd-shard-3") - len(b"sgd-shard-2")

    with pytest.raises(PinnedSourceDownloadError, match="numbering is incomplete"):
        build_sgd_download_plan(manifest)


def test_plan_fails_if_shard_byte_total_does_not_match_statistics():
    manifest = manifest_fixture()
    sgd = next(item for item in manifest["source_records"] if item["id"] == "sgd")
    sgd["statistics"]["train_dialogue_files_total_bytes"] += 1

    with pytest.raises(PinnedSourceDownloadError, match="byte-total mismatch"):
        build_sgd_download_plan(manifest)


def test_plan_requires_raw_sha_for_comparison_files():
    manifest = manifest_fixture()
    clinc = next(item for item in manifest["source_records"] if item["id"] == "clinc150_data_full")
    del clinc["files"][0]["raw_sha256"]

    with pytest.raises(PinnedSourceDownloadError, match="requires a raw SHA-256 pin"):
        build_sgd_download_plan(manifest)


def test_download_verifies_sha256_blob_and_size(tmp_path: Path):
    data = b"pinned bytes\n"
    item = {
        "source_id": "fixture",
        "repository": "owner/repo",
        "commit": "d" * 40,
        "path": "data/file.json",
        "git_blob_sha": git_blob_sha(data),
        "size_bytes": len(data),
        "expected_raw_sha256": hashlib.sha256(data).hexdigest(),
    }
    target = tmp_path / "source" / "file.json"

    record = download_pinned_file(
        item,
        target,
        opener=lambda _url, timeout: io.BytesIO(data),
    )

    assert target.read_bytes() == data
    assert record["size_bytes"] == len(data)
    assert record["git_blob_sha"] == item["git_blob_sha"]
    assert record["raw_sha256"] == item["expected_raw_sha256"]
    assert record["raw_sha256_was_previously_pinned"] is True


def test_download_rejects_hash_mismatch_and_removes_partial_file(tmp_path: Path):
    data = b"pinned bytes\n"
    item = {
        "source_id": "fixture",
        "repository": "owner/repo",
        "commit": "d" * 40,
        "path": "data/file.json",
        "git_blob_sha": git_blob_sha(data),
        "size_bytes": len(data),
        "expected_raw_sha256": "0" * 64,
    }
    target = tmp_path / "source" / "file.json"

    with pytest.raises(PinnedSourceDownloadError, match="Raw SHA-256 mismatch"):
        download_pinned_file(
            item,
            target,
            opener=lambda _url, timeout: io.BytesIO(data),
        )

    assert not target.exists()


def test_download_rejects_size_or_git_blob_mismatch(tmp_path: Path):
    data = b"actual bytes"
    item = {
        "source_id": "fixture",
        "repository": "owner/repo",
        "commit": "d" * 40,
        "path": "data/file.json",
        "git_blob_sha": "0" * 40,
        "size_bytes": len(data),
        "expected_raw_sha256": None,
    }
    target = tmp_path / "source" / "file.json"

    with pytest.raises(PinnedSourceDownloadError, match="Git blob SHA mismatch"):
        download_pinned_file(
            item,
            target,
            opener=lambda _url, timeout: io.BytesIO(data),
        )

    assert not target.exists()


def test_plan_fails_if_an_sgd_train_raw_sha256_pin_is_missing():
    manifest = manifest_fixture()
    sgd = next(item for item in manifest["source_records"] if item["id"] == "sgd")
    del next(item for item in sgd["files"] if item["path"] == "train/dialogues_001.json")["raw_sha256"]

    with pytest.raises(PinnedSourceDownloadError, match="requires a raw SHA-256 pin"):
        build_sgd_download_plan(manifest)


def test_materialize_returns_named_input_paths_and_all_verified_hash_records(tmp_path, monkeypatch):
    manifest = manifest_fixture()
    seen = []

    def fake_download(item, destination, *, opener=None):
        seen.append((item["source_id"], item["path"], item["required_raw_sha256"]))
        return {
            "source_id": item["source_id"],
            "path": item["path"],
            "size_bytes": item["size_bytes"],
            "git_blob_sha": item["git_blob_sha"],
            "raw_sha256": item["expected_raw_sha256"],
        }

    monkeypatch.setattr(pinned_source_download, "download_pinned_file", fake_download)
    result = materialize_sgd_audit_inputs(manifest, tmp_path)

    assert result["sgd_root"] == tmp_path / "sgd"
    assert result["clinc_path"] == tmp_path / "clinc150_data_full" / "data/data_full.json"
    assert result["slurp_path"] == tmp_path / "slurp_text" / "dataset/slurp/train.jsonl"
    assert result["hint3_dir"] == tmp_path / "hint3_v1" / "dataset/v1/train"
    assert result["banking_train_path"] == tmp_path / "banking77" / "banking_data/train.csv"
    assert result["taskmaster_data_dir"] == tmp_path / "taskmaster2" / "TM-2-2020" / "data"
    assert len(result["hash_records"]) == 16
    assert len(seen) == 16
    assert {source_id for source_id, _, _ in seen} == {
        "sgd", "clinc150_data_full", "slurp_text", "hint3_v1", "banking77", "taskmaster2"
    }
    assert all(required_raw for _, _, required_raw in seen)
