from __future__ import annotations

import hashlib
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable

_DIALOGUE_RE = re.compile(r"^train/dialogues_(\d{3})\.json$")
_TASKMASTER2_PATHS = (
    "TM-2-2020/data/flights.json",
    "TM-2-2020/data/food-ordering.json",
    "TM-2-2020/data/hotels.json",
    "TM-2-2020/data/movies.json",
    "TM-2-2020/data/music.json",
    "TM-2-2020/data/restaurant-search.json",
    "TM-2-2020/data/sports.json",
)



class PinnedSourceDownloadError(ValueError):
    """Raised when a source cannot be fetched or does not match its registry pin."""


def _find_source(manifest: dict[str, Any], source_id: str) -> dict[str, Any]:
    records = manifest.get("source_records")
    if not isinstance(records, list):
        raise PinnedSourceDownloadError("Manifest must contain source_records.")
    matches = [
        item for item in records
        if isinstance(item, dict) and item.get("id") == source_id
    ]
    if len(matches) != 1:
        raise PinnedSourceDownloadError(
            f"Expected exactly one source record for {source_id!r}, found {len(matches)}."
        )
    return matches[0]


def _blob_and_size(pin: dict[str, Any], source_id: str) -> tuple[str, int, str | None]:
    blob = pin.get("git_blob_sha") or pin.get("blob_sha") or pin.get("blob")
    size = pin.get("size_bytes", pin.get("size"))
    raw_sha = pin.get("raw_sha256") or pin.get("sha256")
    if not isinstance(blob, str) or not re.fullmatch(r"[0-9a-f]{40}", blob):
        raise PinnedSourceDownloadError(
            f"Missing/invalid Git blob SHA for {source_id}:{pin.get('path')}."
        )
    if not isinstance(size, int) or size <= 0:
        raise PinnedSourceDownloadError(
            f"Missing/invalid byte size for {source_id}:{pin.get('path')}."
        )
    if raw_sha is not None and (
        not isinstance(raw_sha, str) or not re.fullmatch(r"[0-9a-f]{64}", raw_sha)
    ):
        raise PinnedSourceDownloadError(
            f"Invalid raw SHA-256 for {source_id}:{pin.get('path')}."
        )
    return blob, size, raw_sha


def build_sgd_download_plan(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Build an explicit TRAIN-only plan plus pinned comparison sources.

    The SGD manifest must declare the expected train shard count, and every
    shard 001..N must be present. No official SGD dev/test payload is selected.
    """
    sgd = _find_source(manifest, "sgd")
    repo, commit = sgd.get("repo"), sgd.get("commit")
    if not isinstance(repo, str) or not repo or not isinstance(commit, str) or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise PinnedSourceDownloadError("SGD repository/commit pin is invalid.")

    files = sgd.get("files")
    if not isinstance(files, list):
        raise PinnedSourceDownloadError("SGD manifest record must contain files.")
    schema = [
        pin for pin in files
        if isinstance(pin, dict) and pin.get("path") == "train/schema.json"
    ]
    shards = [
        pin for pin in files
        if isinstance(pin, dict) and isinstance(pin.get("path"), str)
        and _DIALOGUE_RE.fullmatch(pin["path"])
    ]
    stats = sgd.get("statistics", {})
    expected_count = stats.get("train_dialogue_files") if isinstance(stats, dict) else None
    if type(expected_count) is not int or expected_count <= 0:
        raise PinnedSourceDownloadError("SGD statistics.train_dialogue_files is missing/invalid.")
    if len(schema) != 1:
        raise PinnedSourceDownloadError(
            f"Expected one pinned SGD train/schema.json, found {len(schema)}."
        )
    train_tree_sha = sgd.get("train_dialogue_tree_sha")
    if not isinstance(train_tree_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", train_tree_sha):
        raise PinnedSourceDownloadError("SGD train_dialogue_tree_sha is missing/invalid.")
    if len(shards) != expected_count:
        raise PinnedSourceDownloadError(
            f"SGD train shard count mismatch: expected {expected_count}, found {len(shards)}."
        )
    shard_numbers = sorted(int(_DIALOGUE_RE.fullmatch(pin["path"]).group(1)) for pin in shards)
    if shard_numbers != list(range(1, expected_count + 1)):
        raise PinnedSourceDownloadError("SGD train dialogue shard numbering is incomplete or non-contiguous.")

    expected_total_bytes = stats.get("train_dialogue_files_total_bytes")
    if type(expected_total_bytes) is not int or expected_total_bytes <= 0:
        raise PinnedSourceDownloadError("SGD statistics.train_dialogue_files_total_bytes is missing/invalid.")
    pinned_total_bytes = sum(_blob_and_size(pin, "sgd")[1] for pin in shards)
    if pinned_total_bytes != expected_total_bytes:
        raise PinnedSourceDownloadError(
            f"SGD train shard byte-total mismatch: expected {expected_total_bytes}, pins sum to {pinned_total_bytes}."
        )

    plan: list[dict[str, Any]] = []

    def add(source_id: str, pin: dict[str, Any], *, required_raw_sha: bool = False) -> None:
        source = _find_source(manifest, source_id)
        source_repo, source_commit = source.get("repo"), source.get("commit")
        path = pin.get("path")
        if not isinstance(source_repo, str) or not source_repo:
            raise PinnedSourceDownloadError(f"Invalid repository for {source_id}.")
        if not isinstance(source_commit, str) or not re.fullmatch(r"[0-9a-f]{40}", source_commit):
            raise PinnedSourceDownloadError(f"Invalid commit for {source_id}.")
        if not isinstance(path, str) or not path or path.startswith("/") or ".." in Path(path).parts:
            raise PinnedSourceDownloadError(f"Invalid pinned path for {source_id}.")
        blob, size, raw_sha = _blob_and_size(pin, source_id)
        if required_raw_sha and raw_sha is None:
            raise PinnedSourceDownloadError(
                f"Comparison file requires a raw SHA-256 pin: {source_id}:{path}."
            )
        plan.append({
            "source_id": source_id,
            "repository": source_repo,
            "commit": source_commit,
            "path": path,
            "git_blob_sha": blob,
            "size_bytes": size,
            "expected_raw_sha256": raw_sha,
            "license": source.get("license"),
            "required_raw_sha256": required_raw_sha,
        })

    # SGD train only: train/schema.json plus train/dialogues_001..N.json.
    add("sgd", schema[0], required_raw_sha=True)
    for pin in sorted(shards, key=lambda item: item["path"]):
        add("sgd", pin, required_raw_sha=True)

    # Comparison sets are explicitly train-only and must have raw SHA-256 pins.
    compare_specs = [
        ("clinc150_data_full", {"data/data_full.json"}),
        ("slurp_text", {"dataset/slurp/train.jsonl"}),
        ("banking77", {"banking_data/train.csv"}),
    ]
    for source_id, required_paths in compare_specs:
        source = _find_source(manifest, source_id)
        selected = [
            pin for pin in source.get("files", [])
            if isinstance(pin, dict) and pin.get("path") in required_paths
        ]
        if len(selected) != 1:
            raise PinnedSourceDownloadError(
                f"Expected one comparison file for {source_id}, found {len(selected)}."
            )
        add(source_id, selected[0], required_raw_sha=True)

    hint = _find_source(manifest, "hint3_v1")
    hint_train = [
        pin for pin in hint.get("files", [])
        if isinstance(pin, dict) and isinstance(pin.get("path"), str)
        and pin["path"].startswith("dataset/v1/train/")
        and pin["path"].endswith("_train.csv")
    ]
    if len(hint_train) != 3:
        raise PinnedSourceDownloadError(
            f"Expected exactly 3 pinned HINT3 v1 train CSVs, found {len(hint_train)}."
        )
    for pin in sorted(hint_train, key=lambda item: item["path"]):
        add("hint3_v1", pin, required_raw_sha=True)

    taskmaster = _find_source(manifest, "taskmaster2")
    taskmaster_files = [
        pin for pin in taskmaster.get("files", [])
        if isinstance(pin, dict) and pin.get("path") in _TASKMASTER2_PATHS
    ]
    if len(taskmaster_files) != len(_TASKMASTER2_PATHS):
        raise PinnedSourceDownloadError(
            f"Expected exactly {len(_TASKMASTER2_PATHS)} pinned Taskmaster-2 domain files, "
            f"found {len(taskmaster_files)}."
        )
    if {pin.get("path") for pin in taskmaster_files} != set(_TASKMASTER2_PATHS):
        raise PinnedSourceDownloadError("Taskmaster-2 domain file set is incomplete.")
    for pin in sorted(taskmaster_files, key=lambda item: item["path"]):
        add("taskmaster2", pin, required_raw_sha=True)

    # This explicit guard makes accidental dev/test downloads a plan error.
    forbidden = [
        item["path"] for item in plan
        if item["source_id"] == "sgd"
        and (item["path"].startswith("dev/") or item["path"].startswith("test/"))
    ]
    if forbidden:
        raise PinnedSourceDownloadError(f"SGD dev/test payloads are forbidden: {forbidden}")
    return plan


def download_pinned_file(
    item: dict[str, Any],
    destination: str | Path,
    *,
    timeout_seconds: int = 90,
    chunk_size: int = 1024 * 1024,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Stream one pinned raw file to a temporary path and verify its Git/SHA pins."""
    path = item["path"]
    repo = item["repository"]
    commit = item["commit"]
    url = (
        "https://raw.githubusercontent.com/"
        + repo
        + "/"
        + commit
        + "/"
        + urllib.parse.quote(path, safe="/")
    )
    target = Path(destination)
    target.parent.mkdir(parents=True, exist_ok=True)

    expected_size = item["size_bytes"]
    git_hash = hashlib.sha1()
    git_hash.update(b"blob " + str(expected_size).encode("ascii") + b"\0")
    raw_hash = hashlib.sha256()
    actual_size = 0

    try:
        with opener(url, timeout=timeout_seconds) as response, target.open("wb") as output:
            while True:
                chunk = response.read(chunk_size)
                if not chunk:
                    break
                actual_size += len(chunk)
                if actual_size > expected_size:
                    raise PinnedSourceDownloadError(
                        f"Downloaded size exceeds pin for {item['source_id']}:{path}."
                    )
                output.write(chunk)
                git_hash.update(chunk)
                raw_hash.update(chunk)
    except (OSError, urllib.error.URLError, TimeoutError) as exc:
        target.unlink(missing_ok=True)
        raise PinnedSourceDownloadError(
            f"Download failed for {item['source_id']}:{path}: {exc}"
        ) from exc
    except Exception:
        target.unlink(missing_ok=True)
        raise

    if actual_size != expected_size:
        target.unlink(missing_ok=True)
        raise PinnedSourceDownloadError(
            f"Byte-size mismatch for {item['source_id']}:{path}: "
            f"expected {expected_size}, got {actual_size}."
        )

    actual_blob = git_hash.hexdigest()
    if actual_blob != item["git_blob_sha"]:
        target.unlink(missing_ok=True)
        raise PinnedSourceDownloadError(
            f"Git blob SHA mismatch for {item['source_id']}:{path}: "
            f"expected {item['git_blob_sha']}, got {actual_blob}."
        )

    actual_sha256 = raw_hash.hexdigest()
    expected_sha256 = item.get("expected_raw_sha256")
    if expected_sha256 is not None and actual_sha256 != expected_sha256:
        target.unlink(missing_ok=True)
        raise PinnedSourceDownloadError(
            f"Raw SHA-256 mismatch for {item['source_id']}:{path}: "
            f"expected {expected_sha256}, got {actual_sha256}."
        )

    return {
        "source_id": item["source_id"],
        "repository": repo,
        "commit": commit,
        "path": path,
        "size_bytes": actual_size,
        "git_blob_sha": actual_blob,
        "raw_sha256": actual_sha256,
        "raw_sha256_was_previously_pinned": expected_sha256 is not None,
    }


def materialize_sgd_audit_inputs(
    manifest: dict[str, Any],
    work_dir: str | Path,
    *,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> dict[str, Any]:
    """Download pinned SGD train and exact-comparison sources.

    SGD and Banking77 are train-only. Taskmaster-2 has no official train/test
    split in this usage: all seven pinned domain dialogue files are scanned
    for USER turns only, with conversation_id retained as the parent group.
    """
    root = Path(work_dir)
    plan = build_sgd_download_plan(manifest)
    hash_records: list[dict[str, Any]] = []
    destinations: dict[tuple[str, str], Path] = {}

    for item in plan:
        destination = root / item["source_id"] / item["path"]
        record = download_pinned_file(item, destination, opener=opener)
        hash_records.append(record)
        destinations[(item["source_id"], item["path"])] = destination

    return {
        "sgd_root": root / "sgd",
        "clinc_path": destinations[("clinc150_data_full", "data/data_full.json")],
        "slurp_path": destinations[("slurp_text", "dataset/slurp/train.jsonl")],
        "hint3_dir": root / "hint3_v1" / "dataset/v1/train",
        "banking_train_path": destinations[("banking77", "banking_data/train.csv")],
        "taskmaster_data_dir": root / "taskmaster2" / "TM-2-2020" / "data",
        "hash_records": hash_records,
    }
