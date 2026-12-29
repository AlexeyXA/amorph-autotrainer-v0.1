from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable


_DIALOGUE_PATH = re.compile(r"^train/dialogues_\d+\.json$")
_SERVICE_SUFFIX = re.compile(r"^(?P<domain>.+)_\d+$")


class SGDAuditError(ValueError):
    """Raised when pinned SGD files or optional comparison sources are invalid."""


def normalize_sgd_text(value: str) -> str:
    """NFKC + lowercase + whitespace collapse + trim; punctuation is retained."""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", value).lower()).strip()


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _git_blob_sha(data: bytes) -> str:
    header = b"blob " + str(len(data)).encode("ascii") + b"\0"
    return hashlib.sha1(header + data).hexdigest()


def _text_hash(value: str) -> str:
    return _sha256(normalize_sgd_text(value).encode("utf-8"))


def _load_manifest_sgd_files(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SGDAuditError(f"Cannot read source manifest: {exc}") from exc

    records = manifest.get("source_records")
    if not isinstance(records, list):
        raise SGDAuditError("Manifest must contain source_records.")
    source = next((item for item in records if item.get("id") == "sgd"), None)
    if source is None:
        raise SGDAuditError("Manifest has no source record with id='sgd'.")
    files = source.get("files")
    if not isinstance(files, list):
        raise SGDAuditError("SGD manifest record must contain files.")

    dialogue_files = [
        item for item in files
        if isinstance(item, dict) and isinstance(item.get("path"), str)
        and _DIALOGUE_PATH.fullmatch(item["path"])
    ]
    dialogue_files.sort(key=lambda item: item["path"])
    if not dialogue_files:
        raise SGDAuditError("Manifest contains no pinned train/dialogues_*.json files.")

    paths = [item["path"] for item in dialogue_files]
    if len(paths) != len(set(paths)):
        raise SGDAuditError("Manifest contains duplicate SGD dialogue paths.")
    for item in dialogue_files:
        if not re.fullmatch(r"[0-9a-f]{40}", str(item.get("git_blob_sha", ""))):
            raise SGDAuditError(f"Missing/invalid Git blob SHA for {item['path']}.")
        if not re.fullmatch(r"[0-9a-f]{64}", str(item.get("raw_sha256", ""))):
            raise SGDAuditError(f"Missing/invalid raw SHA-256 for {item['path']}.")
        if type(item.get("size_bytes")) is not int or item["size_bytes"] <= 0:
            raise SGDAuditError(f"Missing/invalid size_bytes for {item['path']}.")
    schema = next((item for item in files if item.get("path") == "train/schema.json"), None)
    if schema is None:
        raise SGDAuditError("Manifest is missing train/schema.json pin.")
    if not re.fullmatch(r"[0-9a-f]{40}", str(schema.get("git_blob_sha", ""))):
        raise SGDAuditError("Manifest train/schema.json Git blob SHA is invalid.")
    if not re.fullmatch(r"[0-9a-f]{64}", str(schema.get("raw_sha256", ""))):
        raise SGDAuditError("Manifest train/schema.json raw SHA-256 is missing/invalid.")
    if type(schema.get("size_bytes")) is not int or schema["size_bytes"] <= 0:
        raise SGDAuditError("Manifest train/schema.json size_bytes is missing/invalid.")
    return manifest, source, [schema, *dialogue_files]


def _source_record(manifest: dict[str, Any], source_id: str) -> dict[str, Any]:
    records = manifest.get("source_records", [])
    source = next((item for item in records if item.get("id") == source_id), None)
    if source is None:
        raise SGDAuditError(f"Manifest is missing source record {source_id!r}.")
    return source


def _read_pinned_source_bytes(
    manifest: dict[str, Any], source_id: str, relative_path: str, actual_path: Path
) -> tuple[bytes, dict[str, Any]]:
    source = _source_record(manifest, source_id)
    file_pin = next(
        (item for item in source.get("files", []) if item.get("path") == relative_path),
        None,
    )
    if file_pin is None:
        raise SGDAuditError(f"Manifest has no pin for {source_id}:{relative_path}.")
    try:
        raw = actual_path.read_bytes()
    except OSError as exc:
        raise SGDAuditError(f"Cannot read pinned comparison file {actual_path}: {exc}") from exc
    expected_size = file_pin.get("size_bytes", file_pin.get("size"))
    if expected_size is not None:
        if not isinstance(expected_size, int) or expected_size < 0:
            raise SGDAuditError(f"Invalid byte-size pin for {source_id}:{relative_path}.")
        if len(raw) != expected_size:
            raise SGDAuditError(
                f"Byte-size mismatch for {source_id}:{relative_path}: expected {expected_size}, got {len(raw)}."
            )
    expected_blob = file_pin.get("git_blob_sha") or file_pin.get("blob")
    if not isinstance(expected_blob, str) or _git_blob_sha(raw) != expected_blob:
        raise SGDAuditError(f"Git blob SHA mismatch for {source_id}:{relative_path}.")
    expected_sha256 = file_pin.get("raw_sha256") or file_pin.get("sha256")
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_sha256):
        raise SGDAuditError(f"Manifest has no completed raw SHA-256 for {source_id}:{relative_path}.")
    actual_sha256 = _sha256(raw)
    if actual_sha256 != expected_sha256:
        raise SGDAuditError(f"Raw SHA-256 mismatch for {source_id}:{relative_path}.")
    return raw, {
        "source_id": source_id,
        "path": relative_path,
        "git_blob_sha": expected_blob,
        "size_bytes": len(raw),
        "raw_sha256": actual_sha256,
    }


def _load_jsonl_texts(raw: bytes, field: str, source_label: str) -> set[str]:
    texts: set[str] = set()
    try:
        content = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise SGDAuditError(f"Invalid UTF-8 in {source_label}: {exc}") from exc
    for line_number, line in enumerate(content.splitlines(), 1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise SGDAuditError(
                f"Invalid JSONL in {source_label} line {line_number}: {exc.msg}"
            ) from exc
        value = record.get(field)
        if isinstance(value, str) and normalize_sgd_text(value):
            texts.add(_text_hash(value))
    return texts


def _load_clinc_sets(raw: bytes) -> dict[str, set[str]]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SGDAuditError(f"Cannot parse pinned CLINC data_full payload: {exc}") from exc

    def hashes(rows: Any, key: str) -> set[str]:
        if not isinstance(rows, list):
            raise SGDAuditError(f"CLINC {key} must be a list.")
        output: set[str] = set()
        for row in rows:
            text: Any = row[0] if isinstance(row, (list, tuple)) and row else None
            if isinstance(row, dict):
                text = row.get("text") or row.get("utterance")
            if isinstance(text, str) and normalize_sgd_text(text):
                output.add(_text_hash(text))
        return output

    return {
        "clinc_in_scope_train": hashes(payload.get("train"), "train"),
        "clinc_oos_train": hashes(payload.get("oos_train"), "oos_train"),
    }


def _load_hint3_train(
    directory: Path, manifest: dict[str, Any]
) -> tuple[set[str], list[dict[str, Any]]]:
    source = _source_record(manifest, "hint3_v1")
    pins = [
        item for item in source.get("files", [])
        if isinstance(item.get("path"), str)
        and item["path"].startswith("dataset/v1/train/")
        and item["path"].endswith("_train.csv")
    ]
    if not pins:
        raise SGDAuditError("Manifest has no pinned HINT3 v1 train CSV files.")
    expected_names = {Path(item["path"]).name for item in pins}
    actual_names = {path.name for path in directory.glob("*_train.csv")}
    if actual_names != expected_names:
        raise SGDAuditError(
            f"HINT3 train file set mismatch: expected {sorted(expected_names)}, got {sorted(actual_names)}."
        )
    output: set[str] = set()
    hash_records: list[dict[str, Any]] = []
    for pin in pins:
        path = directory / Path(pin["path"]).name
        raw, hash_record = _read_pinned_source_bytes(
            manifest, "hint3_v1", pin["path"], path
        )
        hash_records.append(hash_record)
        try:
            content = raw.decode("utf-8-sig")
            reader = csv.DictReader(content.splitlines())
            if not reader.fieldnames or "sentence" not in reader.fieldnames:
                raise SGDAuditError(f"HINT3 file has no sentence column: {path}")
            for row in reader:
                value = row.get("sentence")
                if isinstance(value, str) and normalize_sgd_text(value):
                    output.add(_text_hash(value))
        except UnicodeDecodeError as exc:
            raise SGDAuditError(f"Invalid UTF-8 in HINT3 file {path}: {exc}") from exc
    return output, hash_records


_TASKMASTER2_PATHS = {
    "TM-2-2020/data/flights.json",
    "TM-2-2020/data/food-ordering.json",
    "TM-2-2020/data/hotels.json",
    "TM-2-2020/data/movies.json",
    "TM-2-2020/data/music.json",
    "TM-2-2020/data/restaurant-search.json",
    "TM-2-2020/data/sports.json",
}


def _load_banking77_train(
    path: Path, manifest: dict[str, Any]
) -> tuple[set[str], dict[str, Any], dict[str, Any]]:
    raw, hash_record = _read_pinned_source_bytes(
        manifest, "banking77", "banking_data/train.csv", path
    )
    try:
        reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""))
    except UnicodeDecodeError as exc:
        raise SGDAuditError(f"Invalid Banking77 train UTF-8: {exc}") from exc
    if not reader.fieldnames or not {"text", "category"}.issubset(reader.fieldnames):
        raise SGDAuditError("Banking77 train.csv must contain text and category columns.")

    hashes: set[str] = set()
    text_counts: Counter[str] = Counter()
    category_counts: Counter[str] = Counter()
    rows = 0
    for line_number, row in enumerate(reader, 2):
        text = row.get("text")
        category = row.get("category")
        if not isinstance(text, str) or not normalize_sgd_text(text):
            raise SGDAuditError(f"Banking77 train row {line_number} has empty/invalid text.")
        if not isinstance(category, str) or not category.strip():
            raise SGDAuditError(f"Banking77 train row {line_number} has empty/invalid category.")
        digest = _text_hash(text)
        hashes.add(digest)
        text_counts[digest] += 1
        category_counts[category] += 1
        rows += 1

    duplicates = {digest: count for digest, count in text_counts.items() if count > 1}
    metrics = {
        "partition": "train",
        "official_test_read": False,
        "rows_total": rows,
        "unique_normalized_texts": len(hashes),
        "duplicate_text_groups": len(duplicates),
        "duplicate_excess_rows": sum(count - 1 for count in duplicates.values()),
        "categories_observed": len(category_counts),
        "rows_by_category": dict(sorted(category_counts.items())),
        "raw_utterances_stored_in_report": False,
        "parent_group_policy": "single user utterance; stable row identity is the original train CSV row index",
    }
    return hashes, hash_record, metrics


def _load_taskmaster2_user_turns(
    directory: Path, manifest: dict[str, Any]
) -> tuple[
    set[str],
    list[dict[str, Any]],
    dict[str, Any],
    dict[str, dict[str, Any]],
    Counter[str],
    dict[str, set[str]],
    Counter[str],
    Counter[str],
]:
    source = _source_record(manifest, "taskmaster2")
    pins = [
        item for item in source.get("files", [])
        if isinstance(item, dict) and item.get("path") in _TASKMASTER2_PATHS
    ]
    paths = {item.get("path") for item in pins}
    if paths != _TASKMASTER2_PATHS or len(pins) != len(_TASKMASTER2_PATHS):
        raise SGDAuditError(
            "Taskmaster-2 manifest must pin exactly the seven expected domain JSON files."
        )

    actual_files = {item.name for item in directory.glob("*.json")}
    expected_files = {Path(path).name for path in _TASKMASTER2_PATHS}
    if actual_files != expected_files:
        raise SGDAuditError(
            f"Taskmaster-2 file set mismatch: expected {sorted(expected_files)}, got {sorted(actual_files)}."
        )

    hashes: set[str] = set()
    text_counts: Counter[str] = Counter()
    text_conversations: dict[str, set[str]] = defaultdict(set)
    generic_text_counts: Counter[str] = Counter()
    non_generic_text_counts: Counter[str] = Counter()
    conversation_counts: Counter[str] = Counter()
    file_records: list[dict[str, Any]] = []
    domain_index: dict[str, dict[str, Any]] = {}
    conversations_total = 0
    user_turns_total = 0

    for pin in sorted(pins, key=lambda item: item["path"]):
        relative = pin["path"]
        actual_path = directory / Path(relative).name
        raw, hash_record = _read_pinned_source_bytes(
            manifest, "taskmaster2", relative, actual_path
        )
        file_records.append(hash_record)
        try:
            conversations = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SGDAuditError(f"Cannot parse Taskmaster-2 JSON {relative}: {exc}") from exc
        if not isinstance(conversations, list):
            raise SGDAuditError(f"Taskmaster-2 file {relative} root must be a JSON array.")

        file_hashes: set[str] = set()
        file_text_counts: Counter[str] = Counter()
        file_text_conversations: dict[str, set[str]] = defaultdict(set)
        file_generic_hashes: set[str] = set()
        file_non_generic_hashes: set[str] = set()
        file_conversation_ids: set[str] = set()
        file_user_turns = 0

        for conversation_index, conversation in enumerate(conversations):
            if not isinstance(conversation, dict):
                raise SGDAuditError(
                    f"Taskmaster-2 conversation {relative}#{conversation_index} must be an object."
                )
            conversation_id = conversation.get("conversation_id")
            if not isinstance(conversation_id, str) or not conversation_id.strip():
                raise SGDAuditError(
                    f"Taskmaster-2 conversation {relative}#{conversation_index} has no conversation_id."
                )
            utterances = conversation.get("utterances")
            if not isinstance(utterances, list):
                raise SGDAuditError(
                    f"Taskmaster-2 conversation {conversation_id} has no utterances list."
                )
            conversation_counts[conversation_id] += 1
            file_conversation_ids.add(conversation_id)
            conversations_total += 1
            for turn_index, utterance in enumerate(utterances):
                if not isinstance(utterance, dict):
                    raise SGDAuditError(
                        f"Taskmaster-2 conversation {conversation_id} utterance {turn_index} must be an object."
                    )
                speaker = utterance.get("speaker")
                if not isinstance(speaker, str) or not speaker:
                    raise SGDAuditError(
                        f"Taskmaster-2 conversation {conversation_id} utterance {turn_index} has no speaker."
                    )
                if speaker.upper() != "USER":
                    continue
                text = utterance.get("text")
                if not isinstance(text, str) or not normalize_sgd_text(text):
                    raise SGDAuditError(
                        f"Taskmaster-2 conversation {conversation_id} USER utterance {turn_index} has empty/invalid text."
                    )
                normalized = normalize_sgd_text(text)
                digest = _sha256(normalized.encode("utf-8"))
                hashes.add(digest)
                text_counts[digest] += 1
                text_conversations[digest].add(conversation_id)
                file_hashes.add(digest)
                file_text_counts[digest] += 1
                file_text_conversations[digest].add(conversation_id)
                if len(normalized) <= 20 and len(normalized.split()) <= 3:
                    file_generic_hashes.add(digest)
                    generic_text_counts[digest] += 1
                else:
                    file_non_generic_hashes.add(digest)
                    non_generic_text_counts[digest] += 1
                file_user_turns += 1
                user_turns_total += 1

        domain_index[relative] = {
            "unique_text_hashes": file_hashes,
            "text_counts": file_text_counts,
            "text_conversations": file_text_conversations,
            "generic_text_hashes": file_generic_hashes,
            "non_generic_text_hashes": file_non_generic_hashes,
            "conversation_ids": file_conversation_ids,
            "conversation_records": len(conversations),
            "user_turns": file_user_turns,
        }

    duplicate_text_groups = {
        digest: count for digest, count in text_counts.items() if count > 1
    }
    cross_conversation_groups = sum(
        len(conversation_ids) > 1 for conversation_ids in text_conversations.values()
    )
    duplicate_conversations = {
        conversation_id: count
        for conversation_id, count in conversation_counts.items()
        if count > 1
    }
    metrics = {
        "partition": "all seven pinned domain dialogue files; USER turns only",
        "files_verified": len(file_records),
        "conversation_records_total": conversations_total,
        "unique_conversation_ids": len(conversation_counts),
        "repeated_conversation_id_groups": len(duplicate_conversations),
        "repeated_conversation_id_excess_records": sum(
            count - 1 for count in duplicate_conversations.values()
        ),
        "user_turns_total": user_turns_total,
        "unique_normalized_user_texts": len(hashes),
        "duplicate_user_text_groups": len(duplicate_text_groups),
        "duplicate_user_text_excess_rows": sum(
            count - 1 for count in duplicate_text_groups.values()
        ),
        "cross_conversation_duplicate_text_groups": cross_conversation_groups,
        "parent_group": "conversation_id; duplicate IDs across domain files remain one parent identity and require adjudication",
        "raw_utterances_stored_in_report": False,
    }
    return (
        hashes,
        file_records,
        metrics,
        domain_index,
        text_counts,
        text_conversations,
        generic_text_counts,
        non_generic_text_counts,
    )


def _service_domain(service: str) -> str:
    match = _SERVICE_SUFFIX.fullmatch(service)
    return match.group("domain") if match else service


def _turn_services(turn: dict[str, Any]) -> set[str]:
    """Return services explicitly represented by frames on this user turn."""
    return {
        frame["service"]
        for frame in turn.get("frames", [])
        if isinstance(frame, dict)
        and isinstance(frame.get("service"), str)
        and frame["service"]
    }


def _turn_intents(turn: dict[str, Any]) -> list[tuple[str, str]]:
    """Return (service, intent) pairs explicitly marked by INFORM_INTENT."""
    pairs: set[tuple[str, str]] = set()
    for frame in turn.get("frames", []):
        if not isinstance(frame, dict):
            continue
        service = frame.get("service")
        if not isinstance(service, str) or not service:
            continue
        for action in frame.get("actions", []):
            if not isinstance(action, dict) or action.get("act") != "INFORM_INTENT":
                continue
            values = action.get("canonical_values") or action.get("values") or []
            if isinstance(values, str):
                values = [values]
            for value in values:
                if isinstance(value, str) and value and value != "NONE":
                    pairs.add((service, value))
    return sorted(pairs)



def _load_expected_fingerprint_sets(path: str | Path) -> dict[str, set[str]]:
    """Load sorted, unique SHA-256 sets generated from the pinned comparison inputs."""
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SGDAuditError(f"Cannot read hash-only fingerprint manifest: {exc}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("datasets"), dict):
        raise SGDAuditError("Fingerprint manifest must contain a datasets object.")
    datasets = payload["datasets"]
    expected_keys = {"clinc_in_scope", "clinc_oos", "slurp_train", "hint3_train"}
    if set(datasets) != expected_keys:
        raise SGDAuditError("Fingerprint manifest dataset keys are incomplete or unexpected.")
    result: dict[str, set[str]] = {}
    for key in sorted(expected_keys):
        values = datasets[key]
        if not isinstance(values, list) or not values:
            raise SGDAuditError(f"Fingerprint manifest datasets.{key} must be a non-empty list.")
        if any(not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value) for value in values):
            raise SGDAuditError(f"Fingerprint manifest datasets.{key} contains an invalid SHA-256 value.")
        if values != sorted(values) or len(values) != len(set(values)):
            raise SGDAuditError(f"Fingerprint manifest datasets.{key} must be sorted and unique.")
        result[key] = set(values)
    return result


def audit_sgd_train(
    manifest_path: str | Path,
    source_root: str | Path,
    *,
    clinc_full_path: str | Path | None = None,
    slurp_train_path: str | Path | None = None,
    hint3_train_dir: str | Path | None = None,
    fingerprint_manifest_path: str | Path | None = None,
    banking_train_path: str | Path | None = None,
    taskmaster_data_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only SGD train audit; no raw utterances are written to the report.

    The upstream train split is the only SGD partition read. Each dialogue_id is
    kept as the indivisible parent group. System turns are ignored for text
    overlap comparisons; user turns are normalized and hashed. When a
    fingerprint manifest is supplied, all four comparison fingerprint sets
    are recomputed from the pinned raw files and must match exactly.
    """
    manifest, source, pinned_files = _load_manifest_sgd_files(Path(manifest_path))
    root = Path(source_root)
    source_sets: dict[str, set[str]] = {}
    comparison_file_hashes: list[dict[str, Any]] = []
    if clinc_full_path is not None:
        raw, hash_record = _read_pinned_source_bytes(
            manifest, "clinc150_data_full", "data/data_full.json", Path(clinc_full_path)
        )
        comparison_file_hashes.append(hash_record)
        source_sets.update(_load_clinc_sets(raw))
    if slurp_train_path is not None:
        raw, hash_record = _read_pinned_source_bytes(
            manifest, "slurp_text", "dataset/slurp/train.jsonl", Path(slurp_train_path)
        )
        comparison_file_hashes.append(hash_record)
        source_sets["slurp_train"] = _load_jsonl_texts(raw, "sentence", "pinned SLURP train")
    if hint3_train_dir is not None:
        source_sets["hint3_train"], hint3_hashes = _load_hint3_train(Path(hint3_train_dir), manifest)
        comparison_file_hashes.extend(hint3_hashes)

    banking_metrics: dict[str, Any] | None = None
    if banking_train_path is not None:
        source_sets["banking77_train"], banking_hash, banking_metrics = _load_banking77_train(
            Path(banking_train_path), manifest
        )
        comparison_file_hashes.append(banking_hash)

    taskmaster_metrics: dict[str, Any] | None = None
    taskmaster_by_file: dict[str, dict[str, Any]] = {}
    taskmaster_text_counts: Counter[str] = Counter()
    taskmaster_text_conversations: dict[str, set[str]] = defaultdict(set)
    taskmaster_generic_text_counts: Counter[str] = Counter()
    taskmaster_non_generic_text_counts: Counter[str] = Counter()
    if taskmaster_data_dir is not None:
        (
            source_sets["taskmaster2_user"],
            taskmaster_hashes,
            taskmaster_metrics,
            taskmaster_by_file,
            taskmaster_text_counts,
            taskmaster_text_conversations,
            taskmaster_generic_text_counts,
            taskmaster_non_generic_text_counts,
        ) = _load_taskmaster2_user_turns(Path(taskmaster_data_dir), manifest)
        comparison_file_hashes.extend(taskmaster_hashes)

    if taskmaster_metrics is not None:
        shared_taskmaster_sgd_hashes = (
            source_sets.get("taskmaster2_user", set()) & set(user_text_counts)
        )
        affected_taskmaster_conversations: set[str] = set()
        for digest in shared_taskmaster_sgd_hashes:
            affected_taskmaster_conversations.update(
                taskmaster_text_conversations.get(digest, set())
            )
        taskmaster_metrics.update({
            "unique_texts_shared_with_sgd_train": len(shared_taskmaster_sgd_hashes),
            "taskmaster_user_turn_rows_shared_with_sgd": sum(
                taskmaster_text_counts.get(digest, 0)
                for digest in shared_taskmaster_sgd_hashes
            ),
            "taskmaster_conversations_affected_by_sgd_overlap": len(
                affected_taskmaster_conversations
            ),
            "shared_unique_texts_short_generic_heuristic": len(
                shared_taskmaster_sgd_hashes & set(taskmaster_generic_text_counts)
            ),
            "shared_unique_texts_non_generic_heuristic": len(
                shared_taskmaster_sgd_hashes & set(taskmaster_non_generic_text_counts)
            ),
            "taskmaster_user_turn_rows_shared_with_sgd_short_generic": sum(
                taskmaster_generic_text_counts.get(digest, 0)
                for digest in shared_taskmaster_sgd_hashes
            ),
            "taskmaster_user_turn_rows_shared_with_sgd_non_generic": sum(
                taskmaster_non_generic_text_counts.get(digest, 0)
                for digest in shared_taskmaster_sgd_hashes
            ),
            "exact_match_semantics": "unique normalized text hashes; exact lexical equality only",
        })

    fingerprint_recomputation: dict[str, Any] | None = None
    if fingerprint_manifest_path is not None:
        expected_sets = _load_expected_fingerprint_sets(fingerprint_manifest_path)
        source_name_map = {
            "clinc_in_scope": "clinc_in_scope_train",
            "clinc_oos": "clinc_oos_train",
            "slurp_train": "slurp_train",
            "hint3_train": "hint3_train",
        }
        missing_sources = [
            source_name_map[key]
            for key in source_name_map
            if source_name_map[key] not in source_sets
        ]
        if missing_sources:
            raise SGDAuditError(
                "Cannot recompute source fingerprints; missing pinned comparison inputs: "
                + ", ".join(sorted(missing_sources))
            )
        recomputed_sets = {
            key: source_sets[source_name]
            for key, source_name in source_name_map.items()
        }
        mismatched = [
            key for key in source_name_map
            if recomputed_sets[key] != expected_sets[key]
        ]
        if mismatched:
            details = [
                f"{key}: manifest={len(expected_sets[key])}, raw_recomputed={len(recomputed_sets[key])}"
                for key in mismatched
            ]
            raise SGDAuditError(
                "Raw-source fingerprints differ from the hash-only manifest: "
                + "; ".join(details)
            )
        clinc_in_scope = recomputed_sets["clinc_in_scope"]
        clinc_oos = recomputed_sets["clinc_oos"]
        slurp = recomputed_sets["slurp_train"]
        hint3 = recomputed_sets["hint3_train"]
        fingerprint_recomputation = {
            "status": "verified_exact_set_match",
            "datasets": {
                key: {
                    "unique_normalized_texts": len(recomputed_sets[key]),
                    "matches_hash_only_manifest": True,
                }
                for key in sorted(recomputed_sets)
            },
            "exact_set_intersections": {
                "clinc_in_scope_vs_clinc_oos": len(clinc_in_scope & clinc_oos),
                "clinc_in_scope_vs_slurp_train": len(clinc_in_scope & slurp),
                "clinc_in_scope_vs_hint3_train": len(clinc_in_scope & hint3),
                "clinc_oos_vs_slurp_train": len(clinc_oos & slurp),
                "clinc_oos_vs_hint3_train": len(clinc_oos & hint3),
                "slurp_train_vs_hint3_train": len(slurp & hint3),
                "clinc_in_scope_slurp_hint3_triple_intersection": len(
                    clinc_in_scope & slurp & hint3
                ),
                "hint3_unique_texts_matching_clinc_or_slurp": len(
                    hint3 & (clinc_in_scope | slurp)
                ),
            },
            "individual_fingerprints_emitted": False,
            "raw_utterances_emitted": False,
        }

    file_hashes: list[dict[str, Any]] = []
    schema: list[dict[str, Any]] | None = None
    dialogue_paths = [item for item in pinned_files if _DIALOGUE_PATH.fullmatch(item["path"])]
    seen_dialogue_ids: Counter[str] = Counter()
    user_text_counts: Counter[str] = Counter()
    text_dialogues: dict[str, set[str]] = defaultdict(set)
    text_dialogue_counts: dict[str, Counter[str]] = defaultdict(Counter)
    service_dialogue_counts: Counter[str] = Counter()
    service_intent_pairs: set[tuple[str, str]] = set()
    intent_dialogue_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    domain_intent_pairs: set[tuple[str, str]] = set()
    duplicate_dialogue_locations: dict[str, list[str]] = defaultdict(list)

    total_dialogues = 0
    total_user_turns = 0
    empty_user_turns = 0
    multi_service_dialogues = 0
    no_service_dialogues = 0

    overlap_buckets: dict[str, dict[str, Any]] = {
        name: {
            "rows": 0, "text_hashes": set(), "dialogue_ids": set(),
            "generic_phrase_rows": 0, "non_generic_phrase_rows": 0,
            "unattributed_service_rows": 0, "multi_service_attributed_rows": 0,
            "generic_text_hashes": set(), "non_generic_text_hashes": set(),
            "by_service": Counter(), "examples": [],
        }
        for name in source_sets
    }

    for pin in pinned_files:
        relative = pin["path"]
        path = root / relative
        try:
            raw = path.read_bytes()
        except OSError as exc:
            raise SGDAuditError(f"Cannot read pinned SGD file {path}: {exc}") from exc
        size = len(raw)
        if size != pin["size_bytes"]:
            raise SGDAuditError(
                f"Byte-size mismatch for {relative}: expected {pin['size_bytes']}, got {size}."
            )
        actual_blob = _git_blob_sha(raw)
        if actual_blob != pin["git_blob_sha"]:
            raise SGDAuditError(
                f"Git blob SHA mismatch for {relative}: expected {pin['git_blob_sha']}, got {actual_blob}."
            )
        digest = _sha256(raw)
        recorded_digest = pin.get("raw_sha256") or pin.get("sha256")
        if not isinstance(recorded_digest, str) or not re.fullmatch(r"[0-9a-f]{64}", recorded_digest):
            raise SGDAuditError(f"Missing/invalid raw SHA-256 pin for {relative}.")
        if recorded_digest != digest:
            raise SGDAuditError(
                f"Raw SHA-256 mismatch for {relative}: expected {recorded_digest}, got {digest}."
            )
        file_hashes.append({
            "path": relative,
            "git_blob_sha": actual_blob,
            "size_bytes": size,
            "raw_sha256": digest,
        })

        if relative == "train/schema.json":
            try:
                schema = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise SGDAuditError(f"Invalid train/schema.json: {exc}") from exc
            continue

        try:
            dialogues = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SGDAuditError(f"Invalid JSON in {relative}: {exc}") from exc
        if not isinstance(dialogues, list):
            raise SGDAuditError(f"{relative} root must be a JSON array.")

        for local_index, dialogue in enumerate(dialogues):
            if not isinstance(dialogue, dict):
                raise SGDAuditError(f"{relative} record {local_index} is not an object.")
            dialogue_id = dialogue.get("dialogue_id")
            if not isinstance(dialogue_id, str) or not dialogue_id.strip():
                raise SGDAuditError(f"{relative} record {local_index} has no dialogue_id.")
            seen_dialogue_ids[dialogue_id] += 1
            duplicate_dialogue_locations[dialogue_id].append(
                f"{relative}#{local_index}"
            )
            total_dialogues += 1

            services = {
                value for value in dialogue.get("services", [])
                if isinstance(value, str) and value
            }
            if not services:
                no_service_dialogues += 1
            if len(services) > 1:
                multi_service_dialogues += 1
            for service in services:
                service_dialogue_counts[service] += 1

            for turn_index, turn in enumerate(dialogue.get("turns", [])):
                if not isinstance(turn, dict) or turn.get("speaker") != "USER":
                    continue
                utterance = turn.get("utterance")
                if not isinstance(utterance, str):
                    continue
                normalized = normalize_sgd_text(utterance)
                if not normalized:
                    empty_user_turns += 1
                    continue
                total_user_turns += 1
                digest_text = _sha256(normalized.encode("utf-8"))
                user_text_counts[digest_text] += 1
                text_dialogues[digest_text].add(dialogue_id)
                text_dialogue_counts[digest_text][dialogue_id] += 1

                turn_pairs = _turn_intents(turn)
                turn_services = _turn_services(turn)
                for pair in turn_pairs:
                    service_intent_pairs.add(pair)
                    intent_dialogue_ids[pair].add(dialogue_id)
                    domain_intent_pairs.add((_service_domain(pair[0]), pair[1]))

                generic = len(normalized) <= 20 and len(normalized.split()) <= 3
                for source_name, source_hashes in source_sets.items():
                    if digest_text not in source_hashes:
                        continue
                    bucket = overlap_buckets[source_name]
                    bucket["rows"] += 1
                    bucket["text_hashes"].add(digest_text)
                    bucket["dialogue_ids"].add(dialogue_id)
                    if generic:
                        bucket["generic_phrase_rows"] += 1
                        bucket["generic_text_hashes"].add(digest_text)
                    else:
                        bucket["non_generic_phrase_rows"] += 1
                        bucket["non_generic_text_hashes"].add(digest_text)
                    if not turn_services:
                        bucket["unattributed_service_rows"] += 1
                    elif len(turn_services) > 1:
                        bucket["multi_service_attributed_rows"] += 1
                    for service in turn_services:
                        bucket["by_service"][service] += 1
                    if len(bucket["examples"]) < 20:
                        bucket["examples"].append({
                            "normalized_text_sha256": digest_text,
                            "dialogue_id": dialogue_id,
                            "turn_index": turn_index,
                            "services": sorted(turn_services),
                            "intents": sorted({intent for _, intent in turn_pairs}),
                            "generic_phrase_heuristic": generic,
                        })

    if schema is None:
        raise SGDAuditError("Pinned train/schema.json was not processed.")
    unique_ids = len(seen_dialogue_ids)
    duplicate_ids = {
        dialogue_id: locations
        for dialogue_id, locations in duplicate_dialogue_locations.items()
        if seen_dialogue_ids[dialogue_id] > 1
    }
    duplicate_text_groups = {
        digest: count for digest, count in user_text_counts.items() if count > 1
    }
    within_dialogue_repeat_rows = sum(
        max(0, count - 1)
        for digest, count in user_text_counts.items()
        for count in text_dialogue_counts[digest].values()
    )
    cross_dialogue_groups = sum(
        len(dialogues) > 1 for dialogues in text_dialogues.values()
    )
    cross_dialogue_excess_dialogues = sum(
        max(0, len(dialogues) - 1) for dialogues in text_dialogues.values()
    )

    schema_services = {
        item.get("service_name") for item in schema
        if isinstance(item, dict) and isinstance(item.get("service_name"), str)
    }
    schema_domains = {_service_domain(item) for item in schema_services}
    schema_intents = {
        (item.get("service_name"), intent.get("name"))
        for item in schema if isinstance(item, dict)
        for intent in item.get("intents", [])
        if isinstance(intent, dict) and isinstance(intent.get("name"), str)
    }
    schema_domain_intents = {
        (_service_domain(service), intent) for service, intent in schema_intents
    }

    taskmaster_domain_overlap: dict[str, Any] | None = None
    if taskmaster_by_file:
        taskmaster_domain_overlap = {}
        comparison_sets = {
            name: values
            for name, values in source_sets.items()
            if name != "taskmaster2_user"
        }
        sgd_user_hashes = set(user_text_counts)
        for relative, details in sorted(taskmaster_by_file.items()):
            domain_hashes = details["unique_text_hashes"]
            shared_sgd = domain_hashes & sgd_user_hashes
            affected_taskmaster_conversations: set[str] = set()
            affected_sgd_dialogues: set[str] = set()
            for digest in shared_sgd:
                affected_taskmaster_conversations.update(
                    details["text_conversations"].get(digest, set())
                )
                affected_sgd_dialogues.update(text_dialogues.get(digest, set()))
            taskmaster_domain_overlap[relative] = {
                "conversation_records": details["conversation_records"],
                "unique_conversation_ids": len(details["conversation_ids"]),
                "user_turns": details["user_turns"],
                "unique_normalized_user_texts": len(domain_hashes),
                "unique_texts_shared_with_sgd_train": len(shared_sgd),
                "taskmaster_user_turn_rows_shared_with_sgd": sum(
                    details["text_counts"].get(digest, 0) for digest in shared_sgd
                ),
                "taskmaster_conversations_affected_by_sgd_overlap": len(
                    affected_taskmaster_conversations
                ),
                "sgd_dialogues_affected_by_taskmaster_overlap": len(
                    affected_sgd_dialogues
                ),
                "shared_sgd_texts_short_generic_heuristic": len(
                    shared_sgd & details["generic_text_hashes"]
                ),
                "shared_sgd_texts_non_generic_heuristic": len(
                    shared_sgd & details["non_generic_text_hashes"]
                ),
                "taskmaster_user_turn_rows_shared_with_sgd_short_generic": sum(
                    details["text_counts"].get(digest, 0)
                    for digest in shared_sgd & details["generic_text_hashes"]
                ),
                "taskmaster_user_turn_rows_shared_with_sgd_non_generic": sum(
                    details["text_counts"].get(digest, 0)
                    for digest in shared_sgd & details["non_generic_text_hashes"]
                ),
                "unique_texts_shared_with_other_sources": {
                    name: len(domain_hashes & values)
                    for name, values in sorted(comparison_sets.items())
                },
            }

    rendered_overlaps: dict[str, Any] = {}
    for name, bucket in overlap_buckets.items():
        rendered_overlaps[name] = {
            "matching_user_turn_rows": bucket["rows"],
            "unique_matching_normalized_texts": len(bucket["text_hashes"]),
            "affected_dialogue_ids": len(bucket["dialogue_ids"]),
            "generic_phrase_rows": bucket["generic_phrase_rows"],
            "non_generic_phrase_rows": bucket["non_generic_phrase_rows"],
            "unique_generic_phrase_texts": len(bucket["generic_text_hashes"]),
            "unique_non_generic_phrase_texts": len(bucket["non_generic_text_hashes"]),
            "unattributed_service_rows": bucket["unattributed_service_rows"],
            "multi_service_attributed_rows": bucket["multi_service_attributed_rows"],
            "by_service_rows": dict(sorted(bucket["by_service"].items())),
            "example_refs_without_text": bucket["examples"],
        }

    return {
        "schema_version": "1.0",
        "audit_status": "complete",
        "source": {
            "id": "sgd",
            "repository": source.get("repo"),
            "commit": source.get("commit"),
            "license": source.get("license"),
            "original_partition": "train",
            "dialogue_files": len(dialogue_paths),
            "pinned_files_including_schema": len(file_hashes),
            "dialogue_tree_sha": source.get("train_dialogue_tree_sha"),
            "raw_utterances_stored_in_report": False,
        },
        "file_hashes": file_hashes,
        "comparison_file_hashes": comparison_file_hashes,
        "source_fingerprint_recomputation": fingerprint_recomputation,
        "additional_source_inventory": {
            "banking77_train": banking_metrics,
            "taskmaster2_user_turns": taskmaster_metrics,
            "taskmaster2_by_domain_file": taskmaster_domain_overlap,
        },
        "counts": {
            "dialogues_total": total_dialogues,
            "dialogue_ids_unique": unique_ids,
            "duplicate_dialogue_ids": len(duplicate_ids),
            "duplicate_dialogue_id_preview": {
                key: value[:10] for key, value in list(sorted(duplicate_ids.items()))[:50]
            },
            "user_turns_total": total_user_turns,
            "empty_user_turns": empty_user_turns,
            "unique_normalized_user_texts": len(user_text_counts),
            "duplicate_text_groups": len(duplicate_text_groups),
            "duplicate_user_turn_excess_rows": sum(
                count - 1 for count in duplicate_text_groups.values()
            ),
            "cross_dialogue_duplicate_text_groups": cross_dialogue_groups,
            "cross_dialogue_excess_dialogues": cross_dialogue_excess_dialogues,
            "within_dialogue_repeat_rows": within_dialogue_repeat_rows,
            "multi_service_dialogues": multi_service_dialogues,
            "dialogues_without_services": no_service_dialogues,
            "services_observed": len(service_dialogue_counts),
            "domains_observed": len({_service_domain(service) for service in service_dialogue_counts}),
            "service_intent_pairs_observed": len(service_intent_pairs),
            "domain_intent_pairs_observed": len(domain_intent_pairs),
            "schema_services": len(schema_services),
            "schema_domains": len(schema_domains),
            "schema_service_intent_pairs": len(schema_intents),
            "schema_domain_intent_pairs": len(schema_domain_intents),
        },
        "service_dialogue_counts": dict(sorted(service_dialogue_counts.items())),
        "service_intent_dialogue_counts": {
            f"{service}::{intent}": len(dialogue_ids)
            for (service, intent), dialogue_ids in sorted(intent_dialogue_ids.items())
        },
        "cross_source_exact_matches": rendered_overlaps if source_sets else {
            "status": "not_run",
            "reason": "Pass pinned external source paths to enable cross-source comparison.",
        },
        "all_source_pairwise_exact_intersections": {
            "source_unique_texts": {
                name: len(values) for name, values in sorted({
                    **source_sets,
                    "sgd_user_turns": set(user_text_counts),
                }.items())
            },
            "pairwise_shared_unique_texts": {
                f"{left}_vs_{right}": len(left_set & right_set)
                for index, (left, left_set) in enumerate(sorted({
                    **source_sets,
                    "sgd_user_turns": set(user_text_counts),
                }.items()))
                for right, right_set in sorted({
                    **source_sets,
                    "sgd_user_turns": set(user_text_counts),
                }.items())[index + 1:]
            },
            "comparison_semantics": "unique normalized text hashes; no fuzzy or semantic similarity",
        },
        "normalization": {
            "method": "Unicode NFKC + lowercase + whitespace collapse + trim",
            "punctuation": "retained",
            "generic_phrase_heuristic": "normalized length <= 20 characters and <= 3 whitespace-delimited tokens",
            "similarity_methods": "exact normalized text only; no fuzzy, semantic, translation, embedding or paraphrase matching",
            "pairwise_intersections": "exact SHA-256 sets recomputed from pinned raw bytes; exact lexical equality only",
            "cross_source_service_attribution": "frame.service on the individual USER turn only; no fallback to all services in the parent dialogue",
        },
        "split_policy": {
            "source_partition_used": "train",
            "parent_group": "dialogue_id",
            "official_dev_test_payloads_read": False,
            "user_turns_only_for_cross_source_text_comparison": True,
        },
        "no_training_ingestion_or_split_assignment": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Read-only exact-text and dialogue-group audit of pinned SGD train payloads."
    )
    parser.add_argument("--manifest", required=True, help="Pinned source registry JSON.")
    parser.add_argument("--source-root", required=True, help="Root containing train/dialogues_*.json.")
    parser.add_argument("--clinc-full", help="Optional pinned CLINC data_full.json.")
    parser.add_argument("--slurp-train", help="Optional pinned SLURP train.jsonl.")
    parser.add_argument("--hint3-train-dir", help="Optional directory containing HINT3 *_train.csv files.")
    parser.add_argument("--fingerprint-manifest", help="Optional hash-only fingerprint manifest to recompute from raw sources.")
    parser.add_argument("--report", help="Optional output JSON path.")
    args = parser.parse_args(argv)
    try:
        report = audit_sgd_train(
            args.manifest,
            args.source_root,
            clinc_full_path=args.clinc_full,
            slurp_train_path=args.slurp_train,
            hint3_train_dir=args.hint3_train_dir,
            fingerprint_manifest_path=args.fingerprint_manifest,
        )
    except SGDAuditError as exc:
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
