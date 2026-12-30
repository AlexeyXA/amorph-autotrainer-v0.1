from __future__ import annotations

import csv
import hashlib
import io
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator

_SHA1 = re.compile(r"^[0-9a-f]{40}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_SGD_DIALOGUE = re.compile(r"^train/dialogues_(\d{3})\.json$")

# Intentionally conservative. HWU is omitted pending version/lineage adjudication;
# MASSIVE and Bavard are omitted because no independent pinned payload is available.
_SUPPORTED = {
    "clinc150_data_full",
    "banking77",
    "slurp_text",
    "hint3_v1",
    "sgd",
    "taskmaster2",
}
_EXPECTED_FILES = {
    "clinc150_data_full": {"data/data_full.json"},
    "banking77": {"banking_data/train.csv"},
    "slurp_text": {"dataset/slurp/train.jsonl"},
    "hint3_v1": {
        "dataset/v1/train/curekart_train.csv",
        "dataset/v1/train/powerplay11_train.csv",
        "dataset/v1/train/sofmattress_train.csv",
    },
    "taskmaster2": {
        "TM-2-2020/data/flights.json",
        "TM-2-2020/data/food-ordering.json",
        "TM-2-2020/data/hotels.json",
        "TM-2-2020/data/movies.json",
        "TM-2-2020/data/music.json",
        "TM-2-2020/data/restaurant-search.json",
        "TM-2-2020/data/sports.json",
    },
}


class CanonicalExportError(ValueError):
    """Raised when source rows cannot be exported with complete provenance."""


class ExportAuthorizationError(CanonicalExportError):
    """Raised when the project owner has not explicitly authorized ingestion/export."""


def _git_blob_sha(raw: bytes) -> str:
    header = b"blob " + str(len(raw)).encode("ascii") + b"\0"
    return hashlib.sha1(header + raw).hexdigest()


def _load_manifest(path: str | Path) -> dict[str, Any]:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CanonicalExportError(f"Cannot read source registry: {exc}") from exc
    if not isinstance(value, dict) or not isinstance(value.get("source_records"), list):
        raise CanonicalExportError("Source registry must contain a source_records list.")
    return value


def _source_map(manifest: dict[str, Any]) -> dict[str, dict[str, Any]]:
    records = manifest["source_records"]
    result: dict[str, dict[str, Any]] = {}
    for record in records:
        if not isinstance(record, dict):
            raise CanonicalExportError("Every source_records entry must be an object.")
        source_id = record.get("id")
        if not isinstance(source_id, str) or not source_id:
            raise CanonicalExportError("Every source record must have a non-empty id.")
        if source_id in result:
            raise CanonicalExportError(f"Duplicate source id in registry: {source_id}.")
        result[source_id] = record
    return result


def preflight_export_authorization(
    manifest_path: str | Path,
    source_ids: list[str],
) -> dict[str, Any]:
    """Report export blockers from the registry only; never opens source payloads."""
    if not source_ids or len(source_ids) != len(set(source_ids)):
        raise CanonicalExportError("Select one or more unique source ids.")
    manifest = _load_manifest(manifest_path)
    sources = _source_map(manifest)

    global_blockers: list[str] = []
    ingestion_authorized = manifest.get("ingestion_authorized") is True
    training_not_started = manifest.get("training_started") is False
    if not ingestion_authorized:
        global_blockers.append("ingestion_authorized is not explicitly true")
    if not training_not_started:
        global_blockers.append("training_started is not explicitly false")

    checks: list[dict[str, Any]] = []
    for source_id in source_ids:
        blockers: list[str] = []
        source = sources.get(source_id)
        if source is None:
            checks.append({
                "source_id": source_id,
                "adapter_supported": source_id in _SUPPORTED,
                "source_found": False,
                "export_authorized": False,
                "license_review_status": None,
                "file_pin_status": "not_checked",
                "blockers": ["source record is missing"],
                "can_export": False,
            })
            continue

        adapter_supported = source_id in _SUPPORTED
        if not adapter_supported:
            blockers.append("no approved canonical adapter")
        if source.get("export_authorized") is not True:
            blockers.append("export_authorized is not explicitly true")
        if source.get("license_review_status") != "approved":
            blockers.append("license_review_status is not 'approved'")
        if not isinstance(source.get("license"), str) or not source["license"].strip():
            blockers.append("license statement is missing")
        repository = source.get("repo")
        commit = source.get("commit")
        if (
            not isinstance(repository, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)
            or not isinstance(commit, str)
            or not _SHA1.fullmatch(commit)
        ):
            blockers.append("repository or immutable commit pin is invalid")

        file_pin_status = "not_checked"
        if adapter_supported:
            try:
                pins = _file_pins(source)
                if source_id == "sgd":
                    dialogue_paths = sorted(
                        path for path in pins if _SGD_DIALOGUE.fullmatch(path)
                    )
                    expected_dialogues = [
                        f"train/dialogues_{index:03d}.json" for index in range(1, 128)
                    ]
                    if dialogue_paths != expected_dialogues or "train/schema.json" not in pins:
                        raise CanonicalExportError(
                            "SGD requires train/schema.json and all 127 contiguous train shards"
                        )
                else:
                    expected = _EXPECTED_FILES.get(source_id, set())
                    missing = expected - set(pins)
                    if missing:
                        raise CanonicalExportError(
                            f"required pinned train files are missing: {sorted(missing)}"
                        )
                file_pin_status = "complete"
            except CanonicalExportError as exc:
                blockers.append(f"file pin validation failed: {exc}")
                file_pin_status = "invalid"

        checks.append({
            "source_id": source_id,
            "adapter_supported": adapter_supported,
            "source_found": True,
            "repository": source.get("repo"),
            "commit": source.get("commit"),
            "export_authorized": source.get("export_authorized") is True,
            "license_review_status": source.get("license_review_status"),
            "license_statement_present": isinstance(source.get("license"), str) and bool(source["license"].strip()),
            "file_pin_status": file_pin_status,
            "blockers": blockers,
            "can_export": not blockers and not global_blockers,
        })

    can_export = not global_blockers and all(item["can_export"] for item in checks)
    return {
        "preflight_status": "ready" if can_export else "blocked",
        "can_export": can_export,
        "global_authorization": {
            "ingestion_authorized": ingestion_authorized,
            "training_started_false": training_not_started,
            "blockers": global_blockers,
        },
        "sources": checks,
        "source_payloads_read": False,
        "canonical_rows_written": False,
    }


def _authorize(manifest: dict[str, Any], source_ids: list[str]) -> dict[str, dict[str, Any]]:
    if manifest.get("ingestion_authorized") is not True:
        raise ExportAuthorizationError(
            "Export blocked: source registry ingestion_authorized is not explicitly true."
        )
    if manifest.get("training_started") is not False:
        raise ExportAuthorizationError(
            "Export blocked: training_started must be explicitly false before canonical export."
        )
    sources = _source_map(manifest)
    for source_id in source_ids:
        if source_id not in _SUPPORTED:
            raise CanonicalExportError(
                f"Source {source_id!r} has no approved canonical adapter in this exporter."
            )
        source = sources.get(source_id)
        if source is None:
            raise CanonicalExportError(f"Source registry has no source id {source_id!r}.")
        repository = source.get("repo")
        commit = source.get("commit")
        if (
            not isinstance(repository, str)
            or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", repository)
            or not isinstance(commit, str)
            or not _SHA1.fullmatch(commit)
        ):
            raise CanonicalExportError(f"Source {source_id} has invalid repository/commit pins.")
        if source.get("export_authorized") is not True:
            raise ExportAuthorizationError(
                f"Export blocked: {source_id} lacks export_authorized=true."
            )
        if source.get("license_review_status") != "approved":
            raise ExportAuthorizationError(
                f"Export blocked: {source_id} license_review_status is not 'approved'."
            )
        if not isinstance(source.get("license"), str) or not source["license"].strip():
            raise CanonicalExportError(f"Source {source_id} has no license statement.")
    return sources


def _file_pins(source: dict[str, Any]) -> dict[str, dict[str, Any]]:
    files = source.get("files")
    if not isinstance(files, list):
        raise CanonicalExportError(f"Source {source.get('id')} files must be a list.")
    pins: dict[str, dict[str, Any]] = {}
    for pin in files:
        if not isinstance(pin, dict):
            raise CanonicalExportError(f"Source {source.get('id')} has a non-object file pin.")
        path = pin.get("path")
        if not isinstance(path, str) or not path or path.startswith("/") or ".." in Path(path).parts:
            raise CanonicalExportError(f"Source {source.get('id')} has an invalid file path.")
        if path in pins:
            raise CanonicalExportError(f"Duplicate source file pin: {source.get('id')}:{path}.")
        if not isinstance(pin.get("git_blob_sha"), str) or not _SHA1.fullmatch(pin["git_blob_sha"]):
            raise CanonicalExportError(
                f"Source {source.get('id')} file {path} lacks valid git_blob_sha."
            )
        raw_sha256 = pin.get("raw_sha256") or pin.get("sha256")
        if not isinstance(raw_sha256, str) or not _SHA256.fullmatch(raw_sha256):
            raise CanonicalExportError(
                f"Source {source.get('id')} file {path} lacks valid raw SHA-256."
            )
        if type(pin.get("size_bytes")) is not int or pin["size_bytes"] <= 0:
            raise CanonicalExportError(
                f"Source {source.get('id')} file {path} lacks valid size_bytes."
            )
        # The authoritative registry historically used both key spellings.
        # Normalize to raw_sha256 internally without changing the saved manifest.
        pins[path] = {**pin, "raw_sha256": raw_sha256}
    return pins


def _read_pinned(
    source: dict[str, Any],
    pin: dict[str, Any],
    source_root: str | Path,
) -> bytes:
    source_id = source["id"]
    path = pin["path"]
    target = Path(source_root) / source_id / path
    try:
        raw = target.read_bytes()
    except OSError as exc:
        raise CanonicalExportError(f"Cannot read pinned source file {source_id}:{path}: {exc}") from exc

    if len(raw) != pin["size_bytes"]:
        raise CanonicalExportError(
            f"Byte-size mismatch for {source_id}:{path}: expected {pin['size_bytes']}, got {len(raw)}."
        )
    blob = _git_blob_sha(raw)
    if blob != pin["git_blob_sha"]:
        raise CanonicalExportError(f"Git blob SHA-1 mismatch for {source_id}:{path}.")
    digest = hashlib.sha256(raw).hexdigest()
    if digest != pin["raw_sha256"]:
        raise CanonicalExportError(f"Raw SHA-256 mismatch for {source_id}:{path}.")
    return raw


def _row(
    source: dict[str, Any],
    pin: dict[str, Any],
    *,
    original_split: str,
    domain: str,
    intent: str,
    row_id: str,
    group_id: str,
    lineage_id: str,
    text: str,
    instruction_id: str | None = None,
) -> dict[str, str]:
    if not isinstance(text, str) or not text.strip():
        raise CanonicalExportError(
            f"Empty/non-string utterance in {source['id']}:{pin['path']} row {row_id}."
        )
    values = {
        "source_id": source["id"],
        "repository": source["repo"],
        "commit": source["commit"],
        "file_path": pin["path"],
        "raw_file_sha256": pin["raw_sha256"],
        "license": source["license"],
        "original_split": original_split,
        "domain": domain or "",
        "intent": intent or "",
        "row_id": row_id,
        "group_id": group_id,
        "lineage_id": lineage_id,
        # Keep the source utterance verbatim; normalization belongs to the audit.
        "text": text,
    }
    if instruction_id is not None:
        if not isinstance(instruction_id, str):
            raise CanonicalExportError("Optional instruction_id metadata must be a string.")
        values["instruction_id"] = instruction_id
    if any(not isinstance(value, str) for value in values.values()):
        raise CanonicalExportError("Canonical row contains non-string provenance values.")
    return values


def _csv_rows(raw: bytes, source_id: str, file_path: str) -> list[dict[str, str]]:
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise CanonicalExportError(f"Invalid UTF-8 in {source_id}:{file_path}: {exc}") from exc
    reader = csv.DictReader(io.StringIO(text, newline=""))
    if not reader.fieldnames:
        raise CanonicalExportError(f"CSV has no header: {source_id}:{file_path}.")
    return [dict(row) for row in reader]


def _service_domain(service: str) -> str:
    return service.rsplit("_", 1)[0] if "_" in service and service.rsplit("_", 1)[1].isdigit() else service


def _sgd_turn_pairs(turn: dict[str, Any]) -> list[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    frames = turn.get("frames", [])
    if not isinstance(frames, list):
        raise CanonicalExportError("SGD USER turn frames must be a list.")
    for frame_index, frame in enumerate(frames):
        if not isinstance(frame, dict):
            raise CanonicalExportError(f"SGD frame {frame_index} must be an object.")
        service = frame.get("service")
        if service is not None and not isinstance(service, str):
            raise CanonicalExportError(f"SGD frame {frame_index} has an invalid service.")
        if not isinstance(service, str) or not service:
            continue
        actions = frame.get("actions", [])
        if not isinstance(actions, list):
            raise CanonicalExportError(f"SGD frame {frame_index} actions must be a list.")
        for action_index, action in enumerate(actions):
            if not isinstance(action, dict):
                raise CanonicalExportError(
                    f"SGD frame {frame_index} action {action_index} must be an object."
                )
            act = action.get("act")
            if not isinstance(act, str):
                raise CanonicalExportError(
                    f"SGD frame {frame_index} action {action_index} lacks a string act."
                )
            if act != "INFORM_INTENT":
                continue
            values = action.get("canonical_values")
            if values is None:
                values = action.get("values", [])
            if isinstance(values, str):
                values = [values]
            if not isinstance(values, list):
                raise CanonicalExportError(
                    f"SGD INFORM_INTENT action in frame {frame_index} has invalid values."
                )
            for value in values:
                if not isinstance(value, str):
                    raise CanonicalExportError(
                        f"SGD INFORM_INTENT action in frame {frame_index} contains a non-string intent."
                    )
                if value and value != "NONE":
                    pairs.add((service, value))
    return sorted(pairs)


def _clinc_rows(source: dict[str, Any], pin: dict[str, Any], raw: bytes) -> Iterator[dict[str, str]]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CanonicalExportError(f"Invalid CLINC JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise CanonicalExportError("CLINC data_full root must be a JSON object.")
    for partition in ("train", "oos_train"):
        rows = payload.get(partition)
        if not isinstance(rows, list):
            raise CanonicalExportError(f"CLINC partition {partition} must be a list.")
        for index, item in enumerate(rows):
            if not isinstance(item, list) or len(item) < 2:
                raise CanonicalExportError(f"Malformed CLINC row {partition}:{index}.")
            text, label = item[0], item[1]
            if not isinstance(label, str):
                raise CanonicalExportError(f"Malformed CLINC label {partition}:{index}.")
            row_id = f"{partition}:{index:05d}"
            yield _row(
                source, pin, original_split=partition, domain="", intent=label,
                row_id=row_id, group_id=f"clinc150:{row_id}",
                lineage_id="clinc150", text=text,
            )


def _banking_rows(source: dict[str, Any], pin: dict[str, Any], raw: bytes) -> Iterator[dict[str, str]]:
    for index, item in enumerate(_csv_rows(raw, source["id"], pin["path"])):
        text, label = item.get("text"), item.get("category")
        if not isinstance(label, str) or not label:
            raise CanonicalExportError(f"Banking77 row {index} lacks category.")
        row_id = f"train:{index:05d}"
        yield _row(
            source, pin, original_split="train", domain="banking", intent=label,
            row_id=row_id, group_id=f"banking77:{row_id}",
            lineage_id="banking77", text=text or "",
        )


def _slurp_rows(source: dict[str, Any], pin: dict[str, Any], raw: bytes) -> Iterator[dict[str, str]]:
    seen: set[str] = set()
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise CanonicalExportError(f"Invalid SLURP UTF-8: {exc}") from exc
    for line_no, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise CanonicalExportError(f"Invalid SLURP JSONL line {line_no}: {exc.msg}") from exc
        if not isinstance(item, dict):
            raise CanonicalExportError(f"SLURP JSONL line {line_no} must be an object.")
        slurp_id = item.get("slurp_id")
        if isinstance(slurp_id, bool) or not isinstance(slurp_id, (int, str)) or not str(slurp_id).strip():
            raise CanonicalExportError(f"SLURP row {line_no} has an invalid slurp_id.")
        sentence = item.get("sentence")
        if not isinstance(sentence, str) or not sentence.strip():
            raise CanonicalExportError(f"SLURP row {line_no} has an invalid sentence.")
        scenario = item.get("scenario")
        intent = item.get("intent")
        if scenario is not None and not isinstance(scenario, str):
            raise CanonicalExportError(f"SLURP row {line_no} has an invalid scenario.")
        if intent is not None and not isinstance(intent, str):
            raise CanonicalExportError(f"SLURP row {line_no} has an invalid intent.")
        row_id = str(slurp_id)
        if row_id in seen:
            raise CanonicalExportError(f"Duplicate SLURP slurp_id {row_id!r}.")
        seen.add(row_id)
        yield _row(
            source, pin, original_split="train",
            domain=scenario or "",
            intent=intent or "",
            row_id=row_id, group_id=f"slurp_hwu_family:{row_id}",
            lineage_id="slurp_hwu_text_family",
            text=sentence,
        )


def _hint3_rows(
    source: dict[str, Any], pin: dict[str, Any], raw: bytes
) -> Iterator[dict[str, str]]:
    path = Path(pin["path"])
    bot = path.stem.removesuffix("_train")
    rows = _csv_rows(raw, source["id"], pin["path"])
    if not rows and raw:
        raise CanonicalExportError(f"HINT3 train CSV has no data rows: {pin['path']}.")
    for index, item in enumerate(rows):
        if "sentence" not in item or "label" not in item:
            raise CanonicalExportError(f"HINT3 row {index} lacks sentence/label columns.")
        if not isinstance(item.get("label"), str) or not item["label"].strip():
            raise CanonicalExportError(f"HINT3 row {index} has an invalid label.")
        if not isinstance(item.get("sentence"), str) or not item["sentence"].strip():
            raise CanonicalExportError(f"HINT3 row {index} has an invalid sentence.")
        yield _row(
            source, pin, original_split="train", domain=bot,
            intent=item.get("label") or "",
            row_id=f"{bot}:{index:05d}",
            group_id=f"hint3_v1:bot:{bot}",
            lineage_id="hint3_v1",
            text=item.get("sentence") or "",
        )


def _parse_sgd_train_schema(raw: bytes) -> tuple[set[str], set[tuple[str, str]]]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CanonicalExportError(f"Invalid SGD train schema JSON: {exc}") from exc
    if not isinstance(payload, list) or not payload:
        raise CanonicalExportError("SGD train schema root must be a non-empty list.")

    services: set[str] = set()
    service_intents: set[tuple[str, str]] = set()
    for service_index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise CanonicalExportError(f"SGD train schema entry {service_index} must be an object.")
        service = entry.get("service_name")
        if not isinstance(service, str) or not service.strip():
            raise CanonicalExportError(f"SGD train schema entry {service_index} has no service_name.")
        if service in services:
            raise CanonicalExportError(f"Duplicate SGD train schema service {service!r}.")
        services.add(service)

        intents = entry.get("intents")
        if not isinstance(intents, list):
            raise CanonicalExportError(f"SGD train schema service {service!r} intents must be a list.")
        for intent_index, intent_entry in enumerate(intents):
            if not isinstance(intent_entry, dict):
                raise CanonicalExportError(
                    f"SGD train schema service {service!r} intent {intent_index} must be an object."
                )
            intent = intent_entry.get("name")
            if not isinstance(intent, str) or not intent.strip():
                raise CanonicalExportError(
                    f"SGD train schema service {service!r} intent {intent_index} has no name."
                )
            pair = (service, intent)
            if pair in service_intents:
                raise CanonicalExportError(
                    f"Duplicate SGD train schema service-intent pair {service!r}::{intent!r}."
                )
            service_intents.add(pair)

    return services, service_intents


def _sgd_rows(
    source: dict[str, Any],
    pin: dict[str, Any],
    raw: bytes,
    *,
    schema_services: set[str],
    schema_service_intents: set[tuple[str, str]],
    seen_dialogue_ids: set[str],
) -> Iterator[dict[str, str]]:
    try:
        payload = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CanonicalExportError(f"Invalid SGD JSON in {pin['path']}: {exc}") from exc
    if not isinstance(payload, list):
        raise CanonicalExportError(f"SGD shard root must be a list: {pin['path']}.")
    for dialogue_index, dialogue in enumerate(payload):
        if not isinstance(dialogue, dict):
            raise CanonicalExportError(f"Malformed SGD dialogue at {pin['path']}#{dialogue_index}.")
        dialogue_id = dialogue.get("dialogue_id")
        if not isinstance(dialogue_id, str) or not dialogue_id.strip():
            raise CanonicalExportError(f"SGD dialogue at {pin['path']}#{dialogue_index} lacks dialogue_id.")
        if dialogue_id in seen_dialogue_ids:
            raise CanonicalExportError(
                f"Duplicate SGD dialogue_id {dialogue_id!r} across pinned train shards."
            )
        seen_dialogue_ids.add(dialogue_id)
        dialogue_services = dialogue.get("services")
        if not isinstance(dialogue_services, list):
            raise CanonicalExportError(f"SGD dialogue {dialogue_id} has no services list.")
        for service in dialogue_services:
            if not isinstance(service, str) or not service:
                raise CanonicalExportError(f"SGD dialogue {dialogue_id} has an invalid service entry.")
            if service not in schema_services:
                raise CanonicalExportError(
                    f"SGD dialogue {dialogue_id} service {service!r} is absent from pinned train schema."
                )
        turns = dialogue.get("turns")
        if not isinstance(turns, list):
            raise CanonicalExportError(f"SGD dialogue {dialogue_id} has no turns list.")
        for turn_index, turn in enumerate(turns):
            if not isinstance(turn, dict):
                raise CanonicalExportError(
                    f"Malformed SGD turn {turn_index} in dialogue {dialogue_id}."
                )
            speaker = turn.get("speaker")
            if not isinstance(speaker, str) or not speaker:
                raise CanonicalExportError(
                    f"SGD turn {turn_index} in dialogue {dialogue_id} has no speaker."
                )
            if speaker.upper() != "USER":
                continue
            utterance = turn.get("utterance")
            frames = turn.get("frames", [])
            if not isinstance(frames, list):
                raise CanonicalExportError(
                    f"SGD USER turn {turn_index} in dialogue {dialogue_id} has invalid frames."
                )
            if any(not isinstance(frame, dict) for frame in frames):
                raise CanonicalExportError(
                    f"SGD USER turn {turn_index} in dialogue {dialogue_id} contains a malformed frame."
                )
            services: set[str] = set()
            for frame_index, frame in enumerate(frames):
                service = frame.get("service")
                if service is not None and not isinstance(service, str):
                    raise CanonicalExportError(
                        f"SGD frame {frame_index} in dialogue {dialogue_id} has an invalid service."
                    )
                if isinstance(service, str) and service:
                    if service not in schema_services:
                        raise CanonicalExportError(
                            f"SGD frame service {service!r} is absent from pinned train schema."
                        )
                    if dialogue_services and service not in dialogue_services:
                        raise CanonicalExportError(
                            f"SGD frame service {service!r} is absent from dialogue {dialogue_id} services."
                        )
                    services.add(service)
            pairs = _sgd_turn_pairs(turn)
            if pairs:
                for service, intent in pairs:
                    if service not in schema_services:
                        raise CanonicalExportError(
                            f"SGD intent service {service!r} is absent from pinned train schema."
                        )
                    if (service, intent) not in schema_service_intents:
                        raise CanonicalExportError(
                            f"SGD intent {intent!r} for service {service!r} is absent from pinned train schema."
                        )
                    yield _row(
                        source, pin, original_split="train",
                        domain=_service_domain(service), intent=intent,
                        row_id=f"{dialogue_id}:turn:{turn_index}:service:{service}:intent:{intent}",
                        group_id=f"sgd:{dialogue_id}", lineage_id="sgd",
                        text=utterance or "",
                    )
            else:
                domains = sorted({_service_domain(value) for value in services if value})
                yield _row(
                    source, pin, original_split="train",
                    domain="|".join(domains), intent="",
                    row_id=f"{dialogue_id}:turn:{turn_index}:unlabelled",
                    group_id=f"sgd:{dialogue_id}", lineage_id="sgd",
                    text=utterance or "",
                )


def _taskmaster_rows(
    source: dict[str, Any], pin: dict[str, Any], raw: bytes
) -> Iterator[dict[str, str]]:
    try:
        conversations = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise CanonicalExportError(f"Invalid Taskmaster-2 JSON in {pin['path']}: {exc}") from exc
    if not isinstance(conversations, list):
        raise CanonicalExportError(f"Taskmaster-2 root must be a list: {pin['path']}.")
    domain = Path(pin["path"]).stem
    for dialogue_index, conversation in enumerate(conversations):
        if not isinstance(conversation, dict):
            raise CanonicalExportError(f"Malformed Taskmaster-2 conversation {dialogue_index}.")
        conversation_id = conversation.get("conversation_id")
        instruction_id = conversation.get("instruction_id")
        if instruction_id is not None and not isinstance(instruction_id, str):
            raise CanonicalExportError(
                f"Taskmaster-2 conversation {conversation_id} has an invalid instruction_id."
            )
        utterances = conversation.get("utterances")
        if not isinstance(conversation_id, str) or not conversation_id.strip():
            raise CanonicalExportError(f"Taskmaster-2 conversation {dialogue_index} lacks conversation_id.")
        if not isinstance(utterances, list):
            raise CanonicalExportError(f"Taskmaster-2 conversation {conversation_id} lacks utterances.")
        for turn_index, utterance in enumerate(utterances):
            if not isinstance(utterance, dict):
                raise CanonicalExportError(f"Malformed Taskmaster-2 utterance in {conversation_id}.")
            speaker = utterance.get("speaker")
            if not isinstance(speaker, str) or not speaker:
                raise CanonicalExportError(
                    f"Taskmaster-2 utterance in {conversation_id} has no speaker."
                )
            if speaker.upper() != "USER":
                continue
            if type(utterance.get("index", turn_index)) is not int:
                raise CanonicalExportError(
                    f"Taskmaster-2 utterance in {conversation_id} has an invalid index."
                )
            yield _row(
                source, pin, original_split="full", domain=domain,
                # TM-2 instruction_id references scenario-instruction files, not intent.
                intent="",
                instruction_id=instruction_id or "",
                row_id=f"{conversation_id}:turn:{utterance.get('index', turn_index)}",
                group_id=f"taskmaster2:{conversation_id}",
                lineage_id="taskmaster2",
                text=utterance.get("text") or "",
            )


def iter_canonical_rows(
    manifest: dict[str, Any],
    source_root: str | Path,
    source_ids: list[str],
) -> Iterator[dict[str, str]]:
    """Yield only supported, authorized, exact-pin-verified train/source rows."""
    if not source_ids or len(source_ids) != len(set(source_ids)):
        raise CanonicalExportError("Select one or more unique source ids.")
    sources = _authorize(manifest, source_ids)
    root = Path(source_root)

    for source_id in source_ids:
        source = sources[source_id]
        pins = _file_pins(source)
        expected = _EXPECTED_FILES.get(source_id)
        if source_id == "sgd":
            dialogue_paths = sorted(
                path for path in pins if _SGD_DIALOGUE.fullmatch(path)
            )
            expected_dialogues = [f"train/dialogues_{i:03d}.json" for i in range(1, 128)]
            if dialogue_paths != expected_dialogues:
                raise CanonicalExportError("SGD export requires all 127 contiguous train dialogue shards.")
            required = {"train/schema.json", *expected_dialogues}
            if not required.issubset(pins):
                raise CanonicalExportError("SGD export manifest is missing schema or train shard pins.")
            schema_raw = _read_pinned(source, pins["train/schema.json"], root)
            schema_services, schema_service_intents = _parse_sgd_train_schema(schema_raw)
            seen_dialogue_ids: set[str] = set()
            for path in expected_dialogues:
                raw = _read_pinned(source, pins[path], root)
                yield from _sgd_rows(
                    source,
                    pins[path],
                    raw,
                    schema_services=schema_services,
                    schema_service_intents=schema_service_intents,
                    seen_dialogue_ids=seen_dialogue_ids,
                )
            continue

        if expected is None:
            raise CanonicalExportError(f"No export file policy defined for {source_id}.")
        if not expected.issubset(pins):
            raise CanonicalExportError(
                f"{source_id} export manifest lacks required train files: {sorted(expected - set(pins))}."
            )

        for path in sorted(expected):
            raw = _read_pinned(source, pins[path], root)
            pin = pins[path]
            if source_id == "clinc150_data_full":
                yield from _clinc_rows(source, pin, raw)
            elif source_id == "banking77":
                yield from _banking_rows(source, pin, raw)
            elif source_id == "slurp_text":
                yield from _slurp_rows(source, pin, raw)
            elif source_id == "hint3_v1":
                yield from _hint3_rows(source, pin, raw)
            elif source_id == "taskmaster2":
                yield from _taskmaster_rows(source, pin, raw)


def export_canonical_rows(
    manifest_path: str | Path,
    source_root: str | Path,
    source_ids: list[str],
    output_path: str | Path,
) -> dict[str, Any]:
    """Write an authorized canonical JSONL export atomically.

    Authorization is checked before any source file is opened or any output
    directory/file is created. Existing output paths are never overwritten.
    """
    manifest = _load_manifest(manifest_path)
    # Check all authorization flags before touching the source tree or output.
    _authorize(manifest, source_ids)

    target = Path(output_path)
    if target.exists():
        raise CanonicalExportError(f"Output already exists; refusing overwrite: {target}.")
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    if temporary.exists():
        raise CanonicalExportError(f"Temporary output already exists: {temporary}.")

    counts: Counter[str] = Counter()
    seen_rows: set[tuple[str, str, str, str, str]] = set()
    digest = hashlib.sha256()
    bytes_written = 0
    try:
        with temporary.open("x", encoding="utf-8", newline="\n") as handle:
            for row in iter_canonical_rows(manifest, source_root, source_ids):
                identity = (
                    row["source_id"], row["repository"], row["commit"],
                    row["file_path"], row["row_id"],
                )
                if identity in seen_rows:
                    raise CanonicalExportError(f"Duplicate canonical row identity: {identity!r}.")
                seen_rows.add(identity)
                encoded = (
                    json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n"
                ).encode("utf-8")
                handle.write(encoded.decode("utf-8"))
                digest.update(encoded)
                bytes_written += len(encoded)
                counts[row["source_id"]] += 1
        try:
            # Linking a same-directory temporary file publishes atomically and
            # fails rather than replacing a path created by another process.
            os.link(temporary, target)
        except FileExistsError as exc:
            raise CanonicalExportError(
                f"Output appeared while export was running; refusing to overwrite: {target}."
            ) from exc
        temporary.unlink()
    except Exception:
        temporary.unlink(missing_ok=True)
        raise

    return {
        "export_status": "complete",
        "output_path": str(target),
        "rows_written": sum(counts.values()),
        "rows_by_source": dict(sorted(counts.items())),
        "output_bytes": bytes_written,
        "output_sha256": digest.hexdigest(),
        "raw_text_stored_in_export": True,
        "no_training_performed": True,
        "no_split_assignment_performed": True,
    }
