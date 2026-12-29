from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from amorph_autotrainer.pinned_source_download import (
    PinnedSourceDownloadError,
    materialize_sgd_audit_inputs,
)
from amorph_autotrainer.sgd_audit import SGDAuditError, audit_sgd_train


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def run(
    manifest_path: Path,
    work_dir: Path,
    report_path: Path,
    fingerprint_manifest_path: Path,
) -> dict[str, Any]:
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Cannot read source manifest: {exc}") from exc
    if not isinstance(manifest, dict):
        raise ValueError("Source manifest root must be a JSON object.")

    # This is a read-only research audit. It deliberately does not require
    # ingestion_authorized=true because no source rows are added to AMORPH.
    inputs = materialize_sgd_audit_inputs(manifest, work_dir)

    audit = audit_sgd_train(
        manifest_path,
        inputs["sgd_root"],
        clinc_full_path=inputs["clinc_path"],
        slurp_train_path=inputs["slurp_path"],
        hint3_train_dir=inputs["hint3_dir"],
        fingerprint_manifest_path=fingerprint_manifest_path,
        banking_train_path=inputs["banking_train_path"],
        taskmaster_data_dir=inputs["taskmaster_data_dir"],
    )
    download_hashes = inputs["hash_records"]

    report = {
        "report_version": "1.0",
        "audit_status": "complete",
        "run_scope": {
            "sgd_partition": "train",
            "sgd_train_shards_expected": 127,
            "sgd_dev_payloads_downloaded": False,
            "sgd_test_payloads_downloaded": False,
            "comparison_partitions": {
                "clinc": "data_full train + oos_train only",
                "slurp": "train only",
                "hint3": "v1 train bot CSVs only",
                "banking77": "banking_data/train.csv only; official test excluded",
                "taskmaster2": "all seven pinned domain dialogue JSONs; USER turns only; conversation_id preserved",
            },
            "raw_utterances_in_report": False,
            "raw_source_files_in_artifact": False,
            "no_ingestion_performed": True,
            "no_training_or_benchmark_performed": True,
            "no_split_assignment_performed": True,
        },
        "download_verification": {
            "files_verified": len(download_hashes),
            "total_bytes": sum(item["size_bytes"] for item in download_hashes),
            "files": download_hashes,
            "verification": (
                "Each exact pinned commit file was fetched as raw bytes; byte length, "
                "Git blob SHA-1 and SHA-256 were verified before parsing."
            ),
        },
        "sgd_audit": audit,
    }
    _write_json_atomic(report_path, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Download and audit pinned SGD train shards, CLINC, SLURP, HINT3, "
            "Banking77 train and Taskmaster-2 USER turns. No ingestion or training."
        )
    )
    parser.add_argument(
        "--manifest",
        default="data/manifests/oos_source_registry.v0.1.json",
        help="Pinned source registry JSON.",
    )
    parser.add_argument(
        "--work-dir",
        required=True,
        help="Temporary directory for pinned raw source files; never upload this directory.",
    )
    parser.add_argument(
        "--fingerprint-manifest",
        default="data/manifests/sgd_train_comparison_hashes.v0.1.json",
        help="Hash-only source fingerprint manifest to verify against downloaded raw comparison files.",
    )
    parser.add_argument(
        "--report",
        required=True,
        help="Output path for aggregate JSON report and file hash verification only.",
    )
    args = parser.parse_args(argv)

    manifest_path = Path(args.manifest)
    work_dir = Path(args.work_dir)
    report_path = Path(args.report)
    try:
        report = run(
            manifest_path,
            work_dir,
            report_path,
            Path(args.fingerprint_manifest),
        )
    except (PinnedSourceDownloadError, SGDAuditError, OSError, ValueError) as exc:
        error = {"audit_status": "failed", "error_type": type(exc).__name__, "error": str(exc)}
        print(json.dumps(error, ensure_ascii=False, indent=2), file=sys.stderr)
        return 2

    counts = report["sgd_audit"]["counts"]
    summary = {
        "audit_status": report["audit_status"],
        "files_verified": report["download_verification"]["files_verified"],
        "total_bytes_verified": report["download_verification"]["total_bytes"],
        "sgd_dialogues": counts["dialogues_total"],
        "sgd_unique_dialogue_ids": counts["dialogue_ids_unique"],
        "sgd_user_turns": counts["user_turns_total"],
        "sgd_unique_user_texts": counts["unique_normalized_user_texts"],
        "report_path": str(report_path),
        "raw_utterances_in_report": False,
        "no_ingestion_or_training": True,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
