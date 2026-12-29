#!/usr/bin/env python3
"""Explicitly authorized export of pinned source rows to canonical JSONL."""

from __future__ import annotations

import argparse
import json
import sys

from amorph_autotrainer.canonical_export import (
    CanonicalExportError,
    ExportAuthorizationError,
    export_canonical_rows,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Export selected pinned source rows to canonical JSONL. Requires both "
            "global ingestion authorization and per-source license/export approval."
        )
    )
    parser.add_argument(
        "--manifest",
        default="data/manifests/oos_source_registry.v0.1.json",
        help="Authoritative pinned source registry.",
    )
    parser.add_argument(
        "--source-root",
        required=True,
        help="Directory containing <source_id>/<pinned-relative-path> files.",
    )
    parser.add_argument(
        "--source",
        action="append",
        required=True,
        help="Source id to export; repeat for multiple sources.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="New canonical JSONL output path. Existing paths are never overwritten.",
    )
    try:
        summary = export_canonical_rows(
            parser.parse_args(argv).manifest,
            parser.parse_args(argv).source_root,
            parser.parse_args(argv).source,
            parser.parse_args(argv).output,
        )
    except ExportAuthorizationError as exc:
        print(json.dumps({"export_status": "blocked", "reason": str(exc)}, indent=2))
        return 3
    except CanonicalExportError as exc:
        print(json.dumps({"export_status": "invalid_input", "reason": str(exc)}, indent=2))
        return 2

    print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
