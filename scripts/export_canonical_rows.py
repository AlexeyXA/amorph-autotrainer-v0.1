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
    preflight_export_authorization,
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
        help="New canonical JSONL output path. Existing paths are never overwritten.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Inspect global and per-source approvals without reading source files or writing JSONL.",
    )
    args = parser.parse_args(argv)
    if args.preflight:
        try:
            summary = preflight_export_authorization(args.manifest, args.source)
        except CanonicalExportError as exc:
            print(json.dumps({"preflight_status": "invalid_input", "reason": str(exc)}, indent=2))
            return 2
        print(json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True))
        return 0 if summary["can_export"] else 3

    if not args.source_root or not args.output:
        parser.error("--source-root and --output are required unless --preflight is used")
    try:
        summary = export_canonical_rows(
            args.manifest,
            args.source_root,
            args.source,
            args.output,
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
