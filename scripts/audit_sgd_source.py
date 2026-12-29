#!/usr/bin/env python3
"""Read-only pinned SGD train-payload audit CLI."""

from __future__ import annotations

import sys
from pathlib import Path

# Allow invocation from a repository checkout without requiring package install.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amorph_autotrainer.sgd_audit import main


if __name__ == "__main__":
    raise SystemExit(main())
