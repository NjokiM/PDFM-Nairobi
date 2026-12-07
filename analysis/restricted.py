#!/usr/bin/env python3
"""
restricted.py - one honest failure for stages that need DHS restricted data.

The DHS Program terms of use forbid re-distributing micro-level data, either
directly or inside any tool or dashboard. The cluster GPS files and every
extract built from them are therefore not in this repository (see
DATA_SOURCES.md). That means a fresh clone can run everything downstream of the
published aggregates, but cannot rebuild the cluster panel without registering
at dhsprogram.com and downloading the same files yourself.

The point of this module is that the failure says so, in one line, instead of
surfacing a FileNotFoundError from three levels down in a pandas read.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def require(*paths: str | Path, stage: str = "") -> None:
    """Exit with an actionable message if any restricted input is missing."""
    missing = [p for p in paths if not Path(p).exists()]
    if not missing:
        return
    where = f"{stage}: " if stage else ""
    print(f"\n{where}needs DHS restricted microdata that is not in this repository:\n",
          file=sys.stderr)
    for p in missing:
        try:
            shown = Path(p).resolve().relative_to(ROOT)
        except ValueError:
            shown = p
        print(f"  - {shown}", file=sys.stderr)
    print(
        "\nThe DHS Program terms of use forbid redistributing micro-level data, so these\n"
        "files are deliberately absent. To reproduce this stage: register at\n"
        "https://dhsprogram.com, download the Kenya 2022 DHS cluster GPS dataset, and\n"
        "place it at Data/ (see DATA_SOURCES.md for the exact layout).\n"
        "\nEverything downstream of the published aggregates still runs: "
        "`python -m refresh.run --verify`.\n",
        file=sys.stderr,
    )
    raise SystemExit(2)
