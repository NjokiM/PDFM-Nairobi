"""
refresh -- quarterly data refresh and integrity checks for PDFM Nairobi.

Submodules
----------
registry   the source-of-truth list of external datasets, licences, probes
probe      cheap remote fingerprinting (never bulk-downloads)
reconcile  arithmetic integrity checks on the committed artifacts
report     markdown + json report writer
run        CLI entry point (python -m refresh.run)

Typical use
-----------
    python -m refresh.run --verify          # offline integrity check
    python -m refresh.run                   # full check (network probes)
    python -m refresh.run --refresh         # check + re-run drifted stages
    python -m refresh.run --seed-lock       # record baseline fingerprints
"""

__all__ = ["registry", "probe", "reconcile", "report", "run"]
__version__ = "1.0.0"