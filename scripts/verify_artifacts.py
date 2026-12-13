"""Verify every run directory under a root (default reports/runs and reports/smoke).

Checks required files, status consistency, that metrics.json accuracy is
recomputed exactly from predictions.csv, probability rows, duplicate sample
ids and checkpoint SHA-256. Exit 1 if any run fails.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    from tumorsagenet.reporting.provenance import verify_runs
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("roots", nargs="*", default=[str(ROOT / "reports")])
    a = ap.parse_args()
    results = [r for root in a.roots for r in verify_runs(root)]
    print(json.dumps(results, indent=2))
    bad = [r for r in results if not r["ok"]]
    print(f"{len(results) - len(bad)}/{len(results)} runs verified", file=sys.stderr)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
