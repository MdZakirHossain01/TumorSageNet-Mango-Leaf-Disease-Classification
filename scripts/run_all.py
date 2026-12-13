"""Train and evaluate every primary model on the authorised original data.

    python scripts/run_all.py                    # seed 42, all models in configs/experiments/main.yaml
    python scripts/run_all.py --seeds 42 43 44   # supplemental seed repeats
    python scripts/run_all.py --dry-run          # print the plan, run nothing

Stops with BLOCKED_NO_ORIGINAL_DATA (exit 2) when data/manifest.csv is absent.
After training it runs the paired comparison and rebuilds the report.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plan", default=str(ROOT / "configs/experiments/main.yaml"))
    ap.add_argument("--seeds", nargs="*", type=int)
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--set", nargs="*", default=[], help="extra overrides passed to every run")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    plan = yaml.safe_load(Path(a.plan).read_text(encoding="utf-8"))
    seeds = a.seeds or plan["seeds"]
    models = a.models or plan["models"]
    jobs = [(m, s) for s in seeds for m in models]
    for m, s in jobs:
        print(f"plan: {m} seed {s} <- configs/models/{m}.yaml")
    if a.dry_run:
        return 0
    from tumorsagenet.config import load_config
    manifest = Path(load_config(ROOT / "configs/base.yaml").data.manifest)
    if not (ROOT / manifest).exists() and not manifest.exists():
        print("BLOCKED_NO_ORIGINAL_DATA: data/manifest.csv not found. See docs/DATASET.md.", file=sys.stderr)
        return 2
    runs = []
    for m, s in jobs:
        cmd = [sys.executable, "-m", "tumorsagenet", "train", "--config", str(ROOT / f"configs/models/{m}.yaml"),
               "--set", f"seed={s}", f"split.seed={s}", *a.set]
        print("+", " ".join(cmd), flush=True)
        res = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
        sys.stderr.write(res.stderr[-2000:])
        if res.returncode:
            print(f"FAILED: {m} seed {s} (exit {res.returncode})", file=sys.stderr)
            return res.returncode
        runs.append(res.stdout.strip().splitlines()[-1])
    for s in seeds:
        seed_runs = [r for r, (_, js) in zip(runs, jobs, strict=True) if js == s]
        if len(seed_runs) > 1:
            subprocess.run([sys.executable, "-m", "tumorsagenet", "compare", *seed_runs, "--out",
                            str(ROOT / f"reports/comparisons/seed{s}")], cwd=ROOT, check=True)
    subprocess.run([sys.executable, "-m", "tumorsagenet", "report", "--runs", "reports/runs",
                    "--out", "reports/latex"], cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
