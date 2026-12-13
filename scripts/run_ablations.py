"""Run the ablation chains in src/tumorsagenet/evaluation/ablation.py.

    python scripts/run_ablations.py --dry-run
    python scripts/run_ablations.py --chains cnn_chain hybrid_chain
    python scripts/run_ablations.py --smoke     # synthetic fixture, SMOKE_SYNTHETIC only

Each entry is one training run; outputs land in reports/runs/<status>/ with the
ablation id recorded in run_metadata.json (protocol = ablation:<id>).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def flatten(d: dict, prefix: str = "") -> list[str]:
    out = []
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out += flatten(v, key + ".")
        else:
            out.append(f"{key}={json.dumps(v)}")
    return out


def main() -> int:
    from tumorsagenet.cli import main as cli
    from tumorsagenet.evaluation.ablation import ablation_plan, smoke_overrides
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--chains", nargs="*", default=["cnn_chain", "hybrid_chain", "extensions"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="run on a synthetic fixture (never a result)")
    a = ap.parse_args()
    plan = ablation_plan(tuple(a.chains))
    extra: list[str] = []
    if a.smoke:
        from tumorsagenet.smoke import run_smoke
        out = ROOT / "reports/smoke_ablation"
        run_smoke(out, epochs=1, models=())
        plan = [smoke_overrides(e) for e in plan]
        extra = ["run_status=SMOKE_SYNTHETIC", "data.source_label=synthetic_fixture",
                 f"data.root={out / 'fixture'}", f"data.manifest={out / 'manifest.csv'}",
                 f"output_dir={out / 'runs'}", "data.image_size=64", "train.epochs=1",
                 "train.device=cpu", "train.amp=false", "bootstrap_resamples=100",
                 "data.normalization=channel_stats", "model.pretrained=false"]
    for e in plan:
        cfg = ROOT / "configs/models" / f"{'hybrid' if e.model == 'hybrid_smoke' else e.model}.yaml"
        sets = flatten(e.overrides) + [f"seed={a.seed}", f"protocol=ablation:{e.ablation_id}"] + extra
        if e.model == "hybrid_smoke":
            sets += ["model.name=hybrid_smoke", "model.params.grid=8", "model.params.embed_dim=32",
                     "model.params.heads=4", "model.params.window=2", "model.params.shift=1",
                     "model.params.lstm_hidden=16"]
        if a.smoke and e.model == "custom_cnn":
            sets.append("model.params.input_size=64")
        print(f"{e.ablation_id:24s} {e.model:14s} {e.paper_row}")
        if a.dry_run:
            continue
        code = cli(["train", "--config", str(cfg), "--no-checkpoint", "--set", *sets])
        if code:
            return code
    return 0


if __name__ == "__main__":
    sys.exit(main())
