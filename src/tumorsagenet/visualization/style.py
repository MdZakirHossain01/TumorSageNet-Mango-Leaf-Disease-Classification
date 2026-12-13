"""Shared figure style: Okabe-Ito palette (colour-blind safe), vector output."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

PALETTE = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]
STATUS_TAG = {
    "MEASURED": "Measured on the authors' data",
    "EXTERNAL_DATASET": "EXTERNAL DATASET - not comparable with the paper",
    "SMOKE_SYNTHETIC": "SYNTHETIC SMOKE FIXTURE - not a result",
    "PUBLISHED_REFERENCE": "Published reference values (not reproduced)",
}


def apply_style() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 200, "font.size": 9, "axes.titlesize": 10,
        "axes.labelsize": 9, "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": matplotlib.cycler(color=PALETTE), "legend.frameon": False,
        "svg.fonttype": "none", "savefig.bbox": "tight",
    })


def stamp(fig, status: str) -> None:
    """Provenance watermark in the figure's bottom-left corner."""
    fig.text(0.005, 0.005, STATUS_TAG.get(status, status), fontsize=7, color="#555555",
             ha="left", va="bottom")


def save(fig, out_dir: str | Path, stem: str, formats: tuple[str, ...] = ("png", "svg")) -> list[Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = []
    for fmt in formats:
        p = out / f"{stem}.{fmt}"
        fig.savefig(p, metadata={"Date": None} if fmt == "svg" else None)
        paths.append(p)
    plt.close(fig)
    return paths
