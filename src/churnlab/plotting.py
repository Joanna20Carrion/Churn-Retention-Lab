"""Shared chart style so every figure in the project looks the same."""
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

PURPLE = "#7B2CBF"
SKY = "#00A6D6"
GREEN = "#00A86B"
GREY = "#A6A6A6"
INK = "#2B2B2B"
MUTED = "#6B6B6B"

ROOT = Path(__file__).resolve().parents[2]
FIG_DIRS = [ROOT / "reports" / "figures", ROOT / "docs" / "assets"]


def setup():
    mpl.rcParams.update({
        "figure.dpi": 110,
        "savefig.dpi": 160,
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.edgecolor": "#BFBFBF",
        "axes.labelcolor": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.grid.axis": "y",
        "grid.color": "#E6E6E6",
        "grid.linewidth": 0.8,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "legend.frameon": False,
    })


def save(fig, name):
    for d in FIG_DIRS:
        d.mkdir(parents=True, exist_ok=True)
        fig.savefig(d / f"{name}.png", bbox_inches="tight", facecolor="white")
