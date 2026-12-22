"""Shared look of the figures."""

import pathlib

import matplotlib.pyplot as plt

ROOT = pathlib.Path(__file__).parents[1]
BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#666666"
BLUES = ["#84b9f3", "#338ced", "#1757ac"]  # light to dark, for ordered series

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Segoe UI", "Helvetica Neue", "Arial", "DejaVu Sans"],
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#c2c2c2",
        "axes.labelcolor": GREY,
        "axes.axisbelow": True,
        "axes.grid": True,
        "grid.color": "#e7e7e7",
        "grid.linewidth": 0.8,
        "xtick.color": GREY,
        "ytick.color": GREY,
        "legend.frameon": False,
        "lines.linewidth": 2,
        "savefig.dpi": 160,
    }
)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "figures" / f"{name}.png")
    plt.close(fig)
