"""Publication-grade, colorblind-safe Matplotlib styling helpers."""

from __future__ import annotations

import matplotlib as mpl
from cycler import cycler

PALETTE: dict[str, str] = {
    "blue": "#2563EB",
    "amber": "#D97706",
    "emerald": "#059669",
    "rose": "#DC2626",
    "violet": "#7C3AED",
    "slate": "#475569",
    "sky": "#0284C7",
    "ink": "#0F172A",
    "muted": "#94A3B8",
}


def apply_style() -> None:
    """Apply clean, readable Matplotlib defaults suited for notebooks and reports."""
    mpl.rcParams.update(
        {
            "figure.dpi": 130,
            "savefig.dpi": 160,
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#F8FAFC",
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.9,
            "axes.grid": True,
            "grid.color": "#CBD5E1",
            "grid.linestyle": "--",
            "grid.alpha": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.frameon": True,
            "legend.facecolor": "#FFFFFF",
            "legend.edgecolor": "#E2E8F0",
            "legend.fontsize": 9.5,
            "font.family": "DejaVu Sans",
            "axes.prop_cycle": cycler(
                color=[
                    PALETTE["blue"],
                    PALETTE["amber"],
                    PALETTE["emerald"],
                    PALETTE["rose"],
                    PALETTE["violet"],
                    PALETTE["sky"],
                ]
            ),
        }
    )
