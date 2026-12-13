"""Colorblind-safe blue-grey palette and publication typography constants for SpecSleep."""

from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, ListedColormap

BAND_ORDER: tuple[str, ...] = ("delta", "theta", "alpha", "sigma", "beta")

BAND_COLORS: dict[str, str] = {
    "delta": "#08306B",
    "theta": "#2171B5",
    "alpha": "#4292C6",
    "sigma": "#6BAED6",
    "beta": "#9ECAE1",
}

BAND_LABELS: dict[str, str] = {
    "delta": r"$\delta$",
    "theta": r"$\theta$",
    "alpha": r"$\alpha$",
    "sigma": r"$\sigma$",
    "beta": r"$\beta$",
}

BAND_FREQ_HZ: dict[str, tuple[float, float]] = {
    "delta": (0.5, 4.0),
    "theta": (4.0, 8.0),
    "alpha": (8.0, 12.0),
    "sigma": (12.0, 15.0),
    "beta": (15.0, 30.0),
}

STAGE5_ORDER: tuple[str, ...] = ("W", "N1", "N2", "N3", "REM")

STAGE_COLORS: dict[str, str] = {
    "W": "#F2F2F2",
    "N1": "#D0D0D0",
    "N2": "#A6A6A6",
    "N3": "#525252",
    "REM": "#8FA3BC",
}

STAGE_W_BORDER: str = "#A6A6A6"

BEAT_COLORS: dict[str, str] = {
    "normal": "#6F8BA8",
    "ectopic": "#000000",
    "unknown": "#C3CCD6",
}

BEAT_MARKERS: dict[str, str] = {
    "normal": "o",
    "ectopic": "^",
    "unknown": "s",
}

SIGNAL_COLORS: dict[str, str] = {
    "ecg": "#2F4B6E",
    "edr": "#2F4B6E",
    "eeg": "#3E5573",
    "aux": "#C3CCD6",
    "true_concept": "#525252",
    "text": "#000000",
    "white": "#FFFFFF",
}

UNCERTAINTY_ALPHA: float = 0.25

FONT_SANS_CANDIDATES: list[str] = [
    "Helvetica",
    "Arial",
    "Liberation Sans",
    "DejaVu Sans",
]
FONT_SIZE_BASE_PT: float = 7.0
FONT_SIZE_LABEL_PT: float = 7.0
FONT_SIZE_TICK_PT: float = 6.0
LINEWIDTH_MAIN_PT: float = 0.8
LINEWIDTH_AUX_PT: float = 0.5
MM_PER_INCH: float = 25.4
EXPORT_DPI: int = 300


def mm_to_in(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Convert figure dimensions from millimetres to inches."""
    return (float(width_mm) / MM_PER_INCH, float(height_mm) / MM_PER_INCH)


def get_token_cmap() -> ListedColormap | LinearSegmentedColormap:
    """Return monochrome Blues colormap with white for masked cells."""
    cmap = plt.get_cmap("Blues").copy()
    cmap.set_bad(SIGNAL_COLORS["white"])
    return cmap


def get_diverging_cmap() -> LinearSegmentedColormap:
    """Return grey-to-white-to-blue diverging colormap (#525252 -> #FFFFFF -> #08306B)."""
    cmap = LinearSegmentedColormap.from_list(
        "specsleep_div",
        [STAGE_COLORS["N3"], SIGNAL_COLORS["white"], BAND_COLORS["delta"]],
        N=256,
    )
    cmap.set_bad(SIGNAL_COLORS["white"])
    return cmap


def apply_figure_rcparams() -> None:
    """Apply shared publication rcParams (sans-serif, 7/6 pt, TrueType PDF embedding)."""
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": FONT_SANS_CANDIDATES,
            "mathtext.fontset": "custom",
            "mathtext.rm": "Liberation Sans",
            "mathtext.it": "Liberation Sans:italic",
            "mathtext.bf": "Liberation Sans:bold",
            "mathtext.sf": "Liberation Sans",
            "mathtext.tt": "Liberation Mono",
            "mathtext.cal": "Liberation Sans:italic",
            "font.size": FONT_SIZE_BASE_PT,
            "axes.titlesize": FONT_SIZE_BASE_PT,
            "axes.labelsize": FONT_SIZE_LABEL_PT,
            "xtick.labelsize": FONT_SIZE_TICK_PT,
            "ytick.labelsize": FONT_SIZE_TICK_PT,
            "legend.fontsize": FONT_SIZE_TICK_PT,
            "axes.linewidth": LINEWIDTH_AUX_PT,
            "axes.edgecolor": SIGNAL_COLORS["text"],
            "axes.labelcolor": SIGNAL_COLORS["text"],
            "xtick.color": SIGNAL_COLORS["text"],
            "ytick.color": SIGNAL_COLORS["text"],
            "text.color": SIGNAL_COLORS["text"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": False,
            "xtick.major.width": LINEWIDTH_AUX_PT,
            "ytick.major.width": LINEWIDTH_AUX_PT,
            "xtick.major.size": 2.2,
            "ytick.major.size": 2.2,
            "xtick.major.pad": 1.8,
            "ytick.major.pad": 1.8,
            "lines.linewidth": LINEWIDTH_MAIN_PT,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
            "savefig.facecolor": SIGNAL_COLORS["white"],
            "figure.facecolor": SIGNAL_COLORS["white"],
            "axes.facecolor": SIGNAL_COLORS["white"],
        }
    )
