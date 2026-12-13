#!/usr/bin/env python3
"""Generate publication figures (Fig. 1(a, c) data panels, Fig. 2-4, and Supplementary Fig. S1)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import cnsplots as cns
import matplotlib
import numpy as np
import pandas as pd
import wfdb
from matplotlib.axes import Axes
from matplotlib.colors import BoundaryNorm, ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Patch, Rectangle
from scipy import signal

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specsleep.constants import EPOCH_DURATION_SEC  # noqa: E402
from specsleep.data.tokens import (  # noqa: E402
    RESP_CLIP_BOUND,
    RESP_FS_HZ,
    build_respiratory_windows_4hz,
)
from specsleep.eeg_concepts.spectral import WELCH_OVERLAP_FRAC, WELCH_WINDOW_SEC  # noqa: E402
from specsleep.eval.illustrative import (  # noqa: E402
    NightBundle,
    build_illustrative_bundles,
    compute_residual_tradeoff_df,
    compute_subject_level_figure_data,
    select_illustrative_nights,
)
from specsleep.train.trainer import resolve_device  # noqa: E402
from specsleep.utils.palette import (  # noqa: E402
    BAND_COLORS,
    BAND_FREQ_HZ,
    BAND_LABELS,
    BAND_ORDER,
    BEAT_COLORS,
    BEAT_MARKERS,
    EXPORT_DPI,
    FONT_SIZE_LABEL_PT,
    FONT_SIZE_TICK_PT,
    LINEWIDTH_AUX_PT,
    LINEWIDTH_MAIN_PT,
    SIGNAL_COLORS,
    STAGE5_ORDER,
    STAGE_COLORS,
    STAGE_W_BORDER,
    UNCERTAINTY_ALPHA,
    apply_figure_rcparams,
    get_diverging_cmap,
    get_token_cmap,
    mm_to_in,
)
from specsleep.utils.paths import resolve_data_paths  # noqa: E402

COHORT_KEYS_5: tuple[str, ...] = ("cinc2018_test", "hmc", "isruc", "cap", "ucddb")
COHORT_LABELS_5: dict[str, str] = {
    "cinc2018_test": "CinC test",
    "hmc": "HMC",
    "isruc": "ISRUC",
    "cap": "CAP",
    "ucddb": "UCDDB",
}
COHORT_BLUE_COLORS: dict[str, str] = {
    "cinc2018_test": BAND_COLORS["delta"],
    "hmc": BAND_COLORS["theta"],
    "isruc": BAND_COLORS["alpha"],
    "cap": BAND_COLORS["sigma"],
    "ucddb": BAND_COLORS["beta"],
}

COLOR_SPECSLEEP = BAND_COLORS["delta"]
COLOR_SPECSLEEP_LAM = BAND_COLORS["alpha"]
COLOR_BASELINE = STAGE_COLORS["N3"]
COLOR_REF_GREY = STAGE_COLORS["N2"]

CNS_STYLE: dict[str, Any] = {
    "title_fontsize": FONT_SIZE_LABEL_PT,
    "legend_fontsize": FONT_SIZE_TICK_PT,
    "axes_linewidth": LINEWIDTH_AUX_PT,
}

FIG1_PANEL_SIZES_MM: dict[str, tuple[float, float]] = {
    "a1_ecg": (60.0, 14.0),
    "a2_tachogram": (60.0, 16.0),
    "a3_tokens": (22.0, 30.0),
    "a4_edr": (60.0, 14.0),
    "a5_eeg": (52.0, 12.0),
    "a6_welch": (34.0, 22.0),
    "a7_concepts_night": (78.0, 26.0),
    "c1_hypnogram": (88.0, 18.0),
    "c2_delta": (88.0, 24.0),
    "c3_concepts": (90.0, 40.0),
    "c4_intervention": (90.0, 30.0),
    "c5_gk": (90.0, 30.0),
}

STAGE_CMAP = ListedColormap([STAGE_COLORS[s] for s in STAGE5_ORDER])
STAGE_CMAP.set_bad(SIGNAL_COLORS["white"])
STAGE_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5, 4.5], STAGE_CMAP.N)

MODEL_PLOT_DEFS: tuple[dict[str, Any], ...] = (
    {
        "src": "p2",
        "key": "specsleep",
        "label": "SpecSleep",
        "color": COLOR_SPECSLEEP,
        "marker": "o",
        "facecolor": COLOR_SPECSLEEP,
        "edgecolor": COLOR_SPECSLEEP,
        "ms": 4.2,
        "zorder": 6,
    },
    {
        "src": "p2",
        "key": "specsleep_lr_high",
        "label": r"SpecSleep-$\lambda_r\!\uparrow$",
        "color": COLOR_SPECSLEEP_LAM,
        "marker": "s",
        "facecolor": COLOR_SPECSLEEP_LAM,
        "edgecolor": COLOR_SPECSLEEP_LAM,
        "ms": 3.8,
        "zorder": 5,
    },
    {
        "src": "p2",
        "key": "cnn_bigru_edr",
        "label": "CNN-BiGRU+EDR",
        "color": COLOR_BASELINE,
        "marker": "D",
        "facecolor": COLOR_BASELINE,
        "edgecolor": COLOR_BASELINE,
        "ms": 3.8,
        "zorder": 5,
    },
    {
        "src": "p1",
        "key": "sl_ae",
        "label": r"SL-AE$^\dagger$",
        "color": COLOR_BASELINE,
        "marker": "o",
        "facecolor": SIGNAL_COLORS["white"],
        "edgecolor": COLOR_BASELINE,
        "ms": 3.4,
        "zorder": 3,
    },
    {
        "src": "p1",
        "key": "cnn_bigru",
        "label": r"CNN-BiGRU$^\dagger$",
        "color": COLOR_REF_GREY,
        "marker": "^",
        "facecolor": COLOR_REF_GREY,
        "edgecolor": COLOR_BASELINE,
        "ms": 3.6,
        "zorder": 3,
    },
    {
        "src": "p1",
        "key": "cnn_bigru_clean",
        "label": r"CNN-BiGRU-cl.$^\dagger$",
        "color": COLOR_REF_GREY,
        "marker": "v",
        "facecolor": SIGNAL_COLORS["white"],
        "edgecolor": COLOR_BASELINE,
        "ms": 3.4,
        "zorder": 3,
    },
    {
        "src": "p1",
        "key": "ihr_cnn",
        "label": r"IHR-CNN$^\dagger$",
        "color": COLOR_REF_GREY,
        "marker": "s",
        "facecolor": COLOR_REF_GREY,
        "edgecolor": COLOR_BASELINE,
        "ms": 3.2,
        "zorder": 3,
    },
    {
        "src": "p1",
        "key": "ecg_cpc",
        "label": r"ECG-CPC$^\dagger$",
        "color": COLOR_REF_GREY,
        "marker": "P",
        "facecolor": COLOR_REF_GREY,
        "edgecolor": COLOR_BASELINE,
        "ms": 3.4,
        "zorder": 3,
    },
    {
        "src": "p1",
        "key": "hrv_lgbm",
        "label": r"HRV-LGBM$^\dagger$",
        "color": COLOR_REF_GREY,
        "marker": "X",
        "facecolor": COLOR_REF_GREY,
        "edgecolor": COLOR_BASELINE,
        "ms": 3.4,
        "zorder": 3,
    },
)


def _style_axis_basic(ax: Axes) -> None:
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(LINEWIDTH_AUX_PT)
    ax.spines["bottom"].set_linewidth(LINEWIDTH_AUX_PT)
    ax.grid(False)
    ax.tick_params(
        axis="both",
        which="major",
        labelsize=FONT_SIZE_TICK_PT,
        width=LINEWIDTH_AUX_PT,
        length=2.2,
        pad=1.6,
        colors=SIGNAL_COLORS["text"],
    )


def _save_pair(fig: Figure, out_dir: Path, stem: str, *, tight: bool = True) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    kw: dict[str, Any] = {"dpi": EXPORT_DPI}
    if tight:
        kw["bbox_inches"] = "tight"
    fig.savefig(out_dir / f"{stem}.pdf", format="pdf", **kw)
    fig.savefig(out_dir / f"{stem}.png", format="png", **kw)
    plt.close(fig)


def _plot_hypnogram_strip(
    ax: Axes,
    stages: np.ndarray,
    t_start_h: float,
    t_end_h: float,
    label: str | None = None,
) -> None:
    arr = stages.astype(np.float64).copy()
    arr[arr < 0] = np.nan
    ax.imshow(
        arr[None, :],
        aspect="auto",
        cmap=STAGE_CMAP,
        norm=STAGE_NORM,
        interpolation="nearest",
        extent=(t_start_h, t_end_h, 0.0, 1.0),
        origin="lower",
    )
    ax.set_xlim(t_start_h, t_end_h)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(STAGE_W_BORDER)
        ax.spines[sp].set_linewidth(LINEWIDTH_AUX_PT)
    if label is not None:
        ax.set_ylabel(
            label,
            fontsize=FONT_SIZE_TICK_PT,
            rotation=0,
            ha="right",
            va="center",
            labelpad=3.0,
            color=SIGNAL_COLORS["text"],
        )


def _plot_concept_band_track(
    ax: Axes,
    t_h: np.ndarray,
    mu: np.ndarray,
    sigma: np.ndarray,
    true_z: np.ndarray,
    cmask: np.ndarray,
    band: str,
    rho_val: float,
    t_end_h: float,
    *,
    show_xlabel: bool,
    ylabel: str,
) -> None:
    lo95 = mu - 1.96 * sigma
    hi95 = mu + 1.96 * sigma
    true_plot = np.where(cmask, true_z, np.nan)
    color = BAND_COLORS[band]

    ax.fill_between(
        t_h, lo95, hi95, facecolor=color, alpha=UNCERTAINTY_ALPHA, edgecolor="none", zorder=1
    )
    ax.plot(t_h, true_plot, color=SIGNAL_COLORS["true_concept"], linewidth=LINEWIDTH_AUX_PT, zorder=2)
    ax.plot(t_h, mu, color=color, linewidth=LINEWIDTH_MAIN_PT, zorder=3)

    _style_axis_basic(ax)
    ax.set_xlim(0.0, t_end_h)
    ax.set_ylim(-3.5, 3.5)
    ax.set_yticks([-2, 0, 2])
    ax.set_xticks(np.arange(0, int(np.floor(t_end_h)) + 1, 1))
    if show_xlabel:
        ax.set_xlabel("Time (h)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.4)
    else:
        ax.set_xticklabels([])
    ax.set_ylabel(ylabel, fontsize=FONT_SIZE_LABEL_PT, labelpad=1.5)
    ax.text(
        0.99,
        0.93,
        rf"$\rho = {rho_val:.3f}$",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=FONT_SIZE_TICK_PT,
        color=SIGNAL_COLORS["text"],
        bbox={
            "facecolor": SIGNAL_COLORS["white"],
            "edgecolor": "none",
            "alpha": 0.75,
            "pad": 0.6,
        },
        zorder=5,
    )


def select_panel_a_epoch(bundle: NightBundle) -> int:
    """First N2 150 s window with 0 unknown beats and >= 1 ectopic beat (fallback: 0 unknown)."""
    y5 = bundle.night_df["y_true5"].to_numpy(dtype=np.int64)
    bt = bundle.windows_x[:, :, 2]
    m = bundle.windows_mask
    n_unk = np.sum((bt == 2) & m, axis=1)
    n_ect = np.sum((bt == 1) & m, axis=1)
    cand = np.where((y5 == 2) & (n_unk == 0) & (n_ect >= 1))[0]
    if cand.size > 0:
        return int(cand[0])
    fallback = np.where((y5 == 2) & (n_unk == 0))[0]
    if fallback.size > 0:
        return int(fallback[0])
    raise RuntimeError(f"No valid N2 window found for {bundle.record_id}")


def select_longest_n3_transition(bundle: NightBundle) -> tuple[int, int, int, int]:
    """Select the N2-to-N3 transition entering the longest N3 bout (+/- 60 epochs)."""
    y5 = bundle.night_df["y_true5"].to_numpy(dtype=np.int64)
    n_ep = int(y5.size)
    best: tuple[int, int] | None = None
    for t in range(1, n_ep):
        if y5[t - 1] == 2 and y5[t] == 3:
            k = t
            while k < n_ep and y5[k] == 3:
                k += 1
            cand = (k - t, -t)
            if best is None or cand > best:
                best = cand
    if best is None:
        raise RuntimeError(f"No N2->N3 transition found in {bundle.record_id}")
    bout_len, neg_t = best
    ep_tr = -neg_t
    return ep_tr, bout_len, max(0, ep_tr - 60), min(n_ep, ep_tr + 60)


def _window_beats_in_150s(bundle: NightBundle, ep: int) -> dict[str, np.ndarray]:
    t0 = float(bundle.epoch_starts_s[ep])
    w_start = t0 - 60.0
    w_end = t0 + 90.0
    t_s = bundle.beats["t_s"]
    sel = (t_s >= w_start) & (t_s < w_end)
    return {
        "t_rel_s": t_s[sel] - w_start,
        "rr_s": bundle.beats["rr_s"][sel],
        "beat_type": bundle.beats["beat_type"][sel],
    }


def _apply_panel_labels(
    mp: Any,
    panel_axes: dict[str, Axes],
    titles: dict[str, str],
    *,
    title_pads: dict[str, float] | None = None,
) -> None:
    pads = title_pads or {}
    for letter, title_txt in titles.items():
        ax = panel_axes[letter]
        if letter in pads:
            ax.set_title(title_txt, loc="left", fontsize=FONT_SIZE_LABEL_PT, pad=pads[letter])
        else:
            ax.set_title(title_txt, loc="left", fontsize=FONT_SIZE_LABEL_PT, pad=3.5)
    for txt in mp.fig.texts:
        if txt.get_text().strip() in titles:
            txt.set_fontsize(9.0)
            txt.set_fontweight("bold")


def plot_fig1_panels(
    *,
    main_bundle: NightBundle,
    low_bundle: NightBundle,
    interim_dir: Path,
    raw_dir: Path,
    out_dir: Path,
) -> list[str]:
    """Generate all data panels (a1-a7, c1-c5) for Fig. 1(a, c)."""
    apply_figure_rcparams()
    written: list[str] = []
    main_ep = select_panel_a_epoch(main_bundle)
    low_ep = select_panel_a_epoch(low_bundle)

    # a1_ecg: 10 s raw ECG centered in the 150 s window
    ecg = np.load(interim_dir / "cinc2018" / main_bundle.record_id / "ecg.npy")
    fs = main_bundle.ecg_fs
    t0 = float(main_bundle.epoch_starts_s[main_ep])
    seg_start_s, seg_end_s = t0 + 10.0, t0 + 20.0
    seg = np.asarray(ecg[int(round(seg_start_s * fs)) : int(round(seg_end_s * fs))], dtype=np.float64)
    t_rel = np.arange(seg.size, dtype=np.float64) / fs
    t_beats, bt_all = main_bundle.beats["t_s"], main_bundle.beats["beat_type"]
    in_10 = (t_beats >= seg_start_s) & (t_beats < seg_end_s)
    tb, bt = t_beats[in_10], bt_all[in_10]
    peak_val = ecg[np.clip(np.rint(tb * fs).astype(np.int64), 0, ecg.size - 1)].astype(np.float64)
    fig = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["a1_ecg"]))
    ax = fig.add_axes((0.17, 0.43, 0.80, 0.50))
    ax.plot(t_rel, seg, color=SIGNAL_COLORS["ecg"], linewidth=LINEWIDTH_MAIN_PT, zorder=2)
    for code, name, ms in ((0, "normal", 2.8), (1, "ectopic", 4.0), (2, "unknown", 2.8)):
        m = bt == code
        if np.any(m):
            ax.plot(
                tb[m] - seg_start_s,
                peak_val[m],
                linestyle="None",
                marker=BEAT_MARKERS[name],
                markersize=ms,
                color=BEAT_COLORS[name],
                markeredgewidth=0.0,
                zorder=4 + code,
            )
    _style_axis_basic(ax)
    ax.set_xlim(0.0, 10.0)
    ax.set_xticks([0, 2, 4, 6, 8, 10])
    ymin, ymax = float(np.min(seg)), float(np.max(seg))
    pad = 0.16 * (ymax - ymin)
    ax.set_ylim(ymin - pad, ymax + pad)
    ax.set_yticks([-1.0, 0.0, 1.0])
    ax.set_xlabel("Time (s)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.0)
    ax.set_ylabel("ECG (mV)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2, y=0.30)
    _save_pair(fig, out_dir, "a1_ecg", tight=False)
    written.append("a1_ecg")

    # a2_tachogram: 150 s RR tachogram
    wb = _window_beats_in_150s(main_bundle, main_ep)
    fig = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["a2_tachogram"]))
    ax = fig.add_axes((0.16, 0.38, 0.81, 0.56))
    ax.axvspan(60.0, 90.0, facecolor=STAGE_COLORS["W"], edgecolor="none", zorder=0)
    ax.axvline(60.0, color=STAGE_W_BORDER, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    ax.axvline(90.0, color=STAGE_W_BORDER, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    ax.plot(wb["t_rel_s"], wb["rr_s"], color=SIGNAL_COLORS["aux"], linewidth=LINEWIDTH_AUX_PT, zorder=2)
    for code, name, sz in ((0, "normal", 7.0), (1, "ectopic", 16.0), (2, "unknown", 7.0)):
        m = wb["beat_type"] == code
        if np.any(m):
            ax.scatter(
                wb["t_rel_s"][m],
                wb["rr_s"][m],
                s=sz,
                c=BEAT_COLORS[name],
                marker=BEAT_MARKERS[name],
                linewidths=0.0,
                zorder=3 + code,
            )
    _style_axis_basic(ax)
    ax.set_xlim(0.0, 150.0)
    ax.set_xticks([0, 30, 60, 90, 120, 150])
    ax.set_ylim(0.35, 1.90)
    ax.set_yticks([0.5, 1.0, 1.5])
    ax.set_xlabel("Time (s)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2)
    ax.set_ylabel("RR (s)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.5)
    _save_pair(fig, out_dir, "a2_tachogram", tight=False)
    written.append("a2_tachogram")

    # a3_tokens: 256 x 4 beat-token matrix heatmap
    x_ep = main_bundle.windows_x[main_ep].astype(np.float64)
    mask = main_bundle.windows_mask[main_ep]
    n_valid = int(np.sum(mask))
    disp = np.full_like(x_ep, np.nan, dtype=np.float64)
    rr_v = x_ep[mask, 0]
    disp[mask, 0] = (rr_v - np.nanmin(rr_v)) / max(float(np.nanmax(rr_v) - np.nanmin(rr_v)), 1e-9)
    drr_v = x_ep[mask, 1]
    disp[mask, 1] = 0.5 + 0.5 * (drr_v / max(float(np.nanmax(np.abs(drr_v))), 1e-9))
    bt_v = np.rint(x_ep[mask, 2]).astype(np.int64)
    disp[mask, 2] = np.where(bt_v == 1, 1.0, np.where(bt_v == 2, 0.55, 0.20))
    disp[mask, 3] = np.clip(x_ep[mask, 3], 0.0, 1.0)
    fig = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["a3_tokens"]))
    ax = fig.add_axes((0.36, 0.22, 0.58, 0.72))
    ax.imshow(disp, aspect="auto", cmap=get_token_cmap(), vmin=0.0, vmax=1.0, interpolation="nearest")
    ax.axhline(n_valid - 0.5, color=SIGNAL_COLORS["aux"], linestyle="--", linewidth=LINEWIDTH_AUX_PT)
    for sp in ("top", "right", "bottom", "left"):
        ax.spines[sp].set_visible(True)
        ax.spines[sp].set_color(SIGNAL_COLORS["aux"])
        ax.spines[sp].set_linewidth(LINEWIDTH_AUX_PT)
    ax.spines["left"].set_color(SIGNAL_COLORS["text"])
    ax.spines["bottom"].set_color(SIGNAL_COLORS["text"])
    ax.set_xticks([0, 1, 2, 3])
    ax.set_xticklabels(["RR", r"$\Delta$RR", "Type", "q"], fontsize=FONT_SIZE_TICK_PT, rotation=45, ha="right")
    ax.set_yticks([0, 128, 255])
    ax.set_yticklabels(["0", "128", "256"], fontsize=FONT_SIZE_TICK_PT)
    ax.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.0, pad=1.2)
    ax.set_ylabel("Beat k", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2)
    _save_pair(fig, out_dir, "a3_tokens", tight=False)
    written.append("a3_tokens")

    # a4_edr: standardized QRS amplitudes and 4 Hz EDR r_t
    t_s = main_bundle.beats["t_s"].astype(np.float64)
    r_amp = main_bundle.beats["r_amp"].astype(np.float64)
    v_ok = np.isfinite(t_s) & np.isfinite(r_amp)
    q25, med, q75 = np.percentile(r_amp[v_ok], [25.0, 50.0, 75.0])
    a_norm = np.clip((r_amp - float(med)) / max(float(q75 - q25), 1e-12), -RESP_CLIP_BOUND, RESP_CLIP_BOUND)
    r_win = build_respiratory_windows_4hz(
        t_s=t_s,
        r_amp=r_amp,
        epoch_start_samples=main_bundle.labels_df["start_sample"].to_numpy(dtype=np.int64),
        fs=main_bundle.ecg_fs,
    )
    r_ep = r_win[main_ep]
    t_grid = (np.arange(r_ep.size, dtype=np.float64) + 0.5) / RESP_FS_HZ
    w_start = t0 - 60.0
    in_w = (t_s >= w_start) & (t_s < w_start + 150.0) & v_ok
    fig = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["a4_edr"]))
    ax = fig.add_axes((0.17, 0.43, 0.80, 0.50))
    ax.axvline(60.0, color=SIGNAL_COLORS["aux"], linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    ax.axvline(90.0, color=SIGNAL_COLORS["aux"], linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    ax.plot(t_grid, r_ep, color=SIGNAL_COLORS["edr"], linewidth=LINEWIDTH_MAIN_PT, zorder=2)
    ax.scatter(
        t_s[in_w] - w_start,
        a_norm[in_w],
        s=5.0,
        c=BEAT_COLORS["normal"],
        edgecolors=SIGNAL_COLORS["edr"],
        linewidths=0.25,
        zorder=3,
    )
    _style_axis_basic(ax)
    ax.set_xlim(0.0, 150.0)
    ax.set_xticks([0, 30, 60, 90, 120, 150])
    ymin_e = float(min(np.min(r_ep), np.min(a_norm[in_w])))
    ymax_e = float(max(np.max(r_ep), np.max(a_norm[in_w])))
    pad_e = 0.14 * max(ymax_e - ymin_e, 1.0)
    ax.set_ylim(ymin_e - pad_e, ymax_e + pad_e)
    ax.set_yticks([-4, 0, 2])
    ax.set_xlabel("Time (s)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.0)
    ax.set_ylabel(r"EDR ($r_t$)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2, y=0.32)
    _save_pair(fig, out_dir, "a4_edr", tight=False)
    written.append("a4_edr")

    # a5_eeg & a6_welch: single 30 s C4-M1 EEG epoch and Welch PSD (when raw WFDB files exist)
    hea_matches = [p for p in main_bundle.meta.get("source_files", []) if str(p).endswith(".hea")]
    hea_path = (raw_dir / hea_matches[0]) if hea_matches else None
    if hea_path is not None and hea_path.is_file():
        eeg_ch = str(main_bundle.meta["eeg_e1_channel"])
        rec_base = hea_path.with_suffix("")
        hdr = wfdb.rdheader(str(rec_base))
        eeg_idx = [str(n).strip() for n in hdr.sig_name].index(eeg_ch)
        eeg_fs = float(hdr.fs)
        s0 = int(round(t0 * eeg_fs))
        s1 = s0 + int(round(EPOCH_DURATION_SEC * eeg_fs))
        sig_arr, _ = wfdb.rdsamp(str(rec_base), sampfrom=s0, sampto=s1, channels=[eeg_idx])
        eeg_seg = np.asarray(sig_arr[:, 0], dtype=np.float64)
        t_eeg = np.arange(eeg_seg.size, dtype=np.float64) / eeg_fs

        fig5 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["a5_eeg"]))
        ax5 = fig5.add_axes((0.23, 0.48, 0.74, 0.46))
        ax5.plot(t_eeg, eeg_seg, color=SIGNAL_COLORS["eeg"], linewidth=LINEWIDTH_AUX_PT)
        _style_axis_basic(ax5)
        ax5.set_xlim(0.0, 30.0)
        ax5.set_xticks([0, 10, 20, 30])
        ylim5 = float(max(abs(np.min(eeg_seg)), abs(np.max(eeg_seg)))) * 1.12
        ax5.set_ylim(-ylim5, ylim5)
        ax5.set_yticks([-100, 0, 100])
        ax5.set_xlabel("Time (s)", fontsize=FONT_SIZE_LABEL_PT, labelpad=0.8)
        ax5.set_ylabel("EEG (µV)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.0, y=0.08)
        _save_pair(fig5, out_dir, "a5_eeg", tight=False)
        written.append("a5_eeg")

        nperseg = int(round(WELCH_WINDOW_SEC * eeg_fs))
        noverlap = min(int(round(nperseg * WELCH_OVERLAP_FRAC)), nperseg - 1)
        freqs, psd = signal.welch(
            eeg_seg, fs=eeg_fs, window="hann", nperseg=nperseg, noverlap=noverlap, detrend="constant"
        )
        fmask = (freqs >= 0.5) & (freqs <= 30.0)
        f_plot = freqs[fmask]
        log_psd = np.log10(np.maximum(psd[fmask], 1e-12))
        fig6 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["a6_welch"]))
        ax6 = fig6.add_axes((0.24, 0.29, 0.72, 0.65))
        ymin6 = float(np.floor(np.min(log_psd) * 2.0) / 2.0) - 0.2
        ymax6 = float(np.ceil(np.max(log_psd) * 2.0) / 2.0) + 0.55
        for band in BAND_ORDER:
            f_lo, f_hi = BAND_FREQ_HZ[band]
            ax6.axvspan(f_lo, f_hi, facecolor=BAND_COLORS[band], alpha=UNCERTAINTY_ALPHA, edgecolor="none", zorder=0)
            if f_hi < 30.0:
                ax6.axvline(f_hi, color=SIGNAL_COLORS["aux"], linewidth=LINEWIDTH_AUX_PT, zorder=1)
            ax6.text(
                0.5 * (f_lo + f_hi),
                ymax6 - 0.12,
                BAND_LABELS[band],
                ha="center",
                va="top",
                fontsize=FONT_SIZE_TICK_PT,
                color=BAND_COLORS[band],
                zorder=4,
            )
        ax6.plot(f_plot, log_psd, color=SIGNAL_COLORS["eeg"], linewidth=LINEWIDTH_MAIN_PT, zorder=3)
        _style_axis_basic(ax6)
        ax6.set_xlim(0.5, 30.0)
        ax6.set_xticks([0.5, 10, 20, 30])
        ax6.set_xticklabels(["0.5", "10", "20", "30"], fontsize=FONT_SIZE_TICK_PT)
        ax6.set_ylim(ymin6, ymax6)
        ax6.set_yticks([-1, 0, 1, 2, 3])
        ax6.set_xlabel("Frequency (Hz)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2)
        ax6.set_ylabel(r"$\log_{10}$ PSD", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.5)
        _save_pair(fig6, out_dir, "a6_welch", tight=False)
        written.append("a6_welch")
    else:
        print("[figures] Skipping a5_eeg and a6_welch (raw WFDB header not found under data/raw/).")

    # a7_concepts_night: full-night hypnogram + 5-band concept z-score heatmap
    df_n = main_bundle.night_df
    n_ep = len(df_n)
    t_end_h = n_ep * EPOCH_DURATION_SEC / 3600.0
    t_h = (np.arange(n_ep, dtype=np.float64) + 0.5) * EPOCH_DURATION_SEC / 3600.0
    y5 = df_n["y_true5"].to_numpy(dtype=np.int64)
    cmask = df_n["concept_mask"].astype(bool).to_numpy()
    mat_c = np.vstack([df_n[f"true_{b}"].to_numpy(dtype=np.float64) for b in BAND_ORDER])
    mat_c[:, ~cmask] = np.nan
    fig7 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["a7_concepts_night"]))
    gs7 = GridSpec(
        2, 2, figure=fig7, height_ratios=[1.0, 3.8], width_ratios=[1.0, 0.036],
        hspace=0.10, wspace=0.035, left=0.13, right=0.895, top=0.95, bottom=0.27,
    )
    ax_h7 = fig7.add_subplot(gs7[0, 0])
    _plot_hypnogram_strip(ax_h7, y5, 0.0, t_end_h, label="Stage")
    ax_h7.set_xticks([])
    ax_hm = fig7.add_subplot(gs7[1, 0])
    im7 = ax_hm.imshow(
        mat_c, aspect="auto", cmap=get_diverging_cmap(), vmin=-3.0, vmax=3.0,
        interpolation="nearest", extent=(0.0, t_end_h, 4.5, -0.5), origin="upper",
    )
    _style_axis_basic(ax_hm)
    ax_hm.set_xlim(0.0, t_end_h)
    ax_hm.set_xticks(np.arange(0, int(np.floor(t_end_h)) + 1, 1))
    ax_hm.set_xlabel("Time (h)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.5)
    ax_hm.set_yticks(range(5))
    ax_hm.set_yticklabels([BAND_LABELS[b] for b in BAND_ORDER], fontsize=FONT_SIZE_LABEL_PT)
    ax_hm.tick_params(axis="y", length=0.0, pad=5.5)
    for idx, band in enumerate(BAND_ORDER):
        ax_hm.add_patch(
            Rectangle(
                (-0.022, idx - 0.36), 0.018, 0.72, transform=ax_hm.get_yaxis_transform(),
                facecolor=BAND_COLORS[band], edgecolor="none", clip_on=False,
            )
        )
    cb7 = fig7.colorbar(im7, cax=fig7.add_subplot(gs7[1, 1]))
    cb7.set_ticks([-3, 0, 3])
    cb7.ax.tick_params(labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.0, pad=1.5)
    cb7.outline.set_linewidth(LINEWIDTH_AUX_PT)
    cb7.set_label("z", fontsize=FONT_SIZE_TICK_PT, labelpad=1.5)
    _save_pair(fig7, out_dir, "a7_concepts_night", tight=False)
    written.append("a7_concepts_night")

    # c1_hypnogram: stacked expert and predicted whole-night hypnograms
    y_pred5 = np.argmax(main_bundle.pred["probs5"], axis=1).astype(np.int64)
    fig_c1 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["c1_hypnogram"]))
    gs_c1 = GridSpec(2, 1, figure=fig_c1, hspace=0.16, left=0.11, right=0.98, top=0.75, bottom=0.36)
    ax_top = fig_c1.add_subplot(gs_c1[0, 0])
    _plot_hypnogram_strip(ax_top, y5, 0.0, t_end_h, label="Expert")
    ax_top.set_xticks([])
    ax_bot = fig_c1.add_subplot(gs_c1[1, 0])
    _plot_hypnogram_strip(ax_bot, y_pred5, 0.0, t_end_h, label="Pred.")
    ax_bot.set_xticks(np.arange(0, int(np.floor(t_end_h)) + 1, 1))
    ax_bot.tick_params(axis="x", which="major", labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.2, pad=1.5)
    ax_bot.set_xlabel("Time (h)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2)
    handles = [
        Patch(
            facecolor=STAGE_COLORS[s],
            edgecolor=STAGE_W_BORDER if s == "W" else "none",
            linewidth=LINEWIDTH_AUX_PT,
            label="R" if s == "REM" else s,
        )
        for s in STAGE5_ORDER
    ]
    fig_c1.legend(
        handles=handles, loc="upper right", bbox_to_anchor=(0.985, 1.00), ncol=5, frameon=False,
        fontsize=FONT_SIZE_TICK_PT, handlelength=1.0, handleheight=0.75, handletextpad=0.35, columnspacing=0.9, borderpad=0.1,
    )
    _save_pair(fig_c1, out_dir, "c1_hypnogram", tight=False)
    written.append("c1_hypnogram")

    # c2_delta: whole-night delta concept trajectory
    fig_c2 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["c2_delta"]))
    ax_c2 = fig_c2.add_axes((0.11, 0.27, 0.87, 0.66))
    _plot_concept_band_track(
        ax_c2, t_h,
        df_n["mu_delta"].to_numpy(dtype=np.float64),
        df_n["sigma_delta"].to_numpy(dtype=np.float64),
        df_n["true_delta"].to_numpy(dtype=np.float64),
        cmask, band="delta", rho_val=main_bundle.rhos["delta"],
        t_end_h=t_end_h, show_xlabel=True, ylabel=r"$\delta$ (z)",
    )
    _save_pair(fig_c2, out_dir, "c2_delta", tight=False)
    written.append("c2_delta")

    # c3_concepts: remaining four bands (theta, alpha, sigma, beta)
    sub_bands = ("theta", "alpha", "sigma", "beta")
    fig_c3 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["c3_concepts"]))
    gs_c3 = GridSpec(4, 1, figure=fig_c3, hspace=0.20, left=0.11, right=0.98, top=0.97, bottom=0.16)
    for idx, band in enumerate(sub_bands):
        _plot_concept_band_track(
            fig_c3.add_subplot(gs_c3[idx, 0]), t_h,
            df_n[f"mu_{band}"].to_numpy(dtype=np.float64),
            df_n[f"sigma_{band}"].to_numpy(dtype=np.float64),
            df_n[f"true_{band}"].to_numpy(dtype=np.float64),
            cmask, band=band, rho_val=main_bundle.rhos[band],
            t_end_h=t_end_h, show_xlabel=(idx == len(sub_bands) - 1), ylabel=BAND_LABELS[band],
        )
    _save_pair(fig_c3, out_dir, "c3_concepts", tight=False)
    written.append("c3_concepts")

    # c4_intervention: 60-min N2->N3 transition (Expert + Model + Oracle probs5)
    ep_tr, _, lo, hi = select_longest_n3_transition(main_bundle)
    t_start_h = lo * EPOCH_DURATION_SEC / 3600.0
    t_tr_end_h = hi * EPOCH_DURATION_SEC / 3600.0
    t_tr_h = ep_tr * EPOCH_DURATION_SEC / 3600.0
    t_edges_h = np.arange(lo, hi + 1, dtype=np.float64) * EPOCH_DURATION_SEC / 3600.0
    stack_order = (3, 2, 1, 4, 0)
    stack_colors = [STAGE_COLORS[STAGE5_ORDER[k]] for k in stack_order]
    fig_c4 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["c4_intervention"]))
    gs_c4 = GridSpec(
        3, 1, figure=fig_c4, height_ratios=[0.60, 1.85, 1.85], hspace=0.18,
        left=0.12, right=0.965, top=0.95, bottom=0.23,
    )
    ax_h4 = fig_c4.add_subplot(gs_c4[0, 0])
    _plot_hypnogram_strip(ax_h4, y5[lo:hi], t_start_h, t_tr_end_h, label="Expert")
    ax_h4.axvline(t_tr_h, color=SIGNAL_COLORS["text"], linestyle="--", linewidth=LINEWIDTH_AUX_PT)
    ax_h4.set_xticks([])
    ticks_c4 = np.round(np.linspace(t_start_h, t_tr_end_h, 6), 2)
    for r_idx, (probs, lbl) in enumerate(
        ((main_bundle.pred["probs5"][lo:hi], "Model"), (main_bundle.pred["probs5_oracle"][lo:hi], "Oracle")),
        start=1,
    ):
        ax_s = fig_c4.add_subplot(gs_c4[r_idx, 0])
        ys = [np.append(probs[:, k], probs[-1, k]) for k in stack_order]
        ax_s.stackplot(t_edges_h, *ys, colors=stack_colors, step="post", linewidth=0.0)
        ax_s.axvline(t_tr_h, color=SIGNAL_COLORS["text"], linestyle="--", linewidth=LINEWIDTH_AUX_PT)
        _style_axis_basic(ax_s)
        ax_s.set_xlim(t_start_h, t_tr_end_h)
        ax_s.set_ylim(0.0, 1.0)
        ax_s.set_yticks([0.0, 1.0])
        ax_s.set_ylabel(lbl, fontsize=FONT_SIZE_TICK_PT, labelpad=1.5)
        ax_s.set_xticks(ticks_c4)
        if r_idx == 1:
            ax_s.set_xticklabels([])
        else:
            ax_s.set_xticklabels([f"{v:.1f}" for v in ticks_c4], fontsize=FONT_SIZE_TICK_PT)
            ax_s.set_xlabel("Time (h)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2)
    _save_pair(fig_c4, out_dir, "c4_intervention", tight=False)
    written.append("c4_intervention")

    # c5_gk: signed beat-level IG g_k on 150 s tachograms (low & high ectopic burden nights)
    fig_c5 = plt.figure(figsize=mm_to_in(*FIG1_PANEL_SIZES_MM["c5_gk"]))
    gs_c5 = GridSpec(
        2, 2, figure=fig_c5, width_ratios=[1.0, 0.032], hspace=0.26, wspace=0.04,
        left=0.14, right=0.85, top=0.95, bottom=0.23,
    )
    vmax_gk = 0.25
    norm_gk = TwoSlopeNorm(vmin=-vmax_gk, vcenter=0.0, vmax=vmax_gk)
    sc_ref = None
    for r_idx, bnd, ep_i, row_lbl in ((0, low_bundle, low_ep, "Low"), (1, high_bundle := main_bundle, main_ep, "High")):
        ax_g = fig_c5.add_subplot(gs_c5[r_idx, 0])
        wbi = _window_beats_in_150s(bnd, ep_i)
        gk = bnd.ig_gk[ep_i][bnd.ig_mask[ep_i]]
        t_r, rr_r, bt_r = wbi["t_rel_s"], wbi["rr_s"], wbi["beat_type"]
        if gk.size != t_r.size:
            raise RuntimeError(f"IG beat alignment mismatch on {bnd.record_id} ep {ep_i}")
        ax_g.axvline(60.0, color=SIGNAL_COLORS["aux"], linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
        ax_g.axvline(90.0, color=SIGNAL_COLORS["aux"], linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
        ax_g.plot(t_r, rr_r, color=SIGNAL_COLORS["aux"], linewidth=LINEWIDTH_AUX_PT, zorder=2)
        m_n = bt_r == 0
        if np.any(m_n):
            sc_ref = ax_g.scatter(
                t_r[m_n], rr_r[m_n], c=np.clip(gk[m_n], -vmax_gk, vmax_gk),
                cmap=get_diverging_cmap(), norm=norm_gk, s=9.0, marker=BEAT_MARKERS["normal"],
                edgecolors=STAGE_COLORS["N3"], linewidths=0.30, zorder=3,
            )
        m_e = bt_r == 1
        if np.any(m_e):
            ax_g.scatter(
                t_r[m_e], rr_r[m_e], c=np.clip(gk[m_e], -vmax_gk, vmax_gk),
                cmap=get_diverging_cmap(), norm=norm_gk, s=22.0, marker=BEAT_MARKERS["ectopic"],
                edgecolors=BEAT_COLORS["ectopic"], linewidths=0.65, zorder=5,
            )
        _style_axis_basic(ax_g)
        ax_g.set_xlim(-2.0, 152.0)
        ax_g.set_xticks([0, 30, 60, 90, 120, 150])
        if r_idx == 0:
            ax_g.set_xticklabels([])
        else:
            ax_g.set_xlabel("Time (s)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2)
        rr_lo = float(np.floor(np.nanmin(rr_r) * 5.0) / 5.0) - 0.1
        rr_hi = float(np.ceil(np.nanmax(rr_r) * 5.0) / 5.0) + 0.1
        ax_g.set_ylim(rr_lo, rr_hi)
        ax_g.set_yticks([round(rr_lo + 0.2, 1), round(rr_hi - 0.2, 1)])
        ax_g.set_ylabel(f"{row_lbl}\nRR (s)", fontsize=FONT_SIZE_TICK_PT, labelpad=2.0)
    assert sc_ref is not None
    cb_gk = fig_c5.colorbar(sc_ref, cax=fig_c5.add_subplot(gs_c5[:, 1]))
    cb_gk.set_ticks([-vmax_gk, 0.0, vmax_gk])
    cb_gk.set_ticklabels([f"\u2212{vmax_gk:.2f}", "0", f"+{vmax_gk:.2f}"])
    cb_gk.ax.tick_params(labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.0, pad=1.5)
    cb_gk.outline.set_linewidth(LINEWIDTH_AUX_PT)
    cb_gk.set_label(r"$g_k$", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.5)
    _save_pair(fig_c5, out_dir, "c5_gk", tight=False)
    written.append("c5_gk")
    _ = high_bundle
    return written


def plot_fig2_staging(
    p2_df: pd.DataFrame,
    h1_df: pd.DataFrame,
    comp_df: pd.DataFrame | None,
    subj_data: dict[str, Any],
    out_dir: Path,
) -> None:
    """Plot Fig. 2(a-d): (a) staging across cohorts, (b) H1 delta, (c) scatter, (d) external CM."""
    cns.setup_matplotlib(**CNS_STYLE)
    apply_figure_rcparams()
    mp = cns.multipanel(max_width=182, unit="mm")

    ax_a = mp.panel(
        "a", width=86, height=28, pad_left=8, pad_top=4,
        margin_left=2, margin_top=6, margin_right=6, margin_bottom=20,
        color_cycle=list(BAND_COLORS.values()),
    )
    ax_b = mp.panel(
        "b", width=52, height=36, pad_left=10, pad_top=4,
        margin_left=2, margin_top=6, margin_right=4, margin_bottom=20,
        color_cycle=list(BAND_COLORS.values()),
    )
    ax_c = mp.panel(
        "c", width=72, height=32, pad_left=8, pad_top=4,
        margin_left=2, margin_top=1, margin_right=6, margin_bottom=19,
        below="a", color_cycle=list(BAND_COLORS.values()),
    )
    ax_d = mp.panel(
        "d", width=54, height=32, pad_left=10, pad_top=4,
        margin_left=2, margin_top=1, margin_right=24, margin_bottom=19,
        below="b", color_cycle=list(BAND_COLORS.values()),
    )

    # Panel (a)
    x_base = np.arange(len(COHORT_KEYS_5), dtype=np.float64)
    active_defs = [
        m for m in MODEL_PLOT_DEFS
        if m["src"] == "p2" or (comp_df is not None and m["key"] in set(comp_df["model"]))
    ]
    offsets = np.linspace(-0.34, 0.34, len(active_defs))
    for m_idx, m in enumerate(active_defs):
        src_df = p2_df if m["src"] == "p2" else comp_df
        assert src_df is not None
        ys, ylo, yhi = [], [], []
        for ds in COHORT_KEYS_5:
            sub = src_df.loc[(src_df["dataset"] == ds) & (src_df["model"] == m["key"])]
            if sub.empty:
                ys.append(np.nan)
                ylo.append(0.0)
                yhi.append(0.0)
                continue
            r = sub.iloc[0]
            mv, lo, hi = float(r["kappa4_mean"]), float(r["kappa4_ci_low"]), float(r["kappa4_ci_high"])
            ys.append(mv)
            ylo.append(mv - lo)
            yhi.append(hi - mv)
        lw = LINEWIDTH_MAIN_PT if m["src"] == "p2" else LINEWIDTH_AUX_PT
        ax_a.errorbar(
            x_base + offsets[m_idx], ys, yerr=[ylo, yhi], fmt=m["marker"],
            color=m["color"], markerfacecolor=m["facecolor"], markeredgecolor=m["edgecolor"],
            markeredgewidth=0.7 if m["key"] == "sl_ae" else 0.5, markersize=m["ms"],
            elinewidth=lw, capsize=0.0, label=m["label"], zorder=m["zorder"],
        )
    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5], fontsize=FONT_SIZE_TICK_PT)
    ax_a.set_xlim(-0.55, len(COHORT_KEYS_5) - 0.45)
    ax_a.set_ylim(0.11, 0.63)
    ax_a.set_yticks([0.2, 0.3, 0.4, 0.5, 0.6])
    ax_a.set_ylabel(r"Four-class $\kappa_4$", fontsize=FONT_SIZE_LABEL_PT)
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=3, fontsize=FONT_SIZE_TICK_PT,
        frameon=False, handletextpad=0.22, columnspacing=0.75, labelspacing=0.18, borderpad=0.0,
    )
    _style_axis_basic(ax_a)

    # Panel (b)
    y_pos = np.arange(len(COHORT_KEYS_5))[::-1].astype(np.float64)
    ax_b.axvline(0.0, color=COLOR_REF_GREY, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    ax_b.axvline(-0.03, color=COLOR_REF_GREY, linestyle=":", linewidth=LINEWIDTH_MAIN_PT, zorder=1)
    ax_b.text(-0.029, 4.35, r"$-0.03$", fontsize=FONT_SIZE_TICK_PT, color=COLOR_BASELINE, ha="left", va="top")
    for idx, ds in enumerate(COHORT_KEYS_5):
        r = h1_df.loc[(h1_df["model"] == "specsleep") & (h1_df["dataset"] == ds)].iloc[0]
        dv, lo, hi = float(r["delta_kappa4"]), float(r["ci_low"]), float(r["ci_high"])
        ax_b.errorbar(
            dv, y_pos[idx], xerr=[[dv - lo], [hi - dv]], fmt="o", color=COLOR_SPECSLEEP,
            markersize=4.2, elinewidth=LINEWIDTH_MAIN_PT, capsize=1.8, capthick=LINEWIDTH_AUX_PT, zorder=4,
        )
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5], fontsize=FONT_SIZE_TICK_PT)
    ax_b.set_xlim(-0.04, 0.048)
    ax_b.set_xticks([-0.03, 0.0, 0.02, 0.04])
    ax_b.set_ylim(-0.55, 4.55)
    ax_b.set_xlabel(r"$\Delta\kappa_4$ (SpecSleep $-$ CNN-BiGRU+EDR)", fontsize=FONT_SIZE_LABEL_PT)
    _style_axis_basic(ax_b)

    # Panel (c): Per-subject scatter across 515 test/external subjects
    sdf = subj_data["scatter_df"]
    ax_c.plot([-0.1, 0.9], [-0.1, 0.9], color=COLOR_REF_GREY, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    for ds in COHORT_KEYS_5:
        sub = sdf.loc[sdf["dataset"] == ds]
        ax_c.scatter(
            sub["k4_baseline"], sub["k4_specsleep"], s=8.0, color=COHORT_BLUE_COLORS[ds],
            alpha=0.72, edgecolors="none", label=COHORT_LABELS_5[ds], zorder=3,
        )
    n_tot = len(sdf)
    n_win = int((sdf["k4_specsleep"] > sdf["k4_baseline"]).sum())
    ax_c.text(
        0.03, 0.96, f"SpecSleep > CNN-BiGRU+EDR:\n{n_win}/{n_tot} ({100.0 * n_win / n_tot:.1f}%)",
        transform=ax_c.transAxes, ha="left", va="top", fontsize=FONT_SIZE_TICK_PT, color=SIGNAL_COLORS["text"],
    )
    ax_c.set_xlim(-0.05, 0.88)
    ax_c.set_ylim(-0.05, 0.88)
    ax_c.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    ax_c.set_xlabel(r"CNN-BiGRU+EDR $\kappa_4$", fontsize=FONT_SIZE_LABEL_PT)
    ax_c.set_ylabel(r"SpecSleep $\kappa_4$", fontsize=FONT_SIZE_LABEL_PT)
    ax_c.legend(
        loc="lower right", fontsize=FONT_SIZE_TICK_PT, frameon=False,
        handletextpad=0.2, labelspacing=0.22, markerscale=1.15, borderpad=0.2,
    )
    _style_axis_basic(ax_c)

    # Panel (d): Pooled 4-external row-normalized confusion matrix
    cm_norm = subj_data["cm_ext_norm"]
    classes4 = ["W", "Light", "Deep", "REM"]
    im = ax_d.imshow(cm_norm * 100.0, cmap=get_token_cmap(), vmin=0.0, vmax=100.0, aspect="auto")
    for i in range(4):
        for j in range(4):
            v = cm_norm[i, j] * 100.0
            ax_d.text(
                j, i, f"{v:.1f}%", ha="center", va="center", fontsize=FONT_SIZE_TICK_PT,
                color=SIGNAL_COLORS["white"] if v >= 52.0 else SIGNAL_COLORS["text"],
            )
    ax_d.set_xticks(range(4))
    ax_d.set_yticks(range(4))
    ax_d.set_xticklabels(classes4, fontsize=FONT_SIZE_TICK_PT)
    ax_d.set_yticklabels(classes4, fontsize=FONT_SIZE_TICK_PT)
    ax_d.set_xlabel("Predicted stage", fontsize=FONT_SIZE_LABEL_PT)
    ax_d.set_ylabel("Reference stage", fontsize=FONT_SIZE_LABEL_PT)
    for sp_name in ("top", "right", "left", "bottom"):
        ax_d.spines[sp_name].set_visible(True)
        ax_d.spines[sp_name].set_linewidth(LINEWIDTH_AUX_PT)
        ax_d.spines[sp_name].set_color(SIGNAL_COLORS["text"])
    ax_d.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.0, pad=1.8)
    cb = mp.fig.colorbar(im, cax=ax_d.inset_axes([1.04, 0.0, 0.036, 1.0]))
    cb.set_ticks([0, 25, 50, 75, 100])
    cb.ax.tick_params(labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.0, pad=1.5)
    cb.outline.set_linewidth(LINEWIDTH_AUX_PT)
    cb.set_label("Row %", fontsize=FONT_SIZE_TICK_PT, labelpad=1.5)

    _apply_panel_labels(
        mp,
        {"a": ax_a, "b": ax_b, "c": ax_c, "d": ax_d},
        {
            "a": "Staging across cohorts",
            "b": "Paired difference (H1)",
            "c": "Per-subject agreement",
            "d": "External confusion matrix",
        },
        title_pads={"a": 30.0},
    )
    mp.fig.canvas.draw()
    _save_pair(mp.fig, out_dir, "fig2_staging")


def plot_fig3_concepts(
    h2_df: pd.DataFrame,
    subj_data: dict[str, Any],
    main_bundle: NightBundle,
    out_dir: Path,
) -> None:
    """Plot Fig. 3(a-d): (a) C1, (b) H2 delta rho, (c) C2 coverage, (d) illustrative 4 bands."""
    cns.setup_matplotlib(**CNS_STYLE)
    apply_figure_rcparams()
    mp = cns.multipanel(max_width=182, unit="mm")

    ax_a = mp.panel(
        "a", width=82, height=28, pad_left=8, pad_top=4,
        margin_left=2, margin_top=1, margin_right=6, margin_bottom=20,
        color_cycle=list(BAND_COLORS.values()),
    )
    ax_b = mp.panel(
        "b", width=56, height=31, pad_left=10, pad_top=4,
        margin_left=2, margin_top=1, margin_right=4, margin_bottom=20,
        color_cycle=list(BAND_COLORS.values()),
    )
    ax_c = mp.panel(
        "c", width=78, height=37, pad_left=8, pad_top=4,
        margin_left=2, margin_top=1, margin_right=6, margin_bottom=18,
        below="a", color_cycle=list(BAND_COLORS.values()),
    )
    ax_d_host = mp.panel(
        "d", width=68, height=37, pad_left=10, pad_top=4,
        margin_left=2, margin_top=1, margin_right=4, margin_bottom=18,
        below="b", color_cycle=list(BAND_COLORS.values()),
    )

    x_base = np.arange(len(COHORT_KEYS_5), dtype=np.float64)
    band_offs = np.linspace(-0.28, 0.28, len(BAND_ORDER))
    c1_ci, c2_ci = subj_data["c1_ci"], subj_data["c2_ci"]

    # Panel (a)
    for b_idx, band in enumerate(BAND_ORDER):
        ys = [c1_ci[(ds, band)]["mean"] for ds in COHORT_KEYS_5]
        ylo = [c1_ci[(ds, band)]["mean"] - c1_ci[(ds, band)]["ci_low"] for ds in COHORT_KEYS_5]
        yhi = [c1_ci[(ds, band)]["ci_high"] - c1_ci[(ds, band)]["mean"] for ds in COHORT_KEYS_5]
        ax_a.errorbar(
            x_base + band_offs[b_idx], ys, yerr=[ylo, yhi], fmt="o", color=BAND_COLORS[band],
            markersize=3.6, elinewidth=LINEWIDTH_MAIN_PT, capsize=0.0, label=BAND_LABELS[band], zorder=4,
        )
    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5], fontsize=FONT_SIZE_TICK_PT)
    ax_a.set_xlim(-0.5, len(COHORT_KEYS_5) - 0.5)
    ax_a.set_ylim(0.35, 0.76)
    ax_a.set_yticks([0.4, 0.5, 0.6, 0.7])
    ax_a.set_ylabel(r"Concept fidelity (Spearman $\rho$)", fontsize=FONT_SIZE_LABEL_PT)
    ax_a.legend(
        loc="lower left", bbox_to_anchor=(0.0, 1.02), ncol=5, fontsize=FONT_SIZE_TICK_PT,
        frameon=False, handletextpad=0.15, columnspacing=0.8, borderpad=0.0,
    )
    _style_axis_basic(ax_a)

    # Panel (b)
    h2_keys = [*COHORT_KEYS_5, "pooled_external_4"]
    h2_labels = [*[COHORT_LABELS_5[d] for d in COHORT_KEYS_5], "Pooled ext."]
    y_pos = np.arange(len(h2_keys))[::-1].astype(np.float64)
    ax_b.axvline(0.0, color=COLOR_REF_GREY, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    for idx, ds in enumerate(h2_keys):
        r = h2_df.loc[(h2_df["model"] == "specsleep") & (h2_df["dataset"] == ds)].iloc[0]
        dv, lo, hi = float(r["delta_rho"]), float(r["ci_low"]), float(r["ci_high"])
        is_pool = ds == "pooled_external_4"
        ax_b.errorbar(
            dv, y_pos[idx], xerr=[[dv - lo], [hi - dv]], fmt="D" if is_pool else "o",
            color=COLOR_SPECSLEEP, markersize=4.4 if is_pool else 3.8,
            elinewidth=LINEWIDTH_MAIN_PT, capsize=1.8, capthick=LINEWIDTH_AUX_PT, zorder=4,
        )
    ax_b.axhline(0.5, color=SIGNAL_COLORS["aux"], linestyle="-", linewidth=0.4, zorder=0)
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels(h2_labels, fontsize=FONT_SIZE_TICK_PT)
    ax_b.set_xlim(-0.02, 0.27)
    ax_b.set_xticks([0.0, 0.05, 0.10, 0.15, 0.20, 0.25])
    ax_b.set_ylim(-0.55, len(h2_keys) - 0.45)
    ax_b.set_xlabel(r"$\Delta\rho$ ($\mu_\delta -$ expected depth)", fontsize=FONT_SIZE_LABEL_PT)
    _style_axis_basic(ax_b)

    # Panel (c)
    ax_c.axhline(95.0, color=COLOR_REF_GREY, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    for b_idx, band in enumerate(BAND_ORDER):
        ys = [100.0 * c2_ci[(ds, band)]["mean"] for ds in COHORT_KEYS_5]
        ylo = [100.0 * (c2_ci[(ds, band)]["mean"] - c2_ci[(ds, band)]["ci_low"]) for ds in COHORT_KEYS_5]
        yhi = [100.0 * (c2_ci[(ds, band)]["ci_high"] - c2_ci[(ds, band)]["mean"]) for ds in COHORT_KEYS_5]
        ax_c.errorbar(
            x_base + band_offs[b_idx], ys, yerr=[ylo, yhi], fmt="o", color=BAND_COLORS[band],
            markersize=3.4, elinewidth=LINEWIDTH_AUX_PT, capsize=0.0, label=BAND_LABELS[band], zorder=4,
        )
    ax_c.set_xticks(x_base)
    ax_c.set_xticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5], fontsize=FONT_SIZE_TICK_PT)
    ax_c.set_xlim(-0.5, len(COHORT_KEYS_5) - 0.5)
    ax_c.set_ylim(90.0, 96.5)
    ax_c.set_yticks([90, 92, 94, 95, 96])
    ax_c.set_ylabel("95% interval coverage (%)", fontsize=FONT_SIZE_LABEL_PT)
    _style_axis_basic(ax_c)

    # Panel (d): Native 4-row sub-grid for illustrative night remaining bands
    ax_d_host.set_xticks([])
    ax_d_host.set_yticks([])
    for sp_name in ("top", "right", "bottom", "left"):
        ax_d_host.spines[sp_name].set_visible(False)
    ax_d_host.set_facecolor("none")

    df_n = main_bundle.night_df
    n_ep = len(df_n)
    t_h = (np.arange(n_ep, dtype=np.float64) + 0.5) * EPOCH_DURATION_SEC / 3600.0
    t_end_h = n_ep * EPOCH_DURATION_SEC / 3600.0
    cmask = df_n["concept_mask"].astype(bool).to_numpy()
    sub_bands = ("theta", "alpha", "sigma", "beta")
    gap_frac = 0.035
    row_h = (1.0 - 3 * gap_frac) / 4.0
    for r_idx, band in enumerate(sub_bands):
        y0 = 1.0 - (r_idx + 1) * row_h - r_idx * gap_frac
        _plot_concept_band_track(
            ax_d_host.inset_axes([0.0, y0, 1.0, row_h]),
            t_h,
            df_n[f"mu_{band}"].to_numpy(dtype=np.float64),
            df_n[f"sigma_{band}"].to_numpy(dtype=np.float64),
            df_n[f"true_{band}"].to_numpy(dtype=np.float64),
            cmask,
            band=band,
            rho_val=main_bundle.rhos[band],
            t_end_h=t_end_h,
            show_xlabel=(r_idx == len(sub_bands) - 1),
            ylabel=BAND_LABELS[band],
        )

    _apply_panel_labels(
        mp,
        {"a": ax_a, "b": ax_b, "c": ax_c, "d": ax_d_host},
        {
            "a": "Band-wise concept correlation (C1)",
            "b": "Sleep depth fidelity (H2)",
            "c": "Uncertainty interval coverage (C2)",
            "d": "Illustrative night (remaining bands)",
        },
        title_pads={"a": 13.5},
    )
    mp.fig.canvas.draw()
    _save_pair(mp.fig, out_dir, "fig3_concepts")


def plot_fig4_faithfulness(
    h3_df: pd.DataFrame,
    h3_sb_df: pd.DataFrame,
    tradeoff_df: pd.DataFrame,
    main_bundle: NightBundle,
    out_dir: Path,
) -> None:
    """Plot Fig. 4(a-d): (a) H3 oracle, (b) single-band heatmap, (c) trade-off, (d) transition."""
    cns.setup_matplotlib(**CNS_STYLE)
    apply_figure_rcparams()
    mp = cns.multipanel(max_width=182, unit="mm")

    ax_a = mp.panel(
        "a", width=72, height=35, pad_left=8, pad_top=4,
        margin_left=2, margin_top=1, margin_right=6, margin_bottom=24,
        color_cycle=list(BAND_COLORS.values()),
    )
    ax_b = mp.panel(
        "b", width=60, height=35, pad_left=10, pad_top=4,
        margin_left=2, margin_top=1, margin_right=26, margin_bottom=24,
        color_cycle=list(BAND_COLORS.values()),
    )
    ax_c = mp.panel(
        "c", width=72, height=37, pad_left=8, pad_top=5,
        margin_left=2, margin_top=1, margin_right=6, margin_bottom=21,
        below="a", color_cycle=list(BAND_COLORS.values()),
    )
    ax_d_host = mp.panel(
        "d", width=68, height=37, pad_left=10, pad_top=5,
        margin_left=2, margin_top=1, margin_right=4, margin_bottom=21,
        below="b", color_cycle=list(BAND_COLORS.values()),
    )

    # Panel (a)
    y_pos = np.arange(len(COHORT_KEYS_5))[::-1].astype(np.float64)
    ax_a.plot([0.0, 0.0], [-0.55, 4.55], color=COLOR_REF_GREY, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    for m_off, (mkey, mlbl, mcol, mk) in enumerate(
        (
            ("specsleep", "SpecSleep", COLOR_SPECSLEEP, "o"),
            ("specsleep_lr_high", r"SpecSleep-$\lambda_r\!\uparrow$", COLOR_SPECSLEEP_LAM, "s"),
        )
    ):
        dy = 0.14 if m_off == 0 else -0.14
        for idx, ds in enumerate(COHORT_KEYS_5):
            r = h3_df.loc[(h3_df["model"] == mkey) & (h3_df["dataset"] == ds)].iloc[0]
            dv, lo, hi = float(r["oracle_delta"]), float(r["oracle_ci_low"]), float(r["oracle_ci_high"])
            ax_a.errorbar(
                dv, y_pos[idx] + dy, xerr=[[dv - lo], [hi - dv]], fmt=mk, color=mcol,
                markersize=3.8, elinewidth=LINEWIDTH_MAIN_PT, capsize=1.5, capthick=LINEWIDTH_AUX_PT,
                label=mlbl if idx == 0 else None, zorder=4,
            )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5], fontsize=FONT_SIZE_TICK_PT)
    ax_a.set_xlim(-0.17, 0.10)
    ax_a.set_xticks([-0.15, -0.10, -0.05, 0.0, 0.05, 0.10])
    ax_a.set_ylim(-0.55, 5.25)
    ax_a.set_xlabel(r"Oracle intervention $\Delta\kappa_4$", fontsize=FONT_SIZE_LABEL_PT)
    ax_a.legend(
        loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=2, fontsize=FONT_SIZE_TICK_PT,
        frameon=False, handletextpad=0.25, columnspacing=1.0, borderpad=0.1,
    )
    _style_axis_basic(ax_a)

    # Panel (b)
    mat = np.zeros((len(COHORT_KEYS_5), len(BAND_ORDER)), dtype=np.float64)
    sig_mat = np.zeros_like(mat, dtype=bool)
    for i, ds in enumerate(COHORT_KEYS_5):
        for j, band in enumerate(BAND_ORDER):
            r = h3_sb_df.loc[
                (h3_sb_df["model"] == "specsleep")
                & (h3_sb_df["dataset"] == ds)
                & (h3_sb_df["band"] == band)
            ].iloc[0]
            mat[i, j] = float(r["delta_vs_full"])
            sig_mat[i, j] = (float(r["ci_low"]) > 0.0) or (float(r["ci_high"]) < 0.0)
    vmax = 0.035
    im = ax_b.imshow(mat, cmap=get_diverging_cmap(), norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            ax_b.text(
                j, i, f"{v:+.3f}", ha="center", va="center", fontsize=FONT_SIZE_TICK_PT,
                fontweight="bold" if sig_mat[i, j] else "normal",
                color=SIGNAL_COLORS["white"] if abs(v) >= 0.022 else SIGNAL_COLORS["text"],
            )
    ax_b.set_xticks(range(len(BAND_ORDER)))
    ax_b.set_xticklabels([BAND_LABELS[b] for b in BAND_ORDER], fontsize=FONT_SIZE_LABEL_PT)
    ax_b.set_yticks(range(len(COHORT_KEYS_5)))
    ax_b.set_yticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5], fontsize=FONT_SIZE_TICK_PT)
    ax_b.set_xlabel("Intervened EEG band", fontsize=FONT_SIZE_LABEL_PT)
    for sp_name in ("top", "right", "left", "bottom"):
        ax_b.spines[sp_name].set_visible(True)
        ax_b.spines[sp_name].set_linewidth(LINEWIDTH_AUX_PT)
        ax_b.spines[sp_name].set_color(SIGNAL_COLORS["text"])
    ax_b.tick_params(axis="both", which="major", labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.0, pad=1.8)
    cb = mp.fig.colorbar(im, cax=ax_b.inset_axes([1.04, 0.0, 0.04, 1.0]))
    cb.set_ticks([-0.03, 0.0, 0.03])
    cb.set_ticklabels([r"$-0.03$", "0", r"$+0.03$"])
    cb.ax.tick_params(labelsize=FONT_SIZE_TICK_PT, width=LINEWIDTH_AUX_PT, length=2.0, pad=1.5)
    cb.outline.set_linewidth(LINEWIDTH_AUX_PT)
    cb.set_label(r"$\Delta\kappa_4$", fontsize=FONT_SIZE_TICK_PT, labelpad=1.5)

    # Panel (c): Residual-faithfulness trade-off
    dev_order = [
        ("no_residual", "No-residual", COLOR_BASELINE, "^", (-6.0, 0.5, "right")),
        ("specsleep_lr_high", r"SpecSleep-$\lambda_r\!\uparrow$", COLOR_SPECSLEEP_LAM, "s", (-7.0, 4.0, "right")),
        ("specsleep", "SpecSleep", COLOR_SPECSLEEP, "o", (7.0, 5.0, "left")),
        ("free_residual", "Free-residual", COLOR_REF_GREY, "v", (6.0, 5.0, "left")),
    ]
    dev_df = tradeoff_df.loc[tradeoff_df["dataset"] == "cinc2018_dev_oof"].set_index("model")
    present_dev = [item for item in dev_order if item[0] in dev_df.index]
    xs_dev = [float(dev_df.loc[k, "kappa4_no_res"]) for k, *_ in present_dev]
    ys_dev = [float(dev_df.loc[k, "kappa4_oracle"]) for k, *_ in present_dev]
    if "specsleep" in dev_df.index:
        k4_full_dev = float(dev_df.loc["specsleep", "kappa4_full"])
    elif not dev_df.empty:
        k4_full_dev = float(dev_df["kappa4_full"].max())
    else:
        k4_full_dev = 0.556
    ax_c.axhline(k4_full_dev, color=COLOR_REF_GREY, linestyle="--", linewidth=LINEWIDTH_AUX_PT, zorder=1)
    ax_c.text(0.02, k4_full_dev - 0.008, f"Full dev $\\kappa_4$ ({k4_full_dev:.3f})", fontsize=FONT_SIZE_TICK_PT, color=COLOR_BASELINE, ha="left", va="top")
    if xs_dev:
        ax_c.plot(xs_dev, ys_dev, color=COLOR_BASELINE, linewidth=LINEWIDTH_MAIN_PT, linestyle="-", zorder=2)
    for (mkey, mlbl, mcol, mk, (dx, dy, ha)), xv, yv in zip(present_dev, xs_dev, ys_dev, strict=True):
        ax_c.scatter(
            xv, yv, s=26.0 if mkey == "specsleep" else 20.0, marker=mk, color=mcol,
            edgecolors=SIGNAL_COLORS["text"] if mkey == "free_residual" else mcol, linewidths=0.5, zorder=5,
        )
        ax_c.annotate(
            mlbl, xy=(xv, yv), xytext=(dx, dy), textcoords="offset points",
            fontsize=FONT_SIZE_TICK_PT, color=SIGNAL_COLORS["text"], ha=ha, va="center",
        )
    ext_keys = ("hmc", "isruc", "cap", "ucddb")
    for mkey, mcol, mk, mlbl in (
        ("specsleep", COLOR_SPECSLEEP, "o", "SpecSleep (4 ext.)"),
        ("specsleep_lr_high", COLOR_SPECSLEEP_LAM, "s", r"SpecSleep-$\lambda_r\!\uparrow$ (4 ext.)"),
    ):
        sub = tradeoff_df.loc[(tradeoff_df["model"] == mkey) & (tradeoff_df["dataset"].isin(ext_keys))]
        ax_c.scatter(
            sub["kappa4_no_res"], sub["kappa4_oracle"], s=11.0, marker=mk,
            facecolors=SIGNAL_COLORS["white"], edgecolors=mcol, linewidths=0.75, label=mlbl, zorder=4,
        )
    ax_c.set_xlim(-0.02, 0.62)
    ax_c.set_ylim(0.39, 0.635)
    ax_c.set_xticks([0.0, 0.15, 0.30, 0.45, 0.60])
    ax_c.set_yticks([0.40, 0.45, 0.50, 0.55, 0.60])
    ax_c.set_xlabel(r"$\kappa_4$ with residual ablated ($r'=0$)", fontsize=FONT_SIZE_LABEL_PT)
    ax_c.set_ylabel(r"$\kappa_4$ under oracle intervention", fontsize=FONT_SIZE_LABEL_PT)
    ax_c.legend(loc="lower left", fontsize=FONT_SIZE_TICK_PT, frameon=False, handletextpad=0.25, borderpad=0.2)
    _style_axis_basic(ax_c)

    # Panel (d): Illustrative N2->N3 transition
    ax_d_host.set_xticks([])
    ax_d_host.set_yticks([])
    for sp_name in ("top", "right", "bottom", "left"):
        ax_d_host.spines[sp_name].set_visible(False)
    ax_d_host.set_facecolor("none")

    ep_tr, _, lo, hi = select_longest_n3_transition(main_bundle)
    t_start_h = lo * EPOCH_DURATION_SEC / 3600.0
    t_end_h = hi * EPOCH_DURATION_SEC / 3600.0
    t_tr_h = ep_tr * EPOCH_DURATION_SEC / 3600.0
    t_edges_h = np.arange(lo, hi + 1, dtype=np.float64) * EPOCH_DURATION_SEC / 3600.0
    y_true5 = main_bundle.night_df["y_true5"].to_numpy(dtype=np.int64)[lo:hi]
    p_model = main_bundle.pred["probs5"][lo:hi]
    p_oracle = main_bundle.pred["probs5_oracle"][lo:hi]
    stack_order = (3, 2, 1, 4, 0)
    stack_colors = [STAGE_COLORS[STAGE5_ORDER[k]] for k in stack_order]

    leg_h, h_hyp, gap_d, h_m, h_o = 3.5 / 37.0, 4.0 / 37.0, 1.5 / 37.0, 13.25 / 37.0, 13.25 / 37.0
    y_hyp = 1.0 - leg_h - h_hyp
    y_m = y_hyp - gap_d - h_m
    y_o = y_m - gap_d - h_o

    ax_hyp = ax_d_host.inset_axes([0.0, y_hyp, 1.0, h_hyp])
    _plot_hypnogram_strip(ax_hyp, y_true5, t_start_h, t_end_h, label="Expert")
    ax_hyp.axvline(t_tr_h, color=SIGNAL_COLORS["text"], linestyle="--", linewidth=LINEWIDTH_AUX_PT)
    ax_hyp.set_xticks([])
    st_handles = [
        Patch(
            facecolor=STAGE_COLORS[s],
            edgecolor=STAGE_W_BORDER if s == "W" else "none",
            linewidth=LINEWIDTH_AUX_PT,
            label="R" if s == "REM" else s,
        )
        for s in STAGE5_ORDER
    ]
    ax_hyp.legend(
        handles=st_handles, loc="lower right", bbox_to_anchor=(1.0, 1.08), ncol=5, frameon=False,
        fontsize=FONT_SIZE_TICK_PT, handlelength=0.95, handleheight=0.75, handletextpad=0.3, columnspacing=0.75, borderpad=0.0,
    )
    ticks = np.round(np.linspace(t_start_h, t_end_h, 6), 2)
    for row_idx, (y0, h_r, probs, lbl) in enumerate(((y_m, h_m, p_model, "Model"), (y_o, h_o, p_oracle, "Oracle"))):
        ax_s = ax_d_host.inset_axes([0.0, y0, 1.0, h_r])
        ys = [np.append(probs[:, k], probs[-1, k]) for k in stack_order]
        ax_s.stackplot(t_edges_h, *ys, colors=stack_colors, step="post", linewidth=0.0)
        ax_s.axvline(t_tr_h, color=SIGNAL_COLORS["text"], linestyle="--", linewidth=LINEWIDTH_AUX_PT)
        _style_axis_basic(ax_s)
        ax_s.set_xlim(t_start_h, t_end_h)
        ax_s.set_ylim(0.0, 1.0)
        ax_s.set_yticks([0.0, 1.0])
        ax_s.set_ylabel(lbl, fontsize=FONT_SIZE_TICK_PT, labelpad=1.5)
        ax_s.set_xticks(ticks)
        if row_idx == 0:
            ax_s.set_xticklabels([])
        else:
            ax_s.set_xticklabels([f"{v:.1f}" for v in ticks], fontsize=FONT_SIZE_TICK_PT)
            ax_s.set_xlabel("Time (h)", fontsize=FONT_SIZE_LABEL_PT, labelpad=1.2)

    _apply_panel_labels(
        mp,
        {"a": ax_a, "b": ax_b, "c": ax_c, "d": ax_d_host},
        {
            "a": "Concept intervention (H3)",
            "b": "Single-band oracle (SpecSleep)",
            "c": "Residual-faithfulness trade-off",
            "d": "Illustrative N2 to N3 transition",
        },
    )
    mp.fig.canvas.draw()
    _save_pair(mp.fig, out_dir, "fig4_faithfulness")


def plot_fig_s1_burden(r1_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Supplementary Fig. S1: paired delta kappa4 by ectopic-burden group."""
    cns.setup_matplotlib(**CNS_STYLE)
    apply_figure_rcparams()
    cohorts = [*COHORT_KEYS_5, "pooled_external_4"]
    labels = [*[COHORT_LABELS_5[d] for d in COHORT_KEYS_5], "Pooled ext."]
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.0), dpi=EXPORT_DPI, sharey=True)
    sub = r1_df.loc[r1_df["model"] == "specsleep"]
    groups = ("low", "mid", "high")
    x = np.arange(3, dtype=float)

    for ax, dk, lbl in zip(axes.flat, cohorts, labels, strict=True):
        ax.axhline(0.0, color=SIGNAL_COLORS["text"], lw=LINEWIDTH_AUX_PT, ls="--")
        for gi, grp in enumerate(groups):
            r = sub.loc[(sub["dataset"] == dk) & (sub["burden_group"] == grp)]
            if r.empty or pd.isna(r.iloc[0]["delta_kappa4"]):
                continue
            row = r.iloc[0]
            dv = float(row["delta_kappa4"])
            lo = float(row["ci_low"]) if pd.notna(row["ci_low"]) else dv
            hi = float(row["ci_high"]) if pd.notna(row["ci_high"]) else dv
            ax.errorbar(
                x[gi], dv, yerr=[[max(0.0, dv - lo)], [max(0.0, hi - dv)]],
                fmt="o", color=COLOR_SPECSLEEP, ms=3.8, capsize=1.8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["Low\n(<1%)", "Mid\n(1-5%)", "High\n(>=5%)"])
        ax.set_title(lbl, fontsize=7.0)
        _style_axis_basic(ax)
    axes[0, 0].set_ylabel(r"$\Delta\kappa_4$ (SpecSleep $-$ CNN-BiGRU+EDR)")
    axes[1, 0].set_ylabel(r"$\Delta\kappa_4$ (SpecSleep $-$ CNN-BiGRU+EDR)")
    fig.tight_layout()
    _save_pair(fig, out_dir, "figS1_burden")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate all SpecSleep paper figures and Fig. 1 data panels.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--ablation-oof-dir", type=Path, default=None)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args(argv)

    paths = resolve_data_paths(
        data_root=args.data_dir,
        output_dir=args.output_dir,
        checkpoint_dir=args.checkpoint_dir,
    )
    metrics_dir = paths.output_dir / "metrics"
    preds_dir = paths.output_dir / "predictions_protocol2"
    figs_dir = paths.output_dir / "paper_figures"
    ablation_oof_dir = args.ablation_oof_dir
    if ablation_oof_dir is None and (paths.checkpoint_dir / "ablation_oof").is_dir():
        ablation_oof_dir = paths.checkpoint_dir / "ablation_oof"

    print("[figures] Computing verified per-subject arrays (Fig. 2c/d, Fig. 3a/c)...")
    subj_data = compute_subject_level_figure_data(
        predictions_dir=preds_dir,
        interim_dir=paths.interim_dir,
        eval_concepts_dir=paths.eval_concepts_dir,
        metrics_dir=metrics_dir,
        repo_root=REPO_ROOT,
    )

    print("[figures] Selecting illustrative CinC test nights and computing IG + oracle probs5...")
    selected = select_illustrative_nights(
        predictions_dir=preds_dir, interim_dir=paths.interim_dir, repo_root=REPO_ROOT
    )
    print(
        f"[figures] Selected illustrative nights: "
        f"low={selected['low']['record_id']} (kappa4={selected['low']['kappa4_seed0']:.3f}), "
        f"high={selected['high']['record_id']} (kappa4={selected['high']['kappa4_seed0']:.3f})"
    )
    bundles = build_illustrative_bundles(
        selected=selected,
        processed_dir=paths.processed_dir,
        interim_dir=paths.interim_dir,
        eval_concepts_dir=paths.eval_concepts_dir,
        checkpoint_dir=paths.checkpoint_dir,
        predictions_dir=preds_dir,
        repo_root=REPO_ROOT,
        device=resolve_device(args.device),
    )

    fig1_panels = plot_fig1_panels(
        main_bundle=bundles["high"],
        low_bundle=bundles["low"],
        interim_dir=paths.interim_dir,
        raw_dir=paths.raw_dir,
        out_dir=figs_dir / "fig1_panels",
    )
    print(f"[figures] Wrote {len(fig1_panels)} Fig. 1(a, c) data panels to {figs_dir / 'fig1_panels'}")

    p2_df = pd.read_csv(metrics_dir / "protocol2_metrics.csv")
    h1_df = pd.read_csv(metrics_dir / "hypotheses_h1.csv")
    comp_path = metrics_dir / "comparators_metrics.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.is_file() else None
    plot_fig2_staging(p2_df, h1_df, comp_df, subj_data, figs_dir)
    print(f"[figures] Wrote {figs_dir / 'fig2_staging.pdf'}")

    h2_path = metrics_dir / "hypotheses_h2.csv"
    if h2_path.is_file():
        plot_fig3_concepts(pd.read_csv(h2_path), subj_data, bundles["high"], figs_dir)
        print(f"[figures] Wrote {figs_dir / 'fig3_concepts.pdf'}")

    h3_path = metrics_dir / "hypotheses_h3.csv"
    h3_sb_path = metrics_dir / "hypotheses_h3_single_band.csv"
    if h3_path.is_file() and h3_sb_path.is_file():
        h3_df = pd.read_csv(h3_path)
        abl_path = metrics_dir / "ablations_dev.csv"
        abl_df = pd.read_csv(abl_path) if abl_path.is_file() else None
        tradeoff_df = compute_residual_tradeoff_df(
            h3_df, ablation_oof_dir=ablation_oof_dir, ablations_df=abl_df
        )
        plot_fig4_faithfulness(h3_df, pd.read_csv(h3_sb_path), tradeoff_df, bundles["high"], figs_dir)
        print(f"[figures] Wrote {figs_dir / 'fig4_faithfulness.pdf'}")

    r1_path = metrics_dir / "subgroup_burden.csv"
    if r1_path.is_file():
        plot_fig_s1_burden(pd.read_csv(r1_path), figs_dir)
        print(f"[figures] Wrote {figs_dir / 'figS1_burden.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
