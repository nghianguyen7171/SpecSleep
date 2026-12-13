#!/usr/bin/env python3
"""Generate publication figures (Figs. 2-4 and Supplementary Fig. S1) as vector PDF and 300 dpi PNG."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import cnsplots as cns  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specsleep.utils.palette import (  # noqa: E402
    BAND_COLORS,
    BAND_LABELS,
    BAND_ORDER,
    EXPORT_DPI,
    FONT_SIZE_LABEL_PT,
    FONT_SIZE_TICK_PT,
    LINEWIDTH_AUX_PT,
    LINEWIDTH_MAIN_PT,
    SIGNAL_COLORS,
    STAGE_COLORS,
    apply_figure_rcparams,
    get_diverging_cmap,
)
from specsleep.utils.paths import resolve_data_paths  # noqa: E402

COHORT_KEYS_5: tuple[str, ...] = ("cinc2018_test", "hmc", "isruc", "cap", "ucddb")
COHORT_SHORT_5: dict[str, str] = {
    "cinc2018_test": "CinC\ntest",
    "hmc": "HMC",
    "isruc": "ISRUC",
    "cap": "CAP",
    "ucddb": "UCDDB",
}
COHORT_LABELS_5: dict[str, str] = {
    "cinc2018_test": "CinC test",
    "hmc": "HMC",
    "isruc": "ISRUC",
    "cap": "CAP",
    "ucddb": "UCDDB",
}

COLOR_SPECSLEEP = BAND_COLORS["delta"]
COLOR_SPECSLEEP_LAM = BAND_COLORS["alpha"]
COLOR_BASELINE = STAGE_COLORS["N3"]
COLOR_COMP = STAGE_COLORS["N2"]

CNS_STYLE: dict[str, Any] = {
    "title_fontsize": FONT_SIZE_LABEL_PT,
    "legend_fontsize": FONT_SIZE_TICK_PT,
    "axes_linewidth": LINEWIDTH_AUX_PT,
}


def _save_pair(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.pdf", dpi=EXPORT_DPI, bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=EXPORT_DPI, bbox_inches="tight")
    plt.close(fig)


def plot_fig2_staging(
    p2_df: pd.DataFrame, h1_df: pd.DataFrame, comp_df: pd.DataFrame | None, out_dir: Path
) -> None:
    """Plot Fig. 2(a, b): 4-class kappa across cohorts and paired difference H1."""
    cns.setup_matplotlib(**CNS_STYLE)
    apply_figure_rcparams()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 2.75), dpi=EXPORT_DPI)

    x_base = np.arange(len(COHORT_KEYS_5), dtype=float)
    plot_models: list[tuple[str, pd.DataFrame, str, str, str, float]] = [
        ("specsleep", p2_df, "SpecSleep", COLOR_SPECSLEEP, "o", -0.22),
        ("specsleep_lr_high", p2_df, r"SpecSleep-$\lambda_r\uparrow$", COLOR_SPECSLEEP_LAM, "s", -0.11),
        ("cnn_bigru_edr", p2_df, "CNN-BiGRU+EDR", COLOR_BASELINE, "D", 0.0),
    ]
    if comp_df is not None:
        for i, (mk, ml, mrk) in enumerate(
            (
                ("sl_ae", "SL-AE", "o"),
                ("cnn_bigru", "CNN-BiGRU", "^"),
                ("cnn_bigru_clean", "CNN-BiGRU-clean", "v"),
                ("ihr_cnn", "IHR-CNN", "s"),
                ("ecg_cpc", "ECG-CPC", "P"),
                ("hrv_lgbm", "HRV-LGBM", "X"),
            )
        ):
            plot_models.append((mk, comp_df, ml, COLOR_COMP, mrk, 0.08 + 0.045 * i))

    for mk, df_src, lbl, col, mrk, dx in plot_models:
        sub = df_src.loc[df_src["model"] == mk]
        if sub.empty:
            continue
        ys, lo, hi = [], [], []
        for ds in COHORT_KEYS_5:
            r = sub.loc[sub["dataset"] == ds].iloc[0]
            mv = float(r["kappa4_mean"])
            ys.append(mv)
            lo.append(mv - float(r["kappa4_ci_low"]))
            hi.append(float(r["kappa4_ci_high"]) - mv)
        fc = SIGNAL_COLORS["white"] if mk == "sl_ae" else col
        ax_a.errorbar(
            x_base + dx,
            ys,
            yerr=[lo, hi],
            fmt=mrk,
            color=col,
            mfc=fc,
            mec=col,
            ms=3.4 if mk == "specsleep" else 2.8,
            lw=LINEWIDTH_AUX_PT,
            capsize=1.3,
            label=lbl,
        )
    ax_a.set_xticks(x_base)
    ax_a.set_xticklabels([COHORT_SHORT_5[d] for d in COHORT_KEYS_5])
    ax_a.set_ylabel(r"Four-class $\kappa_4$")
    ax_a.set_title("a", loc="left", fontsize=9, fontweight="bold")
    ax_a.legend(ncol=3, fontsize=5.5, loc="lower left")

    y_pos = np.arange(len(COHORT_KEYS_5), dtype=float)
    ax_b.axvline(0.0, color=SIGNAL_COLORS["text"], lw=LINEWIDTH_AUX_PT, ls="--")
    ax_b.axvline(-0.03, color=COLOR_COMP, lw=LINEWIDTH_AUX_PT, ls=":")
    for i, ds in enumerate(COHORT_KEYS_5):
        r = h1_df.loc[(h1_df["model"] == "specsleep") & (h1_df["dataset"] == ds)].iloc[0]
        dv, lo_v, hi_v = float(r["delta_kappa4"]), float(r["ci_low"]), float(r["ci_high"])
        ax_b.errorbar(
            dv,
            y_pos[i],
            xerr=[[dv - lo_v], [hi_v - dv]],
            fmt="o",
            color=COLOR_SPECSLEEP,
            ms=4.0,
            lw=LINEWIDTH_MAIN_PT,
            capsize=1.8,
        )
    ax_b.set_yticks(y_pos)
    ax_b.set_yticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5])
    ax_b.invert_yaxis()
    ax_b.set_xlabel(r"$\Delta\kappa_4$ (SpecSleep $-$ CNN-BiGRU+EDR)")
    ax_b.set_title("b", loc="left", fontsize=9, fontweight="bold")

    fig.tight_layout()
    _save_pair(fig, out_dir, "fig2_staging")


def plot_fig3_concepts(c1_df: pd.DataFrame, h2_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Fig. 3(a, b, c): 5-band concept fidelity (C1), H2 depth gain, and 95% coverage (C2)."""
    cns.setup_matplotlib(**CNS_STYLE)
    apply_figure_rcparams()
    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(7.16, 2.55), dpi=EXPORT_DPI)

    x = np.arange(len(COHORT_KEYS_5), dtype=float)
    w = 0.14
    sub_c1 = c1_df.loc[c1_df["model"] == "specsleep"]
    for b_i, bname in enumerate(BAND_ORDER):
        vals_c1, vals_c2 = [], []
        for ds in COHORT_KEYS_5:
            r = sub_c1.loc[(sub_c1["dataset"] == ds) & (sub_c1["band"] == bname)].iloc[0]
            vals_c1.append(float(r["c1_rho_mean"]))
            vals_c2.append(100.0 * float(r["c2_cov_95"]))
        off = (b_i - 2.0) * w
        ax_a.bar(x + off, vals_c1, width=w * 0.9, color=BAND_COLORS[bname], label=BAND_LABELS[bname])
        ax_c.plot(x, vals_c2, marker="o", ms=3.0, lw=LINEWIDTH_MAIN_PT, color=BAND_COLORS[bname], label=BAND_LABELS[bname])

    ax_a.set_xticks(x)
    ax_a.set_xticklabels([COHORT_SHORT_5[d] for d in COHORT_KEYS_5])
    ax_a.set_ylabel(r"Spearman $\rho$ (C1)")
    ax_a.set_title("a", loc="left", fontsize=9, fontweight="bold")
    ax_a.legend(ncol=5, fontsize=5.5, loc="upper right")

    h2_order = [*COHORT_KEYS_5, "pooled_external_4"]
    h2_labels = [*[COHORT_LABELS_5[d] for d in COHORT_KEYS_5], "Pooled ext."]
    y_h2 = np.arange(len(h2_order), dtype=float)
    ax_b.axvline(0.0, color=SIGNAL_COLORS["text"], lw=LINEWIDTH_AUX_PT, ls="--")
    for i, dk in enumerate(h2_order):
        r = h2_df.loc[(h2_df["model"] == "specsleep") & (h2_df["dataset"] == dk)].iloc[0]
        dv, lo_v, hi_v = float(r["delta_rho"]), float(r["ci_low"]), float(r["ci_high"])
        mrk = "D" if dk == "pooled_external_4" else "o"
        ax_b.errorbar(dv, y_h2[i], xerr=[[dv - lo_v], [hi_v - dv]], fmt=mrk, color=COLOR_SPECSLEEP, ms=3.8, capsize=1.6)
    ax_b.set_yticks(y_h2)
    ax_b.set_yticklabels(h2_labels)
    ax_b.invert_yaxis()
    ax_b.set_xlabel(r"$\Delta\rho$ vs baseline depth (H2)")
    ax_b.set_title("b", loc="left", fontsize=9, fontweight="bold")

    ax_c.axhline(95.0, color=SIGNAL_COLORS["text"], lw=LINEWIDTH_AUX_PT, ls="--")
    ax_c.set_xticks(x)
    ax_c.set_xticklabels([COHORT_SHORT_5[d] for d in COHORT_KEYS_5])
    ax_c.set_ylim(85.0, 100.0)
    ax_c.set_ylabel("95% interval coverage (%)")
    ax_c.set_title("c", loc="left", fontsize=9, fontweight="bold")

    fig.tight_layout()
    _save_pair(fig, out_dir, "fig3_concepts")


def plot_fig4_faithfulness(h3_df: pd.DataFrame, h3_sb_df: pd.DataFrame, out_dir: Path) -> None:
    """Plot Fig. 4(a, b): 5-band oracle intervention (H3) and single-band intervention heatmap."""
    cns.setup_matplotlib(**CNS_STYLE)
    apply_figure_rcparams()
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(7.16, 2.65), dpi=EXPORT_DPI)

    y_pos = np.arange(len(COHORT_KEYS_5), dtype=float)
    ax_a.axvline(0.0, color=SIGNAL_COLORS["text"], lw=LINEWIDTH_AUX_PT, ls="--")
    for mk, lbl, col, mrk, dy in (
        ("specsleep", "SpecSleep", COLOR_SPECSLEEP, "o", -0.14),
        ("specsleep_lr_high", r"SpecSleep-$\lambda_r\uparrow$", COLOR_SPECSLEEP_LAM, "s", 0.14),
    ):
        for i, ds in enumerate(COHORT_KEYS_5):
            r = h3_df.loc[(h3_df["model"] == mk) & (h3_df["dataset"] == ds)].iloc[0]
            dv, lo_v, hi_v = float(r["oracle_delta"]), float(r["oracle_ci_low"]), float(r["oracle_ci_high"])
            ax_a.errorbar(
                dv,
                y_pos[i] + dy,
                xerr=[[dv - lo_v], [hi_v - dv]],
                fmt=mrk,
                color=col,
                ms=3.6,
                capsize=1.5,
                label=lbl if i == 0 else None,
            )
    ax_a.set_yticks(y_pos)
    ax_a.set_yticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5])
    ax_a.invert_yaxis()
    ax_a.set_xlabel(r"Oracle intervention $\Delta\kappa_4$ (H3)")
    ax_a.set_title("a", loc="left", fontsize=9, fontweight="bold")
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, 1.15), ncol=2, fontsize=6.0)

    mat = np.zeros((len(COHORT_KEYS_5), len(BAND_ORDER)), dtype=float)
    sub_sb = h3_sb_df.loc[h3_sb_df["model"] == "specsleep"]
    for i, ds in enumerate(COHORT_KEYS_5):
        for j, bname in enumerate(BAND_ORDER):
            r = sub_sb.loc[(sub_sb["dataset"] == ds) & (sub_sb["band"] == bname)].iloc[0]
            mat[i, j] = float(r["delta_vs_full"])
    vmax = max(float(np.max(np.abs(mat))), 0.02)
    im = ax_b.imshow(mat, cmap=get_diverging_cmap(), norm=TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax), aspect="auto")
    for i in range(len(COHORT_KEYS_5)):
        for j in range(len(BAND_ORDER)):
            ax_b.text(j, i, f"{mat[i, j]:+.3f}", ha="center", va="center", fontsize=5.8)
    ax_b.set_xticks(np.arange(len(BAND_ORDER)))
    ax_b.set_xticklabels([BAND_LABELS[b] for b in BAND_ORDER])
    ax_b.set_yticks(np.arange(len(COHORT_KEYS_5)))
    ax_b.set_yticklabels([COHORT_LABELS_5[d] for d in COHORT_KEYS_5])
    ax_b.set_title("b", loc="left", fontsize=9, fontweight="bold")
    fig.colorbar(im, ax=ax_b, fraction=0.046, pad=0.04, label=r"$\Delta\kappa_4$")

    fig.tight_layout()
    _save_pair(fig, out_dir, "fig4_faithfulness")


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
                x[gi],
                dv,
                yerr=[[max(0.0, dv - lo)], [max(0.0, hi - dv)]],
                fmt="o",
                color=COLOR_SPECSLEEP,
                ms=3.8,
                capsize=1.8,
            )
        ax.set_xticks(x)
        ax.set_xticklabels(["Low\n(<1%)", "Mid\n(1-5%)", "High\n(>=5%)"])
        ax.set_title(lbl, fontsize=7.0)
    axes[0, 0].set_ylabel(r"$\Delta\kappa_4$ (SpecSleep $-$ baseline)")
    axes[1, 0].set_ylabel(r"$\Delta\kappa_4$ (SpecSleep $-$ baseline)")
    _ = Line2D([0], [0])
    fig.tight_layout()
    _save_pair(fig, out_dir, "figS1_burden")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate SpecSleep paper figures.")
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)

    paths = resolve_data_paths(output_dir=args.output_dir)
    metrics_dir = paths.output_dir / "metrics"
    figs_dir = paths.output_dir / "paper_figures"

    p2_df = pd.read_csv(metrics_dir / "protocol2_metrics.csv")
    h1_df = pd.read_csv(metrics_dir / "hypotheses_h1.csv")
    comp_path = metrics_dir / "comparators_metrics.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.is_file() else None
    plot_fig2_staging(p2_df, h1_df, comp_df, figs_dir)
    print(f"[figures] Wrote {figs_dir / 'fig2_staging.pdf'}")

    c1_path, h2_path = metrics_dir / "concepts_c1_c2.csv", metrics_dir / "hypotheses_h2.csv"
    if c1_path.is_file() and h2_path.is_file():
        plot_fig3_concepts(pd.read_csv(c1_path), pd.read_csv(h2_path), figs_dir)
        print(f"[figures] Wrote {figs_dir / 'fig3_concepts.pdf'}")

    h3_path = metrics_dir / "hypotheses_h3.csv"
    h3_sb_path = metrics_dir / "hypotheses_h3_single_band.csv"
    if h3_path.is_file() and h3_sb_path.is_file():
        plot_fig4_faithfulness(pd.read_csv(h3_path), pd.read_csv(h3_sb_path), figs_dir)
        print(f"[figures] Wrote {figs_dir / 'fig4_faithfulness.pdf'}")

    r1_path = metrics_dir / "subgroup_burden.csv"
    if r1_path.is_file():
        plot_fig_s1_burden(pd.read_csv(r1_path), figs_dir)
        print(f"[figures] Wrote {figs_dir / 'figS1_burden.pdf'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
