#!/usr/bin/env python3
"""Generate publication tables (Tables I-IV and Supplementary Table S1) in CSV and LaTeX."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specsleep.data.splits import load_cinc_split, load_external_cohorts  # noqa: E402
from specsleep.utils.paths import resolve_data_paths  # noqa: E402

COHORT_KEYS_5: tuple[str, ...] = ("cinc2018_test", "hmc", "isruc", "cap", "ucddb")
COHORT_LABELS_5: dict[str, str] = {
    "cinc2018_test": "CinC test",
    "hmc": "HMC",
    "isruc": "ISRUC",
    "cap": "CAP",
    "ucddb": "UCDDB",
}

MODEL_TABLE_DEFS: tuple[dict[str, str], ...] = (
    {"src": "p2", "key": "specsleep", "csv": "SpecSleep", "tex": "SpecSleep", "proto": "Protocol 2"},
    {
        "src": "p2",
        "key": "specsleep_lr_high",
        "csv": "SpecSleep-λr↑",
        "tex": r"SpecSleep-$\lambda_r\uparrow$",
        "proto": "Protocol 2",
    },
    {
        "src": "p2",
        "key": "cnn_bigru_edr",
        "csv": "CNN-BiGRU+EDR",
        "tex": "CNN-BiGRU+EDR",
        "proto": "Protocol 2",
    },
    {"src": "p1", "key": "sl_ae", "csv": "SL-AE", "tex": r"SL-AE$^\dagger$", "proto": "Protocol 1"},
    {
        "src": "p1",
        "key": "cnn_bigru",
        "csv": "CNN-BiGRU",
        "tex": r"CNN-BiGRU$^\dagger$",
        "proto": "Protocol 1",
    },
    {
        "src": "p1",
        "key": "cnn_bigru_clean",
        "csv": "CNN-BiGRU-clean",
        "tex": r"CNN-BiGRU-cl.$^\dagger$",
        "proto": "Protocol 1",
    },
    {
        "src": "p1",
        "key": "ihr_cnn",
        "csv": "IHR-CNN",
        "tex": r"IHR-CNN$^\dagger$",
        "proto": "Protocol 1",
    },
    {
        "src": "p1",
        "key": "ecg_cpc",
        "csv": "ECG-CPC",
        "tex": r"ECG-CPC$^\dagger$",
        "proto": "Protocol 1",
    },
    {
        "src": "p1",
        "key": "hrv_lgbm",
        "csv": "HRV-LGBM",
        "tex": r"HRV-LGBM$^\dagger$",
        "proto": "Protocol 1",
    },
)

ABLATION_DISPLAY_MAP: dict[str, tuple[str, str]] = {
    "specsleep_lr_high": ("SpecSleep-λr↑ (ref, s0-2)", r"SpecSleep-$\lambda_r\uparrow$ (ref)"),
    "no_eeg": ("No-EEG (A1)", "No-EEG (A1)"),
    "no_edr": ("No-EDR (A2)", "No-EDR (A2)"),
    "no_residual": ("No-residual (A3)", "No-residual (A3)"),
    "free_residual": ("Free-residual (A4)", "Free-residual (A4)"),
    "delta_only": ("Delta-only (A5)", "Delta-only (A5)"),
    "mse": ("MSE (A6)", "MSE (A6)"),
}


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_table_1_cohorts(interim_dir: Path, out_dir: Path) -> None:
    """Build Table I (tab_cohorts.csv and .tex) from interim labels and metadata."""
    sp = load_cinc_split(repo_root=REPO_ROOT)
    ext = load_external_cohorts(repo_root=REPO_ROOT)
    cohort_defs = [
        ("CinC dev", "cinc2018", "Development", sp.loc[sp["split"] == "dev"]),
        ("CinC test", "cinc2018", "Internal test", sp.loc[sp["split"] == "test"]),
        ("HMC", "hmc", "External", ext.loc[ext["dataset"] == "hmc"]),
        ("ISRUC", "isruc", "External", ext.loc[ext["dataset"] == "isruc"]),
        ("CAP", "cap", "External", ext.loc[ext["dataset"] == "cap"]),
        ("UCDDB", "ucddb", "External", ext.loc[ext["dataset"] == "ucddb"]),
    ]
    stats: dict[str, dict[str, Any]] = {}
    for cname, ds, role, df in cohort_defs:
        rids = df["record_id"].astype(str).tolist()
        durs: list[float] = []
        s5_counts: Counter[int] = Counter()
        for rid in rids:
            meta = json.loads((interim_dir / ds / rid / "meta.json").read_text(encoding="utf-8"))
            durs.append(float(meta["duration_h"]))
            lbl = pd.read_csv(interim_dir / ds / rid / "labels.csv")
            m = lbl["in_metric"].astype(bool)
            for s in lbl.loc[m, "stage5"].to_numpy():
                s5_counts[int(s)] += 1
        dur_med = float(np.median(durs))
        dur_q25, dur_q75 = np.percentile(durs, [25.0, 75.0])
        tot = sum(s5_counts.values())
        s5_pct = {k: 100.0 * s5_counts[k] / tot for k in range(5)}
        bur = df["burden_pct"].to_numpy(dtype=float)
        bur_med = float(np.median(bur))
        bur_q25, bur_q75 = np.percentile(bur, [25.0, 75.0])
        grp = df["burden_group"].value_counts().to_dict()
        stats[cname] = {
            "role": role,
            "n_rec": len(rids),
            "dur": f"{dur_med:.2f} [{dur_q25:.2f}, {dur_q75:.2f}]",
            "s5_pct": s5_pct,
            "bur": f"{bur_med:.2f} [{bur_q25:.2f}, {bur_q75:.2f}]",
            "groups": f"{int(grp.get('low', 0))} / {int(grp.get('mid', 0))} / {int(grp.get('high', 0))}",
        }
    cols = [c[0] for c in cohort_defs]
    rows = [
        {"Characteristic": "Role", **{c: stats[c]["role"] for c in cols}},
        {"Characteristic": "Recordings included", **{c: str(stats[c]["n_rec"]) for c in cols}},
        {"Characteristic": "Recording duration, h (median [IQR])", **{c: stats[c]["dur"] for c in cols}},
        {"Characteristic": "Stage W (%)", **{c: f"{stats[c]['s5_pct'][0]:.1f}" for c in cols}},
        {"Characteristic": "Stage N1 (%)", **{c: f"{stats[c]['s5_pct'][1]:.1f}" for c in cols}},
        {"Characteristic": "Stage N2 (%)", **{c: f"{stats[c]['s5_pct'][2]:.1f}" for c in cols}},
        {"Characteristic": "Stage N3 (%)", **{c: f"{stats[c]['s5_pct'][3]:.1f}" for c in cols}},
        {"Characteristic": "Stage REM (%)", **{c: f"{stats[c]['s5_pct'][4]:.1f}" for c in cols}},
        {"Characteristic": "Ectopic burden, % (median [IQR])", **{c: stats[c]["bur"] for c in cols}},
        {"Characteristic": "Ectopic burden groups (low / mid / high)", **{c: stats[c]["groups"] for c in cols}},
    ]
    _write_csv(out_dir / "tab_cohorts.csv", ["Characteristic", *cols], rows)


def build_table_2_main(
    p2_df: pd.DataFrame,
    h1_df: pd.DataFrame,
    comp_df: pd.DataFrame | None,
    out_dir: Path,
) -> None:
    """Build Table II (tab_main.csv and .tex): four-class kappa across five test cohorts."""
    csv_rows: list[dict[str, Any]] = []
    tex_body: list[str] = []

    for idx, m in enumerate(MODEL_TABLE_DEFS):
        if m["src"] == "p1" and comp_df is None:
            continue
        src_df = p2_df if m["src"] == "p2" else comp_df
        assert src_df is not None
        sub_m = src_df.loc[src_df["model"] == m["key"]]
        if sub_m.empty:
            continue

        row_csv: dict[str, Any] = {"Model": m["csv"], "Protocol": m["proto"]}
        tex_cells: list[str] = []
        is_primary = m["key"] == "specsleep"
        for ds in COHORT_KEYS_5:
            r = sub_m.loc[sub_m["dataset"] == ds].iloc[0]
            mv, lo, hi = float(r["kappa4_mean"]), float(r["kappa4_ci_low"]), float(r["kappa4_ci_high"])
            row_csv[COHORT_LABELS_5[ds]] = f"{mv:.3f} [{lo:.3f}, {hi:.3f}]"
            tex_cells.append(
                rf"\textbf{{{mv:.3f}}} [{lo:.3f},\,{hi:.3f}]"
                if is_primary
                else f"{mv:.3f} [{lo:.3f},\\,{hi:.3f}]"
            )
        csv_rows.append(row_csv)
        if idx == 3:
            tex_body.append(r"\midrule")
        lbl = rf"\textbf{{{m['tex']}}}" if is_primary else m["tex"]
        tex_body.append(f"{lbl} & " + " & ".join(tex_cells) + r" \\")

    delta_row: dict[str, Any] = {
        "Model": "Δκ4 (SpecSleep - CNN-BiGRU+EDR)",
        "Protocol": "Paired diff.",
    }
    for ds in COHORT_KEYS_5:
        r = h1_df.loc[(h1_df["model"] == "specsleep") & (h1_df["dataset"] == ds)].iloc[0]
        delta_row[COHORT_LABELS_5[ds]] = (
            f"{float(r['delta_kappa4']):+.3f} [{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}]"
        )
    csv_rows.append(delta_row)

    _write_csv(
        out_dir / "tab_main.csv",
        ["Model", "Protocol", *[COHORT_LABELS_5[d] for d in COHORT_KEYS_5]],
        csv_rows,
    )
    tex = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Four-class sleep staging performance ($\kappa_4$, mean [95\% CI]) across the internal and four external test cohorts.}",
        r"\label{tab:main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Model & CinC test ($n=147$) & HMC ($n=146$) & ISRUC ($n=100$) & CAP ($n=98$) & UCDDB ($n=24$) \\",
        r"\midrule",
        *tex_body,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    (out_dir / "tab_main.tex").write_text("\n".join(tex), encoding="utf-8")


def build_table_3_hypotheses(
    h1_df: pd.DataFrame, h2_df: pd.DataFrame, h3_df: pd.DataFrame, out_dir: Path
) -> None:
    """Build Table III (tab_hyp_compact.csv and .tex): pre-specified H1-H3 tests."""
    def _fmt(val: float, passed: bool) -> str:
        s = f"+{val:.3f}" if val >= 0.0 else f"$-${abs(val):.3f}"
        return rf"\textbf{{{s}}}" if passed else s

    def _get(df: pd.DataFrame, model: str, ds: str, vcol: str, pcol: str) -> tuple[float, bool]:
        r = df.loc[(df["model"] == model) & (df["dataset"] == ds)].iloc[0]
        return float(r[vcol]), bool(r[pcol])

    csv_rows: list[dict[str, Any]] = []
    tex_rows: list[str] = []

    def _append(lbl: str, dk: str) -> None:
        cells: list[str] = []
        rd: dict[str, Any] = {"Cohort": lbl.strip()}
        for mk, mp in (("specsleep", "SpecSleep"), ("specsleep_lr_high", "SpecSleep-λr↑")):
            v1, p1 = _get(h1_df, mk, dk, "delta_kappa4", "pass_ni_003")
            v2, p2 = _get(h2_df, mk, dk, "delta_rho", "pass_h2")
            v3, p3 = _get(h3_df, mk, dk, "oracle_delta", "pass_h3")
            cells.extend([_fmt(v1, p1), _fmt(v2, p2), _fmt(v3, p3)])
            rd[f"{mp}_H1"], rd[f"{mp}_H2"], rd[f"{mp}_H3"] = f"{v1:+.3f}", f"{v2:+.3f}", f"{v3:+.3f}"
        csv_rows.append(rd)
        tex_rows.append(f"{lbl} & " + " & ".join(cells) + r" \\")

    for lbl, dk in (("HMC  ", "hmc"), ("ISRUC", "isruc"), ("CAP  ", "cap")):
        _append(lbl, dk)

    prim = ("hmc", "isruc", "cap")
    k_cells: list[str] = []
    k_csv: dict[str, Any] = {"Cohort": "Met (k/3)"}
    for mk, mp in (("specsleep", "SpecSleep"), ("specsleep_lr_high", "SpecSleep-λr↑")):
        k1 = sum(int(_get(h1_df, mk, d, "delta_kappa4", "pass_ni_003")[1]) for d in prim)
        k2 = sum(int(_get(h2_df, mk, d, "delta_rho", "pass_h2")[1]) for d in prim)
        k3 = sum(int(_get(h3_df, mk, d, "oracle_delta", "pass_h3")[1]) for d in prim)
        k_cells.extend([f"{k1}/3", f"{k2}/3", f"{k3}/3"])
        k_csv[f"{mp}_H1"], k_csv[f"{mp}_H2"], k_csv[f"{mp}_H3"] = f"{k1}/3", f"{k2}/3", f"{k3}/3"
    csv_rows.append(k_csv)
    tex_rows.append(r"Met ($k/3$) & " + " & ".join(k_cells) + r" \\")
    tex_rows.append(r"\midrule")

    for lbl, dk in (("CinC test", "cinc2018_test"), ("UCDDB    ", "ucddb")):
        _append(lbl, dk)

    vp1, pp1 = _get(h2_df, "specsleep", "pooled_external_4", "delta_rho", "pass_h2")
    vp2, pp2 = _get(h2_df, "specsleep_lr_high", "pooled_external_4", "delta_rho", "pass_h2")
    csv_rows.append(
        {
            "Cohort": "Pooled ext.",
            "SpecSleep_H1": "",
            "SpecSleep_H2": f"{vp1:+.3f}",
            "SpecSleep_H3": "",
            "SpecSleep-λr↑_H1": "",
            "SpecSleep-λr↑_H2": f"{vp2:+.3f}",
            "SpecSleep-λr↑_H3": "",
        }
    )
    tex_rows.append(f"Pooled ext. & & {_fmt(vp1, pp1)} & & & {_fmt(vp2, pp2)} & \\\\")

    _write_csv(
        out_dir / "tab_hyp_compact.csv",
        [
            "Cohort",
            "SpecSleep_H1",
            "SpecSleep_H2",
            "SpecSleep_H3",
            "SpecSleep-λr↑_H1",
            "SpecSleep-λr↑_H2",
            "SpecSleep-λr↑_H3",
        ],
        csv_rows,
    )
    tex = [
        r"\begin{table}[!t]",
        r"\centering",
        r"\caption{Pre-specified hypothesis tests: paired differences (bold: criterion met).}",
        r"\label{tab:hypotheses}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lrrrrrr}",
        r"\toprule",
        r" & \multicolumn{3}{c}{SpecSleep} & \multicolumn{3}{c}{SpecSleep-$\lambda_r{\uparrow}$} \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Cohort & H1 & H2 & H3 & H1 & H2 & H3 \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    (out_dir / "tab_hyp_compact.tex").write_text("\n".join(tex), encoding="utf-8")


def build_table_4_ablation(abl_df: pd.DataFrame, out_dir: Path) -> None:
    """Build Table IV (tab_ablation.csv and .tex): CinC dev 5-fold CV ablations."""
    csv_rows: list[dict[str, Any]] = []
    tex_rows: list[str] = []

    for idx, row in abl_df.iterrows():
        vkey = str(row["variant"])
        csv_lbl, tex_lbl = ABLATION_DISPLAY_MAP[vkey]
        k4 = float(row["kappa4_mean"])
        dk, lo, hi = float(row["delta_kappa4"]), float(row["delta_ci_low"]), float(row["delta_ci_high"])
        c1_d = float(row["c1_delta_wnrem"])
        k_or = float(row["kappa4_oracle"])
        k_zr = float(row["kappa4_zero_res"])
        c2 = row["c2_coverage_mean"]
        c2_csv = "n/a" if pd.isna(c2) or str(c2).strip() == "" else f"{100.0 * float(c2):.1f}%"
        c2_tex = "n/a" if pd.isna(c2) or str(c2).strip() == "" else f"{100.0 * float(c2):.1f}"
        if vkey == "specsleep_lr_high":
            dk_csv = dk_tex = "ref"
        else:
            dk_csv = f"{dk:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            dk_tex = f"${dk:+.3f}$ $[{lo:+.3f}, {hi:+.3f}]$"

        csv_rows.append(
            {
                "Variant": csv_lbl,
                "kappa4": f"{k4:.3f}",
                "Delta_kappa4 [95% CI]": dk_csv,
                "C1_delta": f"{c1_d:+.3f}",
                "kappa4_oracle": f"{k_or:.3f}",
                "kappa4_r0": f"{k_zr:.3f}",
                "C2 (%)": c2_csv,
            }
        )
        tex_rows.append(
            f"{tex_lbl} & {k4:.3f} & {dk_tex} & ${c1_d:+.3f}$ & {k_or:.3f} & {k_zr:.3f} & {c2_tex} \\\\"
        )
        if idx == 0:
            tex_rows.append(r"\midrule")

    _write_csv(
        out_dir / "tab_ablation.csv",
        ["Variant", "kappa4", "Delta_kappa4 [95% CI]", "C1_delta", "kappa4_oracle", "kappa4_r0", "C2 (%)"],
        csv_rows,
    )
    tex = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Ablations around the SpecSleep-$\lambda_r\uparrow$ operating point on the CinC 2018 development set (5-fold CV, 3 seeds, $n=831$).}",
        r"\label{tab:ablation}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Variant & $\kappa_4$ & $\Delta\kappa_4$ [95\% CI] & C1 ($\delta$) & $\kappa_4$ (oracle) & $\kappa_4$ ($r'=0$) & C2 (\%) \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table*}",
        "",
    ]
    (out_dir / "tab_ablation.tex").write_text("\n".join(tex), encoding="utf-8")


def build_table_s1_secondary(
    p2_df: pd.DataFrame, ba_df: pd.DataFrame, acc_df: pd.DataFrame, out_dir: Path
) -> None:
    """Build Supplementary Table S1 (tabS1_secondary.csv and .tex) including post hoc Acc4."""
    csv_rows: list[dict[str, Any]] = []
    tex_rows: list[str] = []
    pair = (("specsleep", "SpecSleep"), ("cnn_bigru_edr", "CNN-BiGRU+EDR"))

    for d_idx, ds in enumerate(COHORT_KEYS_5):
        if d_idx > 0:
            tex_rows.append(r"\addlinespace[2pt]")
        for m_idx, (mkey, mlbl) in enumerate(pair):
            r = p2_df.loc[(p2_df["dataset"] == ds) & (p2_df["model"] == mkey)].iloc[0]
            ra = acc_df.loc[(acc_df["dataset"] == ds) & (acc_df["model"] == mkey)].iloc[0]
            ba = ba_df.loc[(ba_df["dataset"] == ds) & (ba_df["model"] == mkey)].set_index("index")
            tst, rem, n3 = ba.loc["TST"], ba.loc["pct_REM"], ba.loc["N3_min"]

            csv_rows.append(
                {
                    "Cohort": COHORT_LABELS_5[ds],
                    "Model": mlbl,
                    "Macro-F1": f"{float(r['macro_f1_mean']):.3f}",
                    "Acc4": f"{float(ra['acc4_mean']):.3f}",
                    "kappa5": f"{float(r['kappa5_mean']):.3f}",
                    "ECE": f"{float(r['ece4_mean']):.3f}",
                    "TST bias [LoA] (min)": f"{tst['bias']:+.1f} [{tst['loa_lower']:+.1f}, {tst['loa_upper']:+.1f}]",
                    "%REM bias [LoA] (%)": f"{rem['bias']:+.1f} [{rem['loa_lower']:+.1f}, {rem['loa_upper']:+.1f}]",
                    "N3 bias [LoA] (min)": f"{n3['bias']:+.1f} [{n3['loa_lower']:+.1f}, {n3['loa_upper']:+.1f}]",
                }
            )
            ds_cell = COHORT_LABELS_5[ds] if m_idx == 0 else ""
            tex_rows.append(
                f"{ds_cell} & {mlbl} & {float(r['macro_f1_mean']):.3f} & {float(ra['acc4_mean']):.3f} & "
                f"{float(r['kappa5_mean']):.3f} & {float(r['ece4_mean']):.3f} & "
                f"${tst['bias']:+.1f}$ $[{tst['loa_lower']:+.1f}, {tst['loa_upper']:+.1f}]$ & "
                f"${rem['bias']:+.1f}$ $[{rem['loa_lower']:+.1f}, {rem['loa_upper']:+.1f}]$ & "
                f"${n3['bias']:+.1f}$ $[{n3['loa_lower']:+.1f}, {n3['loa_upper']:+.1f}]$ \\\\"
            )

    _write_csv(
        out_dir / "tabS1_secondary.csv",
        [
            "Cohort",
            "Model",
            "Macro-F1",
            "Acc4",
            "kappa5",
            "ECE",
            "TST bias [LoA] (min)",
            "%REM bias [LoA] (%)",
            "N3 bias [LoA] (min)",
        ],
        csv_rows,
    )
    tex = [
        r"\begin{table*}[!t]",
        r"\centering",
        r"\caption{Secondary staging, calibration, and Bland--Altman agreement metrics for SpecSleep and the matched-input baseline.}",
        r"\label{tab:S1_secondary}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3.5pt}",
        r"\begin{tabular}{llccccccc}",
        r"\toprule",
        r"Cohort & Model & Macro-F1 & Acc$_4$ & $\kappa_5$ & ECE & TST bias [LoA] (min) & \%REM bias [LoA] (\%) & N3 bias [LoA] (min) \\",
        r"\midrule",
        *tex_rows,
        r"\bottomrule",
        r"\end{tabular}",
        r"\begin{flushleft}\scriptsize",
        r"Acc$_4$: 4-class accuracy (post hoc, descriptive; per-subject mean across 5 seeds). ECE: 15 equal-width confidence bins. Bland--Altman values show mean difference (predicted minus reference) and 95\% limits of agreement (LoA).",
        r"\end{flushleft}",
        r"\end{table*}",
        "",
    ]
    (out_dir / "tabS1_secondary.tex").write_text("\n".join(tex), encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Tables I-IV and Supplementary Table S1.")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--skip-table1", action="store_true")
    args = parser.parse_args(argv)

    paths = resolve_data_paths(data_root=args.data_dir, output_dir=args.output_dir)
    metrics_dir = paths.output_dir / "metrics"
    out_dir = paths.output_dir / "paper_tables"
    out_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_table1 and paths.interim_dir.is_dir():
        build_table_1_cohorts(paths.interim_dir, out_dir)
        print(f"[tables] Wrote {out_dir / 'tab_cohorts.csv'}")

    p2_df = pd.read_csv(metrics_dir / "protocol2_metrics.csv")
    h1_df = pd.read_csv(metrics_dir / "hypotheses_h1.csv")
    ba_df = pd.read_csv(metrics_dir / "bland_altman.csv")
    acc_df = pd.read_csv(metrics_dir / "accuracy_posthoc.csv")
    comp_path = metrics_dir / "comparators_metrics.csv"
    comp_df = pd.read_csv(comp_path) if comp_path.is_file() else None

    build_table_2_main(p2_df, h1_df, comp_df, out_dir)
    print(f"[tables] Wrote {out_dir / 'tab_main.csv'} and .tex")

    h2_path, h3_path = metrics_dir / "hypotheses_h2.csv", metrics_dir / "hypotheses_h3.csv"
    if h2_path.is_file() and h3_path.is_file():
        build_table_3_hypotheses(h1_df, pd.read_csv(h2_path), pd.read_csv(h3_path), out_dir)
        print(f"[tables] Wrote {out_dir / 'tab_hyp_compact.csv'} and .tex")

    abl_path = metrics_dir / "ablations_dev.csv"
    if abl_path.is_file():
        build_table_4_ablation(pd.read_csv(abl_path), out_dir)
        print(f"[tables] Wrote {out_dir / 'tab_ablation.csv'} and .tex")

    build_table_s1_secondary(p2_df, ba_df, acc_df, out_dir)
    print(f"[tables] Wrote {out_dir / 'tabS1_secondary.csv'} and .tex")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
