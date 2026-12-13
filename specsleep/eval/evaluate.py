"""Cohort-level evaluation of Protocol 2 models, Table II comparators, and Table IV ablations."""

from __future__ import annotations

import csv
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from specsleep.constants import IGNORE_LABEL, STAGE_4_LABELS
from specsleep.eeg_concepts.spectral import CONCEPT_BAND_NAMES, load_record_concepts
from specsleep.eval.inference import (
    BOTTLENECK_MODELS,
    COMPARATOR_MODELS,
    PROTOCOL2_MODELS,
    SEEDS,
    TARGET_COHORTS,
    get_cohort_records,
)
from specsleep.metrics import (
    BURDEN_GROUP_ORDER,
    accuracy_per_subject,
    aggregate_across_seeds,
    bland_altman,
    bootstrap_ci,
    burden_group_slope,
    expected_calibration_error,
    expected_depth,
    f1_scores,
    kappa5_per_subject,
    kappa_per_subject,
    night_indices,
    paired_bootstrap,
    spearman_per_subject,
)

PRIMARY_EXTERNAL_KEYS: tuple[str, ...] = ("hmc", "isruc", "cap")
ALL_EXTERNAL_KEYS: tuple[str, ...] = ("hmc", "isruc", "cap", "ucddb")
H2_DEPTH_RANKS: tuple[float, float, float, float] = (0.0, 1.0, 2.0, 3.0)
N_BOOT: int = 2000
BOOT_SEED: int = 0
H1_MARGIN: float = -0.03

ABLATION_DEFS: tuple[tuple[str, str, str], ...] = (
    ("specsleep_lr_high", "ref", "SpecSleep-lr-high (ref, s0-2)"),
    ("no_eeg", "A1", "No-EEG (A1)"),
    ("no_edr", "A2", "No-EDR (A2)"),
    ("no_residual", "A3", "No-residual (A3)"),
    ("free_residual", "A4", "Free-residual (A4)"),
    ("delta_only", "A5", "Delta-only (A5)"),
    ("mse", "A6", "MSE (A6)"),
)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def _load_cohort_gt(
    dataset: str,
    split: str,
    *,
    interim_dir: Path,
    eval_concepts_dir: Path | None,
    repo_root: Path | None = None,
) -> dict[str, Any]:
    rids, subj_map, burden_map = get_cohort_records(dataset, split, repo_root=repo_root)
    y4_parts, y5_parts, sid_parts = [], [], []
    c_parts: list[np.ndarray] = []
    cm_parts: list[np.ndarray] = []
    has_concepts = eval_concepts_dir is not None and (eval_concepts_dir / dataset / "concepts").is_dir()

    for rid in rids:
        sid = subj_map[rid]
        lbl = pd.read_csv(interim_dir / dataset / rid / "labels.csv")
        in_m = lbl["in_metric"].astype(bool).to_numpy()
        y4 = np.where(in_m, lbl["stage4"].to_numpy(dtype=np.int64), IGNORE_LABEL)
        y5 = np.where(in_m, lbl["stage5"].to_numpy(dtype=np.int64), IGNORE_LABEL)
        y4_parts.append(y4)
        y5_parts.append(y5)
        sid_parts.append(np.full(len(y4), sid, dtype=object))
        if has_concepts and eval_concepts_dir is not None:
            cd = load_record_concepts(eval_concepts_dir / dataset / "concepts", rid)
            c_parts.append(cd["concepts"].astype(np.float64))
            cm_parts.append(cd["mask"].astype(bool))

    return {
        "dataset": dataset,
        "record_ids": rids,
        "burden_map": burden_map,
        "y4": np.concatenate(y4_parts),
        "y5": np.concatenate(y5_parts),
        "sids": np.concatenate(sid_parts),
        "concepts_true": np.vstack(c_parts) if c_parts else None,
        "concept_mask": np.concatenate(cm_parts) if cm_parts else None,
        "n_subjects": len(set(subj_map.values())),
    }


def _spearman_all_clean(
    pred: np.ndarray, true: np.ndarray, sids: np.ndarray, c_mask: np.ndarray, y4: np.ndarray
) -> dict[str, float]:
    out: dict[str, float] = {}
    valid = (y4 != IGNORE_LABEL) & c_mask & np.isfinite(pred) & np.isfinite(true)
    for sid in sorted(set(sids.tolist())):
        m = (sids == sid) & valid
        if int(np.sum(m)) < 3 or float(np.std(pred[m])) <= 1e-12 or float(np.std(true[m])) <= 1e-12:
            out[str(sid)] = float("nan")
            continue
        rho = float(spearmanr(pred[m], true[m])[0])
        out[str(sid)] = rho if np.isfinite(rho) else float("nan")
    return out


def _coverage_per_subject(
    mu: np.ndarray, sigma: np.ndarray, c_true: np.ndarray, sids: np.ndarray, c_mask: np.ndarray, y4: np.ndarray
) -> dict[str, np.ndarray]:
    valid = (y4 != IGNORE_LABEL) & c_mask
    inside = np.abs(c_true - mu) <= (1.96 * sigma)
    out: dict[str, np.ndarray] = {}
    for sid in sorted(set(sids.tolist())):
        m = (sids == sid) & valid
        out[str(sid)] = (
            np.mean(inside[m], axis=0, dtype=np.float64)
            if int(np.sum(m)) > 0
            else np.full(mu.shape[1], np.nan, dtype=np.float64)
        )
    return out


def evaluate_protocol2(
    *,
    predictions_dir: Path,
    interim_dir: Path,
    eval_concepts_dir: Path | None,
    tables_dir: Path,
    models: Sequence[str] = PROTOCOL2_MODELS,
    seeds: Sequence[int] = SEEDS,
    repo_root: Path | None = None,
) -> dict[str, Path]:
    """Evaluate Protocol 2 predictions and write all summary CSVs for Tables II, III, S1 and Figs 2-4."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    m1_rows: list[dict[str, Any]] = []
    ba_rows: list[dict[str, Any]] = []
    h1_rows: list[dict[str, Any]] = []
    h2_rows: list[dict[str, Any]] = []
    h3_rows: list[dict[str, Any]] = []
    h3_sb_rows: list[dict[str, Any]] = []
    c1_rows: list[dict[str, Any]] = []
    r1_rows: list[dict[str, Any]] = []
    acc_rows: list[dict[str, Any]] = []

    cohort_eval: dict[str, dict[str, Any]] = {}
    cohort_gt: dict[str, dict[str, Any]] = {}

    for dataset, split, ds_key, ds_lbl, expected_n in TARGET_COHORTS:
        gt = _load_cohort_gt(
            dataset,
            split,
            interim_dir=interim_dir,
            eval_concepts_dir=eval_concepts_dir,
            repo_root=repo_root,
        )
        if gt["n_subjects"] != expected_n:
            raise RuntimeError(f"Subject count mismatch on {ds_key}: {gt['n_subjects']} != {expected_n}")
        cohort_gt[ds_key] = gt
        cohort_eval[ds_key] = {}

        y4, y5, sids = gt["y4"], gt["y5"], gt["sids"]
        c_true, c_mask = gt["concepts_true"], gt["concept_mask"]
        valid = y4 != IGNORE_LABEL
        unique_sids = sorted(set(sids.tolist()))
        p_true_coh = np.bincount(y4[valid], minlength=4).astype(np.float64) / float(np.sum(valid))

        ba_true_ref = {str(sid): night_indices(y4[sids == sid]) for sid in unique_sids}

        for mname in models:
            is_cbm = mname in BOTTLENECK_MODELS
            per_seed_k4, per_seed_k5, per_seed_acc, per_seed_pe = [], [], [], []
            per_seed_f1, per_seed_ece = [], []
            per_seed_f1_cls: dict[str, list[float]] = {n: [] for n in STAGE_4_LABELS.values()}
            per_seed_rho_wnrem: list[dict[str, float]] = []
            per_seed_c1: dict[str, list[dict[str, float]]] = {b: [] for b in CONCEPT_BAND_NAMES}
            per_seed_c2: list[dict[str, np.ndarray]] = []
            per_seed_k4_or, per_seed_k4_nr, per_seed_k4_mr = [], [], []
            per_seed_k4_ob: dict[str, list[dict[str, float]]] = {b: [] for b in CONCEPT_BAND_NAMES}
            ba_pred_accum: dict[str, dict[str, list[float]]] = {}
            pred_counts_total = np.zeros(4, dtype=np.float64)

            for seed in seeds:
                sdir = predictions_dir / dataset / mname / f"seed{seed}"
                p4_l, p5_l, mu_l, sig_l, p4_or_l, p4_nr_l, p4_mr_l, p4_ob_l = (
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                    [],
                )
                for rid in gt["record_ids"]:
                    with np.load(sdir / f"{rid}.npz", allow_pickle=False) as d:
                        p4_l.append(np.asarray(d["probs4"], dtype=np.float64))
                        p5_l.append(np.asarray(d["probs5"], dtype=np.float64))
                        if is_cbm:
                            mu_l.append(np.asarray(d["mu"], dtype=np.float64))
                            sig_l.append(np.asarray(d["sigma"], dtype=np.float64))
                            p4_nr_l.append(np.asarray(d["probs4_no_res"], dtype=np.float64))
                            p4_mr_l.append(np.asarray(d["probs4_mean_res"], dtype=np.float64))
                            if "probs4_oracle" in d.files:
                                p4_or_l.append(np.asarray(d["probs4_oracle"], dtype=np.float64))
                            if "probs4_oracle_by_band" in d.files:
                                p4_ob_l.append(
                                    np.asarray(d["probs4_oracle_by_band"], dtype=np.float64)
                                )

                p4 = np.vstack(p4_l)
                p5 = np.vstack(p5_l)
                pred4 = np.argmax(p4, axis=1).astype(np.int64)
                pred5 = np.argmax(p5, axis=1).astype(np.int64)
                pred_counts_total += np.bincount(pred4[valid], minlength=4).astype(np.float64)

                per_seed_k4.append(kappa_per_subject(y4, pred4, sids))
                per_seed_k5.append(kappa5_per_subject(y5, pred5, sids))
                per_seed_acc.append(accuracy_per_subject(y4, pred4, sids))

                pe_s_map: dict[str, float] = {}
                for sid in unique_sids:
                    ms = (sids == sid) & valid
                    pt = np.bincount(y4[ms], minlength=4).astype(np.float64) / float(np.sum(ms))
                    pp = np.bincount(pred4[ms], minlength=4).astype(np.float64) / float(np.sum(ms))
                    pe_s_map[str(sid)] = float(np.dot(pt, pp))
                per_seed_pe.append(pe_s_map)

                f1_res = f1_scores(y4, pred4)
                per_seed_f1.append(float(f1_res["macro_f1"]))
                for cname in STAGE_4_LABELS.values():
                    per_seed_f1_cls[cname].append(float(f1_res["per_class"][cname]))
                per_seed_ece.append(float(expected_calibration_error(y4, p4, n_bins=15)))

                for sid in unique_sids:
                    m = sids == sid
                    pred_m = np.where(y4[m] == IGNORE_LABEL, IGNORE_LABEL, pred4[m])
                    idx_p = night_indices(pred_m)
                    bucket = ba_pred_accum.setdefault(str(sid), {"TST": [], "pct_REM": [], "N3_min": []})
                    for k_idx in ("TST", "pct_REM", "N3_min"):
                        bucket[k_idx].append(float(idx_p[k_idx]))

                if c_true is not None and c_mask is not None:
                    if is_cbm:
                        mu = np.vstack(mu_l)
                        sig = np.vstack(sig_l)
                        per_seed_rho_wnrem.append(
                            spearman_per_subject(
                                mu[:, 0], c_true[:, 0], sids, stages=y4, artifact_mask=~c_mask
                            )
                        )
                        for b_i, bname in enumerate(CONCEPT_BAND_NAMES):
                            per_seed_c1[bname].append(
                                _spearman_all_clean(mu[:, b_i], c_true[:, b_i], sids, c_mask, y4)
                            )
                        per_seed_c2.append(_coverage_per_subject(mu, sig, c_true, sids, c_mask, y4))
                    else:
                        ed = expected_depth(p5, ranks=H2_DEPTH_RANKS)
                        per_seed_rho_wnrem.append(
                            spearman_per_subject(
                                ed, c_true[:, 0], sids, stages=y4, artifact_mask=~c_mask
                            )
                        )

                if is_cbm:
                    per_seed_k4_nr.append(kappa_per_subject(y4, np.argmax(np.vstack(p4_nr_l), axis=1), sids))
                    per_seed_k4_mr.append(kappa_per_subject(y4, np.argmax(np.vstack(p4_mr_l), axis=1), sids))
                    if p4_or_l:
                        per_seed_k4_or.append(
                            kappa_per_subject(y4, np.argmax(np.vstack(p4_or_l), axis=1), sids)
                        )
                    if p4_ob_l:
                        p4_ob = np.concatenate(p4_ob_l, axis=1)
                        for b_i, bname in enumerate(CONCEPT_BAND_NAMES):
                            per_seed_k4_ob[bname].append(
                                kappa_per_subject(y4, np.argmax(p4_ob[b_i], axis=1), sids)
                            )

            agg_k4 = aggregate_across_seeds(per_seed_k4)
            agg_k5 = aggregate_across_seeds(per_seed_k5)
            agg_acc = aggregate_across_seeds(per_seed_acc)
            agg_pe = aggregate_across_seeds(per_seed_pe)
            ci_k4 = bootstrap_ci(agg_k4["per_subject_mean"], n_resamples=N_BOOT, seed=BOOT_SEED)
            ci_acc = bootstrap_ci(agg_acc["per_subject_mean"], n_resamples=N_BOOT, seed=BOOT_SEED)

            ba_stats: dict[str, dict[str, float]] = {}
            for idx_name in ("TST", "pct_REM", "N3_min"):
                ref_v = np.asarray([ba_true_ref[s][idx_name] for s in unique_sids], dtype=np.float64)
                pred_v = np.asarray(
                    [float(np.mean(ba_pred_accum[s][idx_name])) for s in unique_sids], dtype=np.float64
                )
                ba_s = bland_altman(ref_v, pred_v)
                ba_stats[idx_name] = ba_s
                ba_rows.append(
                    {
                        "dataset": ds_key,
                        "model": mname,
                        "index": idx_name,
                        "bias": round(float(ba_s["bias"]), 4),
                        "sd_diff": round(float(ba_s["sd_diff"]), 4),
                        "loa_lower": round(float(ba_s["loa_lower"]), 4),
                        "loa_upper": round(float(ba_s["loa_upper"]), 4),
                        "n": int(ba_s["n"]),
                    }
                )

            m1_rows.append(
                {
                    "dataset": ds_key,
                    "model": mname,
                    "n_subjects": expected_n,
                    "kappa4_mean": round(float(agg_k4["mean_across_subjects"]), 6),
                    "kappa4_seed_sd": round(float(agg_k4["seed_sd"]), 6),
                    "kappa4_median": round(float(agg_k4["median_across_subjects"]), 6),
                    "kappa4_ci_low": round(float(ci_k4["ci_low"]), 6),
                    "kappa4_ci_high": round(float(ci_k4["ci_high"]), 6),
                    "macro_f1_mean": round(float(np.mean(per_seed_f1)), 6),
                    "macro_f1_sd": round(float(np.std(per_seed_f1, ddof=1)), 6),
                    "f1_W": round(float(np.mean(per_seed_f1_cls["W"])), 6),
                    "f1_Light": round(float(np.mean(per_seed_f1_cls["Light"])), 6),
                    "f1_Deep": round(float(np.mean(per_seed_f1_cls["Deep"])), 6),
                    "f1_REM": round(float(np.mean(per_seed_f1_cls["REM"])), 6),
                    "kappa5_mean": round(float(agg_k5["mean_across_subjects"]), 6),
                    "kappa5_seed_sd": round(float(agg_k5["seed_sd"]), 6),
                    "ece4_mean": round(float(np.mean(per_seed_ece)), 6),
                    "ece4_sd": round(float(np.std(per_seed_ece, ddof=1)), 6),
                    "tst_bias": round(float(ba_stats["TST"]["bias"]), 3),
                    "tst_loa_low": round(float(ba_stats["TST"]["loa_lower"]), 3),
                    "tst_loa_high": round(float(ba_stats["TST"]["loa_upper"]), 3),
                    "pct_rem_bias": round(float(ba_stats["pct_REM"]["bias"]), 3),
                    "n3_min_bias": round(float(ba_stats["N3_min"]["bias"]), 3),
                }
            )

            p_pred_coh = pred_counts_total / float(pred_counts_total.sum())
            pe_coh = float(np.dot(p_true_coh, p_pred_coh))
            acc_m = float(agg_acc["mean_across_subjects"])
            k4_m = float(agg_k4["mean_across_subjects"])
            k_hat_coh = (acc_m - pe_coh) / (1.0 - pe_coh)
            pe_sub = float(agg_pe["mean_across_subjects"])
            k_hat_sub = (acc_m - pe_sub) / (1.0 - pe_sub)

            subj_rho = (
                aggregate_across_seeds(per_seed_rho_wnrem)["per_subject_mean"]
                if per_seed_rho_wnrem
                else {}
            )
            ev_obj: dict[str, Any] = {
                "subj_k4": agg_k4["per_subject_mean"],
                "subj_acc": agg_acc["per_subject_mean"],
                "subj_rho": subj_rho,
                "acc_summary": {
                    "acc4_mean": acc_m,
                    "acc4_seed_sd": float(agg_acc["seed_sd"]),
                    "acc4_median": float(agg_acc["median_across_subjects"]),
                    "acc4_ci_low": float(ci_acc["ci_low"]),
                    "acc4_ci_high": float(ci_acc["ci_high"]),
                    "kappa4_mean": k4_m,
                    "p_e_cohort": pe_coh,
                    "kappa4_from_acc_pe_cohort": k_hat_coh,
                    "kappa4_sanity_diff_cohort": k4_m - k_hat_coh,
                    "p_e_subj_mean": pe_sub,
                    "kappa4_from_acc_pe_subj": k_hat_sub,
                    "kappa4_sanity_diff_subj": k4_m - k_hat_sub,
                },
            }

            if is_cbm:
                if per_seed_c1["delta"]:
                    for b_i, bname in enumerate(CONCEPT_BAND_NAMES):
                        agg_c1 = aggregate_across_seeds(per_seed_c1[bname])
                        cov_map_seeds = [
                            {s: float(m[s][b_i]) for s in unique_sids} for m in per_seed_c2
                        ]
                        agg_c2 = aggregate_across_seeds(cov_map_seeds)
                        c1_rows.append(
                            {
                                "dataset": ds_key,
                                "model": mname,
                                "band": bname,
                                "c1_rho_mean": round(float(agg_c1["mean_across_subjects"]), 6),
                                "c1_rho_seed_sd": round(float(agg_c1["seed_sd"]), 6),
                                "c2_cov_95": round(float(agg_c2["mean_across_subjects"]), 6),
                                "c2_cov_seed_sd": round(float(agg_c2["seed_sd"]), 6),
                            }
                        )
                agg_nr = aggregate_across_seeds(per_seed_k4_nr)
                agg_mr = aggregate_across_seeds(per_seed_k4_mr)
                pb_nr = paired_bootstrap(agg_nr["per_subject_mean"], agg_k4["per_subject_mean"], n_resamples=N_BOOT, seed=BOOT_SEED)
                pb_mr = paired_bootstrap(agg_mr["per_subject_mean"], agg_k4["per_subject_mean"], n_resamples=N_BOOT, seed=BOOT_SEED)
                if per_seed_k4_or:
                    agg_or = aggregate_across_seeds(per_seed_k4_or)
                    pb_or = paired_bootstrap(agg_or["per_subject_mean"], agg_k4["per_subject_mean"], n_resamples=N_BOOT, seed=BOOT_SEED)
                    h3_rows.append(
                        {
                            "model": mname,
                            "dataset": ds_key,
                            "in_k3": ds_key in PRIMARY_EXTERNAL_KEYS,
                            "n_subjects": expected_n,
                            "full_kappa4": round(k4_m, 6),
                            "oracle_kappa4": round(float(agg_or["mean_across_subjects"]), 6),
                            "oracle_delta": round(float(pb_or["delta_mean"]), 6),
                            "oracle_ci_low": round(float(pb_or["ci_low"]), 6),
                            "oracle_ci_high": round(float(pb_or["ci_high"]), 6),
                            "pass_h3": bool(pb_or["delta_mean"] > 0.0 and pb_or["ci_low"] > 0.0),
                            "no_res_kappa4": round(float(agg_nr["mean_across_subjects"]), 6),
                            "no_res_delta": round(float(pb_nr["delta_mean"]), 6),
                            "mean_res_kappa4": round(float(agg_mr["mean_across_subjects"]), 6),
                            "mean_res_delta": round(float(pb_mr["delta_mean"]), 6),
                        }
                    )
                if per_seed_k4_ob["delta"]:
                    for bname in CONCEPT_BAND_NAMES:
                        agg_b = aggregate_across_seeds(per_seed_k4_ob[bname])
                        pb_b = paired_bootstrap(agg_b["per_subject_mean"], agg_k4["per_subject_mean"], n_resamples=N_BOOT, seed=BOOT_SEED)
                        h3_sb_rows.append(
                            {
                                "model": mname,
                                "dataset": ds_key,
                                "band": bname,
                                "oracle_band_kappa4": round(float(agg_b["mean_across_subjects"]), 6),
                                "delta_vs_full": round(float(pb_b["delta_mean"]), 6),
                                "ci_low": round(float(pb_b["ci_low"]), 6),
                                "ci_high": round(float(pb_b["ci_high"]), 6),
                            }
                        )
            cohort_eval[ds_key][mname] = ev_obj

        # Accuracy rows (with paired delta vs cnn_bigru_edr)
        for mname in models:
            st = cohort_eval[ds_key][mname]["acc_summary"]
            if mname == "cnn_bigru_edr":
                dm = dl = dh = ""
            else:
                pb_a = paired_bootstrap(
                    cohort_eval[ds_key][mname]["subj_acc"],
                    cohort_eval[ds_key]["cnn_bigru_edr"]["subj_acc"],
                    n_resamples=N_BOOT,
                    seed=BOOT_SEED,
                )
                dm = f"{float(pb_a['delta_mean']):.6f}"
                dl = f"{float(pb_a['ci_low']):.6f}"
                dh = f"{float(pb_a['ci_high']):.6f}"
            acc_rows.append(
                {
                    "dataset": ds_key,
                    "cohort": ds_lbl,
                    "model": mname,
                    "n_subjects": expected_n,
                    "acc4_mean": f"{st['acc4_mean']:.6f}",
                    "acc4_seed_sd": f"{st['acc4_seed_sd']:.6f}",
                    "acc4_median": f"{st['acc4_median']:.6f}",
                    "acc4_ci_low": f"{st['acc4_ci_low']:.6f}",
                    "acc4_ci_high": f"{st['acc4_ci_high']:.6f}",
                    "delta_acc4_vs_baseline": dm,
                    "delta_acc4_ci_low": dl,
                    "delta_acc4_ci_high": dh,
                    "kappa4_mean": f"{st['kappa4_mean']:.6f}",
                    "p_e_cohort": f"{st['p_e_cohort']:.6f}",
                    "kappa4_from_acc_pe_cohort": f"{st['kappa4_from_acc_pe_cohort']:.6f}",
                    "kappa4_sanity_diff_cohort": f"{st['kappa4_sanity_diff_cohort']:.6f}",
                    "p_e_subj_mean": f"{st['p_e_subj_mean']:.6f}",
                    "kappa4_from_acc_pe_subj": f"{st['kappa4_from_acc_pe_subj']:.6f}",
                    "kappa4_sanity_diff_subj": f"{st['kappa4_sanity_diff_subj']:.6f}",
                }
            )

    # H1, H2, and ectopic-burden subgroup summaries
    for cbm_name in BOTTLENECK_MODELS:
        pooled_h2_a, pooled_h2_b, pooled_h2_st = {}, {}, {}
        pooled_r1_a, pooled_r1_b, pooled_r1_g, pooled_r1_st = {}, {}, {}, {}

        for _, _, ds_key, _, expected_n in TARGET_COHORTS:
            sa = cohort_eval[ds_key][cbm_name]["subj_k4"]
            sb = cohort_eval[ds_key]["cnn_bigru_edr"]["subj_k4"]
            pb1 = paired_bootstrap(sa, sb, n_resamples=N_BOOT, seed=BOOT_SEED)
            h1_rows.append(
                {
                    "model": cbm_name,
                    "dataset": ds_key,
                    "in_k3": ds_key in PRIMARY_EXTERNAL_KEYS,
                    "n_subjects": expected_n,
                    "model_kappa4": round(float(pb1["mean_a"]), 6),
                    "baseline_kappa4": round(float(pb1["mean_b"]), 6),
                    "delta_kappa4": round(float(pb1["delta_mean"]), 6),
                    "ci_low": round(float(pb1["ci_low"]), 6),
                    "ci_high": round(float(pb1["ci_high"]), 6),
                    "pass_ni_003": bool(pb1["ci_low"] > H1_MARGIN),
                    "superior_ci_gt_0": bool(pb1["ci_low"] > 0.0),
                }
            )

            ra = cohort_eval[ds_key][cbm_name]["subj_rho"]
            rb = cohort_eval[ds_key]["cnn_bigru_edr"]["subj_rho"]
            if ra and rb:
                pb2 = paired_bootstrap(ra, rb, n_resamples=N_BOOT, seed=BOOT_SEED)
                h2_rows.append(
                    {
                        "model": cbm_name,
                        "dataset": ds_key,
                        "in_k3": ds_key in PRIMARY_EXTERNAL_KEYS,
                        "n_subjects": int(pb2["n_subjects"]),
                        "model_rho_delta": round(float(pb2["mean_a"]), 6),
                        "baseline_rho_expected_depth": round(float(pb2["mean_b"]), 6),
                        "delta_rho": round(float(pb2["delta_mean"]), 6),
                        "ci_low": round(float(pb2["ci_low"]), 6),
                        "ci_high": round(float(pb2["ci_high"]), 6),
                        "pass_h2": bool(pb2["delta_mean"] > 0.0 and pb2["ci_low"] > 0.0),
                    }
                )
                if ds_key in ALL_EXTERNAL_KEYS:
                    for sid, val in ra.items():
                        kp = f"{ds_key}::{sid}"
                        pooled_h2_a[kp] = val
                        pooled_h2_b[kp] = rb[sid]
                        pooled_h2_st[kp] = ds_key

            gmap = cohort_gt[ds_key]["burden_map"]
            sl = burden_group_slope(sa, gmap, scores_b=sb, n_resamples=N_BOOT, seed=BOOT_SEED)
            for grp in BURDEN_GROUP_ORDER:
                g_ids = [s for s, g in gmap.items() if g == grp and s in sa and s in sb]
                n_g = len(g_ids)
                if n_g >= 2:
                    bg = paired_bootstrap({s: sa[s] for s in g_ids}, {s: sb[s] for s in g_ids}, n_resamples=N_BOOT, seed=BOOT_SEED)
                    d_m, ci_l, ci_h = float(bg["delta_mean"]), float(bg["ci_low"]), float(bg["ci_high"])
                elif n_g == 1:
                    d_m, ci_l, ci_h = float(sa[g_ids[0]] - sb[g_ids[0]]), float("nan"), float("nan")
                else:
                    d_m = ci_l = ci_h = float("nan")
                r1_rows.append(
                    {
                        "model": cbm_name,
                        "dataset": ds_key,
                        "burden_group": grp,
                        "n": n_g,
                        "delta_kappa4": round(d_m, 6) if np.isfinite(d_m) else float("nan"),
                        "ci_low": round(ci_l, 6) if np.isfinite(ci_l) else float("nan"),
                        "ci_high": round(ci_h, 6) if np.isfinite(ci_h) else float("nan"),
                        "slope": round(float(sl["slope"]), 6),
                        "slope_ci_low": round(float(sl["ci_low"]), 6),
                        "slope_ci_high": round(float(sl["ci_high"]), 6),
                    }
                )
            if ds_key in ALL_EXTERNAL_KEYS:
                for sid, g in gmap.items():
                    kp = f"{ds_key}::{sid}"
                    pooled_r1_a[kp], pooled_r1_b[kp], pooled_r1_g[kp], pooled_r1_st[kp] = (
                        sa[sid],
                        sb[sid],
                        g,
                        ds_key,
                    )

        if pooled_h2_a:
            pb2_p = paired_bootstrap(pooled_h2_a, pooled_h2_b, n_resamples=N_BOOT, seed=BOOT_SEED, strata=pooled_h2_st)
            h2_rows.append(
                {
                    "model": cbm_name,
                    "dataset": "pooled_external_4",
                    "in_k3": False,
                    "n_subjects": int(pb2_p["n_subjects"]),
                    "model_rho_delta": round(float(pb2_p["mean_a"]), 6),
                    "baseline_rho_expected_depth": round(float(pb2_p["mean_b"]), 6),
                    "delta_rho": round(float(pb2_p["delta_mean"]), 6),
                    "ci_low": round(float(pb2_p["ci_low"]), 6),
                    "ci_high": round(float(pb2_p["ci_high"]), 6),
                    "pass_h2": bool(pb2_p["delta_mean"] > 0.0 and pb2_p["ci_low"] > 0.0),
                }
            )
        sl_p = burden_group_slope(pooled_r1_a, pooled_r1_g, scores_b=pooled_r1_b, n_resamples=N_BOOT, seed=BOOT_SEED, strata=pooled_r1_st)
        for grp in BURDEN_GROUP_ORDER:
            g_ids = [k for k, g in pooled_r1_g.items() if g == grp]
            bg = paired_bootstrap(
                {k: pooled_r1_a[k] for k in g_ids},
                {k: pooled_r1_b[k] for k in g_ids},
                n_resamples=N_BOOT,
                seed=BOOT_SEED,
                strata={k: pooled_r1_st[k] for k in g_ids},
            )
            r1_rows.append(
                {
                    "model": cbm_name,
                    "dataset": "pooled_external_4",
                    "burden_group": grp,
                    "n": len(g_ids),
                    "delta_kappa4": round(float(bg["delta_mean"]), 6),
                    "ci_low": round(float(bg["ci_low"]), 6),
                    "ci_high": round(float(bg["ci_high"]), 6),
                    "slope": round(float(sl_p["slope"]), 6),
                    "slope_ci_low": round(float(sl_p["ci_low"]), 6),
                    "slope_ci_high": round(float(sl_p["ci_high"]), 6),
                }
            )

    written: dict[str, Path] = {}
    for fname, rows in (
        ("protocol2_metrics.csv", m1_rows),
        ("bland_altman.csv", ba_rows),
        ("hypotheses_h1.csv", h1_rows),
        ("hypotheses_h2.csv", h2_rows),
        ("hypotheses_h3.csv", h3_rows),
        ("hypotheses_h3_single_band.csv", h3_sb_rows),
        ("concepts_c1_c2.csv", c1_rows),
        ("subgroup_burden.csv", r1_rows),
        ("accuracy_posthoc.csv", acc_rows),
    ):
        if rows:
            p = tables_dir / fname
            _write_csv(p, rows)
            written[fname] = p
    return written


def evaluate_comparators(
    *,
    predictions_dir: Path,
    interim_dir: Path,
    tables_dir: Path,
    models: Sequence[str] = COMPARATOR_MODELS,
    seeds: Sequence[int] = SEEDS,
    repo_root: Path | None = None,
) -> Path:
    """Evaluate Protocol 1 comparator predictions and write ``comparators_metrics.csv``."""
    rows: list[dict[str, Any]] = []
    for dataset, split, ds_key, _, expected_n in TARGET_COHORTS:
        gt = _load_cohort_gt(
            dataset, split, interim_dir=interim_dir, eval_concepts_dir=None, repo_root=repo_root
        )
        y4, y5, sids = gt["y4"], gt["y5"], gt["sids"]
        for mname in models:
            per_seed_k4, per_seed_k5, per_seed_f1, per_seed_ece = [], [], [], []
            for seed in seeds:
                sdir = predictions_dir / dataset / mname / f"seed{seed}"
                p4_l, p5_l = [], []
                for rid in gt["record_ids"]:
                    with np.load(sdir / f"{rid}.npz", allow_pickle=False) as d:
                        p4_l.append(np.asarray(d["probs4"], dtype=np.float64))
                        p5_l.append(np.asarray(d["probs5"], dtype=np.float64))
                p4, p5 = np.vstack(p4_l), np.vstack(p5_l)
                pred4 = np.argmax(p4, axis=1).astype(np.int64)
                pred5 = np.argmax(p5, axis=1).astype(np.int64)
                per_seed_k4.append(kappa_per_subject(y4, pred4, sids))
                per_seed_k5.append(kappa5_per_subject(y5, pred5, sids))
                per_seed_f1.append(float(f1_scores(y4, pred4)["macro_f1"]))
                per_seed_ece.append(float(expected_calibration_error(y4, p4, n_bins=15)))
            agg_k4 = aggregate_across_seeds(per_seed_k4)
            agg_k5 = aggregate_across_seeds(per_seed_k5)
            ci_k4 = bootstrap_ci(agg_k4["per_subject_mean"], n_resamples=N_BOOT, seed=BOOT_SEED)
            rows.append(
                {
                    "dataset": ds_key,
                    "model": mname,
                    "n_subjects": expected_n,
                    "kappa4_mean": round(float(agg_k4["mean_across_subjects"]), 6),
                    "kappa4_seed_sd": round(float(agg_k4["seed_sd"]), 6),
                    "kappa4_ci_low": round(float(ci_k4["ci_low"]), 6),
                    "kappa4_ci_high": round(float(ci_k4["ci_high"]), 6),
                    "macro_f1_mean": round(float(np.mean(per_seed_f1)), 6),
                    "kappa5_mean": round(float(agg_k5["mean_across_subjects"]), 6),
                    "ece4_mean": round(float(np.mean(per_seed_ece)), 6),
                }
            )
    out = tables_dir / "comparators_metrics.csv"
    _write_csv(out, rows)
    return out


def _load_oof_fold(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        if "unique_subject_ids" in d.files and "subject_idx" in d.files:
            sids = d["unique_subject_ids"][d["subject_idx"]]
        else:
            sids = d["subject_id"]
        pred4 = (
            np.asarray(d["pred4"], dtype=np.int64)
            if "pred4" in d.files
            else np.argmax(d["probs4"], axis=1).astype(np.int64)
        )
        pred4_or = (
            np.asarray(d["pred4_oracle"], dtype=np.int64)
            if "pred4_oracle" in d.files
            else np.argmax(d["probs4_oracle"], axis=1).astype(np.int64)
        )
        pred4_nr = (
            np.asarray(d["pred4_no_res"], dtype=np.int64)
            if "pred4_no_res" in d.files
            else np.argmax(d["probs4_no_res"], axis=1).astype(np.int64)
        )
        return {
            "subject_id": sids.astype(str),
            "y4": np.asarray(d["y4"], dtype=np.int64),
            "pred4": pred4,
            "pred4_oracle": pred4_or,
            "pred4_no_res": pred4_nr,
            "mu": np.asarray(d["mu"], dtype=np.float64),
            "sigma": np.asarray(d["sigma"], dtype=np.float64),
            "concepts_true": np.asarray(d["concepts_true"], dtype=np.float64),
            "concept_mask": np.asarray(d["concept_mask"], dtype=bool),
        }


def evaluate_ablations(
    *,
    ablation_oof_dir: Path,
    tables_dir: Path,
    seeds: Sequence[int] = (0, 1, 2),
) -> Path:
    """Evaluate 5-fold CV x 3-seed OOF predictions for Table IV ablations."""
    subj_k4_by_variant: dict[str, dict[str, float]] = {}
    stats_by_variant: dict[str, dict[str, Any]] = {}

    for vname, code, label in ABLATION_DEFS:
        vdir = ablation_oof_dir / vname
        if not vdir.is_dir():
            raise FileNotFoundError(f"Ablation OOF folder not found: {vdir}")
        per_seed_k4, per_seed_or, per_seed_nr, per_seed_c1d, per_seed_c2 = [], [], [], [], []
        for seed in seeds:
            folds = [_load_oof_fold(vdir / f"seed{seed}" / f"fold{f}.npz") for f in range(5)]
            sids = np.concatenate([x["subject_id"] for x in folds])
            y4 = np.concatenate([x["y4"] for x in folds])
            pred4 = np.concatenate([x["pred4"] for x in folds])
            pred4_or = np.concatenate([x["pred4_oracle"] for x in folds])
            pred4_nr = np.concatenate([x["pred4_no_res"] for x in folds])
            mu = np.vstack([x["mu"] for x in folds])
            sigma = np.vstack([x["sigma"] for x in folds])
            c_true = np.vstack([x["concepts_true"] for x in folds])
            c_mask = np.concatenate([x["concept_mask"] for x in folds])

            per_seed_k4.append(kappa_per_subject(y4, pred4, sids))
            per_seed_or.append(kappa_per_subject(y4, pred4_or, sids))
            per_seed_nr.append(kappa_per_subject(y4, pred4_nr, sids))
            per_seed_c1d.append(
                spearman_per_subject(mu[:, 0], c_true[:, 0], sids, stages=y4, artifact_mask=~c_mask)
            )
            if vname != "mse":
                k_dim = mu.shape[1]
                valid = (y4 != IGNORE_LABEL) & c_mask
                inside = np.abs(c_true[:, :k_dim] - mu) <= (1.96 * sigma)
                cov_map = {}
                for sid in sorted(set(sids.tolist())):
                    ms = (sids == sid) & valid
                    cov_map[str(sid)] = float(np.mean(inside[ms])) if np.any(ms) else float("nan")
                per_seed_c2.append(cov_map)

        agg_k4 = aggregate_across_seeds(per_seed_k4)
        agg_or = aggregate_across_seeds(per_seed_or)
        agg_nr = aggregate_across_seeds(per_seed_nr)
        agg_c1 = aggregate_across_seeds(per_seed_c1d)
        c2_val = (
            float(aggregate_across_seeds(per_seed_c2)["mean_across_subjects"])
            if per_seed_c2
            else float("nan")
        )
        subj_k4_by_variant[vname] = agg_k4["per_subject_mean"]
        stats_by_variant[vname] = {
            "variant": vname,
            "code": code,
            "display_name": label,
            "kappa4_mean": float(agg_k4["mean_across_subjects"]),
            "kappa4_seed_sd": float(agg_k4["seed_sd"]),
            "c1_delta_wnrem": float(agg_c1["mean_across_subjects"]),
            "kappa4_oracle": float(agg_or["mean_across_subjects"]),
            "kappa4_zero_res": float(agg_nr["mean_across_subjects"]),
            "c2_coverage_mean": c2_val,
        }

    ref_subj = subj_k4_by_variant["specsleep_lr_high"]
    rows: list[dict[str, Any]] = []
    for vname, _, _ in ABLATION_DEFS:
        st = stats_by_variant[vname]
        if vname == "specsleep_lr_high":
            dk, lo, hi = 0.0, 0.0, 0.0
        else:
            pb = paired_bootstrap(subj_k4_by_variant[vname], ref_subj, n_resamples=N_BOOT, seed=BOOT_SEED)
            dk, lo, hi = float(pb["delta_mean"]), float(pb["ci_low"]), float(pb["ci_high"])
        rows.append(
            {
                "variant": vname,
                "code": st["code"],
                "display_name": st["display_name"],
                "kappa4_mean": round(st["kappa4_mean"], 6),
                "kappa4_seed_sd": round(st["kappa4_seed_sd"], 6),
                "delta_kappa4": round(dk, 6),
                "delta_ci_low": round(lo, 6),
                "delta_ci_high": round(hi, 6),
                "c1_delta_wnrem": round(st["c1_delta_wnrem"], 6),
                "kappa4_oracle": round(st["kappa4_oracle"], 6),
                "kappa4_zero_res": round(st["kappa4_zero_res"], 6),
                "c2_coverage_mean": (
                    round(st["c2_coverage_mean"], 6) if np.isfinite(st["c2_coverage_mean"]) else ""
                ),
            }
        )
    out = tables_dir / "ablations_dev.csv"
    _write_csv(out, rows)
    return out
