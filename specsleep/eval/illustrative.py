"""Data builders for publication figure panels (Fig. 1(a, c), Fig. 2(c, d), Fig. 3(a, c, d), Fig. 4(c, d))."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

from specsleep.constants import IGNORE_LABEL
from specsleep.data.splits import load_cinc_split
from specsleep.eeg_concepts.spectral import load_record_concepts
from specsleep.eval.inference import (
    SEEDS,
    TARGET_COHORTS,
    _load_record_ecg_inputs,
    get_cohort_records,
    infer_record_protocol2,
    load_protocol2_model,
)
from specsleep.metrics import aggregate_across_seeds, bootstrap_ci, kappa_per_subject
from specsleep.models.specsleep_model import IG_DEFAULT_STEPS
from specsleep.train.trainer import resolve_device
from specsleep.utils.palette import BAND_ORDER as BAND_NAMES


@dataclass
class NightBundle:
    """In-memory bundle of signals, tokens, predictions, and attributions for one night."""

    group: str
    record_id: str
    meta: dict[str, Any]
    labels_df: pd.DataFrame
    night_df: pd.DataFrame
    beats: dict[str, np.ndarray]
    windows_x: np.ndarray
    windows_mask: np.ndarray
    ig_gk: np.ndarray
    ig_mask: np.ndarray
    pred: dict[str, np.ndarray]
    ecg_fs: float
    epoch_starts_s: np.ndarray
    rhos: dict[str, float]


def _load_oof_fold_kappa(variant_dir: Path, seeds: tuple[int, ...]) -> dict[str, float] | None:
    """Compute subject-averaged full, oracle, and zero-residual kappa4 from saved OOF folds."""
    available_seeds = [s for s in seeds if (variant_dir / f"seed{s}" / "fold0.npz").is_file()]
    if not available_seeds:
        return None
    full_seeds: list[dict[str, float]] = []
    oracle_seeds: list[dict[str, float]] = []
    nores_seeds: list[dict[str, float]] = []
    for seed in available_seeds:
        y4_all, p_full_all, p_or_all, p_nr_all, sid_all = [], [], [], [], []
        for fold in range(5):
            fpath = variant_dir / f"seed{seed}" / f"fold{fold}.npz"
            if not fpath.is_file():
                return None
            with np.load(fpath, allow_pickle=False) as d:
                u_sids = d["unique_subject_ids"].astype(str)
                sids = u_sids[np.asarray(d["subject_idx"], dtype=np.int64)]
                y4_all.append(np.asarray(d["y4"], dtype=np.int64))
                p_full_all.append(np.asarray(d["pred4"], dtype=np.int64))
                p_or_all.append(np.asarray(d["pred4_oracle"], dtype=np.int64))
                p_nr_all.append(np.asarray(d["pred4_no_res"], dtype=np.int64))
                sid_all.append(sids)
        y4 = np.concatenate(y4_all)
        sids_cat = np.concatenate(sid_all)
        full_seeds.append(kappa_per_subject(y4, np.concatenate(p_full_all), sids_cat))
        oracle_seeds.append(kappa_per_subject(y4, np.concatenate(p_or_all), sids_cat))
        nores_seeds.append(kappa_per_subject(y4, np.concatenate(p_nr_all), sids_cat))

    return {
        "kappa4_full": float(aggregate_across_seeds(full_seeds)["mean_across_subjects"]),
        "kappa4_oracle": float(aggregate_across_seeds(oracle_seeds)["mean_across_subjects"]),
        "kappa4_no_res": float(aggregate_across_seeds(nores_seeds)["mean_across_subjects"]),
        "n_seeds": float(len(available_seeds)),
    }


def compute_residual_tradeoff_df(
    h3_df: pd.DataFrame,
    ablation_oof_dir: Path | None = None,
    ablations_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build the residual-faithfulness trade-off table for Fig. 4(c)."""
    rows: list[dict[str, Any]] = []
    dev_variants = (
        ("no_residual", (0, 1, 2)),
        ("specsleep_lr_high", (0, 1, 2, 3, 4)),
        ("specsleep", (0, 1, 2, 3, 4)),
        ("free_residual", (0, 1, 2)),
    )
    abl_by_v = (
        ablations_df.set_index("variant")
        if ablations_df is not None and "variant" in ablations_df.columns
        else None
    )

    for vname, seeds in dev_variants:
        stats: dict[str, float] | None = None
        if vname in ("no_residual", "free_residual") and abl_by_v is not None and vname in abl_by_v.index:
            r = abl_by_v.loc[vname]
            stats = {
                "kappa4_full": float(r["kappa4_mean"]),
                "kappa4_oracle": float(r["kappa4_oracle"]),
                "kappa4_no_res": float(r["kappa4_zero_res"]),
            }
        elif ablation_oof_dir is not None and (ablation_oof_dir / vname).is_dir():
            stats = _load_oof_fold_kappa(ablation_oof_dir / vname, seeds)
        if stats is None and abl_by_v is not None and vname in abl_by_v.index:
            r = abl_by_v.loc[vname]
            stats = {
                "kappa4_full": float(r["kappa4_mean"]),
                "kappa4_oracle": float(r["kappa4_oracle"]),
                "kappa4_no_res": float(r["kappa4_zero_res"]),
            }
        if stats is not None:
            rows.append(
                {
                    "dataset": "cinc2018_dev_oof",
                    "model": vname,
                    "kappa4_full": stats["kappa4_full"],
                    "kappa4_no_res": stats["kappa4_no_res"],
                    "kappa4_oracle": stats["kappa4_oracle"],
                }
            )

    for ds_key in ("cinc2018_test", "hmc", "isruc", "cap", "ucddb"):
        for mname in ("specsleep", "specsleep_lr_high"):
            sub = h3_df.loc[(h3_df["dataset"] == ds_key) & (h3_df["model"] == mname)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            rows.append(
                {
                    "dataset": ds_key,
                    "model": mname,
                    "kappa4_full": float(r["full_kappa4"]),
                    "kappa4_no_res": float(r["no_res_kappa4"]),
                    "kappa4_oracle": float(r["oracle_kappa4"]),
                }
            )
    return pd.DataFrame(rows)


def compute_subject_level_figure_data(
    *,
    predictions_dir: Path,
    interim_dir: Path,
    eval_concepts_dir: Path,
    metrics_dir: Path,
    repo_root: Path,
) -> dict[str, Any]:
    """Compute per-subject kappa4 (Fig. 2c), external CM (Fig. 2d), and C1/C2 CIs (Fig. 3a, c)."""
    p2_df = pd.read_csv(metrics_dir / "protocol2_metrics.csv")
    c1_df = pd.read_csv(metrics_dir / "concepts_c1_c2.csv")

    scatter_records: list[dict[str, Any]] = []
    cm_ext = np.zeros((4, 4), dtype=np.float64)
    c1_ci_table: dict[tuple[str, str], dict[str, float]] = {}
    c2_ci_table: dict[tuple[str, str], dict[str, float]] = {}

    for ds, split, ds_key, _, _ in TARGET_COHORTS:
        rids, sids_list, _ = get_cohort_records(ds, split, repo_root=repo_root)
        smap = dict(zip(rids, sids_list, strict=True))

        y4_parts, sid_parts, c_parts, m_parts = [], [], [], []
        for rid in rids:
            lbl = pd.read_csv(interim_dir / ds / rid / "labels.csv")
            in_m = lbl["in_metric"].astype(bool).to_numpy()
            y4 = np.where(in_m, lbl["stage4"].to_numpy(dtype=np.int64), IGNORE_LABEL)
            cd = load_record_concepts(eval_concepts_dir / ds / "concepts", rid)
            y4_parts.append(y4)
            sid_parts.append(np.full(len(y4), smap[rid], dtype=object))
            c_parts.append(cd["concepts"].astype(np.float64))
            m_parts.append(cd["mask"].astype(bool))
        y4 = np.concatenate(y4_parts)
        sids = np.concatenate(sid_parts)
        c_true = np.vstack(c_parts)
        c_mask = np.concatenate(m_parts)
        valid_global = (y4 != IGNORE_LABEL) & c_mask
        unique_sids = sorted(set(sids.tolist()))

        subj_k4_by_model: dict[str, dict[str, float]] = {}
        for model in ("specsleep", "cnn_bigru_edr"):
            per_seed_k4: list[dict[str, float]] = []
            per_seed_c1: dict[str, list[dict[str, float]]] = {b: [] for b in BAND_NAMES}
            per_seed_c2: dict[str, list[dict[str, float]]] = {b: [] for b in BAND_NAMES}

            for seed in SEEDS:
                sdir = predictions_dir / ds / model / f"seed{seed}"
                p4_list, mu_list, sig_list = [], [], []
                for rid in rids:
                    with np.load(sdir / f"{rid}.npz", allow_pickle=False) as d:
                        p4_list.append(np.asarray(d["probs4"], dtype=np.float64))
                        if model == "specsleep":
                            mu_list.append(np.asarray(d["mu"], dtype=np.float64))
                            sig_list.append(np.asarray(d["sigma"], dtype=np.float64))
                p4 = np.vstack(p4_list)
                pred4 = np.argmax(p4, axis=1).astype(np.int64)
                per_seed_k4.append(kappa_per_subject(y4, pred4, sids))

                if model == "specsleep" and split == "external":
                    vm = y4 != IGNORE_LABEL
                    yt, yp = y4[vm], pred4[vm]
                    for a in range(4):
                        for b in range(4):
                            cm_ext[a, b] += float(np.sum((yt == a) & (yp == b)))

                if model == "specsleep":
                    mu = np.vstack(mu_list)
                    sig = np.vstack(sig_list)
                    inside = np.abs(c_true - mu) <= (1.96 * sig)
                    for b_i, bname in enumerate(BAND_NAMES):
                        m_c1: dict[str, float] = {}
                        m_c2: dict[str, float] = {}
                        for sid in unique_sids:
                            ms = (sids == sid) & valid_global
                            n_m = int(np.sum(ms))
                            if (
                                n_m >= 3
                                and float(np.std(mu[ms, b_i])) > 1e-12
                                and float(np.std(c_true[ms, b_i])) > 1e-12
                            ):
                                rv = float(spearmanr(mu[ms, b_i], c_true[ms, b_i])[0])
                                m_c1[sid] = rv if np.isfinite(rv) else float("nan")
                            else:
                                m_c1[sid] = float("nan")
                            m_c2[sid] = float(np.mean(inside[ms, b_i])) if n_m > 0 else float("nan")
                        per_seed_c1[bname].append(m_c1)
                        per_seed_c2[bname].append(m_c2)

            agg = aggregate_across_seeds(per_seed_k4)
            subj_k4_by_model[model] = agg["per_subject_mean"]
            ref_k4 = float(
                p2_df.loc[
                    (p2_df["dataset"] == ds_key) & (p2_df["model"] == model), "kappa4_mean"
                ].iloc[0]
            )
            if abs(float(agg["mean_across_subjects"]) - ref_k4) > 1e-5:
                raise RuntimeError(f"kappa4 mismatch on {ds_key}/{model}")

            if model == "specsleep":
                for bname in BAND_NAMES:
                    s_c1 = np.asarray(
                        [
                            float(np.nanmean([m[s] for m in per_seed_c1[bname]]))
                            for s in unique_sids
                        ],
                        dtype=np.float64,
                    )
                    s_c2 = np.asarray(
                        [
                            float(np.nanmean([m[s] for m in per_seed_c2[bname]]))
                            for s in unique_sids
                        ],
                        dtype=np.float64,
                    )
                    ref_row = c1_df.loc[
                        (c1_df["dataset"] == ds_key)
                        & (c1_df["model"] == model)
                        & (c1_df["band"] == bname)
                    ].iloc[0]
                    if (
                        abs(float(np.nanmean(s_c1)) - float(ref_row["c1_rho_mean"])) > 1e-5
                        or abs(float(np.nanmean(s_c2)) - float(ref_row["c2_cov_95"])) > 1e-5
                    ):
                        raise RuntimeError(f"C1/C2 mismatch on {ds_key}/{bname}")

                    ci1 = bootstrap_ci(s_c1[np.isfinite(s_c1)], n_resamples=2000, seed=0)
                    ci2 = bootstrap_ci(s_c2[np.isfinite(s_c2)], n_resamples=2000, seed=0)
                    c1_ci_table[(ds_key, bname)] = {
                        "mean": float(ref_row["c1_rho_mean"]),
                        "ci_low": float(ci1["ci_low"]),
                        "ci_high": float(ci1["ci_high"]),
                    }
                    c2_ci_table[(ds_key, bname)] = {
                        "mean": float(ref_row["c2_cov_95"]),
                        "ci_low": float(ci2["ci_low"]),
                        "ci_high": float(ci2["ci_high"]),
                    }

        for sid in unique_sids:
            scatter_records.append(
                {
                    "dataset": ds_key,
                    "k4_specsleep": subj_k4_by_model["specsleep"][sid],
                    "k4_baseline": subj_k4_by_model["cnn_bigru_edr"][sid],
                }
            )

    cm_row_norm = cm_ext / cm_ext.sum(axis=1, keepdims=True)
    return {
        "scatter_df": pd.DataFrame(scatter_records),
        "cm_ext_norm": cm_row_norm,
        "c1_ci": c1_ci_table,
        "c2_ci": c2_ci_table,
    }


def select_illustrative_nights(
    *,
    predictions_dir: Path,
    interim_dir: Path,
    repo_root: Path,
) -> dict[str, dict[str, Any]]:
    """Deterministically select low- and high-burden CinC test nights closest to median kappa4."""
    sp = load_cinc_split(repo_root=repo_root)
    test_df = sp.loc[sp["split"] == "test"].sort_values("record_id").copy()
    rids = test_df["record_id"].astype(str).tolist()
    sids = test_df["subject_id"].astype(str).tolist()

    y4_parts, p4_parts, sid_parts = [], [], []
    sdir = predictions_dir / "cinc2018" / "specsleep" / "seed0"
    for rid, sid in zip(rids, sids, strict=True):
        lbl = pd.read_csv(interim_dir / "cinc2018" / rid / "labels.csv")
        in_m = lbl["in_metric"].astype(bool).to_numpy()
        y4 = np.where(in_m, lbl["stage4"].to_numpy(dtype=np.int64), IGNORE_LABEL)
        with np.load(sdir / f"{rid}.npz", allow_pickle=False) as d:
            p4 = np.argmax(np.asarray(d["probs4"], dtype=np.float64), axis=1).astype(np.int64)
        y4_parts.append(y4)
        p4_parts.append(p4)
        sid_parts.append(np.full(len(y4), sid, dtype=object))

    k4_map = kappa_per_subject(
        np.concatenate(y4_parts), np.concatenate(p4_parts), np.concatenate(sid_parts)
    )

    selected: dict[str, dict[str, Any]] = {}
    for grp in ("low", "high"):
        sub = test_df.loc[test_df["burden_group"] == grp].copy()
        sub["kappa4_seed0"] = sub["subject_id"].astype(str).map(k4_map)
        sub = sub[np.isfinite(sub["kappa4_seed0"].to_numpy(dtype=np.float64))]
        med = float(np.median(sub["kappa4_seed0"].to_numpy(dtype=np.float64)))
        sub["abs_diff"] = np.abs(sub["kappa4_seed0"] - med)
        sub = sub.sort_values(["abs_diff", "record_id"], ascending=[True, True])
        top = sub.iloc[0]
        selected[grp] = {
            "group": grp,
            "record_id": str(top["record_id"]),
            "subject_id": str(top["subject_id"]),
            "ectopic_burden_pct": float(top["burden_pct"]),
            "kappa4_seed0": float(top["kappa4_seed0"]),
            "group_median_kappa4_seed0": med,
        }
    return selected


def build_illustrative_bundles(
    *,
    selected: dict[str, dict[str, Any]],
    processed_dir: Path,
    interim_dir: Path,
    eval_concepts_dir: Path,
    checkpoint_dir: Path,
    predictions_dir: Path,
    repo_root: Path,
    device: torch.device | None = None,
) -> dict[str, NightBundle]:
    """Compute exact 5-class oracle probabilities and 32-step IG for the 2 illustrative nights."""
    dev = device if device is not None else resolve_device()
    model, cfg, scaler, ckpt = load_protocol2_model(
        "specsleep", 0, checkpoint_dir=checkpoint_dir, repo_root=repo_root, device=dev
    )

    bundles: dict[str, NightBundle] = {}
    for grp, info in selected.items():
        rid = str(info["record_id"])
        rec_in = _load_record_ecg_inputs(
            "cinc2018", rid, processed_dir=processed_dir, interim_dir=interim_dir
        )
        cdata = load_record_concepts(eval_concepts_dir / "cinc2018" / "concepts", rid)
        pred = infer_record_protocol2(
            model,
            "specsleep",
            cfg,
            scaler,
            ckpt,
            rec_in,
            device=dev,
            oracle_concepts=cdata["concepts"],
            oracle_mask=cdata["mask"],
            compute_ig=True,
            ig_steps=IG_DEFAULT_STEPS,
        )

        saved_path = predictions_dir / "cinc2018" / "specsleep" / "seed0" / f"{rid}.npz"
        if saved_path.is_file():
            with np.load(saved_path, allow_pickle=False) as saved:
                mu_err = float(np.max(np.abs(pred["mu"] - saved["mu"])))
                if mu_err > 1e-4:
                    raise RuntimeError(f"Illustrative mu mismatch on {rid}: {mu_err}")

        beat_mask = rec_in["mask"].astype(bool)
        pad_mask = ~beat_mask
        if np.any(pad_mask):
            pad_err = float(np.max(np.abs(pred["g_k"][pad_mask])))
            if pad_err != 0.0:
                raise RuntimeError(f"Non-zero IG on padded beats for {rid}: {pad_err}")

        meta = json.loads((interim_dir / "cinc2018" / rid / "meta.json").read_text(encoding="utf-8"))
        labels_df = pd.read_csv(interim_dir / "cinc2018" / rid / "labels.csv")
        in_m = labels_df["in_metric"].astype(bool).to_numpy()
        y4 = np.where(in_m, labels_df["stage4"].to_numpy(dtype=np.int64), IGNORE_LABEL)
        y5 = np.where(in_m, labels_df["stage5"].to_numpy(dtype=np.int64), IGNORE_LABEL)

        mu = pred["mu"]
        sigma = pred["sigma"]
        c_true = cdata["concepts"]
        c_mask = cdata["mask"].astype(bool)

        df_dict: dict[str, Any] = {
            "epoch_idx": labels_df["epoch_idx"].to_numpy(dtype=np.int32),
            "in_metric": in_m,
            "y_true4": y4,
            "y_true5": y5,
            "pred4": pred["pred4"],
            "pred5": pred["pred5"],
            "concept_mask": c_mask,
        }
        valid = (y4 != IGNORE_LABEL) & c_mask
        rhos: dict[str, float] = {}
        for b_i, bname in enumerate(BAND_NAMES):
            df_dict[f"mu_{bname}"] = mu[:, b_i]
            df_dict[f"sigma_{bname}"] = sigma[:, b_i]
            df_dict[f"true_{bname}"] = c_true[:, b_i]
            rhos[bname] = float(spearmanr(mu[valid, b_i], c_true[valid, b_i])[0])

        ecg_fs = float(meta["ecg_fs"])
        epoch_starts_s = labels_df["start_sample"].to_numpy(dtype=np.float64) / ecg_fs
        bundles[grp] = NightBundle(
            group=grp,
            record_id=rid,
            meta=meta,
            labels_df=labels_df,
            night_df=pd.DataFrame(df_dict),
            beats=rec_in["beats"],
            windows_x=rec_in["X"],
            windows_mask=beat_mask,
            ig_gk=pred["g_k"],
            ig_mask=beat_mask,
            pred=pred,
            ecg_fs=ecg_fs,
            epoch_starts_s=epoch_starts_s,
            rhos=rhos,
        )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return bundles
