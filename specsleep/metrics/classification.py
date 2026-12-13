"""Classification metrics (Cohen's kappa, macro-F1, and 4-class accuracy)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from sklearn.metrics import f1_score

from specsleep.constants import IGNORE_LABEL, STAGE_4_LABELS, STAGE_5_LABELS


def _validate_class_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int,
    ignore_label: int,
) -> tuple[np.ndarray, np.ndarray]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    if yt.ndim != 1 or yp.ndim != 1 or yt.shape != yp.shape:
        raise ValueError(
            f"y_true and y_pred must be 1D arrays of equal shape; got {yt.shape} and {yp.shape}"
        )
    if num_classes < 2:
        raise ValueError(f"num_classes must be >= 2, got {num_classes}")

    valid_mask = yt != ignore_label
    yt_valid = yt[valid_mask].astype(np.int64, copy=False)
    yp_valid = yp[valid_mask].astype(np.int64, copy=False)

    if yt_valid.size > 0:
        if np.any((yt_valid < 0) | (yt_valid >= num_classes)):
            bad = np.unique(yt_valid[(yt_valid < 0) | (yt_valid >= num_classes)]).tolist()
            raise ValueError(f"Invalid y_true values {bad} outside [0, {num_classes - 1}]")
        if np.any((yp_valid < 0) | (yp_valid >= num_classes)):
            bad = np.unique(yp_valid[(yp_valid < 0) | (yp_valid >= num_classes)]).tolist()
            raise ValueError(f"Invalid y_pred values {bad} outside [0, {num_classes - 1}]")
    return yt_valid, yp_valid


def cohen_kappa(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 4,
    ignore_label: int = IGNORE_LABEL,
) -> float:
    """Compute unweighted Cohen's kappa on a single sequence, ignoring ``ignore_label``."""
    yt, yp = _validate_class_labels(y_true, y_pred, num_classes, ignore_label)
    n = yt.size
    if n == 0:
        return float("nan")

    flat_idx = yt * num_classes + yp
    cm = (
        np.bincount(flat_idx, minlength=num_classes * num_classes)
        .reshape(num_classes, num_classes)
        .astype(np.float64)
    )

    sum_rows = cm.sum(axis=1)
    sum_cols = cm.sum(axis=0)
    expected = np.outer(sum_rows, sum_cols) / float(n)

    w_offdiag = 1.0 - np.eye(num_classes, dtype=np.float64)
    denom = float(np.sum(expected * w_offdiag))
    if denom == 0.0:
        return float("nan")
    numer = float(np.sum(cm * w_offdiag))
    return float(1.0 - numer / denom)


def _kappa_by_subject(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    num_classes: int,
    ignore_label: int,
) -> dict[str, float]:
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    sids = np.asarray(subject_ids)
    if yt.ndim != 1 or yp.ndim != 1 or sids.ndim != 1 or not (yt.shape == yp.shape == sids.shape):
        raise ValueError("y_true, y_pred, and subject_ids must be 1D arrays of equal length")
    if yt.size == 0:
        return {}

    sids_str = np.asarray([str(s) for s in sids], dtype=object)
    unique_subjects = sorted(set(sids_str.tolist()))
    return {
        sid: cohen_kappa(
            yt[sids_str == sid],
            yp[sids_str == sid],
            num_classes=num_classes,
            ignore_label=ignore_label,
        )
        for sid in unique_subjects
    }


def kappa_per_subject(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    ignore_label: int = IGNORE_LABEL,
) -> dict[str, float]:
    """Compute 4-class Cohen's kappa per subject."""
    return _kappa_by_subject(y_true, y_pred, subject_ids, num_classes=4, ignore_label=ignore_label)


def kappa5_per_subject(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    ignore_label: int = IGNORE_LABEL,
) -> dict[str, float]:
    """Compute 5-class AASM Cohen's kappa per subject."""
    return _kappa_by_subject(y_true, y_pred, subject_ids, num_classes=5, ignore_label=ignore_label)


def accuracy_per_subject(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subject_ids: np.ndarray,
    num_classes: int = 4,
    ignore_label: int = IGNORE_LABEL,
) -> dict[str, float]:
    """Compute per-subject accuracy on valid epochs (post hoc descriptive metric)."""
    yt = np.asarray(y_true)
    yp = np.asarray(y_pred)
    sids = np.asarray(subject_ids)
    if yt.ndim != 1 or yp.ndim != 1 or sids.ndim != 1 or not (yt.shape == yp.shape == sids.shape):
        raise ValueError("y_true, y_pred, and subject_ids must be 1D arrays of equal length")
    if yt.size == 0:
        return {}

    sids_str = np.asarray([str(s) for s in sids], dtype=object)
    unique_subjects = sorted(set(sids_str.tolist()))
    result: dict[str, float] = {}
    for sid in unique_subjects:
        mask = sids_str == sid
        yt_v, yp_v = _validate_class_labels(yt[mask], yp[mask], num_classes, ignore_label)
        result[sid] = float(np.mean(yt_v == yp_v)) if yt_v.size > 0 else float("nan")
    return result


def f1_scores(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    num_classes: int = 4,
    ignore_label: int = IGNORE_LABEL,
) -> dict[str, Any]:
    """Compute macro-F1 and per-class F1 scores."""
    yt, yp = _validate_class_labels(y_true, y_pred, num_classes, ignore_label)
    if num_classes == 4:
        label_names = [STAGE_4_LABELS[c] for c in range(4)]
    elif num_classes == 5:
        label_names = [STAGE_5_LABELS[c] for c in range(5)]
    else:
        label_names = [str(c) for c in range(num_classes)]

    if yt.size == 0:
        nan_arr = np.full(num_classes, np.nan, dtype=np.float64)
        return {
            "macro_f1": float("nan"),
            "per_class": {name: float("nan") for name in label_names},
            "per_class_array": nan_arr,
            "support": {name: 0 for name in label_names},
            "n_valid_epochs": 0,
        }

    labels = list(range(num_classes))
    per_class_arr = np.asarray(
        f1_score(yt, yp, labels=labels, average=None, zero_division=0.0),
        dtype=np.float64,
    )
    supports = np.bincount(yt, minlength=num_classes)
    return {
        "macro_f1": float(np.mean(per_class_arr)),
        "per_class": {name: float(per_class_arr[i]) for i, name in enumerate(label_names)},
        "per_class_array": per_class_arr,
        "support": {name: int(supports[i]) for i, name in enumerate(label_names)},
        "n_valid_epochs": int(yt.size),
    }


def aggregate_subject_scores(scores: Mapping[str, float]) -> dict[str, float]:
    """Summarize per-subject scores across finite subjects."""
    vals = np.asarray([float(v) for v in scores.values()], dtype=np.float64)
    n_total = int(vals.size)
    finite = vals[np.isfinite(vals)]
    n_valid = int(finite.size)
    if n_valid == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "sd": float("nan"),
            "n_total": float(n_total),
            "n_valid": 0.0,
            "n_nan": float(n_total),
        }
    return {
        "mean": float(np.mean(finite)),
        "median": float(np.median(finite)),
        "sd": float(np.std(finite, ddof=1)) if n_valid >= 2 else 0.0,
        "n_total": float(n_total),
        "n_valid": float(n_valid),
        "n_nan": float(n_total - n_valid),
    }


def aggregate_across_seeds(
    per_seed_scores: Sequence[Mapping[str, float]],
) -> dict[str, Any]:
    """Average per-subject metrics across seeds first, then summarize over subjects."""
    if not per_seed_scores:
        raise ValueError("per_seed_scores must be a non-empty sequence")

    ref_keys = sorted(str(k) for k in per_seed_scores[0].keys())
    ref_set = set(ref_keys)
    for idx, seed_map in enumerate(per_seed_scores[1:], start=1):
        keys_i = {str(k) for k in seed_map.keys()}
        if keys_i != ref_set:
            raise ValueError(f"Subject keys mismatch between seed 0 and seed {idx}")

    normalized_seeds = [{str(k): float(v) for k, v in sm.items()} for sm in per_seed_scores]
    per_subject_mean: dict[str, float] = {}
    for sid in ref_keys:
        vals = np.asarray([sm[sid] for sm in normalized_seeds], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        per_subject_mean[sid] = float(np.mean(finite)) if finite.size > 0 else float("nan")

    seed_means: list[float] = []
    for sm in normalized_seeds:
        vals = np.asarray([sm[sid] for sid in ref_keys], dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        seed_means.append(float(np.mean(finite)) if finite.size > 0 else float("nan"))

    seed_means_arr = np.asarray(seed_means, dtype=np.float64)
    finite_seed_means = seed_means_arr[np.isfinite(seed_means_arr)]
    subj_summary = aggregate_subject_scores(per_subject_mean)

    seed_mean = float(np.mean(finite_seed_means)) if finite_seed_means.size > 0 else float("nan")
    if finite_seed_means.size >= 2:
        seed_sd = float(np.std(finite_seed_means, ddof=1))
    elif finite_seed_means.size == 1:
        seed_sd = 0.0
    else:
        seed_sd = float("nan")

    return {
        "per_subject_mean": per_subject_mean,
        "mean_across_subjects": subj_summary["mean"],
        "median_across_subjects": subj_summary["median"],
        "sd_across_subjects": subj_summary["sd"],
        "seed_means": seed_means,
        "seed_mean": seed_mean,
        "seed_sd": seed_sd,
        "n_seeds": len(normalized_seeds),
        "n_subjects": len(ref_keys),
        "n_valid_subjects": int(subj_summary["n_valid"]),
    }
