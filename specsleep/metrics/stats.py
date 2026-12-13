"""Subject-level bootstrap confidence intervals and ectopic-burden subgroup summaries."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

BURDEN_GROUP_ORDER: tuple[str, ...] = ("low", "mid", "high")
BURDEN_GROUP_RANK: dict[str, int] = {"low": 0, "mid": 1, "high": 2}


def _align_scores(
    scores_a: np.ndarray | Mapping[str, float],
    scores_b: np.ndarray | Mapping[str, float] | None = None,
    strata: Sequence[str] | np.ndarray | Mapping[str, str] | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    if isinstance(scores_a, Mapping):
        keys_a = {str(k): float(v) for k, v in scores_a.items()}
        if scores_b is not None:
            if not isinstance(scores_b, Mapping):
                raise TypeError("When scores_a is a Mapping, scores_b must also be a Mapping")
            keys_b = {str(k): float(v) for k, v in scores_b.items()}
            common_ids = sorted(set(keys_a.keys()) & set(keys_b.keys()))
            arr_a = np.asarray([keys_a[s] for s in common_ids], dtype=np.float64)
            arr_b: np.ndarray | None = np.asarray([keys_b[s] for s in common_ids], dtype=np.float64)
        else:
            common_ids = sorted(keys_a.keys())
            arr_a = np.asarray([keys_a[s] for s in common_ids], dtype=np.float64)
            arr_b = None

        if strata is not None:
            if not isinstance(strata, Mapping):
                raise TypeError("When scores_a is a Mapping, strata must also be a Mapping")
            strata_map = {str(k): str(v) for k, v in strata.items()}
            arr_strata: np.ndarray | None = np.asarray(
                [strata_map[s] for s in common_ids], dtype=object
            )
        else:
            arr_strata = None
    else:
        arr_a = np.asarray(scores_a, dtype=np.float64)
        arr_b = np.asarray(scores_b, dtype=np.float64) if scores_b is not None else None
        arr_strata = (
            np.asarray([str(s) for s in strata], dtype=object) if strata is not None else None
        )

    valid = np.isfinite(arr_a)
    if arr_b is not None:
        valid &= np.isfinite(arr_b)

    return (
        arr_a[valid],
        arr_b[valid] if arr_b is not None else None,
        arr_strata[valid] if arr_strata is not None else None,
    )


def _sample_bootstrap_indices(
    n: int,
    n_resamples: int,
    rng: np.random.Generator,
    strata: np.ndarray | None = None,
) -> np.ndarray:
    if strata is None:
        return rng.integers(0, n, size=(n_resamples, n))

    unique_strata = sorted(set(strata.tolist()))
    blocks: list[np.ndarray] = []
    for st in unique_strata:
        idx_st = np.flatnonzero(strata == st)
        k = idx_st.size
        blocks.append(idx_st[rng.integers(0, k, size=(n_resamples, k))])
    return np.concatenate(blocks, axis=1)


def bootstrap_ci(
    scores: np.ndarray | Mapping[str, float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    strata: Sequence[str] | np.ndarray | Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Compute subject-level bootstrap mean and percentile CI."""
    arr, _, arr_strata = _align_scores(scores, None, strata)
    n = arr.size
    if n == 0:
        return {
            "mean": float("nan"),
            "median": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "half_width": float("nan"),
            "n_subjects": 0.0,
        }

    rng = np.random.default_rng(seed)
    idx = _sample_bootstrap_indices(n, n_resamples, rng, strata=arr_strata)
    boot_means = np.mean(arr[idx], axis=1)
    alpha = 1.0 - ci
    ci_low, ci_high = np.percentile(boot_means, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "mean": float(np.mean(arr)),
        "median": float(np.median(arr)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "half_width": float(0.5 * (ci_high - ci_low)),
        "n_subjects": float(n),
    }


def paired_bootstrap(
    scores_a: np.ndarray | Mapping[str, float],
    scores_b: np.ndarray | Mapping[str, float],
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    strata: Sequence[str] | np.ndarray | Mapping[str, str] | None = None,
) -> dict[str, float]:
    """Compute subject-level paired bootstrap difference and percentile CI."""
    arr_a, arr_b, arr_strata = _align_scores(scores_a, scores_b, strata)
    assert arr_b is not None
    n = arr_a.size
    if n == 0:
        return {
            "delta_mean": float("nan"),
            "delta_median": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "half_width": float("nan"),
            "mean_a": float("nan"),
            "mean_b": float("nan"),
            "n_subjects": 0.0,
        }

    diffs = arr_a - arr_b
    rng = np.random.default_rng(seed)
    idx = _sample_bootstrap_indices(n, n_resamples, rng, strata=arr_strata)
    boot_deltas = np.mean(diffs[idx], axis=1)
    alpha = 1.0 - ci
    ci_low, ci_high = np.percentile(boot_deltas, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
    return {
        "delta_mean": float(np.mean(diffs)),
        "delta_median": float(np.median(diffs)),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "half_width": float(0.5 * (ci_high - ci_low)),
        "mean_a": float(np.mean(arr_a)),
        "mean_b": float(np.mean(arr_b)),
        "n_subjects": float(n),
    }


def _ols_slope(ranks: np.ndarray, values: np.ndarray) -> float:
    r = ranks.astype(np.float64, copy=False)
    v = values.astype(np.float64, copy=False)
    if r.size < 2:
        return float("nan")
    rc = r - np.mean(r)
    denom = float(np.dot(rc, rc))
    if denom == 0.0:
        return float("nan")
    return float(np.dot(rc, v - np.mean(v)) / denom)


def scores_by_group(
    scores: Mapping[str, float],
    groups: Mapping[str, str],
    group_order: Sequence[str] = BURDEN_GROUP_ORDER,
) -> dict[str, dict[str, float]]:
    """Aggregate subject-level scores by ectopic-burden group (low <1%, mid 1-5%, high >=5%)."""
    scores_str = {str(k): float(v) for k, v in scores.items()}
    groups_str = {str(k): str(v) for k, v in groups.items()}
    common_ids = sorted(set(scores_str.keys()) & set(groups_str.keys()))
    grouped: dict[str, list[float]] = {g: [] for g in group_order}
    for sid in common_ids:
        grouped[groups_str[sid]].append(scores_str[sid])

    out: dict[str, dict[str, float]] = {}
    for g in group_order:
        arr = np.asarray(grouped[g], dtype=np.float64)
        finite = arr[np.isfinite(arr)]
        n_total = int(arr.size)
        n_valid = int(finite.size)
        if n_valid == 0:
            out[g] = {
                "n": float(n_total),
                "n_valid": 0.0,
                "mean": float("nan"),
                "median": float("nan"),
                "sd": float("nan"),
            }
        else:
            out[g] = {
                "n": float(n_total),
                "n_valid": float(n_valid),
                "mean": float(np.mean(finite)),
                "median": float(np.median(finite)),
                "sd": float(np.std(finite, ddof=1)) if n_valid >= 2 else 0.0,
            }
    return out


def burden_group_slope(
    scores_a: Mapping[str, float],
    groups: Mapping[str, str],
    scores_b: Mapping[str, float] | None = None,
    n_resamples: int = 2000,
    ci: float = 0.95,
    seed: int = 0,
    strata: Mapping[str, str] | None = None,
    group_order: Sequence[str] = BURDEN_GROUP_ORDER,
) -> dict[str, Any]:
    """Compute subgroup summaries and OLS trend slope across ordinal burden groups (0, 1, 2)."""
    rank_map = {g: idx for idx, g in enumerate(group_order)}
    groups_str = {str(k): str(v) for k, v in groups.items()}
    a_str = {str(k): float(v) for k, v in scores_a.items()}
    if scores_b is not None:
        b_str = {str(k): float(v) for k, v in scores_b.items()}
        common_ids = sorted(set(a_str.keys()) & set(b_str.keys()) & set(groups_str.keys()))
        subject_values = {sid: a_str[sid] - b_str[sid] for sid in common_ids}
    else:
        common_ids = sorted(set(a_str.keys()) & set(groups_str.keys()))
        subject_values = {sid: a_str[sid] for sid in common_ids}

    by_group = scores_by_group(subject_values, groups_str, group_order=group_order)
    valid_ids = [sid for sid in common_ids if np.isfinite(subject_values[sid])]
    n = len(valid_ids)
    if n < 2:
        return {
            "by_group": by_group,
            "slope": float("nan"),
            "ci_low": float("nan"),
            "ci_high": float("nan"),
            "n_subjects": n,
        }

    ranks = np.asarray([rank_map[groups_str[sid]] for sid in valid_ids], dtype=np.float64)
    vals = np.asarray([subject_values[sid] for sid in valid_ids], dtype=np.float64)
    arr_strata: np.ndarray | None = (
        np.asarray([str(strata[sid]) for sid in valid_ids], dtype=object)
        if strata is not None
        else None
    )

    point_slope = _ols_slope(ranks, vals)
    rng = np.random.default_rng(seed)
    idx = _sample_bootstrap_indices(n, n_resamples, rng, strata=arr_strata)
    r_boot = ranks[idx]
    v_boot = vals[idx]
    rc = r_boot - np.mean(r_boot, axis=1, keepdims=True)
    vc = v_boot - np.mean(v_boot, axis=1, keepdims=True)
    denom = np.sum(rc * rc, axis=1)
    numer = np.sum(rc * vc, axis=1)
    boot_slopes = np.full(n_resamples, np.nan, dtype=np.float64)
    good = denom > 0.0
    boot_slopes[good] = numer[good] / denom[good]
    finite_boot = boot_slopes[np.isfinite(boot_slopes)]

    alpha = 1.0 - ci
    if finite_boot.size == 0:
        ci_low = ci_high = float("nan")
    else:
        lo, hi = np.percentile(finite_boot, [100.0 * alpha / 2.0, 100.0 * (1.0 - alpha / 2.0)])
        ci_low, ci_high = float(lo), float(hi)

    return {
        "by_group": by_group,
        "slope": point_slope,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_subjects": n,
    }
