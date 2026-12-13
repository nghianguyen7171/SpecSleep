"""Concept fidelity and baseline expected sleep depth metrics."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.stats import spearmanr

from specsleep.constants import IGNORE_LABEL

DEFAULT_DEPTH_RANKS: tuple[float, float, float] = (0.0, 1.0, 2.0)


def expected_depth(
    probs: np.ndarray,
    ranks: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Compute expected sleep depth ``sum(p_k * rank_k)`` over Wake and NREM stages."""
    p = np.asarray(probs, dtype=np.float64)
    if p.ndim != 2:
        raise ValueError(f"probs must be 2D of shape (N, C), got shape {p.shape}")
    if p.shape[0] == 0:
        return np.empty(0, dtype=np.float64)
    p = np.clip(p, 0.0, None)

    n_cols = p.shape[1]
    if ranks is None:
        rank_vec = np.asarray(DEFAULT_DEPTH_RANKS, dtype=np.float64)
        if n_cols == 4:
            p_wn = p[:, :3]
        elif n_cols == 3:
            p_wn = p
        elif n_cols == 5:
            p_wn = np.column_stack([p[:, 0], p[:, 1] + p[:, 2], p[:, 3]])
        else:
            raise ValueError(f"probs with ranks=None must have 3, 4, or 5 columns; got {n_cols}")
    else:
        rank_vec = np.asarray(ranks, dtype=np.float64)
        if rank_vec.size == n_cols:
            p_wn = p
        elif rank_vec.size == n_cols - 1:
            p_wn = p[:, :-1]
        else:
            raise ValueError(
                f"ranks length ({rank_vec.size}) must match probs columns ({n_cols}) or {n_cols - 1}"
            )

    denom = np.sum(p_wn, axis=1)
    out = np.full(p.shape[0], np.nan, dtype=np.float64)
    pos = denom > 0.0
    if np.any(pos):
        p_norm = p_wn[pos] / denom[pos, None]
        out[pos] = p_norm @ rank_vec
    return out


def spearman_per_subject(
    z_depth: np.ndarray,
    eeg_delta: np.ndarray,
    subject_ids: np.ndarray,
    stages: np.ndarray | None = None,
    ignore_label: int = IGNORE_LABEL,
    artifact_mask: np.ndarray | None = None,
    num_classes: int = 4,
) -> dict[str, float]:
    """Compute per-subject Spearman correlation against EEG delta power on Wake+NREM epochs."""
    z = np.asarray(z_depth, dtype=np.float64)
    delta = np.asarray(eeg_delta, dtype=np.float64)
    sids = np.asarray(subject_ids)
    if z.ndim != 1 or delta.ndim != 1 or sids.ndim != 1 or not (z.shape == delta.shape == sids.shape):
        raise ValueError("z_depth, eeg_delta, and subject_ids must be 1D arrays of equal length")
    rem_label = 3 if num_classes == 4 else 4
    if z.size == 0:
        return {}

    keep = np.isfinite(z) & np.isfinite(delta)
    if artifact_mask is not None:
        keep &= ~np.asarray(artifact_mask, dtype=bool)
    if stages is not None:
        st = np.asarray(stages)
        keep &= (st != ignore_label) & (st != rem_label)

    sids_str = np.asarray([str(s) for s in sids], dtype=object)
    unique_subjects = sorted(set(sids_str.tolist()))
    result: dict[str, float] = {}
    for sid in unique_subjects:
        m = (sids_str == sid) & keep
        if int(np.sum(m)) < 2:
            result[sid] = float("nan")
            continue
        zs, ds = z[m], delta[m]
        if float(np.ptp(zs)) == 0.0 or float(np.ptp(ds)) == 0.0:
            result[sid] = float("nan")
            continue
        result[sid] = float(spearmanr(zs, ds).statistic)
    return result
