"""Beat tokenization, 150 s epoch context windows, and 4 Hz ECG-derived respiration (EDR)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from specsleep.constants import EPOCH_DURATION_SEC

BEAT_NORMAL: int = 0
BEAT_ECTOPIC: int = 1
BEAT_UNKNOWN: int = 2
BEAT_TYPE_MAP: dict[str, int] = {
    "normal": BEAT_NORMAL,
    "ectopic": BEAT_ECTOPIC,
    "unknown": BEAT_UNKNOWN,
}

WINDOW_MAX_BEATS: int = 256
WINDOW_CONTEXT_BEFORE_EPOCHS: int = 2
WINDOW_CONTEXT_AFTER_EPOCHS: int = 2
RESP_FS_HZ: float = 4.0
RESP_WINDOW_LEN: int = 600
RESP_CLIP_BOUND: float = 5.0


def encode_beat_types(beat_types: np.ndarray | Sequence[Any]) -> np.ndarray:
    """Encode beat type labels into ``int8`` codes ``{0: normal, 1: ectopic, 2: unknown}``."""
    arr = np.asarray(beat_types)
    if arr.size == 0:
        return np.empty(0, dtype=np.int8)
    if np.issubdtype(arr.dtype, np.integer):
        return arr.astype(np.int8, copy=True)
    codes = np.empty(arr.size, dtype=np.int8)
    for i, val in enumerate(arr):
        key = str(val)
        if key not in BEAT_TYPE_MAP:
            raise ValueError(f"Unknown beat type: {val!r}")
        codes[i] = BEAT_TYPE_MAP[key]
    return codes


def build_beat_tokens(
    peak_samples: np.ndarray,
    r_amplitude: np.ndarray,
    beat_types: np.ndarray | Sequence[Any],
    q_scores: np.ndarray,
    fs: float,
) -> dict[str, np.ndarray]:
    """Build per-beat token arrays without deleting or interpolating any beat."""
    peaks = np.asarray(peak_samples, dtype=np.float64)
    r_amp = np.asarray(r_amplitude, dtype=np.float32)
    q = np.asarray(q_scores, dtype=np.float32)
    bt = encode_beat_types(beat_types)

    n = peaks.size
    t_s = peaks / float(fs)
    rr_s = np.full(n, np.nan, dtype=np.float64)
    drr_s = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        rr_s[1:] = np.diff(t_s)
    if n >= 3:
        drr_s[2:] = np.diff(rr_s[1:])

    return {
        "t_s": t_s,
        "rr_s": rr_s,
        "drr_s": drr_s,
        "beat_type": bt,
        "q": q,
        "r_amp": r_amp,
    }


def build_epoch_windows(
    t_s: np.ndarray,
    rr_s: np.ndarray,
    drr_s: np.ndarray,
    beat_type: np.ndarray,
    q: np.ndarray,
    epoch_start_samples: Sequence[int] | np.ndarray,
    epoch_idx: Sequence[int] | np.ndarray,
    fs: float,
    epoch_duration_s: float = float(EPOCH_DURATION_SEC),
    context_before_epochs: int = WINDOW_CONTEXT_BEFORE_EPOCHS,
    context_after_epochs: int = WINDOW_CONTEXT_AFTER_EPOCHS,
    max_beats: int = WINDOW_MAX_BEATS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Construct per-epoch 150 s beat windows ``[t - 2 ep, t + 3 ep)`` padded to 256 beats."""
    times = np.asarray(t_s, dtype=np.float64)
    n_beats = times.size
    starts_s = np.asarray(epoch_start_samples, dtype=np.float64) / float(fs)
    ep_idx = np.asarray(epoch_idx, dtype=np.int32)
    n_epochs = starts_s.size

    X = np.zeros((n_epochs, max_beats, 4), dtype=np.float32)
    mask = np.zeros((n_epochs, max_beats), dtype=bool)
    n_truncated = 0
    if n_epochs == 0 or n_beats == 0:
        return X, mask, ep_idx, n_truncated

    beat_feats = np.empty((n_beats, 4), dtype=np.float32)
    beat_feats[:, 0] = np.asarray(rr_s, dtype=np.float32)
    beat_feats[:, 1] = np.asarray(drr_s, dtype=np.float32)
    beat_feats[:, 2] = np.asarray(beat_type, dtype=np.float32)
    beat_feats[:, 3] = np.asarray(q, dtype=np.float32)

    win_starts = starts_s - float(context_before_epochs) * float(epoch_duration_s)
    win_ends = starts_s + float(1 + context_after_epochs) * float(epoch_duration_s)
    centers = starts_s + 0.5 * float(epoch_duration_s)

    lo_indices = np.searchsorted(times, win_starts, side="left")
    hi_indices = np.searchsorted(times, win_ends, side="left")

    for i in range(n_epochs):
        i0, i1 = int(lo_indices[i]), int(hi_indices[i])
        count = i1 - i0
        if count <= 0:
            continue
        if count <= max_beats:
            X[i, :count, :] = beat_feats[i0:i1]
            mask[i, :count] = True
        else:
            n_truncated += 1
            dists = np.abs(times[i0:i1] - float(centers[i]))
            local_order = np.lexsort((np.arange(count, dtype=np.int64), dists))
            keep_local = np.sort(local_order[:max_beats])
            X[i, :max_beats, :] = beat_feats[i0 + keep_local]
            mask[i, :max_beats] = True

    return X, mask, ep_idx, n_truncated


def build_respiratory_windows_4hz(
    t_s: np.ndarray,
    r_amp: np.ndarray,
    epoch_start_samples: np.ndarray,
    fs: float,
    *,
    epoch_duration_s: float = float(EPOCH_DURATION_SEC),
    context_before_epochs: int = WINDOW_CONTEXT_BEFORE_EPOCHS,
    context_after_epochs: int = WINDOW_CONTEXT_AFTER_EPOCHS,
) -> np.ndarray:
    """Build 150 s ECG-derived respiration (EDR) windows at 4 Hz (600 samples/epoch).

    R-peak amplitudes are robustly standardized per recording using median and IQR
    (invariant to amplitude scale), clipped to ``[-5, 5]``, linearly interpolated
    onto a 4 Hz grid, and sliced into ``[t - 2 ep, t + 3 ep)`` windows.
    """
    starts_s = np.asarray(epoch_start_samples, dtype=np.float64) / float(fs)
    n_epochs = int(starts_s.size)
    if n_epochs == 0:
        return np.empty((0, RESP_WINDOW_LEN), dtype=np.float32)

    times = np.asarray(t_s, dtype=np.float64)
    amps = np.asarray(r_amp, dtype=np.float64)
    valid = np.isfinite(times) & np.isfinite(amps)
    if int(np.sum(valid)) < 2:
        return np.zeros((n_epochs, RESP_WINDOW_LEN), dtype=np.float32)

    t_v = times[valid]
    a_v = amps[valid]
    if t_v.size >= 2:
        uniq = np.concatenate([[True], np.diff(t_v) > 1e-9])
        t_v, a_v = t_v[uniq], a_v[uniq]
    if t_v.size < 2:
        return np.zeros((n_epochs, RESP_WINDOW_LEN), dtype=np.float32)

    q25, med, q75 = np.percentile(a_v, [25.0, 50.0, 75.0])
    iqr = float(q75 - q25)
    if not np.isfinite(iqr) or iqr <= 1e-12:
        a_norm = np.zeros_like(a_v, dtype=np.float64)
    else:
        a_norm = np.clip((a_v - float(med)) / iqr, -RESP_CLIP_BOUND, RESP_CLIP_BOUND)

    win_start_offset = -float(context_before_epochs) * float(epoch_duration_s)
    rel_t = win_start_offset + (np.arange(RESP_WINDOW_LEN, dtype=np.float64) + 0.5) / RESP_FS_HZ
    grid_t = starts_s[:, None] + rel_t[None, :]
    r_win = np.interp(grid_t, t_v, a_norm, left=0.0, right=0.0)
    r_win = np.where(np.isfinite(r_win), r_win, 0.0)
    return r_win.astype(np.float32, copy=False)
