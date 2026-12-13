"""Beat quality scoring (bSQI), rule-based 3-class beat classification, and epoch usability."""

from __future__ import annotations

import numpy as np

from specsleep.ecg.rpeak import detect_raw_peaks, detect_rpeaks, preprocess_ecg

BSQI_WINDOW_S: float = 5.0
BSQI_TOLERANCE_S: float = 0.150
FLATLINE_STD_THRESHOLD: float = 0.01
FLATLINE_MIN_DURATION_S: float = 1.0
SATURATION_MIN_SAMPLES: int = 50
DEFAULT_Q_THRESHOLD: float = 0.80

RR_MIN_S: float = 0.3
RR_MAX_S: float = 2.0
LOCAL_RR_NEIGHBORS: int = 10
TEMPLATE_NEIGHBORS: int = 20
QRS_HALF_WINDOW_S: float = 0.100
QRS_WIDTH_REL_THRESHOLD: float = 0.20

RULE_P: float = 0.85
RULE_R: float = 1.20
RULE_C: float = 0.80


def _count_matched_peaks(t_a: np.ndarray, t_b: np.ndarray, tol_s: float) -> int:
    """Greedy two-pointer one-to-one peak matching within ``tol_s`` seconds."""
    i = j = tp = 0
    na, nb = t_a.size, t_b.size
    while i < na and j < nb:
        diff = t_a[i] - t_b[j]
        if abs(diff) <= tol_s:
            tp += 1
            i += 1
            j += 1
        elif diff < -tol_s:
            i += 1
        else:
            j += 1
    return tp


def _compute_flatline_start_mask(
    ecg_norm: np.ndarray,
    fs: float,
    min_duration_s: float = FLATLINE_MIN_DURATION_S,
    std_threshold: float = FLATLINE_STD_THRESHOLD,
) -> tuple[np.ndarray, int]:
    n = ecg_norm.size
    w = max(2, int(round(min_duration_s * float(fs))))
    if n < w:
        return np.zeros(0, dtype=bool), w
    n_win = n - w + 1
    flat_starts = np.zeros(n_win, dtype=bool)
    var_thr = std_threshold * std_threshold
    chunk_step = 16384
    for start in range(0, n_win, chunk_step):
        end_win = min(n_win, start + chunk_step)
        seg = ecg_norm[start : end_win + w - 1]
        centered = seg - float(np.mean(seg))
        cs1 = np.empty(centered.size + 1, dtype=np.float64)
        cs2 = np.empty(centered.size + 1, dtype=np.float64)
        cs1[0] = 0.0
        cs2[0] = 0.0
        np.cumsum(centered, out=cs1[1:])
        np.cumsum(centered * centered, out=cs2[1:])
        s1 = cs1[w:] - cs1[:-w]
        s2 = cs2[w:] - cs2[:-w]
        var = (s2 - (s1 * s1) / float(w)) / float(w)
        flat_starts[start:end_win] = var < var_thr
    return flat_starts, w


def _compute_saturation_mask(ecg: np.ndarray, min_run: int = SATURATION_MIN_SAMPLES) -> np.ndarray:
    x = np.asarray(ecg, dtype=np.float64)
    n = x.size
    if n == 0:
        return np.zeros(0, dtype=bool)
    x_min, x_max = float(np.min(x)), float(np.max(x))
    if x_max == x_min:
        return np.ones(n, dtype=bool)
    sat_mask = np.zeros(n, dtype=bool)
    for target in (x_min, x_max):
        eq = x == target
        if not np.any(eq):
            continue
        padded = np.concatenate(([False], eq, [False]))
        diff = np.diff(padded.astype(np.int8))
        for s, e in zip(np.flatnonzero(diff == 1), np.flatnonzero(diff == -1)):
            if int(e - s) >= min_run:
                sat_mask[int(s) : int(e)] = True
    return sat_mask


def beat_quality(
    ecg: np.ndarray,
    fs: float,
    peak_samples: np.ndarray | None = None,
    ecg_norm: np.ndarray | None = None,
) -> np.ndarray:
    """Compute amplitude- and polarity-invariant beat quality score ``q_k in [0, 1]``."""
    sig = np.asarray(ecg, dtype=np.float64)
    peaks = (
        detect_rpeaks(sig, fs)[0]
        if peak_samples is None
        else np.asarray(peak_samples, dtype=np.float64)
    )
    n_beats = peaks.size
    if n_beats == 0:
        return np.empty(0, dtype=np.float64)

    norm = preprocess_ecg(sig, fs)[1] if ecg_norm is None else np.asarray(ecg_norm, dtype=np.float64)
    if not np.any(norm != 0.0):
        return np.zeros(n_beats, dtype=np.float64)

    nk_raw = detect_raw_peaks(norm, fs=fs, method="neurokit")
    n_samples = sig.size
    flat_starts, flat_w = _compute_flatline_start_mask(norm, fs=fs)
    flat_prefix = np.zeros(flat_starts.size + 1, dtype=np.int64)
    if flat_starts.size > 0:
        np.cumsum(flat_starts, out=flat_prefix[1:])

    sat_mask = _compute_saturation_mask(sig, min_run=SATURATION_MIN_SAMPLES)
    sat_prefix = np.zeros(n_samples + 1, dtype=np.int64)
    np.cumsum(sat_mask, out=sat_prefix[1:])

    xqrs_times = peaks / float(fs)
    nk_times = nk_raw.astype(np.float64) / float(fs)
    half_win = int(round(BSQI_WINDOW_S * float(fs)))
    x_lo = np.searchsorted(xqrs_times, xqrs_times - BSQI_WINDOW_S, side="left")
    x_hi = np.searchsorted(xqrs_times, xqrs_times + BSQI_WINDOW_S, side="right")
    nk_lo = np.searchsorted(nk_times, xqrs_times - BSQI_WINDOW_S, side="left")
    nk_hi = np.searchsorted(nk_times, xqrs_times + BSQI_WINDOW_S, side="right")

    q = np.zeros(n_beats, dtype=np.float64)
    for k in range(n_beats):
        center = int(round(float(peaks[k])))
        lo = max(0, center - half_win)
        hi = min(n_samples, center + half_win + 1)
        if sat_prefix[hi] - sat_prefix[lo] > 0:
            continue
        if flat_starts.size > 0 and hi - lo >= flat_w:
            if flat_prefix[hi - flat_w + 1] - flat_prefix[lo] > 0:
                continue
        xw = xqrs_times[int(x_lo[k]) : int(x_hi[k])]
        nw = nk_times[int(nk_lo[k]) : int(nk_hi[k])]
        if xw.size == 0 or nw.size == 0:
            continue
        tp = _count_matched_peaks(xw, nw, tol_s=BSQI_TOLERANCE_S)
        denom = xw.size + nw.size - tp
        q[k] = float(tp / denom) if denom > 0 else 0.0
    return q


def _nearest_valid_neighbors(valid_indices: np.ndarray, target_idx: int, k: int) -> np.ndarray:
    n_valid = valid_indices.size
    if n_valid == 0:
        return np.empty(0, dtype=np.int64)
    pos = int(np.searchsorted(valid_indices, target_idx))
    cand = valid_indices[max(0, pos - k - 1) : min(n_valid, pos + k + 1)]
    cand = cand[cand != target_idx]
    if cand.size <= k:
        return cand
    order = np.lexsort((cand, np.abs(cand - target_idx)))
    return cand[order[:k]]


def classify_beats(
    ecg: np.ndarray,
    fs: float,
    peak_samples: np.ndarray,
    *,
    q_threshold: float = DEFAULT_Q_THRESHOLD,
    p_premature: float = RULE_P,
    r_pause: float = RULE_R,
    c_corr: float = RULE_C,
) -> tuple[np.ndarray, np.ndarray]:
    """Classify each beat as ``'normal'``, ``'ectopic'``, or ``'unknown'`` and return ``q_k``."""
    sig = np.asarray(ecg, dtype=np.float64)
    peaks = np.asarray(peak_samples, dtype=np.float64)
    ecg_filt, ecg_norm = preprocess_ecg(sig, fs)
    q_k = beat_quality(sig, fs, peak_samples=peaks, ecg_norm=ecg_norm)

    n = peaks.size
    if n == 0:
        return np.empty(0, dtype=object), q_k

    rr_prev = np.full(n, np.nan, dtype=np.float64)
    rr_next = np.full(n, np.nan, dtype=np.float64)
    if n >= 2:
        diffs = np.diff(peaks) / float(fs)
        rr_prev[1:] = diffs
        rr_next[:-1] = diffs

    unknown_mask = (
        (q_k < float(q_threshold))
        | (~np.isfinite(rr_prev))
        | (rr_prev < RR_MIN_S)
        | (rr_prev > RR_MAX_S)
        | (~np.isfinite(rr_next))
        | (rr_next < RR_MIN_S)
        | (rr_next > RR_MAX_S)
    )
    preds = np.full(n, "normal", dtype=object)
    preds[unknown_mask] = "unknown"

    valid_indices = np.flatnonzero(~unknown_mask)
    if valid_indices.size == 0:
        return preds, q_k

    rr_record = float(np.mean(rr_prev[valid_indices]))
    hw = max(1, int(round(QRS_HALF_WINDOW_S * float(fs))))
    offsets = np.arange(-hw, hw + 1, dtype=np.float64)
    sample_grid = peaks[:, None] + offsets[None, :]
    x_axis = np.arange(ecg_filt.size, dtype=np.float64)
    qrs_filt = np.interp(sample_grid, x_axis, ecg_filt, left=0.0, right=0.0)

    for k in valid_indices:
        idx = int(k)
        rr_nbrs = _nearest_valid_neighbors(valid_indices, idx, LOCAL_RR_NEIGHBORS)
        rr_local = float(np.mean(rr_prev[rr_nbrs])) if rr_nbrs.size > 0 else rr_record
        rp, rn = float(rr_prev[idx]), float(rr_next[idx])
        ratio_prev_local = rp / rr_local if rr_local > 0.0 else 1.0
        ratio_next_prev = rn / rp if rp > 0.0 else 1.0

        tmpl_nbrs = _nearest_valid_neighbors(valid_indices, idx, TEMPLATE_NEIGHBORS)
        if tmpl_nbrs.size > 0:
            template = np.median(qrs_filt[tmpl_nbrs], axis=0)
            beat_vec = qrs_filt[idx]
            b_c = beat_vec - float(np.mean(beat_vec))
            t_c = template - float(np.mean(template))
            denom = float(np.linalg.norm(b_c) * np.linalg.norm(t_c))
            qrs_corr = float(np.dot(b_c, t_c) / denom) if denom > 1e-12 else 0.0
        else:
            qrs_corr = 1.0

        if ((ratio_prev_local < p_premature) and (ratio_next_prev > r_pause)) or (
            qrs_corr < c_corr
        ):
            preds[idx] = "ectopic"

    return preds, q_k


def usable_epochs(
    peak_samples: np.ndarray,
    q_k: np.ndarray,
    epoch_start_samples: np.ndarray,
    fs: float,
    *,
    epoch_duration_s: float = 30.0,
    q_threshold: float = DEFAULT_Q_THRESHOLD,
    min_coverage: float = 0.80,
    min_usable_hours: float = 4.0,
) -> tuple[np.ndarray, np.ndarray, float, bool]:
    """Identify epochs with >=80% time coverage by beats with ``q_k >= 0.8``."""
    starts_s = np.asarray(epoch_start_samples, dtype=np.float64) / float(fs)
    n_ep = starts_s.size
    if n_ep == 0:
        return np.empty(0, dtype=bool), np.empty(0, dtype=np.float64), 0.0, False

    peaks_s = np.asarray(peak_samples, dtype=np.float64) / float(fs)
    good = np.asarray(q_k, dtype=np.float64) >= float(q_threshold)

    coverage = np.zeros(n_ep, dtype=np.float64)
    if peaks_s.size >= 2:
        t0 = peaks_s[:-1]
        t1 = peaks_s[1:]
        dt = t1 - t0
        seg_ok = good[:-1] & good[1:] & (dt >= RR_MIN_S) & (dt <= RR_MAX_S)
        ok_t0 = t0[seg_ok]
        ok_t1 = t1[seg_ok]
        for i in range(n_ep):
            e0 = float(starts_s[i])
            e1 = e0 + float(epoch_duration_s)
            lo = int(np.searchsorted(ok_t1, e0, side="right"))
            hi = int(np.searchsorted(ok_t0, e1, side="left"))
            if hi > lo:
                ov = np.minimum(ok_t1[lo:hi], e1) - np.maximum(ok_t0[lo:hi], e0)
                coverage[i] = float(np.sum(np.maximum(ov, 0.0)) / float(epoch_duration_s))

    ep_usable = coverage >= float(min_coverage)
    usable_hours = float(np.sum(ep_usable)) * float(epoch_duration_s) / 3600.0
    return ep_usable, coverage, usable_hours, bool(usable_hours >= float(min_usable_hours))
