"""ECG bandpass filtering, chunked XQRS R-peak detection, and parabolic refinement."""

from __future__ import annotations

import neurokit2 as nk
import numpy as np
import wfdb.processing
from scipy.signal import butter, sosfiltfilt

BANDPASS_LOW_HZ: float = 0.5
BANDPASS_HIGH_HZ: float = 40.0
BANDPASS_ORDER: int = 4
MAD_SCALE: float = 1.4826
REFINE_WINDOW_S: float = 0.050
CHUNK_DURATION_S: float = 300.0
CHUNK_OVERLAP_S: float = 30.0
DEDUP_MIN_RR_S: float = 0.150


def bandpass_filter(
    ecg: np.ndarray,
    fs: float,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
    order: int = BANDPASS_ORDER,
) -> np.ndarray:
    """Apply zero-phase 4th-order Butterworth bandpass filter at native sampling rate."""
    sig = np.asarray(ecg, dtype=np.float64)
    if sig.ndim != 1:
        raise ValueError(f"Expected 1D ECG signal, got shape {sig.shape}")
    if fs <= 0:
        raise ValueError(f"Sampling frequency must be positive, got {fs}")
    nyquist = 0.5 * float(fs)
    if not (0.0 < low_hz < high_hz < nyquist):
        raise ValueError(f"Invalid bandpass [{low_hz}, {high_hz}] Hz for fs={fs} Hz")
    if sig.size == 0:
        return np.empty(0, dtype=np.float64)
    if not np.all(np.isfinite(sig)):
        raise ValueError("ECG signal contains non-finite values")

    sos = butter(order, [low_hz, high_hz], btype="bandpass", fs=float(fs), output="sos")
    return np.asarray(sosfiltfilt(sos, sig), dtype=np.float64)


def robust_zscore(signal: np.ndarray) -> np.ndarray:
    """Scale-invariant normalization using median and 1.4826 * MAD."""
    sig = np.asarray(signal, dtype=np.float64)
    if sig.size == 0:
        return np.empty(0, dtype=np.float64)
    med = float(np.median(sig))
    mad = float(np.median(np.abs(sig - med)))
    scale = MAD_SCALE * mad
    if not np.isfinite(scale) or scale <= 0.0:
        return np.zeros_like(sig, dtype=np.float64)
    return (sig - med) / scale


def preprocess_ecg(
    ecg: np.ndarray,
    fs: float,
    low_hz: float = BANDPASS_LOW_HZ,
    high_hz: float = BANDPASS_HIGH_HZ,
    order: int = BANDPASS_ORDER,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(ecg_filtered, ecg_normalized)`` at native sampling frequency."""
    ecg_filt = bandpass_filter(ecg, fs=fs, low_hz=low_hz, high_hz=high_hz, order=order)
    ecg_norm = robust_zscore(ecg_filt)
    return ecg_filt, ecg_norm


def detect_raw_peaks(ecg_norm: np.ndarray, fs: float, method: str = "xqrs") -> np.ndarray:
    """Detect raw integer R-peak indices with default detector settings."""
    sig = np.ascontiguousarray(ecg_norm, dtype=np.float64)
    if sig.size == 0 or not np.any(sig != 0.0):
        return np.empty(0, dtype=np.int64)

    if method == "xqrs":
        xqrs = wfdb.processing.XQRS(sig=sig, fs=float(fs))
        xqrs.detect(verbose=False)
        raw = np.asarray(xqrs.qrs_inds, dtype=np.int64)
    elif method in ("neurokit", "pantompkins1985"):
        info = nk.ecg_findpeaks(sig, sampling_rate=int(round(fs)), method=method)
        raw = np.asarray(info["ECG_R_Peaks"], dtype=np.int64)
    else:
        raise ValueError(f"Unsupported detector method: {method!r}")

    if raw.size == 0:
        return np.empty(0, dtype=np.int64)
    return np.unique(raw[(raw >= 0) & (raw < sig.size)])


def refine_peaks(
    ecg_filt: np.ndarray,
    raw_peaks: np.ndarray,
    fs: float,
    window_s: float = REFINE_WINDOW_S,
) -> tuple[np.ndarray, np.ndarray, int]:
    """Snap raw peaks to local dominant-polarity extrema and apply 3-point parabolic refinement."""
    raw = np.asarray(raw_peaks, dtype=np.int64)
    n = ecg_filt.size
    if raw.size == 0 or n == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64), 1

    polarity = 1 if float(np.median(ecg_filt[raw])) >= 0.0 else -1
    aligned = ecg_filt if polarity == 1 else -ecg_filt
    half_win = int(round(window_s * float(fs)))

    snapped = np.empty(raw.size, dtype=np.int64)
    for k, p in enumerate(raw):
        lo = max(0, int(p) - half_win)
        hi = min(n - 1, int(p) + half_win)
        snapped[k] = lo + int(np.argmax(aligned[lo : hi + 1]))

    unique_idx = np.unique(snapped)
    peak_samples = np.empty(unique_idx.size, dtype=np.float64)
    r_amplitude = np.empty(unique_idx.size, dtype=np.float64)

    for k, idx in enumerate(unique_idx):
        i = int(idx)
        if 0 < i < n - 1:
            y_m1 = float(aligned[i - 1])
            y_0 = float(aligned[i])
            y_p1 = float(aligned[i + 1])
            denom = y_m1 - 2.0 * y_0 + y_p1
            if denom < 0.0:
                delta = max(-0.5, min(0.5, 0.5 * (y_m1 - y_p1) / denom))
                peak_samples[k] = float(i) + delta
                r_amplitude[k] = y_0 - 0.25 * (y_m1 - y_p1) * delta
            else:
                peak_samples[k] = float(i)
                r_amplitude[k] = y_0
        else:
            peak_samples[k] = float(i)
            r_amplitude[k] = float(aligned[i])

    return peak_samples, r_amplitude, polarity


def _detect_single_chunk(
    ecg: np.ndarray,
    fs: float,
    method: str,
    low_hz: float,
    high_hz: float,
    order: int,
    window_s: float,
) -> tuple[np.ndarray, np.ndarray, int]:
    ecg_filt, ecg_norm = preprocess_ecg(ecg, fs=fs, low_hz=low_hz, high_hz=high_hz, order=order)
    raw_peaks = detect_raw_peaks(ecg_norm, fs=fs, method=method)
    return refine_peaks(ecg_filt, raw_peaks, fs=fs, window_s=window_s)


def _iter_chunk_spans(
    n_samples: int,
    fs: float,
    chunk_s: float = CHUNK_DURATION_S,
    overlap_s: float = CHUNK_OVERLAP_S,
) -> list[tuple[int, int, float, float]]:
    if n_samples <= 0:
        return []
    chunk_len = int(round(float(chunk_s) * float(fs)))
    overlap_len = int(round(float(overlap_s) * float(fs)))
    if n_samples <= chunk_len:
        return [(0, n_samples, 0.0, float(n_samples))]

    step_len = chunk_len - overlap_len
    bounds: list[tuple[int, int]] = []
    start = 0
    while True:
        end = min(start + chunk_len, n_samples)
        bounds.append((start, end))
        if end >= n_samples:
            break
        start += step_len

    spans: list[tuple[int, int, float, float]] = []
    n_chunks = len(bounds)
    for i, (s, e) in enumerate(bounds):
        core_lo = 0.0 if i == 0 else 0.5 * float(s + bounds[i - 1][1])
        core_hi = float(n_samples) if i == n_chunks - 1 else 0.5 * float(bounds[i + 1][0] + e)
        spans.append((s, e, core_lo, core_hi))
    return spans


def _dedup_close_peaks(
    peak_samples: np.ndarray,
    r_amplitude: np.ndarray,
    min_dist_samples: float,
) -> tuple[np.ndarray, np.ndarray]:
    if peak_samples.size <= 1:
        return peak_samples.astype(np.float64, copy=True), r_amplitude.astype(np.float64, copy=True)
    order = np.argsort(peak_samples, kind="mergesort")
    p_sorted = peak_samples[order]
    a_sorted = r_amplitude[order]
    kept_p = [float(p_sorted[0])]
    kept_a = [float(a_sorted[0])]
    for p_val, a_val in zip(p_sorted[1:], a_sorted[1:]):
        pf, af = float(p_val), float(a_val)
        if (pf - kept_p[-1]) < min_dist_samples:
            if abs(af) > abs(kept_a[-1]):
                kept_p[-1], kept_a[-1] = pf, af
        else:
            kept_p.append(pf)
            kept_a.append(af)
    return np.asarray(kept_p, dtype=np.float64), np.asarray(kept_a, dtype=np.float64)


def detect_rpeaks(
    ecg: np.ndarray,
    fs: float,
    *,
    method: str = "xqrs",
    chunked: bool = True,
    chunk_s: float = CHUNK_DURATION_S,
    overlap_s: float = CHUNK_OVERLAP_S,
    min_rr_s: float = DEDUP_MIN_RR_S,
) -> tuple[np.ndarray, np.ndarray]:
    """Detect sub-sample R-peak locations and polarity-aligned amplitudes at native fs."""
    sig = np.asarray(ecg, dtype=np.float64)
    if sig.size == 0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)

    if not chunked:
        peaks, amps, _ = _detect_single_chunk(
            sig, fs, method, BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, BANDPASS_ORDER, REFINE_WINDOW_S
        )
        return peaks, amps

    spans = _iter_chunk_spans(sig.size, fs, chunk_s=chunk_s, overlap_s=overlap_s)
    if len(spans) == 1:
        peaks, amps, _ = _detect_single_chunk(
            sig, fs, method, BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, BANDPASS_ORDER, REFINE_WINDOW_S
        )
        return peaks, amps

    all_peaks: list[np.ndarray] = []
    all_amps: list[np.ndarray] = []
    n_chunks = len(spans)
    for idx, (s, e, core_lo, core_hi) in enumerate(spans):
        c_peaks, c_amps, _ = _detect_single_chunk(
            sig[s:e], fs, method, BANDPASS_LOW_HZ, BANDPASS_HIGH_HZ, BANDPASS_ORDER, REFINE_WINDOW_S
        )
        if c_peaks.size == 0:
            continue
        g_peaks = c_peaks + float(s)
        keep = (
            (g_peaks >= core_lo) & (g_peaks <= core_hi)
            if idx == n_chunks - 1
            else (g_peaks >= core_lo) & (g_peaks < core_hi)
        )
        if np.any(keep):
            all_peaks.append(g_peaks[keep])
            all_amps.append(c_amps[keep])

    if not all_peaks:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    return _dedup_close_peaks(
        np.concatenate(all_peaks),
        np.concatenate(all_amps),
        min_dist_samples=float(min_rr_s) * float(fs),
    )
