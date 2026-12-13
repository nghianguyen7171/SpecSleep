"""Welch five-band EEG spectral power extraction and per-recording z-scoring.

Extracts log10 absolute power in delta (0.5-4 Hz), theta (4-8 Hz), alpha (8-12 Hz),
sigma (12-15 Hz), and beta (15-30 Hz) from a single central EEG channel at native
sampling rate (4 s Hann window, 50% overlap, constant detrend), flags scale-invariant
artifact epochs, and z-scores each band across clean epochs per recording.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
from scipy import signal

from specsleep.constants import EPOCH_DURATION_SEC

CONCEPT_BANDS_HZ: tuple[tuple[str, float, float], ...] = (
    ("delta", 0.5, 4.0),
    ("theta", 4.0, 8.0),
    ("alpha", 8.0, 12.0),
    ("sigma", 12.0, 15.0),
    ("beta", 15.0, 30.0),
)
CONCEPT_BAND_NAMES: tuple[str, ...] = tuple(name for name, _, _ in CONCEPT_BANDS_HZ)
N_CONCEPTS: int = len(CONCEPT_BANDS_HZ)

WELCH_WINDOW_SEC: float = 4.0
WELCH_OVERLAP_FRAC: float = 0.5
ARTIFACT_PTP_MEDIAN_MULT: float = 10.0
ARTIFACT_STD_MEDIAN_MULT: float = 0.01
STD_FLOOR: float = 1e-12


def zscore_concepts_clean(log_power: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Z-score each band per recording over clean epochs (``mask == True``); set masked rows to 0."""
    lp = np.asarray(log_power, dtype=np.float64)
    m = np.asarray(mask, dtype=bool)
    n_epochs, n_bands = lp.shape
    out = np.zeros((n_epochs, n_bands), dtype=np.float64)
    if n_epochs == 0 or not np.any(m):
        return out

    clean_vals = lp[m]
    means = np.mean(clean_vals, axis=0)
    stds = np.std(clean_vals, axis=0, ddof=0)
    safe_stds = np.where(stds > STD_FLOOR, stds, 1.0)
    z_clean = (clean_vals - means[None, :]) / safe_stds[None, :]
    zero_std = stds <= STD_FLOOR
    if np.any(zero_std):
        z_clean[:, zero_std] = 0.0
    out[m] = z_clean
    out[~m] = 0.0
    return out


def compute_record_eeg_concepts(
    eeg: np.ndarray,
    eeg_fs: float,
    epoch_indices: Sequence[int],
    start_samples_ecg: Sequence[int],
    ecg_fs: float,
    epoch_duration_sec: int = EPOCH_DURATION_SEC,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute per-epoch 5-band z-scored EEG concepts, clean mask, and raw log10 band power."""
    eeg_1d = np.asarray(eeg, dtype=np.float64)
    n_epochs = len(epoch_indices)
    log_power = np.full((n_epochs, N_CONCEPTS), np.nan, dtype=np.float64)
    artifact = np.zeros(n_epochs, dtype=bool)
    if n_epochs == 0:
        return np.empty((0, N_CONCEPTS), dtype=np.float64), np.empty(0, dtype=bool), log_power

    n_eeg = int(eeg_1d.shape[0])
    eeg_len = int(round(epoch_duration_sec * eeg_fs))
    nperseg = int(round(WELCH_WINDOW_SEC * eeg_fs))
    if eeg_len <= 0 or nperseg <= 0 or eeg_len < nperseg:
        artifact[:] = True
        return np.zeros((n_epochs, N_CONCEPTS), dtype=np.float64), ~artifact, log_power
    noverlap = min(int(round(nperseg * WELCH_OVERLAP_FRAC)), nperseg - 1)

    valid_positions: list[int] = []
    valid_starts: list[int] = []
    for pos, start_ecg in enumerate(start_samples_ecg):
        eeg_start = int(round((float(start_ecg) / float(ecg_fs)) * float(eeg_fs)))
        eeg_end = eeg_start + eeg_len
        if eeg_start < 0 or eeg_end > n_eeg:
            artifact[pos] = True
            continue
        if not np.all(np.isfinite(eeg_1d[eeg_start:eeg_end])):
            artifact[pos] = True
            continue
        valid_positions.append(pos)
        valid_starts.append(eeg_start)

    if not valid_positions:
        return np.zeros((n_epochs, N_CONCEPTS), dtype=np.float64), ~artifact, log_power

    n_valid = len(valid_positions)
    valid_segs = np.empty((n_valid, eeg_len), dtype=np.float64)
    for k, eeg_start in enumerate(valid_starts):
        valid_segs[k] = eeg_1d[eeg_start : eeg_start + eeg_len]

    ptp = np.ptp(valid_segs, axis=-1)
    std = np.std(valid_segs, axis=-1)
    high_ptp = ptp > (ARTIFACT_PTP_MEDIAN_MULT * float(np.median(ptp)))
    low_std = std < (ARTIFACT_STD_MEDIAN_MULT * float(np.median(std)))

    freqs, psd = signal.welch(
        valid_segs,
        fs=float(eeg_fs),
        window="hann",
        nperseg=nperseg,
        noverlap=noverlap,
        detrend="constant",
        axis=-1,
    )

    valid_idx = np.asarray(valid_positions, dtype=np.int64)
    all_bands_pos = np.ones(n_valid, dtype=bool)
    for b_idx, (_, f_lo, f_hi) in enumerate(CONCEPT_BANDS_HZ):
        band_mask = (freqs >= f_lo) & (freqs <= f_hi)
        if not np.any(band_mask):
            all_bands_pos[:] = False
            continue
        band_power = np.trapezoid(psd[:, band_mask], freqs[band_mask], axis=-1)
        pos_b = np.isfinite(band_power) & (band_power > 0.0)
        if np.any(pos_b):
            log_power[valid_idx[pos_b], b_idx] = np.log10(band_power[pos_b])
        all_bands_pos &= pos_b

    artifact[valid_idx] = high_ptp | low_std | (~all_bands_pos)
    mask = ~artifact
    concepts_z = zscore_concepts_clean(log_power, mask)
    return concepts_z, mask, log_power


def load_record_concepts(concepts_dir: Path, record_id: str) -> dict[str, np.ndarray]:
    """Load saved 5-band EEG concepts ``.npz`` for one recording."""
    path = Path(concepts_dir) / f"{record_id}.npz"
    if not path.is_file():
        raise FileNotFoundError(f"Concept file not found for {record_id}: {path}")
    with np.load(path, allow_pickle=False) as data:
        return {
            "concepts": np.asarray(data["concepts"], dtype=np.float32),
            "mask": np.asarray(data["mask"], dtype=bool),
            "log_power": np.asarray(data["log_power"], dtype=np.float32),
            "epoch_idx": np.asarray(data["epoch_idx"], dtype=np.int32),
        }
