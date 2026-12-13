"""Calibration metrics (Expected Calibration Error) and temperature scaling."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp, softmax

from specsleep.constants import IGNORE_LABEL


def apply_temperature(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Apply positive scalar temperature scaling to logits and return probabilities."""
    temp = float(temperature)
    if not math.isfinite(temp) or temp <= 0.0:
        raise ValueError(f"temperature must be finite and positive, got {temperature!r}")

    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError(f"logits must be 2D with >= 2 classes, got shape {arr.shape}")
    if arr.shape[0] == 0:
        return np.empty_like(arr, dtype=np.float64)
    if not np.all(np.isfinite(arr)):
        raise ValueError("logits contains non-finite values")
    return np.asarray(softmax(arr / temp, axis=1), dtype=np.float64)


def fit_temperature(
    logits_val: np.ndarray,
    y_val: np.ndarray,
    ignore_label: int = IGNORE_LABEL,
    t_min: float = 0.05,
    t_max: float = 20.0,
) -> float:
    """Fit scalar temperature minimizing validation negative log-likelihood."""
    logits = np.asarray(logits_val, dtype=np.float64)
    y = np.asarray(y_val)
    if logits.ndim != 2 or logits.shape[1] < 2:
        raise ValueError(f"logits_val must be 2D with >= 2 classes, got shape {logits.shape}")
    if y.ndim != 1 or y.shape[0] != logits.shape[0]:
        raise ValueError(f"y_val length ({y.shape}) must match logits_val rows ({logits.shape[0]})")

    valid = y != ignore_label
    logits_v = logits[valid]
    y_v = y[valid].astype(np.int64, copy=False)
    if y_v.size == 0:
        raise ValueError("No valid validation epochs available to fit temperature")

    row_idx = np.arange(y_v.size)

    def _nll(log_t: float) -> float:
        temp = math.exp(log_t)
        scaled = logits_v / temp
        lse = logsumexp(scaled, axis=1)
        return float(np.mean(lse - scaled[row_idx, y_v]))

    res = minimize_scalar(
        _nll,
        bounds=(math.log(t_min), math.log(t_max)),
        method="bounded",
        options={"xatol": 1e-7},
    )
    best_log_t = float(res.x)
    best_nll = float(res.fun)
    for cand_log_t in (0.0, math.log(t_min), math.log(t_max)):
        cand_nll = _nll(cand_log_t)
        if cand_nll < best_nll:
            best_nll = cand_nll
            best_log_t = cand_log_t
    return float(math.exp(best_log_t))


def expected_calibration_error(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 15,
    ignore_label: int = IGNORE_LABEL,
) -> float:
    """Compute Expected Calibration Error with equal-width confidence bins."""
    if n_bins <= 0:
        raise ValueError(f"n_bins must be positive, got {n_bins}")

    yt = np.asarray(y_true)
    probs = np.asarray(y_prob, dtype=np.float64)
    if yt.ndim != 1 or probs.ndim != 2 or probs.shape[0] != yt.shape[0]:
        raise ValueError(f"Invalid shapes: y_true={yt.shape}, y_prob={probs.shape}")

    valid = yt != ignore_label
    yt_v = yt[valid].astype(np.int64, copy=False)
    probs_v = probs[valid]
    n_valid = yt_v.size
    if n_valid == 0:
        return float("nan")

    probs_clipped = np.clip(probs_v, 0.0, 1.0)
    confidences = np.max(probs_clipped, axis=1)
    predictions = np.argmax(probs_clipped, axis=1)
    accuracies = (predictions == yt_v).astype(np.float64)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        in_bin = (
            (confidences >= lo) & (confidences <= hi)
            if b == 0
            else (confidences > lo) & (confidences <= hi)
        )
        count = int(np.sum(in_bin))
        if count == 0:
            continue
        ece += (count / float(n_valid)) * abs(
            float(np.mean(accuracies[in_bin])) - float(np.mean(confidences[in_bin]))
        )
    return float(ece)
