"""Bland-Altman agreement statistics for night-level sleep indices."""

from __future__ import annotations

import numpy as np


def bland_altman(reference: np.ndarray, predicted: np.ndarray) -> dict[str, float]:
    """Compute Bland-Altman bias (predicted minus reference) and 95% limits of agreement."""
    ref = np.asarray(reference, dtype=np.float64)
    pred = np.asarray(predicted, dtype=np.float64)
    if ref.ndim != 1 or pred.ndim != 1 or ref.shape != pred.shape:
        raise ValueError("reference and predicted must be 1D arrays of equal shape")

    valid = np.isfinite(ref) & np.isfinite(pred)
    n = int(np.sum(valid))
    if n == 0:
        return {
            "bias": float("nan"),
            "sd_diff": float("nan"),
            "loa_lower": float("nan"),
            "loa_upper": float("nan"),
            "n": 0.0,
        }

    diff = pred[valid] - ref[valid]
    bias = float(np.mean(diff))
    if n < 2:
        return {
            "bias": bias,
            "sd_diff": float("nan"),
            "loa_lower": float("nan"),
            "loa_upper": float("nan"),
            "n": float(n),
        }

    sd_diff = float(np.std(diff, ddof=1))
    margin = 1.96 * sd_diff
    return {
        "bias": bias,
        "sd_diff": sd_diff,
        "loa_lower": float(bias - margin),
        "loa_upper": float(bias + margin),
        "n": float(n),
    }
