"""Clinical night-level sleep indices (TST, SE, WASO, %REM, N3 minutes)."""

from __future__ import annotations

import numpy as np

from specsleep.constants import EPOCH_DURATION_SEC, IGNORE_LABEL


def night_indices(
    labels: np.ndarray,
    epoch_duration_sec: int = EPOCH_DURATION_SEC,
    ignore_label: int = IGNORE_LABEL,
    num_classes: int = 4,
) -> dict[str, float]:
    """Compute night-level sleep indices from one recording's stage sequence."""
    if epoch_duration_sec <= 0:
        raise ValueError(f"epoch_duration_sec must be positive, got {epoch_duration_sec}")
    if num_classes == 4:
        deep_label, rem_label = 2, 3
    elif num_classes == 5:
        deep_label, rem_label = 3, 4
    else:
        raise ValueError(f"num_classes must be 4 or 5, got {num_classes}")

    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ValueError(f"labels must be 1D, got shape {arr.shape}")

    valid = arr[arr != ignore_label].astype(np.int64, copy=False)
    if valid.size == 0:
        return {k: float("nan") for k in ("TST", "SE", "WASO", "pct_REM", "N3_min", "TIB", "SOL")}

    epoch_min = float(epoch_duration_sec) / 60.0
    tib = float(valid.size) * epoch_min
    is_sleep = valid != 0
    n_sleep = int(np.sum(is_sleep))
    tst = float(n_sleep) * epoch_min
    se = 100.0 * tst / tib
    n3_min = float(np.sum(valid == deep_label)) * epoch_min
    rem_min = float(np.sum(valid == rem_label)) * epoch_min

    if n_sleep == 0:
        waso = sol = pct_rem = float("nan")
    else:
        first_sleep_idx = int(np.flatnonzero(is_sleep)[0])
        sol = float(first_sleep_idx) * epoch_min
        waso = float(np.sum(valid[first_sleep_idx:] == 0)) * epoch_min
        pct_rem = 100.0 * rem_min / tst

    return {
        "TST": float(tst),
        "SE": float(se),
        "WASO": float(waso),
        "pct_REM": float(pct_rem),
        "N3_min": float(n3_min),
        "TIB": float(tib),
        "SOL": float(sol),
    }
