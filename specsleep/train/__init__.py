"""Training routines for SpecSleep, CNN-BiGRU+EDR, and Table IV ablations."""

from __future__ import annotations

from specsleep.train.trainer import (
    TrainConfig,
    compute_train_residual_mean,
    move_batch_to_device,
    resolve_amp_dtype,
    resolve_device,
    train_cv_fold,
    train_final_model,
)

__all__ = [
    "TrainConfig",
    "compute_train_residual_mean",
    "move_batch_to_device",
    "resolve_amp_dtype",
    "resolve_device",
    "train_cv_fold",
    "train_final_model",
]
