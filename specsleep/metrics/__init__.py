"""Evaluation metrics for sleep staging, calibration, sleep indices, and concept fidelity."""

from __future__ import annotations

from specsleep.metrics.agreement import bland_altman
from specsleep.metrics.calibration import (
    apply_temperature,
    expected_calibration_error,
    fit_temperature,
)
from specsleep.metrics.classification import (
    accuracy_per_subject,
    aggregate_across_seeds,
    aggregate_subject_scores,
    cohen_kappa,
    f1_scores,
    kappa5_per_subject,
    kappa_per_subject,
)
from specsleep.metrics.explain import expected_depth, spearman_per_subject
from specsleep.metrics.night_indices import night_indices
from specsleep.metrics.stats import (
    BURDEN_GROUP_ORDER,
    BURDEN_GROUP_RANK,
    bootstrap_ci,
    burden_group_slope,
    paired_bootstrap,
    scores_by_group,
)

__all__ = [
    "BURDEN_GROUP_ORDER",
    "BURDEN_GROUP_RANK",
    "accuracy_per_subject",
    "aggregate_across_seeds",
    "aggregate_subject_scores",
    "apply_temperature",
    "bland_altman",
    "bootstrap_ci",
    "burden_group_slope",
    "cohen_kappa",
    "expected_calibration_error",
    "expected_depth",
    "f1_scores",
    "fit_temperature",
    "kappa5_per_subject",
    "kappa_per_subject",
    "night_indices",
    "paired_bootstrap",
    "scores_by_group",
    "spearman_per_subject",
]
