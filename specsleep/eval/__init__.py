"""Inference and evaluation routines for SpecSleep, comparators, and ablations."""

from __future__ import annotations

from specsleep.eval.evaluate import (
    evaluate_ablations,
    evaluate_comparators,
    evaluate_protocol2,
)
from specsleep.eval.inference import (
    COMPARATOR_MODELS,
    PROTOCOL2_MODELS,
    SEEDS,
    TARGET_COHORTS,
    run_comparator_inference,
    run_protocol2_inference,
)

__all__ = [
    "COMPARATOR_MODELS",
    "PROTOCOL2_MODELS",
    "SEEDS",
    "TARGET_COHORTS",
    "evaluate_ablations",
    "evaluate_comparators",
    "evaluate_protocol2",
    "run_comparator_inference",
    "run_protocol2_inference",
]
