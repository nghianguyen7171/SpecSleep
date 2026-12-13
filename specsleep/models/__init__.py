"""Model architectures for SpecSleep, CNN-BiGRU+EDR, ablations, and Table II comparators."""

from __future__ import annotations

from specsleep.models.cnn_bigru_edr import (
    BeatWindowCnnEncoder,
    CnnBiGruEdrBackbone,
    CnnBiGruEdrConfig,
    CnnBiGruEdrModel,
    RespBranchCnn,
    collapse_probs_5_to_4,
    collapse_probs_5_to_4_np,
    unweighted_stage5_ce_loss,
)
from specsleep.models.comparators import (
    CnnBiGruModel,
    EcgCpcBiGruModel,
    IhrDilatedCnnModel,
    StructuredLatentAeConfig,
    StructuredLatentAeModel,
    build_night_hrv_features,
    build_night_ihr_2hz,
    clean_beats_cubic_spline,
    extract_epoch_hrv_features,
    slice_and_resample_epochs_240hz,
)
from specsleep.models.specsleep_model import (
    SpecSleepConfig,
    SpecSleepModel,
    StageHead,
    compute_concept_loss,
    compute_residual_l2_loss,
)

__all__ = [
    "BeatWindowCnnEncoder",
    "CnnBiGruEdrBackbone",
    "CnnBiGruEdrConfig",
    "CnnBiGruEdrModel",
    "CnnBiGruModel",
    "EcgCpcBiGruModel",
    "IhrDilatedCnnModel",
    "RespBranchCnn",
    "SpecSleepConfig",
    "SpecSleepModel",
    "StageHead",
    "StructuredLatentAeConfig",
    "StructuredLatentAeModel",
    "build_night_hrv_features",
    "build_night_ihr_2hz",
    "clean_beats_cubic_spline",
    "collapse_probs_5_to_4",
    "collapse_probs_5_to_4_np",
    "compute_concept_loss",
    "compute_residual_l2_loss",
    "extract_epoch_hrv_features",
    "slice_and_resample_epochs_240hz",
    "unweighted_stage5_ce_loss",
]
