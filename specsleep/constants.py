"""Shared sleep-stage encodings and epoch constants for SpecSleep.

Conventions:
- 5-class AASM stages: ``{0: "W", 1: "N1", 2: "N2", 3: "N3", 4: "REM"}``.
- 4-class stages: ``{0: "W", 1: "Light", 2: "Deep", 3: "REM"}``, where
  ``Light`` merges ``N1 + N2`` and ``Deep`` corresponds to ``N3``.
- ``-1`` marks an epoch excluded from evaluation metrics (movement, artifact,
  unscored, or outside lights-off/lights-on).
- Epoch duration is 30 seconds.
"""

from __future__ import annotations

STAGE_5_LABELS: dict[int, str] = {
    0: "W",
    1: "N1",
    2: "N2",
    3: "N3",
    4: "REM",
}

STAGE_4_LABELS: dict[int, str] = {
    0: "W",
    1: "Light",
    2: "Deep",
    3: "REM",
}

IGNORE_LABEL: int = -1
EPOCH_DURATION_SEC: int = 30
COHORT_NAMES: tuple[str, ...] = ("cinc2018", "hmc", "isruc", "cap", "ucddb")
