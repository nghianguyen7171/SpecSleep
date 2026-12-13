"""Load fixed subject-level development/test splits and external cohort manifests."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from specsleep.utils.paths import REPO_ROOT


def load_cinc_split(repo_root: Path | None = None) -> pd.DataFrame:
    """Load the subject-level CinC 2018 dev/test split and 5-fold assignments."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / "splits" / "cinc2018_split.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Split file not found: {path}")
    return pd.read_csv(path)


def load_dev_split(repo_root: Path | None = None) -> pd.DataFrame:
    """Load the 831 CinC 2018 development subjects (folds 0-4)."""
    df = load_cinc_split(repo_root=repo_root)
    dev = df.loc[df["split"] == "dev"].copy().reset_index(drop=True)
    if sorted(dev["fold"].unique().tolist()) != [0, 1, 2, 3, 4]:
        raise RuntimeError("Expected 5 development folds [0, 1, 2, 3, 4]")
    return dev


def load_external_cohorts(repo_root: Path | None = None) -> pd.DataFrame:
    """Load the external test cohort manifest (HMC, ISRUC, CAP, UCDDB) with burden groups."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    path = root / "splits" / "external_cohorts.csv"
    if not path.is_file():
        raise FileNotFoundError(f"External cohort manifest not found: {path}")
    return pd.read_csv(path)
