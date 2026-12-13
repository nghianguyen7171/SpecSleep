"""Repository and configurable data/output path helpers."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT: Path = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class DataPaths:
    """Resolved paths for raw, interim, processed, concept, and output artifacts."""

    data_root: Path
    raw_dir: Path
    interim_dir: Path
    processed_dir: Path
    dev_concepts_dir: Path
    eval_concepts_dir: Path
    output_dir: Path
    checkpoint_dir: Path


def resolve_data_paths(
    *,
    data_root: Path | str | None = None,
    output_dir: Path | str | None = None,
    checkpoint_dir: Path | str | None = None,
) -> DataPaths:
    """Resolve data, checkpoint, and output folders from arguments or environment variables."""
    d_root = Path(
        data_root
        if data_root is not None
        else os.environ.get("SPECSLEEP_DATA_DIR", str(REPO_ROOT / "data"))
    ).expanduser().resolve()
    o_root = Path(
        output_dir
        if output_dir is not None
        else os.environ.get("SPECSLEEP_OUTPUT_DIR", str(REPO_ROOT / "outputs"))
    ).expanduser().resolve()
    c_root = Path(
        checkpoint_dir
        if checkpoint_dir is not None
        else os.environ.get("SPECSLEEP_CHECKPOINT_DIR", str(REPO_ROOT / "checkpoints"))
    ).expanduser().resolve()

    eval_concepts = d_root / "eval_concepts"
    if not eval_concepts.is_dir() and (d_root / "eval_only").is_dir():
        eval_concepts = d_root / "eval_only"

    return DataPaths(
        data_root=d_root,
        raw_dir=d_root / "raw",
        interim_dir=d_root / "interim",
        processed_dir=d_root / "processed",
        dev_concepts_dir=d_root / "concepts" / "cinc_dev",
        eval_concepts_dir=eval_concepts,
        output_dir=o_root,
        checkpoint_dir=c_root,
    )
