"""Whole-night PyTorch dataset, robust beat feature scaling, and subject-level fold splits."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from specsleep.constants import IGNORE_LABEL
from specsleep.data.splits import load_dev_split
from specsleep.data.tokens import build_respiratory_windows_4hz
from specsleep.eeg_concepts.spectral import N_CONCEPTS, load_record_concepts

MIN_IQR_EPS: float = 1e-6


@dataclass
class NightSample:
    """In-memory representation of a single recording's beat-token windows and labels."""

    record_id: str
    subject_id: str
    fold: int
    X: np.ndarray  # (T, 256, 4) float32: [rr_s, drr_s, beat_type, q]
    mask: np.ndarray  # (T, 256) bool
    epoch_idx: np.ndarray  # (T,) int32
    y4: np.ndarray  # (T,) int64 in {-1, 0, 1, 2, 3}
    y5: np.ndarray  # (T,) int64 in {-1, 0, 1, 2, 3, 4}


@dataclass(frozen=True)
class RobustBeatScaler:
    """Training-fold robust scaler (median and IQR) for ``rr_s`` and ``drr_s``."""

    rr_median: float
    rr_iqr: float
    drr_median: float
    drr_iqr: float

    @classmethod
    def fit(cls, nights: Sequence[NightSample]) -> RobustBeatScaler:
        """Fit median and IQR strictly on finite unmasked beats of training nights."""
        rr_chunks: list[np.ndarray] = []
        drr_chunks: list[np.ndarray] = []
        for night in nights:
            m = night.mask
            if not np.any(m):
                continue
            rr_vals = night.X[:, :, 0][m]
            drr_vals = night.X[:, :, 1][m]
            rr_fin = rr_vals[np.isfinite(rr_vals)]
            drr_fin = drr_vals[np.isfinite(drr_vals)]
            if rr_fin.size > 0:
                rr_chunks.append(rr_fin.astype(np.float64, copy=False))
            if drr_fin.size > 0:
                drr_chunks.append(drr_fin.astype(np.float64, copy=False))
        rr_all = np.concatenate(rr_chunks)
        drr_all = np.concatenate(drr_chunks)
        rr_q25, rr_med, rr_q75 = np.percentile(rr_all, [25.0, 50.0, 75.0])
        drr_q25, drr_med, drr_q75 = np.percentile(drr_all, [25.0, 50.0, 75.0])
        return cls(
            rr_median=float(rr_med),
            rr_iqr=max(float(rr_q75 - rr_q25), MIN_IQR_EPS),
            drr_median=float(drr_med),
            drr_iqr=max(float(drr_q75 - drr_q25), MIN_IQR_EPS),
        )

    def transform_window(
        self, X: np.ndarray, mask: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Standardize ``(T, L, 4)`` beat windows -> ``(x_cont (T, L, 3), beat_type (T, L))``."""
        arr = np.asarray(X, dtype=np.float32)
        m = np.asarray(mask, dtype=bool)
        rr = (arr[:, :, 0] - np.float32(self.rr_median)) / np.float32(self.rr_iqr)
        drr = (arr[:, :, 1] - np.float32(self.drr_median)) / np.float32(self.drr_iqr)
        q = arr[:, :, 3].copy()

        rr = np.where(np.isfinite(rr) & m, rr, np.float32(0.0))
        drr = np.where(np.isfinite(drr) & m, drr, np.float32(0.0))
        q = np.where(np.isfinite(q) & m, np.clip(q, 0.0, 1.0), np.float32(0.0))

        bt_raw = arr[:, :, 2]
        bt_clean = np.clip(
            np.where(np.isfinite(bt_raw) & m, np.rint(bt_raw), 0.0).astype(np.int64), 0, 2
        )
        x_cont = np.stack([rr, drr, q], axis=-1).astype(np.float32, copy=False)
        return x_cont, bt_clean

    def to_dict(self) -> dict[str, float]:
        return {
            "rr_median": self.rr_median,
            "rr_iqr": self.rr_iqr,
            "drr_median": self.drr_median,
            "drr_iqr": self.drr_iqr,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> RobustBeatScaler:
        return cls(
            rr_median=float(data["rr_median"]),
            rr_iqr=float(data["rr_iqr"]),
            drr_median=float(data["drr_median"]),
            drr_iqr=float(data["drr_iqr"]),
        )


def get_fold_splits(split_df: pd.DataFrame, val_fold: int) -> tuple[list[str], list[str]]:
    """Return subject-disjoint ``(train_record_ids, val_record_ids)`` for a CV fold."""
    if not (split_df["split"] == "dev").all():
        raise ValueError("Cross-validation splits must only include development records")
    train_df = split_df.loc[split_df["fold"] != val_fold]
    val_df = split_df.loc[split_df["fold"] == val_fold]
    overlap = set(train_df["subject_id"].astype(str)) & set(val_df["subject_id"].astype(str))
    if overlap:
        raise ValueError(f"Subject overlap between train and validation folds: {sorted(overlap)[:5]}")
    return (
        sorted(train_df["record_id"].astype(str).tolist()),
        sorted(val_df["record_id"].astype(str).tolist()),
    )


def load_dev_nights(
    *,
    processed_dir: Path,
    interim_dir: Path,
    dev_concepts_dir: Path | None = None,
    record_ids: Sequence[str] | None = None,
    repo_root: Path | None = None,
) -> tuple[
    pd.DataFrame,
    dict[str, NightSample],
    dict[str, np.ndarray],
    dict[str, tuple[np.ndarray, np.ndarray]],
]:
    """Load CinC 2018 development beat windows, 4 Hz EDR signals, and 5-band EEG concepts."""
    dev_df = load_dev_split(repo_root=repo_root)
    allowed = {
        str(r.record_id): (str(r.subject_id), int(r.fold))
        for r in dev_df.itertuples(index=False)
    }
    target_ids = sorted(allowed.keys()) if record_ids is None else [str(r) for r in record_ids]

    proc_cinc = Path(processed_dir) / "cinc2018"
    inter_cinc = Path(interim_dir) / "cinc2018"

    nights: dict[str, NightSample] = {}
    resp_map: dict[str, np.ndarray] = {}
    concept_map: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    for rid in target_ids:
        sid, fold = allowed[rid]
        with np.load(proc_cinc / rid / "windows.npz", allow_pickle=False) as w:
            X = np.asarray(w["X"], dtype=np.float32)
            mask = np.asarray(w["mask"], dtype=bool)
            ep_idx = np.asarray(w["epoch_idx"], dtype=np.int32)

        lbl_df = pd.read_csv(
            inter_cinc / rid / "labels.csv",
            usecols=["epoch_idx", "start_sample", "stage4", "stage5", "in_metric"],
        )
        in_m = lbl_df["in_metric"].astype(bool).to_numpy()
        y4 = np.where(in_m, lbl_df["stage4"].to_numpy(dtype=np.int64), IGNORE_LABEL)
        y5 = np.where(in_m, lbl_df["stage5"].to_numpy(dtype=np.int64), IGNORE_LABEL)
        nights[rid] = NightSample(
            record_id=rid,
            subject_id=sid,
            fold=fold,
            X=X,
            mask=mask,
            epoch_idx=ep_idx,
            y4=y4,
            y5=y5,
        )

        meta = json.loads((inter_cinc / rid / "meta.json").read_text(encoding="utf-8"))
        with np.load(proc_cinc / rid / "beats.npz", allow_pickle=False) as b:
            resp_map[rid] = build_respiratory_windows_4hz(
                t_s=b["t_s"],
                r_amp=b["r_amp"],
                epoch_start_samples=lbl_df["start_sample"].to_numpy(dtype=np.int64),
                fs=float(meta["ecg_fs"]),
            )

        if dev_concepts_dir is not None:
            cd = load_record_concepts(dev_concepts_dir, rid)
            concept_map[rid] = (cd["concepts"], cd["mask"])

    return dev_df, nights, resp_map, concept_map


class SpecSleepNightDataset(Dataset[dict[str, Any]]):
    """In-memory whole-night dataset carrying beat tokens, EDR windows, and EEG concepts."""

    def __init__(
        self,
        nights: Sequence[NightSample],
        scaler: RobustBeatScaler,
        resp_map: Mapping[str, np.ndarray] | None = None,
        concept_map: Mapping[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> None:
        self._items: list[dict[str, Any]] = []
        for night in nights:
            x_cont, beat_type = scaler.transform_window(night.X, night.mask)
            n_ep = int(night.y5.shape[0])
            if concept_map is not None and night.record_id in concept_map:
                c_arr, c_mask = concept_map[night.record_id]
                concepts = np.asarray(c_arr, dtype=np.float32)
                concept_mask = np.asarray(c_mask, dtype=bool)
            else:
                concepts = np.zeros((n_ep, N_CONCEPTS), dtype=np.float32)
                concept_mask = np.zeros(n_ep, dtype=bool)

            item: dict[str, Any] = {
                "record_id": night.record_id,
                "subject_id": night.subject_id,
                "x_cont": torch.from_numpy(x_cont),
                "beat_type": torch.from_numpy(beat_type),
                "beat_mask": torch.from_numpy(night.mask.astype(bool, copy=False)),
                "y4": torch.from_numpy(night.y4.astype(np.int64, copy=False)),
                "y5": torch.from_numpy(night.y5.astype(np.int64, copy=False)),
                "concepts": torch.from_numpy(concepts),
                "concept_mask": torch.from_numpy(concept_mask),
                "length": n_ep,
            }
            if resp_map is not None:
                item["r_t"] = torch.from_numpy(
                    np.asarray(resp_map[night.record_id], dtype=np.float32)
                )
            self._items.append(item)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self._items[idx]


def collate_nights(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pad variable-length nights along the epoch axis."""
    bsz = len(batch)
    lengths = torch.tensor([int(item["length"]) for item in batch], dtype=torch.long)
    max_t = int(lengths.max().item())
    n_beats = int(batch[0]["x_cont"].shape[1])
    n_concepts = int(batch[0]["concepts"].shape[1])

    x_cont = torch.zeros((bsz, max_t, n_beats, 3), dtype=torch.float32)
    beat_type = torch.zeros((bsz, max_t, n_beats), dtype=torch.long)
    beat_mask = torch.zeros((bsz, max_t, n_beats), dtype=torch.bool)
    y4 = torch.full((bsz, max_t), IGNORE_LABEL, dtype=torch.long)
    y5 = torch.full((bsz, max_t), IGNORE_LABEL, dtype=torch.long)
    concepts = torch.zeros((bsz, max_t, n_concepts), dtype=torch.float32)
    concept_mask = torch.zeros((bsz, max_t), dtype=torch.bool)
    epoch_mask = torch.zeros((bsz, max_t), dtype=torch.bool)

    r_t: torch.Tensor | None = None
    if "r_t" in batch[0]:
        r_t = torch.zeros((bsz, max_t, int(batch[0]["r_t"].shape[1])), dtype=torch.float32)

    record_ids: list[str] = []
    subject_ids: list[str] = []
    for i, item in enumerate(batch):
        t = int(item["length"])
        x_cont[i, :t] = item["x_cont"]
        beat_type[i, :t] = item["beat_type"]
        beat_mask[i, :t] = item["beat_mask"]
        y4[i, :t] = item["y4"]
        y5[i, :t] = item["y5"]
        concepts[i, :t] = item["concepts"]
        concept_mask[i, :t] = item["concept_mask"]
        epoch_mask[i, :t] = True
        if r_t is not None:
            r_t[i, :t] = item["r_t"]
        record_ids.append(str(item["record_id"]))
        subject_ids.append(str(item["subject_id"]))

    out: dict[str, Any] = {
        "x_cont": x_cont,
        "beat_type": beat_type,
        "beat_mask": beat_mask,
        "y4": y4,
        "y5": y5,
        "concepts": concepts,
        "concept_mask": concept_mask,
        "epoch_mask": epoch_mask,
        "lengths": lengths,
        "record_ids": record_ids,
        "subject_ids": subject_ids,
    }
    if r_t is not None:
        out["r_t"] = r_t
    return out
