#!/usr/bin/env python3
"""Prepare ECG beat tokens, 150 s context windows, and 5-band EEG spectral concepts.

Usage examples:
    python scripts/01_prepare_data.py --step beats --cohorts cinc2018 hmc isruc cap ucddb
    python scripts/01_prepare_data.py --step concepts --cohorts cinc2018 hmc isruc cap ucddb
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import mne
import numpy as np
import wfdb

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from specsleep.constants import COHORT_NAMES  # noqa: E402
from specsleep.data.splits import load_cinc_split, load_external_cohorts  # noqa: E402
from specsleep.data.tokens import build_beat_tokens, build_epoch_windows  # noqa: E402
from specsleep.ecg.beatclass import classify_beats  # noqa: E402
from specsleep.ecg.rpeak import detect_rpeaks  # noqa: E402
from specsleep.eeg_concepts.spectral import (  # noqa: E402
    CONCEPT_BAND_NAMES,
    compute_record_eeg_concepts,
)
from specsleep.utils.paths import resolve_data_paths  # noqa: E402


def _read_epoch_grid(labels_csv: Path) -> tuple[np.ndarray, np.ndarray]:
    ep_idx, starts = [], []
    with labels_csv.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            ep_idx.append(int(row["epoch_idx"]))
            starts.append(int(row["start_sample"]))
    return np.asarray(ep_idx, dtype=np.int32), np.asarray(starts, dtype=np.int64)


def _process_beats_one(args: tuple[str, str, str, str]) -> str:
    dataset, rid, interim_root_s, proc_root_s = args
    inter_rec = Path(interim_root_s) / dataset / rid
    out_rec = Path(proc_root_s) / dataset / rid
    if (out_rec / "beats.npz").is_file() and (out_rec / "windows.npz").is_file():
        return f"{dataset}/{rid} (cached)"

    meta = json.loads((inter_rec / "meta.json").read_text(encoding="utf-8"))
    ecg_fs = float(meta["ecg_fs"])
    ecg = np.load(inter_rec / "ecg.npy")
    ep_idx, starts = _read_epoch_grid(inter_rec / "labels.csv")

    peaks, r_amp = detect_rpeaks(ecg, fs=ecg_fs)
    beat_types, q_scores = classify_beats(ecg, fs=ecg_fs, peak_samples=peaks)
    tokens = build_beat_tokens(peaks, r_amp, beat_types, q_scores, fs=ecg_fs)
    X, mask, ep_out, _ = build_epoch_windows(
        t_s=tokens["t_s"],
        rr_s=tokens["rr_s"],
        drr_s=tokens["drr_s"],
        beat_type=tokens["beat_type"],
        q=tokens["q"],
        epoch_start_samples=starts,
        epoch_idx=ep_idx,
        fs=ecg_fs,
    )

    out_rec.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_rec / "beats.npz", **tokens)
    np.savez_compressed(out_rec / "windows.npz", X=X, mask=mask, epoch_idx=ep_out)
    return f"{dataset}/{rid}"


def _read_single_eeg_channel(
    dataset: str, meta: dict[str, Any], raw_root: Path
) -> tuple[np.ndarray, float]:
    eeg_ch = str(meta["eeg_e1_channel"])
    source_files = [str(p) for p in meta["source_files"]]
    if dataset == "cinc2018":
        hea_rel = next(p for p in source_files if p.endswith(".hea"))
        rec_base = (raw_root / hea_rel).with_suffix("")
        hdr = wfdb.rdheader(str(rec_base))
        sig_names = [str(n).strip() for n in hdr.sig_name]
        idx = sig_names.index(eeg_ch)
        sig, _ = wfdb.rdsamp(str(rec_base), channels=[idx])
        return np.asarray(sig[:, 0], dtype=np.float64), float(hdr.fs)

    edf_rel = next(p for p in source_files if p.lower().endswith((".edf", ".rec")))
    raw = mne.io.read_raw_edf(str(raw_root / edf_rel), include=[eeg_ch], preload=True, verbose="ERROR")
    data = raw.get_data(picks=[eeg_ch])[0].astype(np.float64)
    return data, float(raw.info["sfreq"])


def _process_concepts_one(args: tuple[str, str, str, str, str]) -> str:
    dataset, rid, raw_root_s, interim_root_s, out_dir_s = args
    out_path = Path(out_dir_s) / f"{rid}.npz"
    if out_path.is_file():
        return f"{dataset}/{rid} (cached)"

    inter_rec = Path(interim_root_s) / dataset / rid
    meta = json.loads((inter_rec / "meta.json").read_text(encoding="utf-8"))
    ecg_fs = float(meta["ecg_fs"])
    ep_idx, starts = _read_epoch_grid(inter_rec / "labels.csv")
    eeg, eeg_fs = _read_single_eeg_channel(dataset, meta, Path(raw_root_s))

    concepts_z, mask, log_power = compute_record_eeg_concepts(
        eeg=eeg,
        eeg_fs=eeg_fs,
        epoch_indices=ep_idx.tolist(),
        start_samples_ecg=starts.tolist(),
        ecg_fs=ecg_fs,
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        concepts=concepts_z.astype(np.float32),
        mask=mask.astype(bool),
        log_power=log_power.astype(np.float32),
        epoch_idx=ep_idx,
        band_names=np.asarray(CONCEPT_BAND_NAMES),
        eeg_fs=np.asarray(eeg_fs, dtype=np.float32),
    )
    return f"{dataset}/{rid}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Prepare beat tokens and 5-band EEG concepts.")
    parser.add_argument("--step", choices=("beats", "concepts", "all"), default="all")
    parser.add_argument("--cohorts", nargs="+", default=list(COHORT_NAMES), choices=COHORT_NAMES)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args(argv)

    paths = resolve_data_paths(data_root=args.data_dir)
    cinc_df = load_cinc_split(repo_root=REPO_ROOT)
    ext_df = load_external_cohorts(repo_root=REPO_ROOT)

    records_by_cohort: dict[str, list[str]] = {
        "cinc2018": sorted(cinc_df["record_id"].astype(str).tolist()),
    }
    for ds in ("hmc", "isruc", "cap", "ucddb"):
        records_by_cohort[ds] = sorted(
            ext_df.loc[ext_df["dataset"] == ds, "record_id"].astype(str).tolist()
        )
    dev_ids = set(cinc_df.loc[cinc_df["split"] == "dev", "record_id"].astype(str).tolist())

    if args.step in ("beats", "all"):
        tasks = [
            (ds, rid, str(paths.interim_dir), str(paths.processed_dir))
            for ds in args.cohorts
            for rid in records_by_cohort[ds]
        ]
        print(f"[prepare][beats] Processing {len(tasks)} recordings with {args.workers} workers...")
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for _ in ex.map(_process_beats_one, tasks):
                    pass
        else:
            for t in tasks:
                _process_beats_one(t)
        print("[prepare][beats] Done.")

    if args.step in ("concepts", "all"):
        tasks_c: list[tuple[str, str, str, str, str]] = []
        for ds in args.cohorts:
            for rid in records_by_cohort[ds]:
                out_dir = (
                    paths.dev_concepts_dir
                    if (ds == "cinc2018" and rid in dev_ids)
                    else paths.eval_concepts_dir / ds / "concepts"
                )
                tasks_c.append(
                    (ds, rid, str(paths.raw_dir), str(paths.interim_dir), str(out_dir))
                )
        print(f"[prepare][concepts] Processing {len(tasks_c)} recordings...")
        if args.workers > 1:
            with ProcessPoolExecutor(max_workers=args.workers) as ex:
                for _ in ex.map(_process_concepts_one, tasks_c):
                    pass
        else:
            for t in tasks_c:
                _process_concepts_one(t)
        print("[prepare][concepts] Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
