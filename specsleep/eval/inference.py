"""Checkpoint inference for SpecSleep, CNN-BiGRU+EDR, and Table II comparators."""

from __future__ import annotations

import csv
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import torch
import yaml

from specsleep.data.dataset import RobustBeatScaler
from specsleep.data.splits import load_cinc_split, load_external_cohorts
from specsleep.data.tokens import build_epoch_windows, build_respiratory_windows_4hz
from specsleep.eeg_concepts.spectral import load_record_concepts
from specsleep.metrics.calibration import apply_temperature
from specsleep.models.cnn_bigru_edr import (
    CnnBiGruEdrConfig,
    CnnBiGruEdrModel,
    collapse_probs_5_to_4_np,
)
from specsleep.models.comparators import (
    ECGC_CHUNK_SAMPLES,
    ECGC_CHUNKS_PER_EPOCH,
    ECGC_EMB_DIM,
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
from specsleep.models.specsleep_model import SpecSleepConfig, SpecSleepModel
from specsleep.train.trainer import resolve_amp_dtype, resolve_device
from specsleep.utils.paths import REPO_ROOT

PROTOCOL2_MODELS: tuple[str, ...] = ("specsleep", "specsleep_lr_high", "cnn_bigru_edr")
BOTTLENECK_MODELS: tuple[str, ...] = ("specsleep", "specsleep_lr_high")
COMPARATOR_MODELS: tuple[str, ...] = (
    "sl_ae",
    "cnn_bigru",
    "cnn_bigru_clean",
    "ihr_cnn",
    "ecg_cpc",
    "hrv_lgbm",
)
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)

TARGET_COHORTS: tuple[tuple[str, str, str, str, int], ...] = (
    ("cinc2018", "test", "cinc2018_test", "CinC test", 147),
    ("hmc", "external", "hmc", "HMC", 146),
    ("isruc", "external", "isruc", "ISRUC", 100),
    ("cap", "external", "cap", "CAP", 98),
    ("ucddb", "external", "ucddb", "UCDDB", 24),
)


def get_cohort_records(
    dataset: str, split: str, *, repo_root: Path | None = None
) -> tuple[list[str], dict[str, str], dict[str, str]]:
    """Return sorted record IDs, record->subject map, and subject->burden_group map."""
    if dataset == "cinc2018":
        df = load_cinc_split(repo_root=repo_root)
        sub = df.loc[df["split"] == split].sort_values("record_id")
    else:
        df = load_external_cohorts(repo_root=repo_root)
        sub = df.loc[df["dataset"] == dataset].sort_values("record_id")
    rids = sub["record_id"].astype(str).tolist()
    subj_map = dict(zip(sub["record_id"].astype(str), sub["subject_id"].astype(str), strict=True))
    burden_map = dict(
        zip(sub["subject_id"].astype(str), sub["burden_group"].astype(str), strict=True)
    )
    return rids, subj_map, burden_map


def _load_record_ecg_inputs(
    dataset: str, record_id: str, *, processed_dir: Path, interim_dir: Path
) -> dict[str, Any]:
    proc_rec = processed_dir / dataset / record_id
    inter_rec = interim_dir / dataset / record_id
    meta = json.loads((inter_rec / "meta.json").read_text(encoding="utf-8"))
    ecg_fs = float(meta["ecg_fs"])

    with np.load(proc_rec / "windows.npz", allow_pickle=False) as w:
        X = np.asarray(w["X"], dtype=np.float32)
        mask = np.asarray(w["mask"], dtype=bool)
        epoch_idx = np.asarray(w["epoch_idx"], dtype=np.int32)

    with np.load(proc_rec / "beats.npz", allow_pickle=False) as b:
        beats = {
            "t_s": np.asarray(b["t_s"], dtype=np.float64),
            "rr_s": np.asarray(b["rr_s"], dtype=np.float64),
            "beat_type": np.asarray(b["beat_type"], dtype=np.int8),
            "q": np.asarray(b["q"], dtype=np.float32),
            "r_amp": np.asarray(b["r_amp"], dtype=np.float64),
        }

    starts: list[int] = []
    with (inter_rec / "labels.csv").open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            starts.append(int(row["start_sample"]))
    start_arr = np.asarray(starts, dtype=np.int64)
    r_t = build_respiratory_windows_4hz(
        t_s=beats["t_s"], r_amp=beats["r_amp"], epoch_start_samples=start_arr, fs=ecg_fs
    )
    return {
        "record_id": str(record_id),
        "dataset": dataset,
        "fs": ecg_fs,
        "epoch_idx": epoch_idx,
        "start_sample": start_arr,
        "X": X,
        "mask": mask,
        "r_t": r_t,
        "beats": beats,
        "ecg_path": inter_rec / "ecg.npy",
    }


def _resolve_checkpoint_path(ckpt_dir: Path, subdir: str, model_name: str, seed: int) -> Path:
    candidates = [
        ckpt_dir / subdir / model_name / f"seed{seed}" / "model.pt",
        ckpt_dir / model_name / f"seed{seed}" / "model.pt",
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Checkpoint not found for {model_name} seed {seed}; checked {candidates}"
    )


def load_protocol2_model(
    model_name: str,
    seed: int,
    *,
    checkpoint_dir: Path,
    repo_root: Path | None = None,
    device: torch.device | None = None,
) -> tuple[torch.nn.Module, dict[str, Any], RobustBeatScaler, dict[str, Any]]:
    """Load one trained Protocol 2 checkpoint (``specsleep``, ``specsleep_lr_high``, or ``cnn_bigru_edr``)."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    dev = device if device is not None else resolve_device()
    cfg = yaml.safe_load((root / "configs" / f"{model_name}.yaml").read_text(encoding="utf-8"))
    scaler_d = json.loads((root / cfg["scaler_file"]).read_text(encoding="utf-8"))
    scaler = RobustBeatScaler.from_dict(scaler_d)

    ckpt_path = _resolve_checkpoint_path(checkpoint_dir, "protocol2", model_name, int(seed))
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)

    if model_name == "cnn_bigru_edr":
        model: torch.nn.Module = CnnBiGruEdrModel(CnnBiGruEdrConfig(**cfg["backbone"]))
    else:
        model = SpecSleepModel(SpecSleepConfig.from_yaml_dict(cfg))
    model.load_state_dict(ckpt["state_dict"])
    model.to(dev)
    model.eval()
    return model, cfg, scaler, ckpt


def infer_record_protocol2(
    model: torch.nn.Module,
    model_name: str,
    cfg: Mapping[str, Any],
    scaler: RobustBeatScaler,
    ckpt: Mapping[str, Any],
    rec_inputs: Mapping[str, Any],
    *,
    device: torch.device,
    oracle_concepts: np.ndarray | None = None,
    oracle_mask: np.ndarray | None = None,
    compute_ig: bool = False,
    ig_steps: int = 32,
) -> dict[str, np.ndarray]:
    """Run calibrated inference for one recording and one Protocol 2 model."""
    x_cont, beat_type = scaler.transform_window(rec_inputs["X"], rec_inputs["mask"])
    n_ep = int(x_cont.shape[0])
    batch = {
        "x_cont": torch.from_numpy(x_cont).unsqueeze(0).to(device),
        "beat_type": torch.from_numpy(beat_type).unsqueeze(0).to(device),
        "beat_mask": torch.from_numpy(rec_inputs["mask"].astype(bool)).unsqueeze(0).to(device),
        "r_t": torch.from_numpy(rec_inputs["r_t"]).unsqueeze(0).to(device),
        "epoch_mask": torch.ones((1, n_ep), dtype=torch.bool, device=device),
        "lengths": torch.tensor([n_ep], dtype=torch.long, device=device),
    }
    amp_enabled = device.type == "cuda"
    amp_dtype = resolve_amp_dtype(device) if amp_enabled else torch.float32
    temp5 = float(cfg["temperature5"])
    is_cbm = model_name in BOTTLENECK_MODELS

    with torch.no_grad():
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            out = model(batch)
            logits5 = out["logits5"].squeeze(0).float().cpu().numpy()

        probs5 = apply_temperature(logits5, temp5).astype(np.float32)
        probs4 = collapse_probs_5_to_4_np(probs5).astype(np.float32)
        result: dict[str, np.ndarray] = {
            "epoch_idx": np.asarray(rec_inputs["epoch_idx"], dtype=np.int32),
            "logits5": logits5.astype(np.float32),
            "probs5": probs5,
            "probs4": probs4,
            "pred5": np.argmax(probs5, axis=1).astype(np.int8),
            "pred4": np.argmax(probs4, axis=1).astype(np.int8),
        }

        if is_cbm:
            assert isinstance(model, SpecSleepModel)
            mu_t = out["mu"].float()
            sigma_t = out["sigma"].float()
            rp_t = out["r_prime"].float()

            nr_l5 = model.predict_without_residual(mu_t)["logits5"].squeeze(0).float().cpu().numpy()
            p5_nr = apply_temperature(nr_l5, temp5).astype(np.float32)
            p4_nr = collapse_probs_5_to_4_np(p5_nr).astype(np.float32)

            r_mean_np = np.asarray(ckpt["r_train_mean"], dtype=np.float32)
            mr_l5 = (
                model.predict_with_mean_residual(mu_t, torch.from_numpy(r_mean_np).to(device))[
                    "logits5"
                ]
                .squeeze(0)
                .float()
                .cpu()
                .numpy()
            )
            p5_mr = apply_temperature(mr_l5, temp5).astype(np.float32)
            p4_mr = collapse_probs_5_to_4_np(p5_mr).astype(np.float32)

            result.update(
                {
                    "mu": mu_t.squeeze(0).cpu().numpy().astype(np.float32),
                    "sigma": sigma_t.squeeze(0).cpu().numpy().astype(np.float32),
                    "r_prime": rp_t.squeeze(0).cpu().numpy().astype(np.float32),
                    "probs4_no_res": p4_nr,
                    "probs4_mean_res": p4_mr,
                    "r_train_mean": r_mean_np,
                }
            )

            if oracle_concepts is not None and oracle_mask is not None:
                c_np = np.asarray(oracle_concepts, dtype=np.float32)
                m_np = np.asarray(oracle_mask, dtype=bool)
                k_dim = int(model.cfg.concept_dim)
                c_safe = np.where(m_np[:, None], c_np[:, :k_dim], 0.0).astype(np.float32)
                c_true_t = torch.from_numpy(c_safe).unsqueeze(0).to(device=device, dtype=mu_t.dtype)
                c_mask_t = torch.from_numpy(m_np).unsqueeze(0).to(device=device, dtype=torch.bool)

                or_l5 = (
                    model.intervene_oracle(
                        c_true_t, rp_t, concept_mask=c_mask_t, mu_pred=mu_t
                    )["logits5"]
                    .squeeze(0)
                    .float()
                    .cpu()
                    .numpy()
                )
                p5_or = apply_temperature(or_l5, temp5).astype(np.float32)
                result["probs5_oracle"] = p5_or
                result["probs4_oracle"] = collapse_probs_5_to_4_np(p5_or).astype(np.float32)

                p4_by_band = np.empty((k_dim, n_ep, 4), dtype=np.float32)
                for b_idx in range(k_dim):
                    mu_single = mu_t.clone()
                    mu_single[:, :, b_idx] = c_true_t[:, :, b_idx]
                    or_b_l5 = (
                        model.intervene_oracle(
                            mu_single, rp_t, concept_mask=c_mask_t, mu_pred=mu_t
                        )["logits5"]
                        .squeeze(0)
                        .float()
                        .cpu()
                        .numpy()
                    )
                    p4_by_band[b_idx] = collapse_probs_5_to_4_np(
                        apply_temperature(or_b_l5, temp5)
                    ).astype(np.float32)
                result["probs4_oracle_by_band"] = p4_by_band

    if is_cbm and compute_ig:
        assert isinstance(model, SpecSleepModel)
        ig_out = model.compute_mu_delta_ig(batch, n_steps=int(ig_steps))
        assert ig_out["g_k"] is not None
        result["g_k"] = ig_out["g_k"].squeeze(0).float().cpu().numpy().astype(np.float32)
        if ig_out["g_resp"] is not None:
            result["g_resp"] = ig_out["g_resp"].squeeze(0).float().cpu().numpy().astype(np.float32)
    return result


def run_protocol2_inference(
    *,
    processed_dir: Path,
    interim_dir: Path,
    eval_concepts_dir: Path | None,
    checkpoint_dir: Path,
    output_dir: Path,
    models: Sequence[str] = PROTOCOL2_MODELS,
    seeds: Sequence[int] = SEEDS,
    repo_root: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Protocol 2 checkpoint inference across all five test cohorts."""
    dev = device if device is not None else resolve_device()
    n_written = 0
    for dataset, split, ds_key, _, expected_n in TARGET_COHORTS:
        rids, _, _ = get_cohort_records(dataset, split, repo_root=repo_root)
        if len(rids) != expected_n:
            raise RuntimeError(f"Expected {expected_n} records on {ds_key}, got {len(rids)}")
        rec_cache = {
            rid: _load_record_ecg_inputs(
                dataset, rid, processed_dir=processed_dir, interim_dir=interim_dir
            )
            for rid in rids
        }
        oracle_map: dict[str, tuple[np.ndarray, np.ndarray]] | None = None
        if eval_concepts_dir is not None:
            cdir = eval_concepts_dir / dataset / "concepts"
            if cdir.is_dir():
                oracle_map = {}
                for rid in rids:
                    cd = load_record_concepts(cdir, rid)
                    oracle_map[rid] = (cd["concepts"], cd["mask"])

        for mname in models:
            is_cbm = mname in BOTTLENECK_MODELS
            for seed in seeds:
                model, cfg, scaler, ckpt = load_protocol2_model(
                    mname,
                    seed,
                    checkpoint_dir=checkpoint_dir,
                    repo_root=repo_root,
                    device=dev,
                )
                out_dir = output_dir / dataset / mname / f"seed{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                for rid in rids:
                    or_c, or_m = (
                        oracle_map[rid]
                        if (is_cbm and oracle_map is not None and rid in oracle_map)
                        else (None, None)
                    )
                    pred = infer_record_protocol2(
                        model,
                        mname,
                        cfg,
                        scaler,
                        ckpt,
                        rec_cache[rid],
                        device=dev,
                        oracle_concepts=or_c,
                        oracle_mask=or_m,
                    )
                    np.savez_compressed(out_dir / f"{rid}.npz", **pred)
                    n_written += 1
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        print(f"[inference][protocol2] {ds_key}: finished {len(rids)} records x {len(models)} models x {len(seeds)} seeds", flush=True)
    return {"n_written": n_written}


class _CachedS4Kernel(torch.nn.Module):
    def __init__(self, k: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("k", k)

    def forward(self, L: int | None = None, rate: float = 1.0, state: Any = None) -> torch.Tensor:
        return self.k


def _load_ecgcpc_encoder(repo_code_dir: Path, ckpt_path: Path, device: torch.device) -> torch.nn.Module:
    code_str = str(repo_code_dir.resolve())
    if code_str not in sys.path:
        sys.path.insert(0, code_str)
    import clinical_ts.ts.s4_modules.s42 as s42_mod
    from clinical_ts.config import TimeSeriesEncoderConfig
    from clinical_ts.template_modules import TimeSeriesEncoder
    from clinical_ts.ts.encoder import RNNEncoderConfig
    from clinical_ts.ts.s4 import S4PredictorConfig
    from omegaconf import OmegaConf

    def _cauchy_conj_torch(v: torch.Tensor, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        v, z, w = s42_mod._broadcast_dims(v, z, w)
        v64, z64, w64 = v.to(torch.complex128), z.to(torch.complex128), w.to(torch.complex128)
        v_e, w_e, z_e = v64.unsqueeze(-2), w64.unsqueeze(-2), z64.unsqueeze(-1)
        num = z_e * v_e.real - (v_e.real * w_e.real + v_e.imag * w_e.imag)
        denom = (z_e - w_e) * (z_e - w_e.conj())
        return (2.0 * torch.sum(num / denom, dim=-1)).to(v.dtype)

    s42_mod.cauchy_conj = _cauchy_conj_torch

    @dataclass
    class _InputShape:
        length: int
        channels: int
        channels2: int = 0
        sequence_last: bool = False
        static_dim: int = 0
        static_dim_cat: int = 0

    ts_cfg = OmegaConf.structured(
        TimeSeriesEncoderConfig(
            enc=RNNEncoderConfig(
                features=[512, 512, 512, 512],
                kss=[3, 1, 1, 1],
                strides=[2, 1, 1, 1],
            ),
            pred=S4PredictorConfig(
                model_dim=512,
                causal=True,
                state_dim=8,
                layers=4,
                dropout=0.2,
                tie_dropout=True,
                prenorm=False,
                batchnorm=False,
                backbone="s42",
            ),
        )
    )
    encoder = TimeSeriesEncoder(
        ts_cfg,
        _InputShape(length=ECGC_CHUNK_SAMPLES, channels=12),
        static_stats_train=None,
    )
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sd = {
        k[len("ts_encoder.") :]: v
        for k, v in ckpt["state_dict"].items()
        if k.startswith(("ts_encoder.encoder.", "ts_encoder.predictor."))
    }
    encoder.load_state_dict(sd, strict=True, assign=True)
    for p in encoder.parameters():
        p.requires_grad_(False)
    encoder = encoder.eval().to(device)
    s4_len = ECGC_CHUNK_SAMPLES // 2
    with torch.no_grad():
        for layer in encoder.predictor.predictor.s4_layers:
            k_cached = layer.kernel(L=s4_len, rate=1.0).detach().clone()
            layer.kernel = _CachedS4Kernel(k_cached)
    return encoder


def run_comparator_inference(
    *,
    processed_dir: Path,
    interim_dir: Path,
    checkpoint_dir: Path,
    output_dir: Path,
    models: Sequence[str] = COMPARATOR_MODELS,
    seeds: Sequence[int] = SEEDS,
    ecgcpc_repo_dir: Path | None = None,
    ecgcpc_upstream_ckpt: Path | None = None,
    ecgcpc_emb_dir: Path | None = None,
    repo_root: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Run Protocol 1 comparator checkpoint inference across all five test cohorts."""
    root = Path(repo_root) if repo_root is not None else REPO_ROOT
    dev = device if device is not None else resolve_device()
    comp_cfg = yaml.safe_load((root / "configs" / "comparators.yaml").read_text(encoding="utf-8"))
    amp_enabled = dev.type == "cuda"
    amp_dtype = resolve_amp_dtype(dev) if amp_enabled else torch.float32
    encoder_cache: dict[str, Any] = {}
    n_written = 0

    for dataset, split, ds_key, _, expected_n in TARGET_COHORTS:
        rids, _, _ = get_cohort_records(dataset, split, repo_root=repo_root)
        if len(rids) != expected_n:
            raise RuntimeError(f"Expected {expected_n} records on {ds_key}, got {len(rids)}")
        rec_cache = {
            rid: _load_record_ecg_inputs(
                dataset, rid, processed_dir=processed_dir, interim_dir=interim_dir
            )
            for rid in rids
        }

        for mname in models:
            mcfg = comp_cfg["models"][mname]
            t4 = float(mcfg["temperature4"])
            t5 = float(mcfg["temperature5"])

            if mname == "hrv_lgbm":
                hrv_feats_by_rid = {
                    rid: build_night_hrv_features(
                        extract_epoch_hrv_features(
                            rec_cache[rid]["beats"]["t_s"],
                            rec_cache[rid]["beats"]["rr_s"],
                            rec_cache[rid]["beats"]["beat_type"],
                            rec_cache[rid]["start_sample"],
                            rec_cache[rid]["fs"],
                        )
                    )
                    for rid in rids
                }
                for seed in seeds:
                    sdir = checkpoint_dir / "comparators" / mname / f"seed{seed}"
                    if not sdir.is_dir():
                        sdir = checkpoint_dir / mname / f"seed{seed}"
                    b4 = lgb.Booster(model_file=str(sdir / "lgbm_4class.txt"))
                    b5 = lgb.Booster(model_file=str(sdir / "lgbm_5class.txt"))
                    out_dir = output_dir / dataset / mname / f"seed{seed}"
                    out_dir.mkdir(parents=True, exist_ok=True)
                    for rid in rids:
                        x_feat = hrv_feats_by_rid[rid]
                        p4 = apply_temperature(np.asarray(b4.predict(x_feat, raw_score=True)), t4).astype(np.float32)
                        p5 = apply_temperature(np.asarray(b5.predict(x_feat, raw_score=True)), t5).astype(np.float32)
                        np.savez_compressed(
                            out_dir / f"{rid}.npz",
                            epoch_idx=rec_cache[rid]["epoch_idx"],
                            probs4=p4,
                            probs5=p5,
                            pred4=np.argmax(p4, axis=1).astype(np.int8),
                            pred5=np.argmax(p5, axis=1).astype(np.int8),
                        )
                        n_written += 1
                continue

            # Precompute per-record inputs for neural comparators
            inputs_by_rid: dict[str, dict[str, Any]] = {}
            if mname in ("sl_ae", "cnn_bigru", "cnn_bigru_clean"):
                scaler = RobustBeatScaler.from_dict(
                    json.loads((root / mcfg["scaler_file"]).read_text(encoding="utf-8"))
                )
                for rid in rids:
                    rec = rec_cache[rid]
                    if mname == "cnn_bigru_clean":
                        cleaned = clean_beats_cubic_spline(
                            rec["beats"]["t_s"],
                            rec["beats"]["rr_s"],
                            rec["beats"]["beat_type"],
                            rec["beats"]["q"],
                        )
                        X_in, mask_in, _, _ = build_epoch_windows(
                            cleaned["t_s"],
                            cleaned["rr_s"],
                            cleaned["drr_s"],
                            cleaned["beat_type"],
                            cleaned["q"],
                            rec["start_sample"],
                            rec["epoch_idx"],
                            rec["fs"],
                        )
                    else:
                        X_in, mask_in = rec["X"], rec["mask"]
                    xc, bt = scaler.transform_window(X_in, mask_in)
                    inputs_by_rid[rid] = {"x_cont": xc, "beat_type": bt, "beat_mask": mask_in}
            elif mname == "ihr_cnn":
                for rid in rids:
                    rec = rec_cache[rid]
                    inputs_by_rid[rid] = {
                        "ihr": build_night_ihr_2hz(
                            rec["beats"]["t_s"],
                            rec["beats"]["rr_s"],
                            rec["beats"]["beat_type"],
                            rec["start_sample"],
                            rec["fs"],
                        ),
                        "t_len": int(rec["epoch_idx"].size),
                    }
            elif mname == "ecg_cpc":
                scaler_d = json.loads((root / mcfg["scaler_file"]).read_text(encoding="utf-8"))
                mean = np.asarray(scaler_d["mean"], dtype=np.float32)
                std = np.maximum(np.asarray(scaler_d["std"], dtype=np.float32), 1e-6)
                for idx_r, rid in enumerate(rids, start=1):
                    rec = rec_cache[rid]
                    emb_raw: np.ndarray | None = None
                    if ecgcpc_emb_dir is not None:
                        for cand in (
                            ecgcpc_emb_dir / dataset / f"{rid}.npz",
                            ecgcpc_emb_dir / f"{rid}.npz",
                        ):
                            if cand.is_file():
                                with np.load(cand, allow_pickle=False) as d:
                                    emb_raw = np.asarray(d["emb"], dtype=np.float32)
                                break
                    if emb_raw is None:
                        if ecgcpc_repo_dir is None:
                            raise FileNotFoundError(
                                "ECG-CPC requires --ecgcpc-emb-dir or --ecgcpc-repo-dir"
                            )
                        if "encoder" not in encoder_cache:
                            if ecgcpc_upstream_ckpt is not None:
                                up_ckpt = Path(ecgcpc_upstream_ckpt)
                            else:
                                up_ckpt = checkpoint_dir / "comparators" / "ecg_cpc" / "ecgcpc_upstream.ckpt"
                                if not up_ckpt.is_file():
                                    up_ckpt = checkpoint_dir / "ecg_cpc" / "ecgcpc_upstream.ckpt"
                            encoder_cache["encoder"] = _load_ecgcpc_encoder(
                                ecgcpc_repo_dir, up_ckpt, dev
                            )
                        enc = encoder_cache["encoder"]
                        ecg = np.load(rec["ecg_path"])
                        chunks_3d = slice_and_resample_epochs_240hz(ecg, rec["fs"], rec["start_sample"])
                        n_ep = chunks_3d.shape[0]
                        flat = chunks_3d.reshape(n_ep * ECGC_CHUNKS_PER_EPOCH, ECGC_CHUNK_SAMPLES)
                        c_emb = np.empty((flat.shape[0], ECGC_EMB_DIM), dtype=np.float32)
                        with torch.no_grad():
                            for i0 in range(0, flat.shape[0], 128):
                                i1 = min(i0 + 128, flat.shape[0])
                                x12 = torch.from_numpy(flat[i0:i1]).to(dev).unsqueeze(-1).expand(-1, -1, 12).contiguous()
                                c_emb[i0:i1] = enc(seq=x12)["seq"].mean(dim=1).cpu().numpy()
                        emb_raw = c_emb.reshape(n_ep, ECGC_CHUNKS_PER_EPOCH, ECGC_EMB_DIM).mean(axis=1)
                        if ecgcpc_emb_dir is not None:
                            cache_p = ecgcpc_emb_dir / dataset / f"{rid}.npz"
                            cache_p.parent.mkdir(parents=True, exist_ok=True)
                            np.savez_compressed(
                                cache_p,
                                emb=emb_raw.astype(np.float16),
                                epoch_idx=rec["epoch_idx"],
                            )
                        if idx_r % 25 == 0 or idx_r == len(rids):
                            print(
                                f"[inference][ecg_cpc] {ds_key}: {idx_r}/{len(rids)} records",
                                flush=True,
                            )
                    emb_std = np.where(np.isfinite((emb_raw - mean) / std), (emb_raw - mean) / std, 0.0).astype(np.float32)
                    inputs_by_rid[rid] = {"emb": emb_std, "t_len": int(emb_std.shape[0])}

            for seed in seeds:
                ck_path = _resolve_checkpoint_path(checkpoint_dir, "comparators", mname, int(seed))
                ck = torch.load(ck_path, map_location="cpu", weights_only=False)
                sd = ck.get("model_state_dict", ck.get("state_dict"))
                if mname == "sl_ae":
                    model: torch.nn.Module = StructuredLatentAeModel(
                        StructuredLatentAeConfig(**mcfg["model_config"])
                    )
                elif mname in ("cnn_bigru", "cnn_bigru_clean"):
                    p = mcfg["params"]
                    model = CnnBiGruModel(
                        cnn_channels=int(p["cnn_channels"]),
                        gru_hidden=int(p["gru_hidden"]),
                        dropout=float(p["dropout"]),
                    )
                elif mname == "ihr_cnn":
                    p = mcfg["params"]
                    model = IhrDilatedCnnModel(
                        channels=int(p["channels"]),
                        n_stacks=int(p["n_stacks"]),
                        dropout=float(p["dropout"]),
                    )
                elif mname == "ecg_cpc":
                    p = mcfg["params"]
                    model = EcgCpcBiGruModel(
                        proj_dim=int(p["proj_dim"]),
                        gru_hidden=int(p["gru_hidden"]),
                        dropout=float(p["dropout"]),
                    )
                else:
                    raise ValueError(f"Unknown comparator model: {mname}")

                model.load_state_dict(sd)
                model.to(dev)
                model.eval()
                out_dir = output_dir / dataset / mname / f"seed{seed}"
                out_dir.mkdir(parents=True, exist_ok=True)
                for rid in rids:
                    inp = inputs_by_rid[rid]
                    if mname in ("sl_ae", "cnn_bigru", "cnn_bigru_clean"):
                        t_len = int(inp["x_cont"].shape[0])
                        batch = {
                            "x_cont": torch.from_numpy(inp["x_cont"]).unsqueeze(0).to(dev),
                            "beat_type": torch.from_numpy(inp["beat_type"]).unsqueeze(0).to(dev),
                            "beat_mask": torch.from_numpy(inp["beat_mask"]).unsqueeze(0).to(dev),
                            "lengths": torch.tensor([t_len], dtype=torch.long),
                        }
                    elif mname == "ihr_cnn":
                        batch = {
                            "ihr": torch.from_numpy(inp["ihr"]).unsqueeze(0).unsqueeze(0).to(dev),
                            "lengths": torch.tensor([inp["t_len"]], dtype=torch.long),
                        }
                    else:
                        batch = {
                            "emb": torch.from_numpy(inp["emb"]).unsqueeze(0).to(dev),
                            "lengths": torch.tensor([inp["t_len"]], dtype=torch.long),
                        }
                    with torch.no_grad():
                        with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                            l4_t, l5_t = model(batch)
                        l4 = l4_t[0].float().cpu().numpy()
                        l5 = l5_t[0].float().cpu().numpy()
                    p4 = apply_temperature(l4, t4).astype(np.float32)
                    p5 = apply_temperature(l5, t5).astype(np.float32)
                    np.savez_compressed(
                        out_dir / f"{rid}.npz",
                        epoch_idx=rec_cache[rid]["epoch_idx"],
                        probs4=p4,
                        probs5=p5,
                        pred4=np.argmax(p4, axis=1).astype(np.int8),
                        pred5=np.argmax(p5, axis=1).astype(np.int8),
                    )
                    n_written += 1
                del model
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        print(f"[inference][comparators] {ds_key}: finished {len(rids)} records x {len(models)} models x {len(seeds)} seeds", flush=True)
    return {"n_written": n_written}
