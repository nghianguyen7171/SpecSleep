"""Training and cross-validation routines for SpecSleep and CNN-BiGRU+EDR."""

from __future__ import annotations

import copy
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from specsleep.data.dataset import (
    NightSample,
    RobustBeatScaler,
    SpecSleepNightDataset,
    collate_nights,
)
from specsleep.metrics.calibration import apply_temperature, fit_temperature
from specsleep.metrics.classification import (
    aggregate_subject_scores,
    kappa_per_subject,
)
from specsleep.models.cnn_bigru_edr import CnnBiGruEdrModel, collapse_probs_5_to_4_np
from specsleep.models.specsleep_model import SpecSleepModel
from specsleep.utils.seed import set_seed


def resolve_device(device_str: str | None = None) -> torch.device:
    """Resolve PyTorch compute device."""
    if device_str:
        return torch.device(device_str)
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def resolve_amp_dtype(device: torch.device) -> torch.dtype:
    """Use bfloat16 on Ampere+ CUDA GPUs to preserve fp32 dynamic range, else float16/float32."""
    if device.type != "cuda":
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def move_batch_to_device(batch: Mapping[str, Any], device: torch.device) -> dict[str, Any]:
    """Transfer tensor entries of a collated night batch to ``device``."""
    return {
        k: v.to(device, non_blocking=True) if isinstance(v, torch.Tensor) else v
        for k, v in batch.items()
    }


@dataclass
class TrainConfig:
    """Training hyperparameters for one CV fold or full-dev training run."""

    model_name: str
    seed: int = 0
    val_fold: int = 0
    batch_size: int = 4
    max_epochs: int = 60
    patience: int = 10
    lr: float = 6e-4
    weight_decay: float = 1.34e-4
    lambda_c: float = 3.9656750817710114
    lambda_r: float = 0.007013219779945793
    grad_clip: float = 1.0
    use_amp: bool = True
    temperature5: float = 1.0


@torch.no_grad()
def compute_train_residual_mean(
    model: SpecSleepModel,
    train_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> torch.Tensor:
    """Compute mean residual vector ``r'`` across all valid training epochs."""
    model.eval()
    d_r = int(model.cfg.residual_dim)
    if d_r == 0:
        return torch.zeros(0, dtype=torch.float32)
    sum_r = torch.zeros(d_r, dtype=torch.float64)
    total_ep = 0
    for batch_cpu in train_loader:
        batch = move_batch_to_device(batch_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch)
        rp = out["r_prime"].detach().float().cpu()
        valid_rp = rp[batch_cpu["epoch_mask"].bool()]
        if valid_rp.numel() > 0:
            sum_r += valid_rp.double().sum(dim=0)
            total_ep += int(valid_rp.shape[0])
    if total_ep == 0:
        return torch.zeros(d_r, dtype=torch.float32)
    return (sum_r / float(total_ep)).float()


@torch.no_grad()
def _collect_val_outputs(
    model: nn.Module,
    val_loader: DataLoader[dict[str, Any]],
    device: torch.device,
    *,
    use_amp: bool,
    amp_dtype: torch.dtype,
    full_outputs: bool = False,
    r_train_mean: torch.Tensor | None = None,
) -> dict[str, Any]:
    model.eval()
    is_cbm = isinstance(model, SpecSleepModel)
    logits5_list: list[np.ndarray] = []
    y4_list: list[np.ndarray] = []
    y5_list: list[np.ndarray] = []
    sids_list: list[str] = []
    rids_list: list[str] = []

    mu_list: list[np.ndarray] = []
    sigma_list: list[np.ndarray] = []
    c_true_list: list[np.ndarray] = []
    c_mask_list: list[np.ndarray] = []
    or_l5_list: list[np.ndarray] = []
    nr_l5_list: list[np.ndarray] = []
    mr_l5_list: list[np.ndarray] = []

    r_mean_dev = r_train_mean.to(device) if (r_train_mean is not None and is_cbm) else None

    for batch_cpu in val_loader:
        batch = move_batch_to_device(batch_cpu, device)
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            out = model(batch)
            if full_outputs and is_cbm:
                or_out = model.intervene_oracle(
                    batch["concepts"],
                    out["r_prime"],
                    concept_mask=batch["concept_mask"],
                    mu_pred=out["mu"],
                )
                nr_out = model.predict_without_residual(out["mu"])
                mr_out = (
                    model.predict_with_mean_residual(out["mu"], r_mean_dev)
                    if r_mean_dev is not None
                    else nr_out
                )

        l5 = out["logits5"].detach().float().cpu().numpy()
        y4_np = batch_cpu["y4"].numpy()
        y5_np = batch_cpu["y5"].numpy()
        lengths = batch_cpu["lengths"].tolist()

        if full_outputs:
            c_np = batch_cpu["concepts"].numpy()
            cm_np = batch_cpu["concept_mask"].numpy()
            if is_cbm:
                mu_np = out["mu"].detach().float().cpu().numpy()
                sig_np = out["sigma"].detach().float().cpu().numpy()
                ol5_np = or_out["logits5"].detach().float().cpu().numpy()
                nl5_np = nr_out["logits5"].detach().float().cpu().numpy()
                ml5_np = mr_out["logits5"].detach().float().cpu().numpy()

        for i, length in enumerate(lengths):
            logits5_list.append(l5[i, :length])
            y4_list.append(y4_np[i, :length])
            y5_list.append(y5_np[i, :length])
            sids_list.extend([batch_cpu["subject_ids"][i]] * length)
            rids_list.extend([batch_cpu["record_ids"][i]] * length)
            if full_outputs:
                c_true_list.append(c_np[i, :length])
                c_mask_list.append(cm_np[i, :length])
                if is_cbm:
                    mu_list.append(mu_np[i, :length])
                    sigma_list.append(sig_np[i, :length])
                    or_l5_list.append(ol5_np[i, :length])
                    nr_l5_list.append(nl5_np[i, :length])
                    mr_l5_list.append(ml5_np[i, :length])

    res: dict[str, Any] = {
        "logits5": np.concatenate(logits5_list, axis=0),
        "y4": np.concatenate(y4_list, axis=0),
        "y5": np.concatenate(y5_list, axis=0),
        "subject_id": np.asarray(sids_list, dtype=object),
        "record_id": np.asarray(rids_list, dtype=object),
    }
    if full_outputs:
        res["concepts_true"] = np.concatenate(c_true_list, axis=0)
        res["concept_mask"] = np.concatenate(c_mask_list, axis=0)
        if is_cbm:
            res["mu"] = np.concatenate(mu_list, axis=0)
            res["sigma"] = np.concatenate(sigma_list, axis=0)
            res["logits5_oracle"] = np.concatenate(or_l5_list, axis=0)
            res["logits5_no_res"] = np.concatenate(nr_l5_list, axis=0)
            res["logits5_mean_res"] = np.concatenate(mr_l5_list, axis=0)
    return res


def train_cv_fold(
    *,
    model_factory: Callable[[], nn.Module],
    train_nights: Sequence[NightSample],
    val_nights: Sequence[NightSample],
    resp_map: Mapping[str, np.ndarray] | None,
    concept_map: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    config: TrainConfig,
    oof_out_path: Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train one cross-validation fold with fold-local scaling and validation early stopping."""
    t0 = time.perf_counter()
    set_seed(config.seed)
    dev = device if device is not None else resolve_device()
    amp_enabled = bool(config.use_amp and dev.type == "cuda")
    amp_dtype = resolve_amp_dtype(dev) if amp_enabled else torch.float32
    use_grad_scaler = bool(amp_enabled and amp_dtype == torch.float16)

    scaler = RobustBeatScaler.fit(train_nights)
    tr_ds = SpecSleepNightDataset(train_nights, scaler, resp_map=resp_map, concept_map=concept_map)
    va_ds = SpecSleepNightDataset(val_nights, scaler, resp_map=resp_map, concept_map=concept_map)

    gen = torch.Generator().manual_seed(int(config.seed))
    tr_loader: DataLoader[dict[str, Any]] = DataLoader(
        tr_ds,
        batch_size=int(config.batch_size),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_nights,
        generator=gen,
        pin_memory=(dev.type == "cuda"),
    )
    va_loader: DataLoader[dict[str, Any]] = DataLoader(
        va_ds,
        batch_size=int(config.batch_size),
        shuffle=False,
        num_workers=0,
        collate_fn=collate_nights,
        pin_memory=(dev.type == "cuda"),
    )

    model = model_factory().to(dev)
    is_cbm = isinstance(model, SpecSleepModel)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config.lr), weight_decay=float(config.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(int(config.max_epochs), 1)
    )
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    best_kappa4 = -float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    no_improve = 0

    for epoch in range(1, int(config.max_epochs) + 1):
        model.train()
        for batch_cpu in tr_loader:
            batch = move_batch_to_device(batch_cpu, dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(batch)
                if is_cbm:
                    losses = model.compute_loss(
                        out, batch, lambda_c=float(config.lambda_c), lambda_r=float(config.lambda_r)
                    )
                else:
                    assert isinstance(model, CnnBiGruEdrModel)
                    losses = model.compute_loss(out, batch)
                loss = losses["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")

            if use_grad_scaler:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.grad_clip))
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.grad_clip))
                optimizer.step()

        scheduler.step()

        val_raw = _collect_val_outputs(
            model, va_loader, dev, use_amp=amp_enabled, amp_dtype=amp_dtype, full_outputs=False
        )
        probs4_val = collapse_probs_5_to_4_np(apply_temperature(val_raw["logits5"], 1.0))
        k4_map = kappa_per_subject(val_raw["y4"], np.argmax(probs4_val, axis=1), val_raw["subject_id"])
        val_k4 = float(aggregate_subject_scores(k4_map)["mean"])

        if val_k4 > best_kappa4:
            best_kappa4 = val_k4
            best_epoch = epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= int(config.patience):
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    r_train_mean = (
        compute_train_residual_mean(model, tr_loader, dev, use_amp=amp_enabled, amp_dtype=amp_dtype)
        if is_cbm
        else None
    )
    val_full = _collect_val_outputs(
        model,
        va_loader,
        dev,
        use_amp=amp_enabled,
        amp_dtype=amp_dtype,
        full_outputs=True,
        r_train_mean=r_train_mean,
    )
    temp5 = float(fit_temperature(val_full["logits5"], val_full["y5"]))
    probs5 = apply_temperature(val_full["logits5"], temp5).astype(np.float32)
    probs4 = collapse_probs_5_to_4_np(probs5).astype(np.float32)

    if oof_out_path is not None:
        oof_out_path.parent.mkdir(parents=True, exist_ok=True)
        unique_sids, sid_idx = np.unique(val_full["subject_id"].astype(str), return_inverse=True)
        payload: dict[str, Any] = {
            "unique_subject_ids": unique_sids,
            "subject_idx": sid_idx.astype(np.int32),
            "y4": val_full["y4"].astype(np.int8),
            "pred4": np.argmax(probs4, axis=1).astype(np.int8),
            "temperature5": np.asarray(temp5, dtype=np.float32),
            "best_epoch": np.asarray(best_epoch, dtype=np.int32),
        }
        if is_cbm:
            p4_or = collapse_probs_5_to_4_np(
                apply_temperature(val_full["logits5_oracle"], temp5)
            ).astype(np.float32)
            p4_nr = collapse_probs_5_to_4_np(
                apply_temperature(val_full["logits5_no_res"], temp5)
            ).astype(np.float32)
            payload.update(
                {
                    "mu": val_full["mu"].astype(np.float32),
                    "sigma": val_full["sigma"].astype(np.float32),
                    "concepts_true": val_full["concepts_true"].astype(np.float32),
                    "concept_mask": val_full["concept_mask"].astype(bool),
                    "pred4_oracle": np.argmax(p4_or, axis=1).astype(np.int8),
                    "pred4_no_res": np.argmax(p4_nr, axis=1).astype(np.int8),
                }
            )
        np.savez_compressed(oof_out_path, **payload)

    return {
        "model_name": config.model_name,
        "seed": int(config.seed),
        "val_fold": int(config.val_fold),
        "best_epoch": int(best_epoch),
        "val_kappa4_mean": float(best_kappa4),
        "temperature5": float(temp5),
        "train_seconds": float(time.perf_counter() - t0),
    }


def train_final_model(
    *,
    model_factory: Callable[[], nn.Module],
    dev_nights: Sequence[NightSample],
    resp_map: Mapping[str, np.ndarray] | None,
    concept_map: Mapping[str, tuple[np.ndarray, np.ndarray]] | None,
    config: TrainConfig,
    n_epochs: int,
    checkpoint_path: Path,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Train one final seed on all development subjects for a fixed number of epochs."""
    t0 = time.perf_counter()
    set_seed(config.seed)
    dev = device if device is not None else resolve_device()
    amp_enabled = bool(config.use_amp and dev.type == "cuda")
    amp_dtype = resolve_amp_dtype(dev) if amp_enabled else torch.float32
    use_grad_scaler = bool(amp_enabled and amp_dtype == torch.float16)

    scaler = RobustBeatScaler.fit(dev_nights)
    ds = SpecSleepNightDataset(dev_nights, scaler, resp_map=resp_map, concept_map=concept_map)
    gen = torch.Generator().manual_seed(int(config.seed))
    loader: DataLoader[dict[str, Any]] = DataLoader(
        ds,
        batch_size=int(config.batch_size),
        shuffle=True,
        num_workers=0,
        collate_fn=collate_nights,
        generator=gen,
        pin_memory=(dev.type == "cuda"),
    )

    model = model_factory().to(dev)
    is_cbm = isinstance(model, SpecSleepModel)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(config.lr), weight_decay=float(config.weight_decay)
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(int(n_epochs), 1))
    grad_scaler = torch.amp.GradScaler("cuda", enabled=use_grad_scaler)

    last_loss = float("nan")
    for epoch in range(1, int(n_epochs) + 1):
        model.train()
        loss_sum = 0.0
        n_batches = 0
        for batch_cpu in loader:
            batch = move_batch_to_device(batch_cpu, dev)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=dev.type, dtype=amp_dtype, enabled=amp_enabled):
                out = model(batch)
                if is_cbm:
                    losses = model.compute_loss(
                        out, batch, lambda_c=float(config.lambda_c), lambda_r=float(config.lambda_r)
                    )
                else:
                    assert isinstance(model, CnnBiGruEdrModel)
                    losses = model.compute_loss(out, batch)
                loss = losses["loss"]

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite training loss at epoch {epoch}")

            if use_grad_scaler:
                grad_scaler.scale(loss).backward()
                grad_scaler.unscale_(optimizer)
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.grad_clip))
                grad_scaler.step(optimizer)
                grad_scaler.update()
            else:
                loss.backward()
                if config.grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(config.grad_clip))
                optimizer.step()

            loss_sum += float(loss.detach().item())
            n_batches += 1
        scheduler.step()
        last_loss = loss_sum / max(n_batches, 1)

    r_train_mean: list[float] | None = None
    if is_cbm:
        eval_loader: DataLoader[dict[str, Any]] = DataLoader(
            ds, batch_size=int(config.batch_size), shuffle=False, num_workers=0, collate_fn=collate_nights
        )
        r_mean_t = compute_train_residual_mean(
            model, eval_loader, dev, use_amp=amp_enabled, amp_dtype=amp_dtype
        )
        r_train_mean = [float(x) for x in r_mean_t.tolist()]

    elapsed = float(time.perf_counter() - t0)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    ckpt_payload: dict[str, Any] = {
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "model_name": config.model_name,
        "seed": int(config.seed),
        "n_epochs": int(n_epochs),
        "n_dev_subjects": len(dev_nights),
        "scaler": scaler.to_dict(),
        "temperature5": float(config.temperature5),
        "train_seconds": elapsed,
        "last_loss": last_loss,
    }
    if r_train_mean is not None:
        ckpt_payload["r_train_mean"] = r_train_mean
    torch.save(ckpt_payload, checkpoint_path)

    return {
        "model_name": config.model_name,
        "seed": int(config.seed),
        "n_epochs": int(n_epochs),
        "train_seconds": elapsed,
        "last_loss": last_loss,
        "checkpoint_path": str(checkpoint_path),
    }
