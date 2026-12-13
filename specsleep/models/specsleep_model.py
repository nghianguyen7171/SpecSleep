"""SpecSleep: Concept Bottleneck Model with 5 EEG-distilled spectral concepts and residual channel."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from specsleep.models.cnn_bigru_edr import (
    NUM_STAGES_5,
    CnnBiGruEdrBackbone,
    CnnBiGruEdrConfig,
    collapse_probs_5_to_4,
    unweighted_stage5_ce_loss,
)

DEFAULT_CONCEPT_DIM: int = 5
DEFAULT_RESIDUAL_DIM: int = 4
DEFAULT_STAGE_HIDDEN: int = 64
LOG_SIGMA_MIN: float = -5.0
LOG_SIGMA_MAX: float = 3.0
LOG_2PI: float = math.log(2.0 * math.pi)
IG_DEFAULT_STEPS: int = 32


@dataclass(frozen=True)
class SpecSleepConfig:
    """Architecture configuration for SpecSleep, SpecSleep-lr-high, and Table IV ablations."""

    cnn_channels: int = 64
    gru_hidden: int = 128
    gru_layers: int = 2
    dropout: float = 0.18789238907349953
    beat_emb_dim: int = 4
    resp_channels: int = 64
    use_resp: bool = True

    concept_dim: int = DEFAULT_CONCEPT_DIM
    residual_dim: int = DEFAULT_RESIDUAL_DIM
    stage_hidden: int = DEFAULT_STAGE_HIDDEN
    stage_dropout: float = 0.1
    concept_loss_type: str = "gaussian_nll"

    def backbone_config(self) -> CnnBiGruEdrConfig:
        return CnnBiGruEdrConfig(
            cnn_channels=self.cnn_channels,
            gru_hidden=self.gru_hidden,
            gru_layers=self.gru_layers,
            dropout=self.dropout,
            beat_emb_dim=self.beat_emb_dim,
            resp_channels=self.resp_channels,
            use_resp=self.use_resp,
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_yaml_dict(cls, cfg: Mapping[str, Any]) -> SpecSleepConfig:
        bb = cfg["backbone"]
        bn = cfg["bottleneck"]
        return cls(
            cnn_channels=int(bb["cnn_channels"]),
            gru_hidden=int(bb["gru_hidden"]),
            gru_layers=int(bb.get("gru_layers", 2)),
            dropout=float(bb["dropout"]),
            beat_emb_dim=int(bb.get("beat_emb_dim", 4)),
            resp_channels=int(bb["resp_channels"]),
            use_resp=bool(bb.get("use_resp", True)),
            concept_dim=int(bn.get("concept_dim", DEFAULT_CONCEPT_DIM)),
            residual_dim=int(bn.get("residual_dim", DEFAULT_RESIDUAL_DIM)),
            stage_hidden=int(bn.get("stage_hidden", DEFAULT_STAGE_HIDDEN)),
            stage_dropout=float(bn.get("stage_dropout", 0.1)),
            concept_loss_type=str(bn.get("concept_loss_type", "gaussian_nll")),
        )


class StageHead(nn.Module):
    """Standalone 1-hidden-layer MLP predicting 5 sleep stages strictly from ``[mu, r']``."""

    def __init__(
        self,
        concept_dim: int = DEFAULT_CONCEPT_DIM,
        residual_dim: int = DEFAULT_RESIDUAL_DIM,
        hidden_dim: int = DEFAULT_STAGE_HIDDEN,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.concept_dim = int(concept_dim)
        self.residual_dim = int(residual_dim)
        self.in_dim = self.concept_dim + self.residual_dim
        self.hidden_dim = int(hidden_dim)

        self.mlp = nn.Sequential(
            nn.Linear(self.in_dim, self.hidden_dim),
            nn.GELU(),
            nn.Dropout(float(dropout)),
            nn.Linear(self.hidden_dim, NUM_STAGES_5),
        )

    def forward(self, mu: torch.Tensor, r_prime: torch.Tensor | None = None) -> torch.Tensor:
        if self.residual_dim == 0:
            inp = mu
        else:
            if r_prime is None:
                raise ValueError("StageHead requires r_prime when residual_dim > 0")
            inp = torch.cat([mu, r_prime], dim=-1)
        return self.mlp(inp)


def compute_concept_loss(
    mu: torch.Tensor,
    log_sigma: torch.Tensor,
    y_concept: torch.Tensor,
    concept_mask: torch.Tensor,
    *,
    loss_type: str = "gaussian_nll",
) -> torch.Tensor:
    """Compute masked heteroscedastic Gaussian NLL (or masked MSE) on clean EEG epochs."""
    valid_2d = concept_mask.bool()
    if not torch.any(valid_2d):
        return (mu.sum() + log_sigma.sum()) * 0.0

    valid_3d = valid_2d.unsqueeze(-1).expand_as(mu)
    y_safe = torch.where(valid_3d, y_concept.to(dtype=mu.dtype), mu.detach())

    if loss_type == "gaussian_nll":
        ls = torch.clamp(log_sigma, min=LOG_SIGMA_MIN, max=LOG_SIGMA_MAX)
        inv_var = torch.exp(-2.0 * ls)
        elem = 0.5 * (2.0 * ls + (y_safe - mu).pow(2) * inv_var + LOG_2PI)
        return elem[valid_3d].mean()
    if loss_type == "mse":
        return (y_safe - mu).pow(2)[valid_3d].mean()
    raise ValueError(f"Unsupported concept_loss_type: {loss_type!r}")


def compute_residual_l2_loss(
    r_prime: torch.Tensor, epoch_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Compute mean squared L2 norm ``mean(||r'_t||_2^2)`` over valid epochs."""
    if r_prime.shape[-1] == 0:
        return r_prime.sum() * 0.0
    sq_norm = r_prime.pow(2).sum(dim=-1)
    if epoch_mask is not None:
        m = epoch_mask.bool()
        if not torch.any(m):
            return r_prime.sum() * 0.0
        return sq_norm[m].mean()
    return sq_norm.mean()


class SpecSleepModel(nn.Module):
    """SpecSleep concept bottleneck sleep stager with uncertainty-aware EEG spectral concepts."""

    def __init__(self, cfg: SpecSleepConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else SpecSleepConfig()
        self.backbone = CnnBiGruEdrBackbone(self.cfg.backbone_config())
        h_dim = self.backbone.out_dim

        self.concept_mu_head = nn.Linear(h_dim, self.cfg.concept_dim)
        self.concept_log_sigma_head = nn.Linear(h_dim, self.cfg.concept_dim)
        self.residual_head: nn.Linear | None = (
            nn.Linear(h_dim, self.cfg.residual_dim) if self.cfg.residual_dim > 0 else None
        )
        self.stage_head = StageHead(
            concept_dim=self.cfg.concept_dim,
            residual_dim=self.cfg.residual_dim,
            hidden_dim=self.cfg.stage_hidden,
            dropout=self.cfg.stage_dropout,
        )

    def predict_concepts_and_residual(
        self, h_t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mu = self.concept_mu_head(h_t)
        log_sigma = torch.clamp(
            self.concept_log_sigma_head(h_t), min=LOG_SIGMA_MIN, max=LOG_SIGMA_MAX
        )
        sigma = torch.exp(log_sigma)
        r_prime = (
            self.residual_head(h_t)
            if self.residual_head is not None
            else h_t.new_zeros((*h_t.shape[:-1], 0))
        )
        return mu, log_sigma, sigma, r_prime

    def forward(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        h_t = self.backbone(batch)
        mu, log_sigma, sigma, r_prime = self.predict_concepts_and_residual(h_t)
        logits5 = self.stage_head(mu, r_prime if self.cfg.residual_dim > 0 else None)
        probs5 = F.softmax(logits5, dim=-1)
        probs4 = collapse_probs_5_to_4(probs5)
        return {
            "logits5": logits5,
            "probs5": probs5,
            "probs4": probs4,
            "mu": mu,
            "log_sigma": log_sigma,
            "sigma": sigma,
            "r_prime": r_prime,
        }

    def intervene_oracle(
        self,
        mu_true: torch.Tensor,
        r_prime: torch.Tensor | None,
        *,
        concept_mask: torch.Tensor,
        mu_pred: torch.Tensor,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Substitute measured EEG concepts for ``mu`` on clean epochs while holding ``r'`` fixed."""
        mu_sub = mu_true[..., : self.cfg.concept_dim]
        m = concept_mask.bool().unsqueeze(-1).expand_as(mu_sub)
        mu_eff = torch.where(m, mu_sub.to(dtype=mu_pred.dtype), mu_pred)
        rp = r_prime if self.cfg.residual_dim > 0 else None
        logits5 = self.stage_head(mu_eff, rp)
        probs5 = F.softmax(logits5 / float(temperature), dim=-1)
        probs4 = collapse_probs_5_to_4(probs5)
        return {"logits5": logits5, "probs5": probs5, "probs4": probs4, "mu_used": mu_eff}

    def predict_without_residual(
        self, mu: torch.Tensor, *, temperature: float = 1.0
    ) -> dict[str, torch.Tensor]:
        """Predict stages with the residual channel set to zero."""
        if self.cfg.residual_dim > 0:
            r_zero = torch.zeros(
                (*mu.shape[:-1], self.cfg.residual_dim), dtype=mu.dtype, device=mu.device
            )
            logits5 = self.stage_head(mu, r_zero)
        else:
            logits5 = self.stage_head(mu, None)
        probs5 = F.softmax(logits5 / float(temperature), dim=-1)
        return {"logits5": logits5, "probs5": probs5, "probs4": collapse_probs_5_to_4(probs5)}

    def predict_with_mean_residual(
        self,
        mu: torch.Tensor,
        r_mean: torch.Tensor | None,
        *,
        temperature: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Predict stages with the residual channel replaced by its training-set mean."""
        if self.cfg.residual_dim > 0:
            if r_mean is None:
                raise ValueError("r_mean is required when residual_dim > 0")
            rm = r_mean.to(dtype=mu.dtype, device=mu.device).reshape(1, -1)
            r_const = rm.view(*([1] * (mu.ndim - 1)), self.cfg.residual_dim).expand(
                *mu.shape[:-1], self.cfg.residual_dim
            )
            logits5 = self.stage_head(mu, r_const)
        else:
            logits5 = self.stage_head(mu, None)
        probs5 = F.softmax(logits5 / float(temperature), dim=-1)
        return {"logits5": logits5, "probs5": probs5, "probs4": collapse_probs_5_to_4(probs5)}

    def compute_loss(
        self,
        outputs: Mapping[str, torch.Tensor],
        batch: Mapping[str, Any],
        *,
        lambda_c: float = 1.0,
        lambda_r: float = 0.01,
    ) -> dict[str, torch.Tensor]:
        """Joint objective: ``L_cls + lambda_c * L_concept + lambda_r * mean(||r'||^2)``."""
        l_cls = unweighted_stage5_ce_loss(outputs["logits5"], batch["y5"])
        y_concept = batch["concepts"][..., : self.cfg.concept_dim]
        epoch_mask = batch.get("epoch_mask")
        c_mask = batch["concept_mask"].bool()
        if epoch_mask is not None:
            c_mask = c_mask & epoch_mask.bool()

        l_concept = compute_concept_loss(
            outputs["mu"],
            outputs["log_sigma"],
            y_concept,
            c_mask,
            loss_type=self.cfg.concept_loss_type,
        )
        l_res = compute_residual_l2_loss(outputs["r_prime"], epoch_mask=epoch_mask)
        total = l_cls + float(lambda_c) * l_concept + float(lambda_r) * l_res
        return {"loss": total, "loss_cls": l_cls, "loss_concept": l_concept, "loss_res": l_res}

    def _encode_from_beat_features(
        self,
        feat: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run beat-window encoder layers from continuous ``[x_safe, bt_emb]`` features."""
        enc = self.backbone.epoch_encoder
        bsz, n_ep, n_beats, _ = feat.shape
        m = beat_mask.unsqueeze(-1).to(dtype=feat.dtype)
        x = feat * m

        x_flat = x.reshape(bsz * n_ep, n_beats, -1).transpose(1, 2)
        h = enc.conv1(x_flat)
        h = enc.conv2(h)
        h = enc.conv3(h)

        m_flat = beat_mask.reshape(bsz * n_ep, 1, n_beats).to(dtype=h.dtype)
        m_ds = F.max_pool1d(m_flat, kernel_size=8, stride=8) > 0.5
        m_ds_f = m_ds.to(dtype=h.dtype)

        denom = m_ds_f.sum(dim=-1).clamp(min=1.0)
        mean_pool = (h * m_ds_f).sum(dim=-1) / denom

        has_any = m_ds_f.sum(dim=-1) > 0.5
        h_masked = h.masked_fill(~m_ds, -1e4)
        max_pool = h_masked.max(dim=-1).values
        max_pool = torch.where(has_any, max_pool, torch.zeros_like(max_pool))

        pooled = torch.cat([mean_pool, max_pool], dim=-1)
        out = enc.proj(pooled)
        return out.reshape(bsz, n_ep, enc.out_dim)

    def compute_mu_delta_ig(
        self,
        batch: Mapping[str, Any],
        *,
        n_steps: int = IG_DEFAULT_STEPS,
        epoch_indices: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor | None]:
        """Compute Integrated Gradients of ``mu_delta`` wrt beat tokens and ``r_t``.

        Uses the zero-padded beat token (``x_cont = 0, beat_emb = 0``) and zero
        respiratory signal (``r_t = 0``) as the baseline. Returns ``g_k`` of shape
        ``(B, T, 256)`` (strictly zeroed at padded beat positions) and ``g_resp``
        of shape ``(B, T, 600)`` (or ``None`` when ``use_resp=False``).
        """
        if n_steps < 1:
            raise ValueError(f"n_steps must be >= 1, got {n_steps}")

        was_training = self.training
        self.eval()
        try:
            x_cont = batch["x_cont"]
            beat_type = batch["beat_type"]
            beat_mask = batch["beat_mask"]
            lengths = batch["lengths"]

            with torch.no_grad():
                x_safe = torch.clamp(x_cont, min=-50.0, max=50.0)
                bt_emb = self.backbone.epoch_encoder.beat_emb(beat_type)
                feat = torch.cat([x_safe, bt_emb], dim=-1)
                m_f = beat_mask.unsqueeze(-1).to(dtype=feat.dtype)
                feat = (feat * m_f).detach()

                r_t_base: torch.Tensor | None = None
                if self.backbone.resp_encoder is not None:
                    r_t_base = torch.clamp(batch["r_t"], min=-10.0, max=10.0).detach()

            grad_feat_accum = torch.zeros_like(feat)
            grad_resp_accum = torch.zeros_like(r_t_base) if r_t_base is not None else None

            with torch.backends.cudnn.flags(enabled=False):
                for step in range(n_steps):
                    alpha = (float(step) + 0.5) / float(n_steps)
                    feat_s = (alpha * feat).detach().requires_grad_(True)
                    beat_emb = self._encode_from_beat_features(feat_s, beat_mask)

                    if r_t_base is not None and self.backbone.resp_encoder is not None:
                        r_s = (alpha * r_t_base).detach().requires_grad_(True)
                        resp_emb = self.backbone.resp_encoder(r_s)
                        ep_emb = torch.cat([beat_emb, resp_emb], dim=-1)
                    else:
                        r_s = None
                        ep_emb = beat_emb

                    h_t = self.backbone.encode_sequence(ep_emb, lengths)
                    mu = self.concept_mu_head(h_t)
                    mu_delta = mu[..., 0]

                    if epoch_indices is not None:
                        target = mu_delta[:, epoch_indices].sum()
                    elif "epoch_mask" in batch:
                        target = mu_delta[batch["epoch_mask"].bool()].sum()
                    else:
                        target = mu_delta.sum()

                    if r_s is not None:
                        grad_f, grad_r = torch.autograd.grad(
                            target, (feat_s, r_s), retain_graph=False
                        )
                        grad_feat_accum = grad_feat_accum + grad_f.detach()
                        assert grad_resp_accum is not None
                        grad_resp_accum = grad_resp_accum + grad_r.detach()
                    else:
                        (grad_f,) = torch.autograd.grad(target, feat_s, retain_graph=False)
                        grad_feat_accum = grad_feat_accum + grad_f.detach()

            g_k = (feat * (grad_feat_accum / float(n_steps))).sum(dim=-1)
            g_k = (g_k * beat_mask.to(dtype=g_k.dtype)).detach()

            g_resp: torch.Tensor | None = None
            if r_t_base is not None and grad_resp_accum is not None:
                g_resp = (r_t_base * (grad_resp_accum / float(n_steps))).detach()

            return {"g_k": g_k, "g_resp": g_resp}
        finally:
            if was_training:
                self.train()
