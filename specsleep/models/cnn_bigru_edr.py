"""Matched-input baseline CNN-BiGRU+EDR and shared ECG backbone for SpecSleep."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from specsleep.constants import IGNORE_LABEL

NUM_STAGES_5: int = 5
NUM_STAGES_4: int = 4


def collapse_probs_5_to_4(probs5: torch.Tensor) -> torch.Tensor:
    """Map 5-class probabilities ``[W, N1, N2, N3, REM]`` to 4-class ``[W, Light, Deep, REM]``."""
    return torch.stack(
        [probs5[..., 0], probs5[..., 1] + probs5[..., 2], probs5[..., 3], probs5[..., 4]],
        dim=-1,
    )


def collapse_probs_5_to_4_np(probs5: np.ndarray) -> np.ndarray:
    """NumPy version of 5-to-4 probability summation (``Light = N1 + N2, Deep = N3``)."""
    arr = np.asarray(probs5, dtype=np.float64)
    return np.stack(
        [arr[..., 0], arr[..., 1] + arr[..., 2], arr[..., 3], arr[..., 4]],
        axis=-1,
    )


def unweighted_stage5_ce_loss(
    logits5: torch.Tensor,
    y5: torch.Tensor,
    ignore_index: int = IGNORE_LABEL,
) -> torch.Tensor:
    """Unweighted 5-class cross-entropy loss over valid epochs."""
    flat_logits = logits5.reshape(-1, NUM_STAGES_5)
    flat_targets = y5.reshape(-1).long()
    if not torch.any(flat_targets != int(ignore_index)):
        return flat_logits.sum() * 0.0
    return F.cross_entropy(flat_logits, flat_targets, weight=None, ignore_index=int(ignore_index))


class BeatWindowCnnEncoder(nn.Module):
    """Masked 1D CNN mapping per-epoch ``(B, T, 256)`` beat-token windows to ``(B, T, 2*C)``."""

    def __init__(
        self,
        cnn_channels: int = 64,
        beat_emb_dim: int = 4,
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        self.cnn_channels = int(cnn_channels)
        self.beat_emb_dim = int(beat_emb_dim)
        self.out_dim = 2 * self.cnn_channels

        self.beat_emb = nn.Embedding(3, self.beat_emb_dim)
        in_ch = 3 + self.beat_emb_dim
        c = self.cnn_channels
        c2 = 2 * c

        self.conv1 = nn.Sequential(
            nn.Conv1d(in_ch, c, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(c, c2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(c2, c2, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c2),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(2 * c2, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x_cont: torch.Tensor,
        beat_type: torch.Tensor,
        beat_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Encode ``x_cont (B, T, L, 3)``, ``beat_type (B, T, L)``, and ``beat_mask (B, T, L)``."""
        bsz, n_ep, n_beats, _ = x_cont.shape
        x_safe = torch.clamp(x_cont, min=-50.0, max=50.0)
        bt_emb = self.beat_emb(beat_type)
        x = torch.cat([x_safe, bt_emb], dim=-1) * beat_mask.unsqueeze(-1).to(dtype=x_safe.dtype)

        x_flat = x.reshape(bsz * n_ep, n_beats, -1).transpose(1, 2)
        h = self.conv3(self.conv2(self.conv1(x_flat)))

        m_flat = beat_mask.reshape(bsz * n_ep, 1, n_beats).to(dtype=h.dtype)
        m_ds = F.max_pool1d(m_flat, kernel_size=8, stride=8) > 0.5
        m_ds_f = m_ds.to(dtype=h.dtype)

        mean_pool = (h * m_ds_f).sum(dim=-1) / m_ds_f.sum(dim=-1).clamp(min=1.0)
        has_any = m_ds_f.sum(dim=-1) > 0.5
        max_pool = h.masked_fill(~m_ds, -1e4).max(dim=-1).values
        max_pool = torch.where(has_any, max_pool, torch.zeros_like(max_pool))

        out = self.proj(torch.cat([mean_pool, max_pool], dim=-1))
        return out.reshape(bsz, n_ep, self.out_dim)


class RespBranchCnn(nn.Module):
    """Compact 1D CNN branch for 4 Hz 600-sample ECG-derived respiration windows."""

    def __init__(self, resp_channels: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        c = int(resp_channels)
        c_mid = max(4, c // 2)
        self.resp_channels = c
        self.out_dim = c

        self.net = nn.Sequential(
            nn.Conv1d(1, c_mid, kernel_size=9, stride=3, padding=4, bias=False),
            nn.BatchNorm1d(c_mid),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(c_mid, c, kernel_size=7, stride=3, padding=3, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(c, c, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
        )
        self.proj = nn.Sequential(
            nn.Linear(2 * c, self.out_dim),
            nn.LayerNorm(self.out_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )

    def forward(self, r_t: torch.Tensor) -> torch.Tensor:
        """Encode ``(B, T, 600)`` EDR windows -> ``(B, T, resp_channels)``."""
        bsz, n_ep, n_samp = r_t.shape
        x = torch.clamp(r_t, min=-10.0, max=10.0).reshape(bsz * n_ep, 1, n_samp)
        h = self.net(x)
        pooled = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.proj(pooled).reshape(bsz, n_ep, self.out_dim)


@dataclass(frozen=True)
class CnnBiGruEdrConfig:
    """Architecture configuration for CNN-BiGRU+EDR and the shared SpecSleep backbone."""

    cnn_channels: int = 64
    gru_hidden: int = 128
    gru_layers: int = 2
    dropout: float = 0.18789238907349953
    beat_emb_dim: int = 4
    resp_channels: int = 64
    use_resp: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CnnBiGruEdrBackbone(nn.Module):
    """Shared beat-token CNN + EDR CNN + 2-layer BiGRU whole-night backbone."""

    def __init__(self, cfg: CnnBiGruEdrConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.epoch_encoder = BeatWindowCnnEncoder(
            cnn_channels=cfg.cnn_channels,
            beat_emb_dim=cfg.beat_emb_dim,
            dropout=cfg.dropout,
        )
        self.resp_encoder: RespBranchCnn | None = (
            RespBranchCnn(resp_channels=cfg.resp_channels, dropout=cfg.dropout)
            if cfg.use_resp
            else None
        )
        gru_in_dim = self.epoch_encoder.out_dim + (
            self.resp_encoder.out_dim if self.resp_encoder is not None else 0
        )
        self.gru = nn.GRU(
            input_size=gru_in_dim,
            hidden_size=int(cfg.gru_hidden),
            num_layers=int(cfg.gru_layers),
            batch_first=True,
            bidirectional=True,
            dropout=float(cfg.dropout) if int(cfg.gru_layers) > 1 else 0.0,
        )
        self.out_dim = 2 * int(cfg.gru_hidden)
        self.seq_norm = nn.LayerNorm(self.out_dim)
        self.seq_drop = nn.Dropout(cfg.dropout)

    def encode_sequence(self, ep_emb: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """Run packed 2-layer BiGRU over whole-night epoch embeddings."""
        max_t = ep_emb.shape[1]
        packed = nn.utils.rnn.pack_padded_sequence(
            ep_emb, lengths.detach().cpu(), batch_first=True, enforce_sorted=False
        )
        packed_out, _ = self.gru(packed)
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            packed_out, batch_first=True, total_length=max_t
        )
        return self.seq_drop(self.seq_norm(seq_out))

    def forward(self, batch: Mapping[str, Any]) -> torch.Tensor:
        """Encode whole-night ECG batch into contextual embeddings ``h_t (B, T, 2*H)``."""
        beat_emb = self.epoch_encoder(batch["x_cont"], batch["beat_type"], batch["beat_mask"])
        if self.resp_encoder is not None:
            resp_emb = self.resp_encoder(batch["r_t"])
            ep_emb = torch.cat([beat_emb, resp_emb], dim=-1)
        else:
            ep_emb = beat_emb
        return self.encode_sequence(ep_emb, batch["lengths"])


class CnnBiGruEdrModel(nn.Module):
    """Matched-input baseline CNN-BiGRU+EDR with a direct 5-class linear head."""

    def __init__(self, cfg: CnnBiGruEdrConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else CnnBiGruEdrConfig()
        self.backbone = CnnBiGruEdrBackbone(self.cfg)
        self.head5 = nn.Linear(self.backbone.out_dim, NUM_STAGES_5)

    def forward(self, batch: Mapping[str, Any]) -> dict[str, torch.Tensor]:
        h_t = self.backbone(batch)
        logits5 = self.head5(h_t)
        probs5 = F.softmax(logits5, dim=-1)
        probs4 = collapse_probs_5_to_4(probs5)
        return {"logits5": logits5, "probs5": probs5, "probs4": probs4}

    def compute_loss(
        self, outputs: Mapping[str, torch.Tensor], batch: Mapping[str, Any]
    ) -> dict[str, torch.Tensor]:
        l_cls = unweighted_stage5_ce_loss(outputs["logits5"], batch["y5"])
        return {"loss": l_cls, "loss_cls": l_cls}
