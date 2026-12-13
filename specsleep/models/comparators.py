"""Protocol 1 comparator architectures and input preprocessors reported in Table II.

Includes:
- ``StructuredLatentAeModel`` (SL-AE)
- ``CnnBiGruModel`` (CNN-BiGRU and CNN-BiGRU-clean via ``clean_beats_cubic_spline``)
- ``IhrDilatedCnnModel`` (IHR-CNN via ``build_night_ihr_2hz``)
- ``EcgCpcBiGruModel`` (ECG-CPC via ``slice_and_resample_epochs_240hz``)
- HRV-LGBM feature extractors (``extract_epoch_hrv_features``, ``build_night_hrv_features``)
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.interpolate import CubicSpline
from scipy.signal import lombscargle, resample_poly
from torch import nn

from specsleep.constants import EPOCH_DURATION_SEC
from specsleep.data.tokens import (
    BEAT_ECTOPIC,
    BEAT_NORMAL,
    BEAT_UNKNOWN,
    WINDOW_CONTEXT_AFTER_EPOCHS,
    WINDOW_CONTEXT_BEFORE_EPOCHS,
)
from specsleep.models.cnn_bigru_edr import BeatWindowCnnEncoder

# ---------------------------------------------------------------------------
# HRV-LGBM feature extraction (155 features per epoch)
# ---------------------------------------------------------------------------
BASE_HRV_NAMES: tuple[str, ...] = (
    "mean_rr",
    "sdnn",
    "rmssd",
    "pnn50",
    "lf",
    "hf",
    "lf_hf",
    "sd1",
    "sd2",
    "pct_ectopic",
    "pct_unknown",
)
CONTEXT_OFFSETS: tuple[int, ...] = (-2, -1, 0, 1, 2)
ROLLING_HALF_WINDOWS: tuple[int, ...] = (5, 15)
_FREQS_HZ = np.linspace(0.04, 0.40, 145, dtype=np.float64)
_FREQS_RAD = 2.0 * np.pi * _FREQS_HZ
_LF_SLICE = slice(0, 45)
_HF_SLICE = slice(44, 145)
_F_LF = _FREQS_HZ[_LF_SLICE]
_F_HF = _FREQS_HZ[_HF_SLICE]


def extract_epoch_hrv_features(
    t_s: np.ndarray,
    rr_s: np.ndarray,
    beat_type: np.ndarray,
    epoch_start_samples: np.ndarray,
    fs: float,
) -> np.ndarray:
    """Compute 11 base HRV and beat-composition features per 150 s epoch window."""
    times = np.asarray(t_s, dtype=np.float64)
    rr = np.asarray(rr_s, dtype=np.float64)
    bt = np.asarray(beat_type, dtype=np.int8)
    starts_s = np.asarray(epoch_start_samples, dtype=np.float64) / float(fs)
    n_epochs = int(starts_s.size)

    feats = np.full((n_epochs, len(BASE_HRV_NAMES)), np.nan, dtype=np.float32)
    if n_epochs == 0 or times.size == 0:
        return feats

    win_starts = starts_s - float(WINDOW_CONTEXT_BEFORE_EPOCHS) * float(EPOCH_DURATION_SEC)
    win_ends = starts_s + float(1 + WINDOW_CONTEXT_AFTER_EPOCHS) * float(EPOCH_DURATION_SEC)
    lo_idx = np.searchsorted(times, win_starts, side="left")
    hi_idx = np.searchsorted(times, win_ends, side="left")

    for i in range(n_epochs):
        j0, j1 = int(lo_idx[i]), int(hi_idx[i])
        n_total = j1 - j0
        if n_total <= 0:
            continue
        bt_w, rr_w, t_w = bt[j0:j1], rr[j0:j1], times[j0:j1]
        feats[i, 9] = float(np.sum(bt_w == BEAT_ECTOPIC)) / float(n_total)
        feats[i, 10] = float(np.sum(bt_w == BEAT_UNKNOWN)) / float(n_total)

        norm_mask = (bt_w == BEAT_NORMAL) & np.isfinite(rr_w) & (rr_w > 0.0)
        n_norm = int(np.sum(norm_mask))
        if n_norm < 2:
            continue
        rr_n, t_n = rr_w[norm_mask], t_w[norm_mask]
        mean_rr = float(np.mean(rr_n))
        feats[i, 0] = mean_rr
        feats[i, 1] = float(np.std(rr_n, ddof=1))

        consec = np.diff(np.flatnonzero(norm_mask)) == 1
        if np.any(consec):
            dnn = np.diff(rr_n)[consec]
            feats[i, 2] = float(math.sqrt(float(np.mean(dnn * dnn))))
            feats[i, 3] = float(np.mean(np.abs(dnn) > 0.05))
            if dnn.size >= 2:
                var_dnn = float(np.var(dnn, ddof=1))
                var_rr = float(np.var(rr_n, ddof=1))
                feats[i, 7] = float(math.sqrt(max(0.5 * var_dnn, 0.0)))
                feats[i, 8] = float(math.sqrt(max(2.0 * var_rr - 0.5 * var_dnn, 0.0)))

        if n_norm >= 10 and (t_n[-1] - t_n[0]) >= 30.0:
            if float(np.ptp(rr_n)) == 0.0:
                feats[i, 4] = 0.0
                feats[i, 5] = 0.0
            else:
                p_ls = lombscargle(t_n, rr_n - mean_rr, _FREQS_RAD, normalize=False)
                psd = (2.0 * float(np.sum(rr_n)) / float(n_norm)) * p_ls
                lf = float(np.trapezoid(psd[_LF_SLICE], _F_LF))
                hf = float(np.trapezoid(psd[_HF_SLICE], _F_HF))
                feats[i, 4] = lf
                feats[i, 5] = hf
                if hf > 1e-12:
                    feats[i, 6] = lf / hf
    return feats


def _add_context_lags(base_feats: np.ndarray) -> np.ndarray:
    arr = np.asarray(base_feats, dtype=np.float32)
    t_len, n_feat = arr.shape
    out = np.full((t_len, len(CONTEXT_OFFSETS) * n_feat), np.nan, dtype=np.float32)
    for k, off in enumerate(CONTEXT_OFFSETS):
        c0, c1 = k * n_feat, (k + 1) * n_feat
        if off == 0:
            out[:, c0:c1] = arr
        elif off < 0 and (-off) < t_len:
            out[-off:, c0:c1] = arr[:off]
        elif off > 0 and off < t_len:
            out[:-off, c0:c1] = arr[off:]
    return out


def _night_robust_normalize(base_feats: np.ndarray) -> np.ndarray:
    arr = np.asarray(base_feats, dtype=np.float32)
    out = np.full_like(arr, np.nan, dtype=np.float32)
    for j in range(arr.shape[1]):
        col = arr[:, j]
        fin = np.isfinite(col)
        if not np.any(fin):
            continue
        q25, med, q75 = np.percentile(col[fin].astype(np.float64), [25.0, 50.0, 75.0])
        iqr = float(q75 - q25)
        if iqr < 1e-6:
            iqr = 1.0
        scaled = np.clip((col.astype(np.float64) - float(med)) / iqr, -5.0, 5.0)
        out[:, j] = np.where(fin, scaled, np.nan).astype(np.float32)
    return out


def build_night_hrv_features(base_feats: np.ndarray) -> np.ndarray:
    """Assemble 155 per-epoch HRV features (lags, night-normalized lags, rolling stats, rel_time)."""
    arr = np.asarray(base_feats, dtype=np.float32)
    t_len = arr.shape[0]
    raw_lags = _add_context_lags(arr)
    norm_base = _night_robust_normalize(arr)
    norm_lags = _add_context_lags(norm_base)

    df_norm = pd.DataFrame(norm_base)
    roll_blocks: list[np.ndarray] = []
    for hw in ROLLING_HALF_WINDOWS:
        r = df_norm.rolling(window=2 * int(hw) + 1, center=True, min_periods=1)
        roll_blocks.append(r.mean().to_numpy(dtype=np.float32))
        roll_blocks.append(r.std(ddof=0).to_numpy(dtype=np.float32))

    rel_time = (
        np.arange(t_len, dtype=np.float32) / float(max(t_len - 1, 1))
        if t_len > 0
        else np.empty(0, dtype=np.float32)
    ).reshape(t_len, 1)
    return np.concatenate([raw_lags, norm_lags, *roll_blocks, rel_time], axis=1).astype(np.float32)


# ---------------------------------------------------------------------------
# IHR-CNN (2 Hz dilated ResNet)
# ---------------------------------------------------------------------------
IHR_FS_HZ: float = 2.0
IHR_SAMPLES_PER_EPOCH: int = int(round(EPOCH_DURATION_SEC * IHR_FS_HZ))


def build_night_ihr_2hz(
    t_s: np.ndarray,
    rr_s: np.ndarray,
    beat_type: np.ndarray,
    epoch_start_samples: np.ndarray,
    fs: float,
) -> np.ndarray:
    """Build robust night-normalized 2 Hz instantaneous heart rate series ``(60 * T,)``."""
    starts_s = np.asarray(epoch_start_samples, dtype=np.float64) / float(fs)
    if starts_s.size == 0:
        return np.empty(0, dtype=np.float32)
    sub_offsets = (np.arange(IHR_SAMPLES_PER_EPOCH, dtype=np.float64) + 0.5) / IHR_FS_HZ
    t_grid = (starts_s[:, None] + sub_offsets[None, :]).reshape(-1)
    times, rr, bt = (
        np.asarray(t_s, dtype=np.float64),
        np.asarray(rr_s, dtype=np.float64),
        np.asarray(beat_type, dtype=np.int8),
    )
    valid = (bt == BEAT_NORMAL) & np.isfinite(times) & np.isfinite(rr) & (rr > 0.0)
    if int(np.sum(valid)) < 2:
        return np.zeros(t_grid.size, dtype=np.float32)

    ihr_2hz = np.interp(t_grid, times[valid], np.clip(60.0 / rr[valid], 20.0, 200.0))
    q25, med, q75 = np.percentile(ihr_2hz, [25.0, 50.0, 75.0])
    iqr = max(float(q75 - q25), 1.0)
    normed = np.clip((ihr_2hz - float(med)) / iqr, -5.0, 5.0)
    return np.where(np.isfinite(normed), normed, 0.0).astype(np.float32)


class _DilatedResBlock1D(nn.Module):
    def __init__(self, channels: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.net(x))


class IhrDilatedCnnModel(nn.Module):
    """Whole-night 2 Hz IHR dilated convolutional sleep stager."""

    def __init__(
        self,
        channels: int = 128,
        n_stacks: int = 3,
        dropout: float = 0.27,
        dilations: tuple[int, ...] = (1, 2, 4, 8, 16, 32),
    ) -> None:
        super().__init__()
        c = int(channels)
        self.stem = nn.Sequential(
            nn.Conv1d(1, c, kernel_size=7, stride=5, padding=3, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=5, stride=4, padding=2, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
            nn.Conv1d(c, c, kernel_size=5, stride=3, padding=2, bias=False),
            nn.BatchNorm1d(c),
            nn.GELU(),
        )
        blocks = [
            _DilatedResBlock1D(c, dilation=int(d), dropout=float(dropout))
            for _ in range(int(n_stacks))
            for d in dilations
        ]
        self.dilated = nn.Sequential(*blocks)
        self.out_norm = nn.LayerNorm(c)
        self.out_drop = nn.Dropout(dropout)
        self.head4 = nn.Linear(c, 4)
        self.head5 = nn.Linear(c, 5)

    def forward(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.dilated(self.stem(batch["ihr"]))
        h = self.out_drop(self.out_norm(x.transpose(1, 2)))
        return self.head4(h), self.head5(h)


# ---------------------------------------------------------------------------
# CNN-BiGRU and cubic-spline cleaning for CNN-BiGRU-clean
# ---------------------------------------------------------------------------
def clean_beats_cubic_spline(
    t_s: np.ndarray,
    rr_s: np.ndarray,
    beat_type: np.ndarray,
    q: np.ndarray,
) -> dict[str, np.ndarray]:
    """Delete ectopic/unknown beats and interpolate RR via natural cubic spline."""
    times = np.asarray(t_s, dtype=np.float64)
    rr = np.asarray(rr_s, dtype=np.float64)
    bt = np.asarray(beat_type, dtype=np.int8)
    qual = np.asarray(q, dtype=np.float32)

    is_norm = (bt == BEAT_NORMAL) & np.isfinite(times)
    norm_idx = np.flatnonzero(is_norm)
    if norm_idx.size == 0:
        return {
            "t_s": np.empty(0, dtype=np.float64),
            "rr_s": np.empty(0, dtype=np.float64),
            "drr_s": np.empty(0, dtype=np.float64),
            "beat_type": np.empty(0, dtype=np.int8),
            "q": np.empty(0, dtype=np.float32),
        }

    prev_is_norm = np.zeros(times.size, dtype=bool)
    prev_is_norm[1:] = bt[:-1] == BEAT_NORMAL
    rr_ok = np.isfinite(rr) & (rr >= 0.25) & (rr <= 2.50)
    knot_mask = is_norm & prev_is_norm & rr_ok
    if int(np.sum(knot_mask)) < 4:
        knot_mask = is_norm & rr_ok

    t_knots, rr_knots = times[knot_mask], rr[knot_mask]
    if t_knots.size >= 2:
        uniq = np.concatenate([[True], np.diff(t_knots) > 1e-6])
        t_knots, rr_knots = t_knots[uniq], rr_knots[uniq]

    if t_knots.size >= 4:
        cs = CubicSpline(t_knots, rr_knots, bc_type="natural")
        t_lo, t_hi = float(t_knots[0]), float(t_knots[-1])

        def eval_rr(tq: Any) -> np.ndarray:
            return np.clip(cs(np.clip(np.asarray(tq, dtype=np.float64), t_lo, t_hi)), 0.30, 2.00)
    elif t_knots.size >= 2:
        def eval_rr(tq: Any) -> np.ndarray:
            return np.clip(np.interp(np.asarray(tq, dtype=np.float64), t_knots, rr_knots), 0.30, 2.00)
    else:
        fb = float(rr_knots[0]) if rr_knots.size == 1 else 0.85

        def eval_rr(tq: Any) -> np.ndarray:
            return np.full_like(np.asarray(tq, dtype=np.float64), fb, dtype=np.float64)

    t_kept = times[norm_idx]
    rr_kept = rr[norm_idx].copy()
    q_kept = qual[norm_idx].copy()
    need_fix = (~prev_is_norm[norm_idx]) | (~rr_ok[norm_idx])
    if np.any(need_fix):
        rr_kept[need_fix] = eval_rr(t_kept[need_fix])

    extra_t: list[float] = []
    extra_rr: list[float] = []
    extra_q: list[float] = []
    if t_kept.size >= 2:
        dts = np.diff(t_kept)
        orig_gap = np.diff(norm_idx) > 1
        local_rr = 0.5 * (rr_kept[:-1] + rr_kept[1:])
        for gi in np.flatnonzero(orig_gap & (dts > 1.5 * local_rr) & (dts <= 30.0)):
            t_cur, t_end = float(t_kept[gi]), float(t_kept[gi + 1])
            step = float(eval_rr(t_cur))
            t_next = t_cur + step
            while t_next < t_end - 0.5 * step:
                rv = float(eval_rr(t_next))
                extra_t.append(t_next)
                extra_rr.append(rv)
                extra_q.append(1.0)
                step = rv
                t_next += step

    if extra_t:
        all_t = np.concatenate([t_kept, np.asarray(extra_t, dtype=np.float64)])
        all_rr = np.concatenate([rr_kept, np.asarray(extra_rr, dtype=np.float64)])
        all_q = np.concatenate([q_kept, np.asarray(extra_q, dtype=np.float32)])
        order = np.argsort(all_t, kind="mergesort")
        all_t, all_rr, all_q = all_t[order], all_rr[order], all_q[order]
    else:
        all_t, all_rr, all_q = t_kept, rr_kept, q_kept

    all_drr = np.full(all_t.size, np.nan, dtype=np.float64)
    if all_t.size >= 2:
        all_drr[1:] = np.diff(all_rr)
    return {
        "t_s": all_t,
        "rr_s": all_rr,
        "drr_s": all_drr,
        "beat_type": np.full(all_t.size, BEAT_NORMAL, dtype=np.int8),
        "q": all_q,
    }


class CnnBiGruModel(nn.Module):
    """Protocol 1 beat-window CNN + 2-layer BiGRU comparator (dual 4/5-class heads)."""

    def __init__(
        self,
        cnn_channels: int = 96,
        gru_hidden: int = 192,
        gru_layers: int = 2,
        dropout: float = 0.298,
        beat_emb_dim: int = 4,
    ) -> None:
        super().__init__()
        self.epoch_encoder = BeatWindowCnnEncoder(
            cnn_channels=cnn_channels, beat_emb_dim=beat_emb_dim, dropout=dropout
        )
        self.gru = nn.GRU(
            input_size=self.epoch_encoder.out_dim,
            hidden_size=int(gru_hidden),
            num_layers=int(gru_layers),
            batch_first=True,
            bidirectional=True,
            dropout=float(dropout) if int(gru_layers) > 1 else 0.0,
        )
        seq_dim = 2 * int(gru_hidden)
        self.seq_norm = nn.LayerNorm(seq_dim)
        self.seq_drop = nn.Dropout(dropout)
        self.head4 = nn.Linear(seq_dim, 4)
        self.head5 = nn.Linear(seq_dim, 5)

    def forward(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        ep_emb = self.epoch_encoder(batch["x_cont"], batch["beat_type"], batch["beat_mask"])
        max_t = ep_emb.shape[1]
        packed = nn.utils.rnn.pack_padded_sequence(
            ep_emb, batch["lengths"].detach().cpu(), batch_first=True, enforce_sorted=False
        )
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            self.gru(packed)[0], batch_first=True, total_length=max_t
        )
        h = self.seq_drop(self.seq_norm(seq_out))
        return self.head4(h), self.head5(h)


# ---------------------------------------------------------------------------
# ECG-CPC whole-night head
# ---------------------------------------------------------------------------
ECGC_TARGET_FS_HZ: int = 240
ECGC_CHUNK_SAMPLES: int = 2400
ECGC_CHUNKS_PER_EPOCH: int = 3
ECGC_EPOCH_SAMPLES: int = 7200
ECGC_EMB_DIM: int = 512


def slice_and_resample_epochs_240hz(
    ecg: np.ndarray, fs: float, epoch_start_samples: np.ndarray
) -> np.ndarray:
    """Resample single-lead ECG to 240 Hz and slice into ``(T, 3, 2400)`` chunks."""
    sig = np.asarray(ecg, dtype=np.float32)
    fs_int = int(round(float(fs)))
    if fs_int != ECGC_TARGET_FS_HZ:
        frac = Fraction(ECGC_TARGET_FS_HZ, fs_int)
        ecg_240 = resample_poly(sig, frac.numerator, frac.denominator).astype(np.float32)
    else:
        ecg_240 = sig
    n240 = ecg_240.shape[0]
    starts = np.asarray(epoch_start_samples, dtype=np.int64)
    starts_240 = np.rint(starts.astype(np.float64) * (ECGC_TARGET_FS_HZ / float(fs))).astype(np.int64)
    out = np.zeros((starts.size, ECGC_EPOCH_SAMPLES), dtype=np.float32)
    for i, s0 in enumerate(starts_240):
        s_lo, s_hi = max(int(s0), 0), min(int(s0) + ECGC_EPOCH_SAMPLES, n240)
        if s_hi > s_lo:
            out[i, s_lo - int(s0) : s_hi - int(s0)] = ecg_240[s_lo:s_hi]
    return out.reshape(starts.size, ECGC_CHUNKS_PER_EPOCH, ECGC_CHUNK_SAMPLES)


class EcgCpcBiGruModel(nn.Module):
    """Whole-night 2-layer BiGRU head over frozen 512-dim ECG-CPC epoch embeddings."""

    def __init__(
        self,
        in_dim: int = ECGC_EMB_DIM,
        proj_dim: int = 128,
        gru_hidden: int = 192,
        gru_layers: int = 2,
        dropout: float = 0.195,
    ) -> None:
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(int(in_dim), int(proj_dim)),
            nn.LayerNorm(int(proj_dim)),
            nn.GELU(),
            nn.Dropout(float(dropout)),
        )
        self.gru = nn.GRU(
            input_size=int(proj_dim),
            hidden_size=int(gru_hidden),
            num_layers=int(gru_layers),
            batch_first=True,
            bidirectional=True,
            dropout=float(dropout) if int(gru_layers) > 1 else 0.0,
        )
        seq_dim = 2 * int(gru_hidden)
        self.seq_norm = nn.LayerNorm(seq_dim)
        self.seq_drop = nn.Dropout(float(dropout))
        self.head4 = nn.Linear(seq_dim, 4)
        self.head5 = nn.Linear(seq_dim, 5)

    def forward(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.proj(batch["emb"])
        max_t = x.shape[1]
        packed = nn.utils.rnn.pack_padded_sequence(
            x, batch["lengths"].detach().cpu(), batch_first=True, enforce_sorted=False
        )
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            self.gru(packed)[0], batch_first=True, total_length=max_t
        )
        h = self.seq_drop(self.seq_norm(seq_out))
        return self.head4(h), self.head5(h)


# ---------------------------------------------------------------------------
# SL-AE (Protocol 1 structured-latent autoencoder comparator)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StructuredLatentAeConfig:
    cnn_channels: int = 96
    gru_hidden: int = 192
    gru_layers: int = 2
    dropout: float = 0.2982067043054534
    beat_emb_dim: int = 4
    z_depth_dim: int = 1
    z_rem_dim: int = 1
    z_ect_dim: int = 2
    z_res_dim: int = 8
    decoder_hidden: int = 128
    adv_hidden: int = 64
    resp_channels: int = 32
    rr_window_len: int = 256
    structured_latent: bool = True
    use_ect: bool = True
    use_adversary: bool = True
    use_ord: bool = True
    use_decoder: bool = True
    use_night_context: bool = True
    use_resp: bool = False


class _RrWindowDecoder(nn.Module):
    def __init__(self, z_dim: int = 12, hidden_dim: int = 128) -> None:
        super().__init__()
        self.z_dim = int(z_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.z_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 64 * 16),
            nn.GELU(),
        )
        self.up1 = nn.Sequential(nn.ConvTranspose1d(64, 64, 4, 2, 1), nn.GELU())
        self.up2 = nn.Sequential(nn.ConvTranspose1d(64, 32, 4, 2, 1), nn.GELU())
        self.up3 = nn.Sequential(nn.ConvTranspose1d(32, 16, 4, 2, 1), nn.GELU())
        self.up4 = nn.Sequential(nn.ConvTranspose1d(16, 16, 4, 2, 1), nn.GELU())
        self.out_conv = nn.Conv1d(16, 1, kernel_size=5, padding=2)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        lead = z.shape[:-1]
        h = self.mlp(z.reshape(-1, self.z_dim)).reshape(-1, 64, 16)
        h = self.up4(self.up3(self.up2(self.up1(h))))
        return self.out_conv(h).squeeze(1).reshape(*lead, 256)


class _OrdinalLossStub(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.theta0 = nn.Parameter(torch.tensor(-1.0, dtype=torch.float32))
        self.raw_deltas = nn.Parameter(torch.tensor([0.54132485, 0.54132485], dtype=torch.float32))


class _ResidualAdversary(nn.Module):
    def __init__(self, in_dim: int = 8, hidden_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 4),
        )


class StructuredLatentAeModel(nn.Module):
    """Protocol 1 structured-latent autoencoder comparator (SL-AE)."""

    def __init__(self, cfg: StructuredLatentAeConfig | None = None) -> None:
        super().__init__()
        self.cfg = cfg if cfg is not None else StructuredLatentAeConfig()
        self.epoch_encoder = BeatWindowCnnEncoder(
            cnn_channels=self.cfg.cnn_channels,
            beat_emb_dim=self.cfg.beat_emb_dim,
            dropout=self.cfg.dropout,
        )
        self.gru = nn.GRU(
            input_size=self.epoch_encoder.out_dim,
            hidden_size=self.cfg.gru_hidden,
            num_layers=self.cfg.gru_layers,
            batch_first=True,
            bidirectional=True,
            dropout=float(self.cfg.dropout) if self.cfg.gru_layers > 1 else 0.0,
        )
        c_dim = 2 * self.cfg.gru_hidden
        self.seq_norm = nn.LayerNorm(c_dim)
        self.seq_drop = nn.Dropout(self.cfg.dropout)

        self.proj_depth = nn.Linear(c_dim, self.cfg.z_depth_dim)
        self.proj_rem = nn.Linear(c_dim, self.cfg.z_rem_dim)
        self.proj_ect = nn.Linear(c_dim, self.cfg.z_ect_dim)
        self.proj_res = nn.Linear(c_dim, self.cfg.z_res_dim)

        cls_in = self.cfg.z_depth_dim + self.cfg.z_rem_dim
        self.head4 = nn.Linear(cls_in, 4)
        self.head5 = nn.Linear(cls_in, 5)
        self.ord_loss_fn = _OrdinalLossStub()
        self.ect_head = nn.Linear(self.cfg.z_ect_dim, 3)
        z_dim = (
            self.cfg.z_depth_dim + self.cfg.z_rem_dim + self.cfg.z_ect_dim + self.cfg.z_res_dim
        )
        self.decoder = _RrWindowDecoder(z_dim=z_dim, hidden_dim=self.cfg.decoder_hidden)
        self.adversary = _ResidualAdversary(
            in_dim=self.cfg.z_res_dim, hidden_dim=self.cfg.adv_hidden
        )

    def forward(self, batch: Mapping[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        ep_emb = self.epoch_encoder(batch["x_cont"], batch["beat_type"], batch["beat_mask"])
        max_t = ep_emb.shape[1]
        packed = nn.utils.rnn.pack_padded_sequence(
            ep_emb, batch["lengths"].detach().cpu(), batch_first=True, enforce_sorted=False
        )
        seq_out, _ = nn.utils.rnn.pad_packed_sequence(
            self.gru(packed)[0], batch_first=True, total_length=max_t
        )
        c_t = self.seq_drop(self.seq_norm(seq_out))
        s = torch.cat([self.proj_depth(c_t), self.proj_rem(c_t)], dim=-1)
        return self.head4(s), self.head5(s)
