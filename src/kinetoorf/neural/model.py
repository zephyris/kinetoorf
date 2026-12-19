"""UNet (Model B1): Compact single-nucleotide U-Net + Transformer Bottleneck
for multi-task trypanosomatid mRNA/ORF prediction (CDS_f0/1/2, UTR5, UTR3, SLAS, PAS).

Designed for exact 1-bp resolution, 16-32 kb global receptive field, fast training
on a single 12 GB GPU (including Maxwell/Turing/Ampere), and direct plug-in to
the shared sparse-ORF trypanosomatid Viterbi decoder.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class ResConvBlock1D(nn.Module):
    """Pre-norm 1D residual conv block with configurable kernel size and dilation."""

    def __init__(self, channels: int, kernel_size: int = 7, dilation: int = 1, dropout: float = 0.05) -> None:
        super().__init__()
        pad = (kernel_size - 1) * dilation // 2
        groups = min(8, channels)
        self.norm1 = nn.GroupNorm(groups, channels)
        self.conv1 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.norm2 = nn.GroupNorm(groups, channels)
        self.conv2 = nn.Conv1d(channels, channels, kernel_size, padding=pad, dilation=dilation)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(F.gelu(self.norm1(x)))
        h = self.drop(h)
        h = self.conv2(F.gelu(self.norm2(h)))
        return x + h


class SinusoidalPosEnc(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)  # (1, max_len, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, : x.size(1)]


class TrypUNetTransformer(nn.Module):
    """Single-base 1D U-Net (stride 1 -> 4 -> 16 -> 64) + Transformer bottleneck.

    Input:  x of shape (B, 4, L) float32 one-hot DNA (L divisible by 64, e.g. 16384).
    Output: dict with:
        'seg': (B, 2, 6, L) logits for [IG, UTR5, CDS_f0, CDS_f1, CDS_f2, UTR3] per strand
        'ev':  (B, 2, 4, L) logits for [Start, Stop, SLAS, PAS] per strand
    """

    def __init__(
        self,
        c0: int = 64,
        c1: int = 96,
        c2: int = 128,
        c3: int = 192,
        n_transformer_layers: int = 4,
        n_heads: int = 6,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        # Stem at 1 bp resolution
        self.stem = nn.Conv1d(4, c0, kernel_size=9, padding=4)
        self.enc0 = nn.Sequential(
            ResConvBlock1D(c0, kernel_size=7, dilation=1, dropout=dropout),
            ResConvBlock1D(c0, kernel_size=7, dilation=2, dropout=dropout),
        )

        # Down 1: 1x -> 4x
        self.down1 = nn.Conv1d(c0, c1, kernel_size=4, stride=4)
        self.enc1 = nn.Sequential(
            ResConvBlock1D(c1, kernel_size=7, dilation=1, dropout=dropout),
            ResConvBlock1D(c1, kernel_size=7, dilation=2, dropout=dropout),
        )

        # Down 2: 4x -> 16x
        self.down2 = nn.Conv1d(c1, c2, kernel_size=4, stride=4)
        self.enc2 = nn.Sequential(
            ResConvBlock1D(c2, kernel_size=7, dilation=1, dropout=dropout),
            ResConvBlock1D(c2, kernel_size=7, dilation=2, dropout=dropout),
        )

        # Down 3: 16x -> 64x
        self.down3 = nn.Conv1d(c2, c3, kernel_size=4, stride=4)
        self.enc3 = ResConvBlock1D(c3, kernel_size=5, dilation=1, dropout=dropout)

        # Global Transformer bottleneck at 64x resolution (256 tokens for 16384 bp window)
        self.pos_enc = SinusoidalPosEnc(c3, max_len=4096)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=c3,
            nhead=n_heads,
            dim_feedforward=c3 * 3,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=n_transformer_layers)
        self.bot_norm = nn.LayerNorm(c3)

        # Up 3: 64x -> 16x
        self.up3 = nn.ConvTranspose1d(c3, c2, kernel_size=4, stride=4)
        self.fuse2 = nn.Conv1d(c2 * 2, c2, kernel_size=1)
        self.dec2 = ResConvBlock1D(c2, kernel_size=7, dilation=1, dropout=dropout)

        # Up 2: 16x -> 4x
        self.up2 = nn.ConvTranspose1d(c2, c1, kernel_size=4, stride=4)
        self.fuse1 = nn.Conv1d(c1 * 2, c1, kernel_size=1)
        self.dec1 = ResConvBlock1D(c1, kernel_size=7, dilation=1, dropout=dropout)

        # Up 1: 4x -> 1x
        self.up1 = nn.ConvTranspose1d(c1, c0, kernel_size=4, stride=4)
        self.fuse0 = nn.Conv1d(c0 * 2, c0, kernel_size=1)
        self.dec0 = nn.Sequential(
            ResConvBlock1D(c0, kernel_size=7, dilation=1, dropout=dropout),
            ResConvBlock1D(c0, kernel_size=7, dilation=2, dropout=dropout),
        )

        self.head_norm = nn.GroupNorm(min(8, c0), c0)
        # 2 strands * 6 segmentation classes = 12 channels
        self.seg_head = nn.Conv1d(c0, 12, kernel_size=1)
        # 2 strands * 4 binary events (Start, Stop, SLAS, PAS) = 8 channels
        self.ev_head = nn.Conv1d(c0, 8, kernel_size=1)
        # 2 strands * 2 regional distribution logits (SLAS_dist, PAS_dist) = 4 channels
        self.dist_head = nn.Conv1d(c0, 4, kernel_size=1)

        # Initialize event head biases to -4.0 (sparse events) for stable early training
        nn.init.constant_(self.ev_head.bias, -4.0)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        B, _, L = x.shape
        h0 = self.enc0(self.stem(x))
        h1 = self.enc1(self.down1(h0))
        h2 = self.enc2(self.down2(h1))
        h3 = self.enc3(self.down3(h2))

        # Transformer over (B, T, C3)
        t = h3.transpose(1, 2)
        t = self.pos_enc(t)
        t = self.bot_norm(self.transformer(t))
        h3 = h3 + t.transpose(1, 2)

        d2 = self.dec2(self.fuse2(torch.cat([self.up3(h3), h2], dim=1)))
        d1 = self.dec1(self.fuse1(torch.cat([self.up2(d2), h1], dim=1)))
        d0 = self.dec0(self.fuse0(torch.cat([self.up1(d1), h0], dim=1)))

        out = F.gelu(self.head_norm(d0))
        seg = self.seg_head(out).view(B, 2, 6, L)
        ev = self.ev_head(out).view(B, 2, 4, L)
        dist = self.dist_head(out).view(B, 2, 2, L)
        return {"seg": seg, "ev": ev, "dist": dist}

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def _regional_kl_loss_one_channel(
    dist_logits: torch.Tensor,  # (B, 2, Lc)
    usage: torch.Tensor,  # (B, 2, Lc) float32 raw usage counts
    non_cds_mask: torch.Tensor,  # (B, 2, Lc) bool (valid non-CDS positions)
    min_zone_usage: float = 15.0,
    min_zone_len: int = 30,
    max_zone_len: int = 5000,
) -> tuple[torch.Tensor, int]:
    """Compute exact KL(q_zone || softmax(logits_zone)) across inter-CDS processing zones.

    Trains the model to reproduce empirical fractional SLAS/PAS usage distributions
    (producing calibrated multi-step cumulative distributions at alternative-site loci).
    """
    B, S, Lc = dist_logits.shape
    total_kl = dist_logits.new_tensor(0.0)
    n_zones = 0

    # Move only tiny boolean mask + usage sums to CPU for fast zone span slicing
    nc_np = non_cds_mask.detach().cpu().numpy()
    u_np = usage.detach().cpu().numpy()

    for b in range(B):
        for s in range(S):
            if u_np[b, s].sum() < min_zone_usage:
                continue
            m = nc_np[b, s]
            # Vectorized contiguous True run extraction via np.diff (1000x faster than Python while loop)
            padded = np.empty(len(m) + 2, dtype=np.int8)
            padded[0] = 0
            padded[1:-1] = m
            padded[-1] = 0
            diffs = np.diff(padded)
            starts = np.flatnonzero(diffs == 1)
            ends = np.flatnonzero(diffs == -1)
            for idx_r in range(len(starts)):
                i = int(starts[idx_r])
                j = int(ends[idx_r])
                zlen = j - i
                if min_zone_len <= zlen <= max_zone_len:
                    u_sum = float(u_np[b, s, i:j].sum())
                    if u_sum >= min_zone_usage:
                        q = usage[b, s, i:j] / u_sum
                        log_p = F.log_softmax(dist_logits[b, s, i:j], dim=0)
                        pos = q > 0
                        q_pos = q[pos]
                        kl = (q_pos * (torch.log(q_pos) - log_p[pos])).sum()
                        total_kl = total_kl + kl
                        n_zones += 1

    if n_zones == 0:
        return total_kl, 0
    return total_kl / float(n_zones), n_zones


def masked_multitask_loss(
    outputs: dict[str, torch.Tensor],
    seg_target: torch.Tensor,  # (B, 2, L) int64 with -1 ignore
    ev_target: torch.Tensor,  # (B, 2, 4, L) float32 in {0, 1}
    site_mask: torch.Tensor,  # (B, 2, L) uint8 bit 0=SLAS ok, bit 1=PAS ok
    slas_usage: torch.Tensor | None = None,  # (B, 2, L) float32
    pas_usage: torch.Tensor | None = None,  # (B, 2, L) float32
    crop_flank: int = 1024,
    focal_alpha_pos: float = 4.0,
    focal_gamma: float = 1.0,
    w_kl_dist: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute masked segmentation CE + calibrated focal BCE + regional fractional-usage KL."""
    seg_logits = outputs["seg"]
    ev_logits = outputs["ev"]
    dist_logits = outputs.get("dist")

    if crop_flank > 0 and seg_logits.size(-1) > 2 * crop_flank:
        sl = slice(crop_flank, -crop_flank)
        seg_logits = seg_logits[..., sl]
        ev_logits = ev_logits[..., sl]
        seg_target = seg_target[..., sl]
        ev_target = ev_target[..., sl]
        site_mask = site_mask[..., sl]
        if dist_logits is not None:
            dist_logits = dist_logits[..., sl]
        if slas_usage is not None:
            slas_usage = slas_usage[..., sl]
        if pas_usage is not None:
            pas_usage = pas_usage[..., sl]

    # 1. Segmentation Cross-Entropy (ignore_index = -1)
    B, _, C, Lc = seg_logits.shape
    seg_loss = F.cross_entropy(
        seg_logits.reshape(B * 2, C, Lc),
        seg_target.reshape(B * 2, Lc),
        ignore_index=-1,
    )

    # 2. Calibrated mild focal BCE for point events
    valid_seg = (seg_target != -1).float()
    valid_slas = ((site_mask & 1) != 0).float()
    valid_pas = ((site_mask & 2) != 0).float()
    ev_masks = torch.stack([valid_seg, valid_seg, valid_slas, valid_pas], dim=2)

    bce = F.binary_cross_entropy_with_logits(ev_logits, ev_target, reduction="none")
    pt = torch.exp(-bce)
    alpha = torch.where(
        ev_target > 0.5,
        torch.tensor(focal_alpha_pos, device=bce.device),
        torch.tensor(1.0, device=bce.device),
    )
    focal = alpha * ((1.0 - pt) ** focal_gamma) * bce

    ev_losses = []
    ev_names = ["start", "stop", "slas", "pas"]
    metrics: dict[str, float] = {"seg": float(seg_loss.detach().item())}
    for ch, name in enumerate(ev_names):
        m = ev_masks[:, :, ch, :]
        denom = m.sum().clamp_min(1.0)
        ch_loss = (focal[:, :, ch, :] * m).sum() / denom
        ev_losses.append(ch_loss)
        metrics[name] = float(ch_loss.detach().item())

    ev_total = sum(ev_losses)

    # 3. Regional fractional-usage KL loss for multi-step SLAS/PAS CDF calibration
    kl_slas = seg_loss.new_tensor(0.0)
    kl_pas = seg_loss.new_tensor(0.0)
    if dist_logits is not None and w_kl_dist > 0.0:
        is_non_cds = (seg_target == 0) | (seg_target == 1) | (seg_target == 5)
        if slas_usage is not None:
            kl_slas, _ = _regional_kl_loss_one_channel(
                dist_logits[:, :, 0, :], slas_usage, is_non_cds & ((site_mask & 1) != 0)
            )
        if pas_usage is not None:
            kl_pas, _ = _regional_kl_loss_one_channel(
                dist_logits[:, :, 1, :], pas_usage, is_non_cds & ((site_mask & 2) != 0)
            )
    metrics["kl_slas"] = float(kl_slas.detach().item())
    metrics["kl_pas"] = float(kl_pas.detach().item())

    total = seg_loss + 2.0 * ev_total + w_kl_dist * (kl_slas + kl_pas)
    metrics["total"] = float(total.detach().item())
    return total, metrics

