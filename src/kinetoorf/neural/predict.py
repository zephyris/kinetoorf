"""Tiled RC-equivariant inference for UNet (TrypUNetTransformer) + shared Viterbi decoding."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

from kinetoorf.decoder.viterbi import (
    DecoderParams,
    PredictedORF,
    SiteTrack,
    decode_contig_viterbi,
    encode_dna_u8,
)
from kinetoorf.neural.model import TrypUNetTransformer

_RC_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def dna_u8_to_onehot(arr: np.ndarray) -> np.ndarray:
    """Convert uint8 DNA (0..3, 4=N) of length L to float32 (4, L) one-hot."""
    L = len(arr)
    oh = np.zeros((4, L), dtype=np.float32)
    for b in range(4):
        oh[b, arr == b] = 1.0
    return oh


@torch.no_grad()
def predict_contig_logits(
    model: TrypUNetTransformer,
    arr_p: np.ndarray,
    device: torch.device,
    window: int = 16384,
    margin: int = 2048,
    batch_size: int = 8,
    rc_tta: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Run tiled inference over one contig, returning (seg_logits [2,6,L], ev_logits [2,4,L])."""
    L = len(arr_p)
    core = window - 2 * margin
    assert core > 0 and window % 64 == 0

    seg_out = np.zeros((2, 6, L), dtype=np.float32)
    ev_out = np.zeros((2, 4, L), dtype=np.float32)
    counts = np.zeros(L, dtype=np.float32)

    # Pad contig with `margin` N's on both ends so every base gets full context
    pad_len = L + 2 * margin
    if pad_len < window:
        pad_right = window - L - margin
    else:
        pad_right = margin
    padded = np.full(margin + L + pad_right, 4, dtype=np.uint8)
    padded[margin : margin + L] = arr_p

    # Tile start positions covering [0, L) in core-sized steps
    starts: list[int] = []
    pos = 0
    while pos < L:
        # Ensure window stays within padded array
        w_start = min(pos, len(padded) - window)
        starts.append(w_start)
        if pos + core >= L:
            break
        pos += core

    model.eval()
    for i0 in range(0, len(starts), batch_size):
        batch_starts = starts[i0 : i0 + batch_size]
        x_np = np.stack([dna_u8_to_onehot(padded[ws : ws + window]) for ws in batch_starts], axis=0)
        x = torch.from_numpy(x_np).to(device, non_blocking=True)
        out = model(x)
        seg_b = out["seg"]
        ev_b = out["ev"]

        if rc_tta:
            # Reverse complement input: reverse channel order (A<->T, C<->G) and reverse length
            x_rc = torch.flip(x, dims=[1, 2])
            out_rc = model(x_rc)
            # Swap strand dim (dim=1) and flip length dim (dim=-1)
            seg_rc = torch.flip(out_rc["seg"], dims=[1, 3])
            ev_rc = torch.flip(out_rc["ev"], dims=[1, 3])
            seg_b = 0.5 * (seg_b + seg_rc)
            ev_b = 0.5 * (ev_b + ev_rc)

        seg_np = seg_b.cpu().numpy()
        ev_np = ev_b.cpu().numpy()

        for bi, ws in enumerate(batch_starts):
            # Core region in padded coords: [ws + margin, ws + window - margin)
            # Maps to contig coords: [ws, ws + core)
            c_lo = max(0, ws)
            c_hi = min(L, ws + core)
            if c_hi <= c_lo:
                continue
            w_lo = (c_lo - ws) + margin
            w_hi = (c_hi - ws) + margin
            seg_out[:, :, c_lo:c_hi] += seg_np[bi, :, :, w_lo:w_hi]
            ev_out[:, :, c_lo:c_hi] += ev_np[bi, :, :, w_lo:w_hi]
            counts[c_lo:c_hi] += 1.0

    inv = 1.0 / np.maximum(counts, 1.0)
    seg_out *= inv[None, None, :]
    ev_out *= inv[None, None, :]
    return seg_out, ev_out


def _local_peak_positions(probs: np.ndarray, thresh: float, nms_radius: int) -> tuple[np.ndarray, np.ndarray]:
    """Extract local-maximum peaks >= thresh with greedy NMS of +-nms_radius."""
    cand = np.flatnonzero(probs >= thresh)
    if len(cand) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    vals = probs[cand]
    # Sort descending by probability for greedy NMS
    order = np.argsort(-vals)
    kept_pos: list[int] = []
    kept_val: list[float] = []
    # Fast NMS using sorted positions via boolean suppression array over active span
    suppressed = np.zeros(len(probs), dtype=np.bool_)
    n = len(probs)
    for idx in order:
        p = int(cand[idx])
        if suppressed[p]:
            continue
        kept_pos.append(p)
        kept_val.append(float(vals[idx]))
        lo = max(0, p - nms_radius)
        hi = min(n, p + nms_radius + 1)
        suppressed[lo:hi] = True
    if not kept_pos:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    kp = np.array(kept_pos, dtype=np.int32)
    kv = np.array(kept_val, dtype=np.float32)
    s_ord = np.argsort(kp)
    return kp[s_ord], kv[s_ord]


def logits_to_viterbi_inputs(
    seg_logits: np.ndarray,
    ev_logits: np.ndarray,
    llr_scale: float = 0.12,
    tis_offset: float = 0.0,
    use_neural_slas_pas: bool = True,
    slas_prob_thresh: float = 0.75,
    pas_prob_thresh: float = 0.75,
) -> tuple[np.ndarray, np.ndarray, tuple[SiteTrack, SiteTrack], tuple[SiteTrack, SiteTrack]]:
    """Convert neural (seg_logits [2,6,L], ev_logits [2,4,L]) into calibrated Viterbi inputs.

    `llr_scale` calibrates sharp per-base neural log-odds (~+4/bp) down to the same
    scale as discrete Start-event logits and slapquant boundary evidence (~+0.4/bp).
    `tis_offset` shifts raw Start-event logits onto the decoder score scale (default 0.5).
    """
    L = seg_logits.shape[-1]
    m = np.max(seg_logits, axis=1, keepdims=True)
    ex = np.exp(seg_logits - m)
    probs = ex / np.sum(ex, axis=1, keepdims=True)

    p_non_cds = np.clip(probs[:, 0, :] + probs[:, 1, :] + probs[:, 5, :], 1e-6, 1.0)
    log_non_cds = np.log(p_non_cds)
    p_cds_phases = np.clip(probs[:, 2:5, :], 1e-6, 1.0)
    phase_llr = (np.log(p_cds_phases) - log_non_cds[:, None, :]) * llr_scale

    coding_llr = np.empty((2, 3, L), dtype=np.float32)
    idx = np.arange(L, dtype=np.int32)
    rc_idx = (L - 1) - idx
    for frame in range(3):
        p_plus = (idx - frame) % 3
        coding_llr[0, frame] = phase_llr[0, p_plus, idx]
        p_minus = (rc_idx - frame) % 3
        coding_llr[1, frame] = phase_llr[1, p_minus, idx]

    # Start event log-odds directly as TIS score (configurable offset for focal prior calibration)
    tis_scores = np.clip(ev_logits[:, 0, :] - tis_offset, -10.0, 15.0).astype(np.float32)

    slas_tracks = [SiteTrack.empty(), SiteTrack.empty()]
    pas_tracks = [SiteTrack.empty(), SiteTrack.empty()]
    if use_neural_slas_pas:
        slas_p = 1.0 / (1.0 + np.exp(-np.clip(ev_logits[:, 2, :], -20.0, 20.0)))
        pas_p = 1.0 / (1.0 + np.exp(-np.clip(ev_logits[:, 3, :], -20.0, 20.0)))
        for s in (0, 1):
            sp, sv = _local_peak_positions(slas_p[s], thresh=slas_prob_thresh, nms_radius=15)
            if len(sp) > 0:
                w = (sv * 4.0).astype(np.float32)
                slas_tracks[s] = SiteTrack(positions=sp, weights=w, raw_usage=sv)
            pp, pv = _local_peak_positions(pas_p[s], thresh=pas_prob_thresh, nms_radius=50)
            if len(pp) > 0:
                w = (pv * 3.0).astype(np.float32)
                pas_tracks[s] = SiteTrack(positions=pp, weights=w, raw_usage=pv)

    return coding_llr, tis_scores, (slas_tracks[0], slas_tracks[1]), (pas_tracks[0], pas_tracks[1])


def predict_genome_neural(
    model: TrypUNetTransformer,
    seqs: dict[str, str],
    device: torch.device,
    params: DecoderParams | None = None,
    slas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
    pas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
    window: int = 16384,
    margin: int = 2048,
    batch_size: int = 8,
    rc_tta: bool = True,
    llr_scale: float = 0.12,
    tis_offset: float = 0.0,
    use_neural_slas_pas_fallback: bool = True,
) -> list[PredictedORF]:
    """Run full-genome neural inference + shared Viterbi decoding (with optional slapquant override)."""
    if params is None:
        params = DecoderParams(gene_penalty=10.0, w_tis=1.5, w_len=0.0)
    preds: list[PredictedORF] = []
    for chrom, seq in seqs.items():
        if len(seq) < params.min_orf_nt:
            continue
        arr_p = encode_dna_u8(seq)
        arr_m = _RC_LUT[arr_p[::-1]]
        seg_logits, ev_logits = predict_contig_logits(
            model, arr_p, device=device, window=window, margin=margin, batch_size=batch_size, rc_tta=rc_tta
        )
        coding_llr, tis_scores, n_slas, n_pas = logits_to_viterbi_inputs(
            seg_logits,
            ev_logits,
            llr_scale=llr_scale,
            tis_offset=tis_offset,
            use_neural_slas_pas=use_neural_slas_pas_fallback,
        )
        # If empirical slapquant tracks are provided, they override neural SLAS/PAS tracks!
        if slas_by_chrom is not None:
            slas_p, slas_m = slas_by_chrom.get(chrom, (SiteTrack.empty(), SiteTrack.empty()))
        else:
            slas_p, slas_m = n_slas
        if pas_by_chrom is not None:
            pas_p, pas_m = pas_by_chrom.get(chrom, (SiteTrack.empty(), SiteTrack.empty()))
        else:
            pas_p, pas_m = n_pas

        preds.extend(
            decode_contig_viterbi(
                chrom=chrom,
                seq=seq,
                coding_llr=coding_llr,
                params=params,
                tis_scores=tis_scores,
                slas_plus=slas_p,
                slas_minus=slas_m,
                pas_plus=pas_p,
                pas_minus=pas_m,
                arr_p=arr_p,
                arr_m=arr_m,
            )
        )
    return preds
