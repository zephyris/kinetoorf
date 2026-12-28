"""Turnkey self-training intronless GHMM for kinetoplastid genomes.

Models:
  - 3-periodic 5th-order Interpolated Markov Model (IMM) for coding sequence
  - Homogeneous 5th-order IMM for intergenic sequence
  - 1st-order Weight Array Model (WAM) for Translation Initiation Site (Kozak)
    trained as true-start-ATG vs. non-start-ATG log-odds
  - Smoothed empirical log-length CDS prior
  - Sticky PTU strand-switch probability
  - Empirical 5'-UTR (SLAS -> ATG) and 3'-UTR (Stop -> PAS) distance log-odds
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from kinetoorf.decoder.viterbi import (
    BLASTOCRITHIDIA_BOOTSTRAP_STOPS,
    STANDARD_STARTS,
    STANDARD_STOPS,
    DecoderParams,
    PredictedORF,
    SiteTrack,
    decode_contig_viterbi,
    enumerate_candidate_orfs_arrays,
    enumerate_soft_stop_orfs_arrays,
    revcomp,
)

# ASCII -> {A:0, C:1, G:2, T:3, other:4}
_BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _ch, _val in [(ord("A"), 0), (ord("a"), 0), (ord("C"), 1), (ord("c"), 1),
                  (ord("G"), 2), (ord("g"), 2), (ord("T"), 3), (ord("t"), 3)]:
    _BASE_LUT[_ch] = _val

_RC_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def encode_dna(seq: str) -> np.ndarray:
    buf = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _BASE_LUT[buf]


def revcomp_encoded(arr: np.ndarray) -> np.ndarray:
    return _RC_LUT[arr[::-1]]


def compute_hexamer_indices(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute 6-mer index (0..4095) ending at each position i (seq[i-5:i+1]).

    Returns (k6, valid_mask) of length len(arr). Positions < 5 or containing N
    have valid_mask=False and k6=0.
    """
    n = len(arr)
    k6 = np.zeros(n, dtype=np.int32)
    valid = np.zeros(n, dtype=np.bool_)
    if n < 6:
        return k6, valid

    a0 = arr[:-5]
    a1 = arr[1:-4]
    a2 = arr[2:-3]
    a3 = arr[3:-2]
    a4 = arr[4:-1]
    a5 = arr[5:]
    v = (a0 < 4) & (a1 < 4) & (a2 < 4) & (a3 < 4) & (a4 < 4) & (a5 < 4)
    idx = (
        (a0.astype(np.int32) << 10)
        | (a1.astype(np.int32) << 8)
        | (a2.astype(np.int32) << 6)
        | (a3.astype(np.int32) << 4)
        | (a4.astype(np.int32) << 2)
        | a5.astype(np.int32)
    )
    k6[5:] = np.where(v, idx, 0)
    valid[5:] = v
    return k6, valid


def _impute_codon_hexamers(
    coding_hex: np.ndarray,
    src_codon: str = "TGG",
    dst_codon: str = "TGA",
) -> np.ndarray:
    """Impute in-frame coding hexamer counts for a bootstrap-excluded codon (e.g. TGA) from a synonymous codon (TGG).

    Used exclusively on Iteration 0 when bootstrapping soft-stop genomes (such as Blastocrithidia)
    from TGA-delimited fragments so Iteration 1 can read through internal TGA (Trp) codons without
    an artificial zero-count penalty. Subsequent EM iterations learn native TGA frequencies directly.
    """
    bmap = {"A": 0, "C": 1, "G": 2, "T": 3}
    s0, s1, s2 = bmap[src_codon[0]], bmap[src_codon[1]], bmap[src_codon[2]]
    d0, d1, d2 = bmap[dst_codon[0]], bmap[dst_codon[1]], bmap[dst_codon[2]]
    out = coding_hex.copy()
    # Hexamer index encodes (b0, b1, b2, b3, b4, b5) ending at codon position `phase`.
    # Complete in-frame codons inside the 6-mer sit at:
    #   phase 0: (b2, b3, b4)
    #   phase 1: (b1, b2, b3)
    #   phase 2: (b0, b1, b2) and (b3, b4, b5)
    c_views = out.reshape(3, 4, 4, 4, 4, 4, 4)
    src_views = coding_hex.reshape(3, 4, 4, 4, 4, 4, 4)
    # Phase 0: complete codon at indices (2, 3, 4)
    c_views[0, :, :, d0, d1, d2, :] = np.maximum(c_views[0, :, :, d0, d1, d2, :], src_views[0, :, :, s0, s1, s2, :])
    # Phase 1: complete codon at indices (1, 2, 3)
    c_views[1, :, d0, d1, d2, :, :] = np.maximum(c_views[1, :, d0, d1, d2, :, :], src_views[1, :, s0, s1, s2, :, :])
    # Phase 2: complete codons at indices (0, 1, 2) and (3, 4, 5)
    c_views[2, d0, d1, d2, :, :, :] = np.maximum(c_views[2, d0, d1, d2, :, :, :], src_views[2, s0, s1, s2, :, :, :])
    c_views[2, :, :, :, d0, d1, d2] = np.maximum(c_views[2, :, :, :, d0, d1, d2], src_views[2, :, :, :, s0, s1, s2])
    c_views[2, d0, d1, d2, d0, d1, d2] = max(
        int(c_views[2, d0, d1, d2, d0, d1, d2]), int(src_views[2, s0, s1, s2, s0, s1, s2])
    )
    return out


def _imm_logprobs_from_hexamers(hex_counts: np.ndarray, alpha: float = 1.0, max_order: int = 5) -> np.ndarray:
    """Compute interpolated k-th order Markov log P(b_5 | b_{5-k}..b_4) for all 4096 hexamers.

    Uses hierarchical Bayesian/Dirichlet interpolation from order 0 up to max_order (1..5):
        P_k(b | ctx_k) = (count(ctx_k, b) + M_k * P_{k-1}(b | ctx_{k-1})) / (count(ctx_k) + M_k)
    """
    counts5 = hex_counts.astype(np.float64).reshape(4, 4, 4, 4, 4, 4)

    # Order 0: P(b)
    c0 = counts5.sum(axis=(0, 1, 2, 3, 4))
    p = (c0 + alpha) / (c0.sum() + 4.0 * alpha)  # shape (4,)

    backoff = {1: 4.0, 2: 8.0, 3: 16.0, 4: 32.0, 5: 64.0}
    for order in range(1, max_order + 1):
        sum_axes = tuple(range(5 - order))
        ck = counts5.sum(axis=sum_axes) if sum_axes else counts5
        denom = ck.sum(axis=-1, keepdims=True)
        m = backoff[order]
        p = (ck + m * p[np.newaxis, ...]) / (denom + m)

    # Broadcast back to (4,4,4,4,4,4) if max_order < 5
    while p.ndim < 6:
        p = np.broadcast_to(p[np.newaxis, ...], (4,) + p.shape)

    return np.log(np.clip(p.reshape(4096), 1e-12, 1.0)).astype(np.float32)


@dataclass
class KozakWAM:
    """1st-order Weight Array Model around ATG over [-flank_up, +flank_down)."""

    flank_up: int = 12
    flank_down: int = 9  # includes ATG (0,1,2) + 6 downstream bases
    # Log-odds tables of shape (window_len, 16) for dinucleotide (prev_base*4 + cur_base)
    # Position 0 uses 0th-order base log-odds broadcast across prev_base.
    log_odds: np.ndarray = field(default_factory=lambda: np.zeros((21, 16), dtype=np.float32))
    fitted: bool = False

    @property
    def window_len(self) -> int:
        return self.flank_up + self.flank_down

    def fit(self, pos_windows: list[np.ndarray], neg_windows: list[np.ndarray], pseudo: float = 2.0) -> None:
        w = self.window_len
        if len(pos_windows) < 20 or len(neg_windows) < 20:
            self.log_odds = np.zeros((w, 16), dtype=np.float32)
            self.fitted = False
            return

        pos_arr = np.stack(pos_windows, axis=0)  # (N_pos, w)
        neg_arr = np.stack(neg_windows, axis=0)  # (N_neg, w)
        lo = np.zeros((w, 16), dtype=np.float32)

        for j in range(w):
            # Skip fixed ATG codon positions (flank_up, flank_up+1, flank_up+2)
            if self.flank_up <= j < self.flank_up + 3:
                continue
            if j == 0 or j == self.flank_up + 3:
                # 0th-order base counts
                p_valid = pos_arr[:, j] < 4
                n_valid = neg_arr[:, j] < 4
                pc = np.bincount(pos_arr[p_valid, j], minlength=4).astype(np.float64) + pseudo
                nc = np.bincount(neg_arr[n_valid, j], minlength=4).astype(np.float64) + pseudo
                ll = np.log((pc / pc.sum()) / (nc / nc.sum()))
                for prev in range(4):
                    lo[j, prev * 4 : (prev + 1) * 4] = ll
            else:
                p_ok = (pos_arr[:, j - 1] < 4) & (pos_arr[:, j] < 4)
                n_ok = (neg_arr[:, j - 1] < 4) & (neg_arr[:, j] < 4)
                p_di = pos_arr[p_ok, j - 1].astype(np.int32) * 4 + pos_arr[p_ok, j].astype(np.int32)
                n_di = neg_arr[n_ok, j - 1].astype(np.int32) * 4 + neg_arr[n_ok, j].astype(np.int32)
                pc = np.bincount(p_di, minlength=16).astype(np.float64).reshape(4, 4) + pseudo
                nc = np.bincount(n_di, minlength=16).astype(np.float64).reshape(4, 4) + pseudo
                p_prob = pc / pc.sum(axis=1, keepdims=True)
                n_prob = nc / nc.sum(axis=1, keepdims=True)
                lo[j, :] = np.log(p_prob / n_prob).reshape(16)

        self.log_odds = lo
        self.fitted = True

    def score_contig_strand(self, arr: np.ndarray, start_positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Vectorized scoring of start-codon positions on an encoded strand array.

        Returns (valid_positions, scores).
        """
        if not self.fitted or len(start_positions) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
        n = len(arr)
        up = self.flank_up
        down = self.flank_down
        w = self.window_len
        pos = start_positions[(start_positions >= up) & (start_positions + down <= n)]
        if len(pos) == 0:
            return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)

        lo = self.log_odds  # (w, 16)
        offsets = np.arange(-up, down, dtype=np.int32)
        wins = arr[pos[:, None] + offsets[None, :]]  # (K, w) uint8
        scores = np.zeros(len(pos), dtype=np.float32)

        for j in range(w):
            if up <= j < up + 3:
                continue
            cur = wins[:, j]
            if j == 0 or j == up + 3:
                ok = cur < 4
                scores[ok] += lo[j, cur[ok]]
            else:
                prev = wins[:, j - 1]
                ok = (prev < 4) & (cur < 4)
                di = prev[ok].astype(np.int32) * 4 + cur[ok].astype(np.int32)
                scores[ok] += lo[j, di]

        return pos.astype(np.int32), scores


@dataclass
class EmpiricalCurve:
    """Smoothed log-probability density over non-negative integer lengths/distances."""

    max_val: int
    bin_size: int
    log_probs: np.ndarray  # shape (n_bins,)
    fitted: bool = False

    @classmethod
    def fit_lengths(
        cls,
        values: list[int],
        max_val: int = 30_000,
        bin_size: int = 30,
        smooth_sigma_bins: float = 2.0,
        reference_uniform: bool = True,
    ) -> "EmpiricalCurve":
        n_bins = max_val // bin_size + 1
        if len(values) < 20:
            return cls(max_val=max_val, bin_size=bin_size, log_probs=np.zeros(n_bins, dtype=np.float32), fitted=False)

        counts = np.zeros(n_bins, dtype=np.float64)
        for v in values:
            if 0 <= v <= max_val:
                counts[v // bin_size] += 1.0

        # Gaussian kernel smoothing in bin space
        rad = max(1, int(math.ceil(3.0 * smooth_sigma_bins)))
        x = np.arange(-rad, rad + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (x / smooth_sigma_bins) ** 2)
        kern /= kern.sum()
        smoothed = np.convolve(counts, kern, mode="same") + 0.5
        probs = smoothed / smoothed.sum()
        logp = np.log(probs)
        if reference_uniform:
            # Convert to log-odds vs uniform so average score is centered near 0
            logp = logp - math.log(1.0 / n_bins)
        return cls(max_val=max_val, bin_size=bin_size, log_probs=logp.astype(np.float32), fitted=True)

    def __call__(self, val: int) -> float:
        if not self.fitted:
            return 0.0
        if val < 0:
            return float(self.log_probs[0]) - 2.0
        b = min(val // self.bin_size, len(self.log_probs) - 1)
        return float(self.log_probs[b])


class TrypGHMM:
    """Self-training intronless GHMM for kinetoplastid genomes."""

    def __init__(
        self,
        decoder_params: DecoderParams | None = None,
        markov_order: int = 5,
        learn_ptu_switch: bool = True,
    ) -> None:
        self.params = decoder_params or DecoderParams()
        self.markov_order = markov_order
        self.learn_ptu_switch = learn_ptu_switch
        self.coding_logp = np.zeros((3, 4096), dtype=np.float32)
        self.intergenic_logp = np.zeros(4096, dtype=np.float32)
        self.llr_table = np.zeros((3, 4096), dtype=np.float32)
        self.kozak = KozakWAM()
        self.cds_length_curve = EmpiricalCurve(30_000, 30, np.zeros(1001, dtype=np.float32), False)
        self.utr5_curve = EmpiricalCurve(1500, 15, np.zeros(101, dtype=np.float32), False)
        self.utr3_curve = EmpiricalCurve(3000, 30, np.zeros(101, dtype=np.float32), False)
        self.trained_iterations: int = 0

    @staticmethod
    def _filter_nonredundant_orfs(
        encoded_seqs: dict[str, tuple[np.ndarray, np.ndarray]],
        orfs: list[tuple[str, int, int, str]],
        min_train_nt: int = 300,
        max_kmer_copies: int = 3,
        redundant_frac: float = 0.50,
    ) -> tuple[list[tuple[str, int, int, str]], set[tuple[str, int, int, str]]]:
        """Deduplicate tandem/multigene repeat ORFs before IMM/Kozak MLE training.

        Prevents satellite DNA repeats (e.g. T. cruzi 195-bp satellite) or massive
        identical repeat arrays from dominating the 5th-order coding IMM.
        Returns (nonredundant_orfs, repeat_orfs_to_leave_in_intergenic).
        """
        # Process longest ORFs first so full-length unique genes enter before short fragments
        ordered = sorted(orfs, key=lambda x: x[2] - x[1], reverse=True)
        seen_12: dict[int, int] = {}
        kept: list[tuple[str, int, int, str]] = []
        low_comp_repeats: set[tuple[str, int, int, str]] = set()

        # Bit shifts for 12-mer encoding (24 bits)
        shifts = np.arange(22, -1, -2, dtype=np.int32)

        for chrom, s, e, st in ordered:
            olen = e - s
            if olen < min_train_nt:
                low_comp_repeats.add((chrom, s, e, st))
                continue
            pair = encoded_seqs.get(chrom)
            if pair is None:
                continue
            arr_p, arr_m = pair
            L = len(arr_p)
            seg = arr_p[s:e] if st == "+" else arr_m[L - e : L - s]
            # Sample 12-mers every 24 bp along the ORF
            stride = 24 if olen >= 360 else 12
            n_starts = max(0, olen - 12)
            if n_starts <= 0:
                continue
            idx0 = np.arange(0, n_starts, stride, dtype=np.int32)
            wins = seg[idx0[:, None] + np.arange(12, dtype=np.int32)[None, :]]  # (K, 12)
            valid = np.all(wins < 4, axis=1)
            if not np.any(valid):
                continue
            v_wins = wins[valid].astype(np.int32)
            kmers = np.sum(v_wins << shifts[None, :], axis=1).tolist()
            uniq_k = set(kmers)
            # Internal tandem-repeat check (e.g. long homopolymer/satellite concatenation)
            if len(kmers) >= 8 and (len(uniq_k) / len(kmers)) < 0.35:
                low_comp_repeats.add((chrom, s, e, st))
                continue
            dup = sum(1 for k in uniq_k if seen_12.get(k, 0) >= max_kmer_copies)
            if (dup / max(len(uniq_k), 1)) > redundant_frac:
                # High-copy short repeat ORFs (<600 nt) are likely satellite/transposon repeats
                if olen < 600:
                    low_comp_repeats.add((chrom, s, e, st))
                continue
            for k in uniq_k:
                seen_12[k] = seen_12.get(k, 0) + 1
            kept.append((chrom, s, e, st))

        # Safety fallback for tiny contigs/synthetic unit tests
        if len(kept) < min(20, len(orfs)):
            return orfs, set()
        return kept, low_comp_repeats

    def _fit_from_orfs(
        self,
        encoded_seqs: dict[str, tuple[np.ndarray, np.ndarray]],
        orfs: list[tuple[str, int, int, str]],
        slas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        pas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        fit_kozak_and_length: bool = True,
        impute_bootstrap_codons: tuple[tuple[str, str], ...] = (),
    ) -> None:
        """Closed-form MLE estimation of all GHMM sub-models from curated ORFs."""
        coding_hex = np.zeros((3, 4096), dtype=np.int64)
        ig_hex = np.zeros(4096, dtype=np.int64)

        train_orfs, low_comp_repeats = self._filter_nonredundant_orfs(encoded_seqs, orfs)
        train_set = set(train_orfs)

        by_chrom: dict[str, list[tuple[int, int, str]]] = {}
        for chrom, s, e, st in orfs:
            by_chrom.setdefault(chrom, []).append((s, e, st))

        pos_kozak: list[np.ndarray] = []
        neg_kozak: list[np.ndarray] = []
        cds_lens: list[int] = []
        utr5_dists: list[int] = []
        utr3_dists: list[int] = []
        adj_same = 0
        adj_switch = 0

        up = self.kozak.flank_up
        down = self.kozak.flank_down

        for chrom, (arr_p, arr_m) in encoded_seqs.items():
            L = len(arr_p)
            c_orfs = sorted(by_chrom.get(chrom, ()))
            k6_p, val_p = compute_hexamer_indices(arr_p)
            k6_m, val_m = compute_hexamer_indices(arr_m)

            # Build coding mask on forward coordinates to identify intergenic bases
            is_cds = np.zeros(L, dtype=np.bool_)
            prev_st_valid: str | None = None
            for s, e, st in c_orfs:
                if e - s < 6:
                    continue
                key = (chrom, s, e, st)
                if key not in low_comp_repeats:
                    is_cds[s:e] = True
                    if prev_st_valid is not None:
                        if prev_st_valid == st:
                            adj_same += 1
                        else:
                            adj_switch += 1
                    prev_st_valid = st

                if key not in train_set:
                    continue
                cds_lens.append(e - s)

                if st == "+":
                    # Hexamer counts in codon phases 0, 1, 2
                    seg_k6 = k6_p[s:e]
                    seg_v = val_p[s:e]
                    for phase in range(3):
                        sub_k = seg_k6[phase::3]
                        sub_v = seg_v[phase::3]
                        if np.any(sub_v):
                            coding_hex[phase] += np.bincount(sub_k[sub_v], minlength=4096)
                    if fit_kozak_and_length and s >= up and s + down <= L:
                        pos_kozak.append(arr_p[s - up : s + down])
                        # Sample internal in-frame ATGs as hard negative starts!
                        for p_int in range(s + 3, min(e - 3, s + 600), 3):
                            if (
                                p_int + down <= L
                                and arr_p[p_int] == 0
                                and arr_p[p_int + 1] == 3
                                and arr_p[p_int + 2] == 2
                            ):
                                neg_kozak.append(arr_p[p_int - up : p_int + down])
                else:
                    # Minus strand ORF [s, e) -> rc coords [L - e, L - s)
                    rs = L - e
                    re_ = L - s
                    seg_k6 = k6_m[rs:re_]
                    seg_v = val_m[rs:re_]
                    for phase in range(3):
                        sub_k = seg_k6[phase::3]
                        sub_v = seg_v[phase::3]
                        if np.any(sub_v):
                            coding_hex[phase] += np.bincount(sub_k[sub_v], minlength=4096)
                    if fit_kozak_and_length and rs >= up and rs + down <= L:
                        pos_kozak.append(arr_m[rs - up : rs + down])
                        for p_int in range(rs + 3, min(re_ - 3, rs + 600), 3):
                            if (
                                p_int + down <= L
                                and arr_m[p_int] == 0
                                and arr_m[p_int + 1] == 3
                                and arr_m[p_int + 2] == 2
                            ):
                                neg_kozak.append(arr_m[p_int - up : p_int + down])

                # Collect empirical UTR5 / UTR3 distances if slapquant tracks provided
                if slas_by_chrom and chrom in slas_by_chrom:
                    tr = slas_by_chrom[chrom][0 if st == "+" else 1]
                    if len(tr.positions) > 0:
                        if st == "+":
                            ir = int(np.searchsorted(tr.positions, s, side="right")) - 1
                            if ir >= 0 and 0 <= s - int(tr.positions[ir]) <= self.params.max_utr5_nt:
                                utr5_dists.append(s - int(tr.positions[ir]))
                        else:
                            il = int(np.searchsorted(tr.positions, e - 1, side="left"))
                            if il < len(tr.positions) and 0 <= int(tr.positions[il]) - (e - 1) <= self.params.max_utr5_nt:
                                utr5_dists.append(int(tr.positions[il]) - (e - 1))
                if pas_by_chrom and chrom in pas_by_chrom:
                    tr = pas_by_chrom[chrom][0 if st == "+" else 1]
                    if len(tr.positions) > 0:
                        if st == "+":
                            il = int(np.searchsorted(tr.positions, e - 1, side="left"))
                            if il < len(tr.positions) and 0 <= int(tr.positions[il]) - (e - 1) <= self.params.max_utr3_nt:
                                utr3_dists.append(int(tr.positions[il]) - (e - 1))
                        else:
                            ir = int(np.searchsorted(tr.positions, s, side="right")) - 1
                            if ir >= 0 and 0 <= s - int(tr.positions[ir]) <= self.params.max_utr3_nt:
                                utr3_dists.append(s - int(tr.positions[ir]))

            # Intergenic hexamers (both strands symmetrized so IG background is strand-neutral)
            ig_mask_p = (~is_cds) & val_p
            if np.any(ig_mask_p):
                ig_hex += np.bincount(k6_p[ig_mask_p], minlength=4096)
            ig_mask_m = (~is_cds[::-1]) & val_m
            if np.any(ig_mask_m):
                ig_hex += np.bincount(k6_m[ig_mask_m], minlength=4096)

            # Also sample intergenic ATGs as negative Kozak examples (capped to keep balanced)
            if fit_kozak_and_length and len(neg_kozak) < max(5000, len(pos_kozak) * 3):
                # Vectorized ATG find in intergenic region on '+' strand
                if L > up + down + 3:
                    is_atg = (arr_p[:-2] == 0) & (arr_p[1:-1] == 3) & (arr_p[2:] == 2) & (~is_cds[:-2])
                    atg_pos = np.flatnonzero(is_atg)
                    if len(atg_pos) > 0:
                        step = max(1, len(atg_pos) // 200)
                        for p in atg_pos[::step]:
                            pi = int(p)
                            if pi >= up and pi + down <= L:
                                neg_kozak.append(arr_p[pi - up : pi + down])

        # Optionally impute bootstrap-excluded sense codons (e.g. TGA <- TGG on Iter 0 for Blastocrithidia)
        for src_cod, dst_cod in impute_bootstrap_codons:
            coding_hex = _impute_codon_hexamers(coding_hex, src_codon=src_cod, dst_codon=dst_cod)

        # Compute IMM log-probability tables
        for phase in range(3):
            self.coding_logp[phase] = _imm_logprobs_from_hexamers(coding_hex[phase], max_order=self.markov_order)
        self.intergenic_logp = _imm_logprobs_from_hexamers(ig_hex, max_order=self.markov_order)
        self.llr_table = self.coding_logp - self.intergenic_logp[np.newaxis, :]

        if fit_kozak_and_length:
            self.kozak.fit(pos_kozak, neg_kozak)
            self.cds_length_curve = EmpiricalCurve.fit_lengths(
                cds_lens, max_val=30_000, bin_size=30, smooth_sigma_bins=2.0
            )
            if len(utr5_dists) >= 50:
                self.utr5_curve = EmpiricalCurve.fit_lengths(
                    utr5_dists, max_val=self.params.max_utr5_nt, bin_size=15, smooth_sigma_bins=2.0
                )
            if len(utr3_dists) >= 50:
                self.utr3_curve = EmpiricalCurve.fit_lengths(
                    utr3_dists, max_val=self.params.max_utr3_nt, bin_size=30, smooth_sigma_bins=2.0
                )
            if self.learn_ptu_switch and (adj_same + adj_switch >= 20):
                p_sw = (adj_switch + 1.0) / (adj_same + adj_switch + 2.0)
                self.params.p_strand_switch = float(min(max(p_sw, 0.005), 0.25))

    def score_contig(self, arr_p: np.ndarray, arr_m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute (coding_llr [2,3,L], tis_scores [2,L]) for one contig."""
        L = len(arr_p)
        llr = np.zeros((2, 3, L), dtype=np.float32)
        idx = np.arange(L, dtype=np.int32)

        k6_p, val_p = compute_hexamer_indices(arr_p)
        for frame in range(3):
            phases = (idx - frame) % 3
            s = self.llr_table[phases, k6_p]
            s[~val_p] = 0.0
            llr[0, frame] = s

        k6_m, val_m = compute_hexamer_indices(arr_m)
        for frame in range(3):
            phases = (idx - frame) % 3
            s_rc = self.llr_table[phases, k6_m]
            s_rc[~val_m] = 0.0
            # Map rc index j back to forward index i = L - 1 - j
            llr[1, frame] = s_rc[::-1]

        tis = np.zeros((2, L), dtype=np.float32)
        if self.kozak.fitted and L > self.kozak.window_len:
            atg_p = np.flatnonzero((arr_p[:-2] == 0) & (arr_p[1:-1] == 3) & (arr_p[2:] == 2))
            if len(atg_p) > 0:
                vp, sc_p = self.kozak.score_contig_strand(arr_p, atg_p)
                tis[0, vp] = sc_p

            atg_m = np.flatnonzero((arr_m[:-2] == 0) & (arr_m[1:-1] == 3) & (arr_m[2:] == 2))
            if len(atg_m) > 0:
                vm, sc_m = self.kozak.score_contig_strand(arr_m, atg_m)
                tis[1, L - 1 - vm] = sc_m

        return llr, tis

    def predict(
        self,
        seqs: dict[str, str],
        slas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        pas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        encoded_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
    ) -> list[PredictedORF]:
        """Predict non-overlapping trypanosomatid ORFs across all contigs."""
        preds: list[PredictedORF] = []
        for chrom, seq in seqs.items():
            if len(seq) < self.params.min_orf_nt:
                continue
            if encoded_cache and chrom in encoded_cache:
                arr_p, arr_m = encoded_cache[chrom]
            else:
                arr_p = encode_dna(seq)
                arr_m = revcomp_encoded(arr_p)
            llr, tis = self.score_contig(arr_p, arr_m)
            slas_p, slas_m = slas_by_chrom.get(chrom, (None, None)) if slas_by_chrom else (None, None)
            pas_p, pas_m = pas_by_chrom.get(chrom, (None, None)) if pas_by_chrom else (None, None)
            preds.extend(
                decode_contig_viterbi(
                    chrom=chrom,
                    seq=seq,
                    coding_llr=llr,
                    params=self.params,
                    tis_scores=tis,
                    length_logp_fn=self.cds_length_curve if self.cds_length_curve.fitted else None,
                    slas_plus=slas_p,
                    slas_minus=slas_m,
                    pas_plus=pas_p,
                    pas_minus=pas_m,
                    utr5_logp_fn=self.utr5_curve if self.utr5_curve.fitted else None,
                    utr3_logp_fn=self.utr3_curve if self.utr3_curve.fitted else None,
                    arr_p=arr_p,
                    arr_m=arr_m,
                )
            )
        return preds

    @staticmethod
    def _build_seed_orfs(
        seqs: dict[str, str],
        encoded_cache: dict[str, tuple[np.ndarray, np.ndarray]],
        min_seed_nt: int = 450,
        slas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        pas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        min_site_usage: float = 5.0,
        start_codons: frozenset[str] = STANDARD_STARTS,
        stop_codons: frozenset[str] = STANDARD_STOPS,
    ) -> list[tuple[str, int, int, str]]:
        """Generate high-confidence seed ORFs, refined with slapquant SLAS/PAS if available."""
        seeds: list[tuple[str, int, int, str]] = []
        for chrom, seq in seqs.items():
            if len(seq) < min_seed_nt:
                continue
            arr_p, arr_m = encoded_cache[chrom]
            starts, ends, strands, _ = enumerate_candidate_orfs_arrays(
                arr_p,
                arr_m=arr_m,
                min_orf_nt=min_seed_nt,
                start_codons=start_codons,
                stop_codons=stop_codons,
            )
            if len(starts) == 0:
                continue
            # Keep only the longest ORF per stop codon initially
            by_stop: dict[tuple[int, int], tuple[int, int, int]] = {}
            for a, b, s in zip(starts.tolist(), ends.tolist(), strands.tolist()):
                sk = (b if s == 0 else a, s)
                prev = by_stop.get(sk)
                if prev is None or (b - a) > (prev[1] - prev[0]):
                    by_stop[sk] = (a, b, s)

            # Fast O(L) greedy non-overlapping selection via boolean occupancy mask
            longest_list = sorted(by_stop.values(), key=lambda x: x[1] - x[0], reverse=True)
            occupied = np.zeros(len(seq), dtype=np.bool_)
            chosen: list[tuple[int, int, int]] = []
            for a, b, s in longest_list:
                if np.any(occupied[a:b]):
                    continue
                occupied[a:b] = True
                chosen.append((a, b, s))

            slas_tracks = slas_by_chrom.get(chrom) if slas_by_chrom else None
            pas_tracks = pas_by_chrom.get(chrom) if pas_by_chrom else None

            for a, b, s in chosen:
                st = "+" if s == 0 else "-"
                if slas_tracks is None and pas_tracks is None:
                    seeds.append((chrom, a, b, st))
                    continue

                # Refine seed with slapquant:
                # 1. If a strong internal PAS exists inside the ORF, drop it (likely chimeric/false).
                if pas_tracks is not None:
                    pt = pas_tracks[s]
                    if len(pt.positions) > 0:
                        i0 = int(np.searchsorted(pt.positions, a + 15, side="left"))
                        i1 = int(np.searchsorted(pt.positions, b - 15, side="left"))
                        if i1 > i0 and float(np.max(pt.raw_usage[i0:i1])) >= min_site_usage:
                            continue

                # 2. Adjust 5' start to the first in-frame ATG downstream of the strongest SLAS
                #    in [upstream_window, 5'-half of ORF]; drop if a strong SLAS sits deep inside.
                adj_a, adj_b = a, b
                if slas_tracks is not None:
                    st_tr = slas_tracks[s]
                    if len(st_tr.positions) > 0:
                        # Check for strong internal SLAS in the 3' 70% of ORF -> drop
                        if s == 0:
                            deep_lo = a + int(0.35 * (b - a))
                            i0 = int(np.searchsorted(st_tr.positions, deep_lo, side="left"))
                            i1 = int(np.searchsorted(st_tr.positions, b - 15, side="left"))
                            if i1 > i0 and float(np.max(st_tr.raw_usage[i0:i1])) >= min_site_usage:
                                continue
                            # Look for strongest SLAS in [a - 800, deep_lo)
                            w0 = int(np.searchsorted(st_tr.positions, max(0, a - 800), side="left"))
                            w1 = int(np.searchsorted(st_tr.positions, deep_lo, side="left"))
                            if w1 > w0:
                                sub_u = st_tr.raw_usage[w0:w1]
                                best_k = w0 + int(np.argmax(sub_u))
                                if float(st_tr.raw_usage[best_k]) >= min_site_usage:
                                    slas_pos = int(st_tr.positions[best_k])
                                    # Find first in-frame ATG >= slas_pos inside [a, b)
                                    # (or up to a if slas_pos <= a, in which case keep first ATG >= slas_pos)
                                    frame = a % 3
                                    scan_start = max(a, slas_pos + ((frame - slas_pos) % 3))
                                    found = None
                                    for p in range(scan_start, b - 90, 3):
                                        if seq[p : p + 3] in start_codons:
                                            found = p
                                            break
                                    if found is not None:
                                        adj_a = found
                        else:
                            deep_hi = b - int(0.35 * (b - a))
                            i0 = int(np.searchsorted(st_tr.positions, a + 15, side="left"))
                            i1 = int(np.searchsorted(st_tr.positions, deep_hi, side="left"))
                            if i1 > i0 and float(np.max(st_tr.raw_usage[i0:i1])) >= min_site_usage:
                                continue
                            w0 = int(np.searchsorted(st_tr.positions, deep_hi, side="left"))
                            w1 = int(np.searchsorted(st_tr.positions, min(len(seq), b + 800), side="left"))
                            if w1 > w0:
                                sub_u = st_tr.raw_usage[w0:w1]
                                best_k = w0 + int(np.argmax(sub_u))
                                if float(st_tr.raw_usage[best_k]) >= min_site_usage:
                                    slas_pos = int(st_tr.positions[best_k])
                                    rc_starts = frozenset(revcomp(c) for c in start_codons)
                                    # Minus strand start codon ends at e (exclusive), with (b - e) % 3 == 0
                                    # Need e - 1 <= slas_pos -> e <= slas_pos + 1
                                    max_e = min(b, slas_pos + 1)
                                    max_e -= (b - max_e) % 3
                                    found_e = None
                                    for e_cand in range(max_e, a + 90, -3):
                                        if seq[e_cand - 3 : e_cand] in rc_starts:
                                            found_e = e_cand
                                            break
                                    if found_e is not None:
                                        adj_b = found_e

                if adj_b - adj_a >= 240:
                    seeds.append((chrom, adj_a, adj_b, st))
        return seeds

    def calibrate_gene_penalty(
        self,
        seqs: dict[str, str],
        base_preds: list[PredictedORF],
        encoded_cache: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
        *,
        target_delta_per_mb_ig: float = 20.0,
        gp_min: float = 14.0,
        gp_max: float | None = None,
        sample_bp: int = 15_000_000,
        min_genome_bp: int = 250_000,
    ) -> float:
        """Calibrate `gene_penalty` automatically from the target genome's intergenic ORF score tail.

        Starting from the conservative `gp_max` core gene set (`base_preds`), relaxes `gene_penalty`
        in 1-nat steps down to `gp_min` while the incremental density of uncalled intergenic ORFs
        (deduplicated by stop codon) stays <= `target_delta_per_mb_ig` per Mb of intergenic DNA.
        """
        cur_gp = float(self.params.gene_penalty)
        hi_gp = cur_gp if gp_max is None else float(gp_max)
        if hi_gp <= gp_min:
            return cur_gp
        total_bp = sum(len(s) for s in seqs.values())
        if total_bp < min_genome_bp:
            return cur_gp

        preds_by_c: dict[str, list[PredictedORF]] = {}
        for p in base_preds:
            preds_by_c.setdefault(p.chrom, []).append(p)

        sample_chroms: list[str] = []
        tot = 0
        for c, s in sorted(seqs.items(), key=lambda x: -len(x[1])):
            if len(s) < max(1000, self.params.min_orf_nt):
                continue
            sample_chroms.append(c)
            tot += len(s)
            if tot >= sample_bp:
                break
        if not sample_chroms:
            return cur_gp

        ig_bp = 0
        ig_scores: list[float] = []
        l_fitted = self.cds_length_curve.fitted
        l_probs = self.cds_length_curve.log_probs
        l_bin = self.cds_length_curve.bin_size
        l_max_idx = len(l_probs) - 1

        for c in sample_chroms:
            seq = seqs[c]
            L = len(seq)
            if encoded_cache is not None and c in encoded_cache:
                ap, am = encoded_cache[c]
            else:
                ap = encode_dna(seq)
                am = revcomp_encoded(ap)
            llr, tis = self.score_contig(ap, am)
            pref = np.zeros((2, 3, L + 1), dtype=np.float64)
            np.cumsum(llr, axis=2, out=pref[:, :, 1:])

            occ = np.zeros(L, dtype=np.bool_)
            for p in preds_by_c.get(c, ()):
                occ[p.start : p.end] = True
            ig_bp += int(np.sum(~occ))

            if self.params.soft_stop_codons:
                s_arr, e_arr, st_arr, _ = enumerate_soft_stop_orfs_arrays(
                    ap,
                    llr,
                    arr_m=am,
                    tis_scores=tis,
                    params=self.params,
                )
            else:
                s_arr, e_arr, st_arr, _ = enumerate_candidate_orfs_arrays(
                    ap,
                    arr_m=am,
                    min_orf_nt=self.params.min_orf_nt,
                    max_orf_nt=self.params.max_orf_nt,
                    start_codons=self.params.start_codons,
                    stop_codons=self.params.stop_codons,
                )
            if len(s_arr) == 0:
                continue
            mid = (s_arr + e_arr) >> 1
            in_ig = (~occ[s_arr]) & (~occ[e_arr - 1]) & (~occ[mid])
            if not np.any(in_ig):
                continue
            sa, ea, sta = s_arr[in_ig], e_arr[in_ig], st_arr[in_ig]
            frames = np.where(sta == 0, sa % 3, (L - ea) % 3)
            c_sc = pref[sta, frames, ea] - pref[sta, frames, sa]
            tis_idx = np.where(sta == 0, sa, ea - 1)
            t_sc = self.params.w_tis * tis[sta, tis_idx]
            if l_fitted and self.params.w_len != 0.0:
                lens = ea - sa
                l_sc = self.params.w_len * l_probs[np.clip(lens // l_bin, 0, l_max_idx)]
            else:
                l_sc = 0.0
            raw_sc = c_sc + t_sc + l_sc
            keep = raw_sc >= (gp_min - 2.0)
            if not np.any(keep):
                continue
            sk_arr = (sta[keep].astype(np.int64) << 32) | np.where(
                sta[keep] == 0, ea[keep], sa[keep]
            ).astype(np.int64)
            best: dict[int, float] = {}
            for sk, sc in zip(sk_arr.tolist(), raw_sc[keep].tolist()):
                if sk not in best or sc > best[sk]:
                    best[sk] = sc
            ig_scores.extend(best.values())

        ig_mb = max(ig_bp / 1e6, 0.1)
        arr = np.array(ig_scores, dtype=np.float64)
        chosen = hi_gp
        for th in np.arange(gp_min, hi_gp + 0.5, 1.0):
            if float(np.sum(arr >= th)) / ig_mb <= target_delta_per_mb_ig:
                chosen = float(th)
                break
        return chosen

    def fit_iterative(
        self,
        seqs: dict[str, str],
        slas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        pas_by_chrom: dict[str, tuple[SiteTrack, SiteTrack]] | None = None,
        max_iter: int = 4,
        min_seed_nt: int = 450,
        adaptive_gene_penalty: bool = True,
        redecode_after_calibration: bool = True,
        verbose: bool = True,
    ) -> list[PredictedORF]:
        """Run the full self-training loop: seed -> refine -> train -> decode -> iterate."""
        encoded_cache = {
            c: (arr_p := encode_dna(s), revcomp_encoded(arr_p))
            for c, s in seqs.items()
            if len(s) >= self.params.min_orf_nt
        }

        has_slap = slas_by_chrom is not None or pas_by_chrom is not None
        is_soft_stop = bool(self.params.soft_stop_codons)
        no_hard_stops = len(self.params.stop_codons) == 0
        seed_stops = BLASTOCRITHIDIA_BOOTSTRAP_STOPS if (is_soft_stop and no_hard_stops) else self.params.stop_codons
        seed_min_nt = min(min_seed_nt, 360) if (is_soft_stop and no_hard_stops) else min_seed_nt

        seeds = self._build_seed_orfs(
            seqs,
            encoded_cache=encoded_cache,
            min_seed_nt=seed_min_nt,
            slas_by_chrom=slas_by_chrom,
            pas_by_chrom=pas_by_chrom,
            start_codons=self.params.start_codons,
            stop_codons=seed_stops,
        )
        if verbose:
            mode_tag = "soft-stop bootstrap" if (is_soft_stop and no_hard_stops) else "standard"
            print(
                f"[Iter 0] Seed ORFs: {len(seeds):,} (slapquant={'yes' if has_slap else 'no'}, {mode_tag})",
                flush=True,
            )

        # Iteration 0 training:
        # - Without slapquant (or during soft-stop bootstrap on truncated fragments), avoid fitting Kozak/length on seeds!
        # - When bootstrapping all-stop-reassigned genomes (Blastocrithidia) from TGA-delimited seeds,
        #   impute TGA hexamer counts from TGG so Iteration 1 can read through internal TGA (Trp) codons.
        bootstrap_impute = (("TGG", "TGA"),) if (is_soft_stop and no_hard_stops) else ()
        self._fit_from_orfs(
            encoded_cache,
            seeds,
            slas_by_chrom=slas_by_chrom,
            pas_by_chrom=pas_by_chrom,
            fit_kozak_and_length=(has_slap and not (is_soft_stop and no_hard_stops)),
            impute_bootstrap_codons=bootstrap_impute,
        )

        prev_set: set[tuple[str, int, int, str]] = set(seeds)
        preds: list[PredictedORF] = []

        for it in range(1, max_iter + 1):
            preds = self.predict(
                seqs,
                slas_by_chrom=slas_by_chrom,
                pas_by_chrom=pas_by_chrom,
                encoded_cache=encoded_cache,
            )
            cur_tuples = [(p.chrom, p.start, p.end, p.strand) for p in preds]
            cur_set = set(cur_tuples)
            union = len(cur_set | prev_set)
            delta = 1.0 - (len(cur_set & prev_set) / union) if union else 0.0
            if verbose:
                print(
                    f"[Iter {it}] Predicted ORFs: {len(preds):,} | Jaccard delta: {delta:.4f} "
                    f"| p_switch={self.params.p_strand_switch:.4f}",
                    flush=True,
                )
            self.trained_iterations = it
            if it < max_iter and delta >= 0.005:
                # Use higher-confidence subset for retraining (score > 10)
                train_orfs = [
                    (p.chrom, p.start, p.end, p.strand)
                    for p in preds
                    if p.score > 10.0
                ]
                if len(train_orfs) < 200:
                    train_orfs = cur_tuples
                self._fit_from_orfs(
                    encoded_cache,
                    train_orfs,
                    slas_by_chrom=slas_by_chrom,
                    pas_by_chrom=pas_by_chrom,
                    fit_kozak_and_length=True,
                )
            else:
                break
            prev_set = cur_set

        if adaptive_gene_penalty:
            old_gp = float(self.params.gene_penalty)
            cal_gp = self.calibrate_gene_penalty(seqs, preds, encoded_cache=encoded_cache)
            self.params.gene_penalty = cal_gp
            if verbose:
                print(
                    f"[Calibrate] Adaptive gene_penalty: {old_gp:.1f} -> {cal_gp:.1f}",
                    flush=True,
                )
            if redecode_after_calibration and cal_gp != old_gp:
                preds = self.predict(
                    seqs,
                    slas_by_chrom=slas_by_chrom,
                    pas_by_chrom=pas_by_chrom,
                    encoded_cache=encoded_cache,
                )

        return preds
