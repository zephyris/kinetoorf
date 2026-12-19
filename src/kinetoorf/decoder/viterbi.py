"""Shared trypanosomatid sparse-ORF Viterbi & Forward-Backward posterior decoder.

Supports:
  - Sticky PTU strand persistence (IG+ / IG-)
  - Local-dominance filtered slapquant SLAS/PAS penalties + UTR distance priors
  - Ribosome-scanning first-ATG-after-SLAS bonus
  - Exact Forward-Backward gene posterior P(ORF) and per-gene 5'->3' start-codon
    posterior / cumulative probability distributions (CDF)
  - Optional Numba JIT acceleration for 1D DP (with automatic pure-Python fallback)
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

try:
    from numba import njit
    _HAS_NUMBA = True
except Exception:  # pragma: no cover
    _HAS_NUMBA = False

    def njit(*args, **kwargs):  # type: ignore[misc]
        def deco(fn):
            return fn
        return deco


STANDARD_STARTS = frozenset({"ATG"})
STANDARD_STOPS = frozenset({"TAA", "TAG", "TGA"})

_COMP = str.maketrans("ACGTNacgtn", "TGCANtgcan")

_BASE_LUT = np.full(256, 4, dtype=np.uint8)
for _ch, _val in [
    (ord("A"), 0), (ord("a"), 0),
    (ord("C"), 1), (ord("c"), 1),
    (ord("G"), 2), (ord("g"), 2),
    (ord("T"), 3), (ord("t"), 3),
]:
    _BASE_LUT[_ch] = _val

_RC_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def revcomp(seq: str) -> str:
    return seq.translate(_COMP)[::-1]


def encode_dna_u8(seq: str) -> np.ndarray:
    buf = np.frombuffer(seq.encode("ascii", errors="replace"), dtype=np.uint8)
    return _BASE_LUT[buf]


def _build_codon_lut(codons: frozenset[str]) -> np.ndarray:
    lut = np.zeros(64, dtype=np.bool_)
    m = {"A": 0, "C": 1, "G": 2, "T": 3}
    for c in codons:
        cu = c.upper()
        if len(cu) == 3 and all(ch in m for ch in cu):
            lut[m[cu[0]] * 16 + m[cu[1]] * 4 + m[cu[2]]] = True
    return lut


@dataclass
class SiteTrack:
    """Sorted 0-based positions and usage weights for one strand of a contig."""

    positions: np.ndarray  # int32, sorted ascending
    weights: np.ndarray  # float32, calibrated weight
    raw_usage: np.ndarray  # float32, raw read count / usage

    @classmethod
    def empty(cls) -> "SiteTrack":
        return cls(
            positions=np.empty(0, dtype=np.int32),
            weights=np.empty(0, dtype=np.float32),
            raw_usage=np.empty(0, dtype=np.float32),
        )

    @classmethod
    def from_pairs(
        cls,
        pairs: list[tuple[int, float]],
        filter_dominant: bool = True,
        dom_window: int = 800,
        min_usage: float = 8.0,
        min_rel_dominance: float = 0.25,
    ) -> "SiteTrack":
        if not pairs:
            return cls.empty()
        pairs_sorted = sorted(pairs, key=lambda x: x[0])
        pos = np.array([p for p, _ in pairs_sorted], dtype=np.int32)
        usage = np.array([u for _, u in pairs_sorted], dtype=np.float32)

        if filter_dominant and len(pos) > 0:
            eff_min = min(min_usage, max(3.0, float(np.median(usage))))
            l_idx = np.searchsorted(pos, pos - dom_window, side="left")
            r_idx = np.searchsorted(pos, pos + dom_window, side="right")
            keep = np.zeros(len(pos), dtype=np.bool_)
            rel = np.zeros(len(pos), dtype=np.float32)
            for i in range(len(pos)):
                if usage[i] < eff_min:
                    continue
                umax = float(np.max(usage[l_idx[i] : r_idx[i]]))
                r = float(usage[i]) / max(umax, 1e-6)
                if r >= min_rel_dominance:
                    keep[i] = True
                    rel[i] = r
            pos = pos[keep]
            usage = usage[keep]
            rel = rel[keep]
            weights = (rel * np.minimum(np.log1p(np.maximum(usage, 0.0)), 6.0)).astype(np.float32)
        else:
            weights = np.minimum(np.log1p(np.maximum(usage, 0.0)), 6.0).astype(np.float32)
        return cls(positions=pos, weights=weights, raw_usage=usage)


@dataclass
class DecoderParams:
    """Hyperparameters for the trypanosomatid sparse-ORF Viterbi / posterior decoder."""

    min_orf_nt: int = 90
    max_orf_nt: int = 60_000
    max_overlap_nt: int = 0
    gene_penalty: float = 18.0
    min_llr_per_bp: float = -1e9  # optional coding-LLR/bp quality floor
    p_strand_switch: float = 0.03
    w_tis: float = 1.0
    w_len: float = 1.0
    # slapquant evidence terms
    alpha_internal_slas: float = 5.0
    alpha_internal_pas: float = 3.0
    internal_margin_nt: int = 9
    w_utr5: float = 1.0
    w_utr3: float = 0.5
    beta_skip_atg_after_slas: float = 10.0  # penalty for skipping an in-frame ATG downstream of dominant SLAS
    max_utr5_nt: int = 1500
    max_utr3_nt: int = 3000
    # Posterior / CDF decoding options
    compute_posteriors: bool = False
    posterior_temp: float = 1.0  # temperature multiplier tau for Forward-Backward log-scores
    start_codons: frozenset[str] = field(default_factory=lambda: STANDARD_STARTS)
    stop_codons: frozenset[str] = field(default_factory=lambda: STANDARD_STOPS)


@dataclass(slots=True)
class StartAlternative:
    """One candidate start codon in a gene's 5'->3' start-codon probability distribution."""

    start_pos: int  # 0-based genomic start coordinate (5'-most base of start codon: a for '+', b-1 for '-')
    orf_start: int  # 0-based inclusive forward start of [orf_start, orf_end)
    orf_end: int  # 0-based exclusive forward end
    prob: float  # P(this start | gene exists at this stop codon)
    cdf: float  # Cumulative probability from 5'->3' up to and including this start
    score: float  # Raw candidate log-score


@dataclass(slots=True)
class PredictedORF:
    """Decoded non-overlapping ORF prediction with optional exact posteriors."""

    chrom: str
    start: int  # 0-based inclusive
    end: int  # 0-based exclusive (includes stop codon)
    strand: str  # '+' or '-'
    score: float
    coding_score: float
    tis_score: float
    len_score: float
    evidence_score: float
    nearest_slas: int | None = None
    nearest_pas: int | None = None
    gene_posterior: float | None = None  # P(any ORF ending at this stop exists in global parse)
    start_posterior: float | None = None  # P(chosen start | gene exists at this stop)
    start_alternatives: list[StartAlternative] = field(default_factory=list)


def enumerate_candidate_orfs_arrays(
    arr_p: np.ndarray,
    arr_m: np.ndarray | None = None,
    min_orf_nt: int = 90,
    max_orf_nt: int = 60_000,
    start_codons: frozenset[str] = STANDARD_STARTS,
    stop_codons: frozenset[str] = STANDARD_STOPS,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized enumeration of all stop-free [start, end) ORFs on both strands."""
    n = len(arr_p)
    if n < min_orf_nt:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
        )
    if arr_m is None:
        arr_m = _RC_LUT[arr_p[::-1]]

    start_lut = _build_codon_lut(start_codons)
    stop_lut = _build_codon_lut(stop_codons)

    all_s: list[np.ndarray] = []
    all_e: list[np.ndarray] = []
    all_st: list[np.ndarray] = []
    all_prev: list[np.ndarray] = []

    for strand_idx, arr in ((0, arr_p), (1, arr_m)):
        a0, a1, a2 = arr[:-2], arr[1:-1], arr[2:]
        valid = (a0 < 4) & (a1 < 4) & (a2 < 4)
        cidx = np.where(
            valid,
            (a0.astype(np.int32) << 4) | (a1.astype(np.int32) << 2) | a2.astype(np.int32),
            0,
        )
        is_start = valid & start_lut[cidx]
        is_stop = valid & stop_lut[cidx]

        for frame in range(3):
            st_pos = (np.flatnonzero(is_start[frame::3]) * 3 + frame).astype(np.int32)
            sp_pos = (np.flatnonzero(is_stop[frame::3]) * 3 + frame).astype(np.int32)
            if len(st_pos) == 0 or len(sp_pos) == 0:
                continue
            idx = np.searchsorted(sp_pos, st_pos, side="right")
            has_stop = idx < len(sp_pos)
            if not np.any(has_stop):
                continue
            s_all = st_pos[has_stop]
            e_all = sp_pos[idx[has_stop]] + 3
            prev_s = np.full(len(s_all), -1, dtype=np.int32)
            if len(s_all) > 1:
                same_stop = e_all[1:] == e_all[:-1]
                prev_s[1:] = np.where(same_stop, s_all[:-1], -1)

            lengths = e_all - s_all
            len_ok = (lengths >= min_orf_nt) & (lengths <= max_orf_nt)
            if not np.any(len_ok):
                continue
            s_ok = s_all[len_ok]
            e_ok = e_all[len_ok]
            p_ok = prev_s[len_ok]
            if strand_idx == 0:
                all_s.append(s_ok)
                all_e.append(e_ok)
                all_prev.append(p_ok)
            else:
                all_s.append((n - e_ok).astype(np.int32))
                all_e.append((n - s_ok).astype(np.int32))
                all_prev.append(np.where(p_ok >= 0, n - p_ok, -1).astype(np.int32))
            all_st.append(np.full(len(s_ok), strand_idx, dtype=np.uint8))

    if not all_s:
        return (
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.int32),
            np.empty(0, dtype=np.uint8),
            np.empty(0, dtype=np.int32),
        )
    return (
        np.concatenate(all_s),
        np.concatenate(all_e),
        np.concatenate(all_st),
        np.concatenate(all_prev),
    )


def enumerate_candidate_orfs(
    seq: str,
    min_orf_nt: int = 90,
    max_orf_nt: int = 60_000,
    start_codons: frozenset[str] = STANDARD_STARTS,
    stop_codons: frozenset[str] = STANDARD_STOPS,
) -> list[tuple[int, int, int]]:
    arr_p = encode_dna_u8(seq)
    s, e, st, _ = enumerate_candidate_orfs_arrays(
        arr_p,
        min_orf_nt=min_orf_nt,
        max_orf_nt=max_orf_nt,
        start_codons=start_codons,
        stop_codons=stop_codons,
    )
    return list(zip(s.tolist(), e.tolist(), st.tolist()))


def _prefix_sum_sites(track: SiteTrack) -> tuple[np.ndarray, np.ndarray]:
    if len(track.positions) == 0:
        return track.positions, np.zeros(1, dtype=np.float64)
    cs = np.empty(len(track.weights) + 1, dtype=np.float64)
    cs[0] = 0.0
    np.cumsum(track.weights, out=cs[1:])
    return track.positions, cs


def _eval_curve_array(curve_fn: Callable[[int], float] | Any, vals: np.ndarray) -> np.ndarray:
    if curve_fn is None:
        return np.zeros(len(vals), dtype=np.float64)
    if hasattr(curve_fn, "log_probs") and hasattr(curve_fn, "bin_size"):
        if not getattr(curve_fn, "fitted", True):
            return np.zeros(len(vals), dtype=np.float64)
        lp = curve_fn.log_probs
        bins = np.clip(vals // curve_fn.bin_size, 0, len(lp) - 1)
        return lp[bins].astype(np.float64)
    return np.array([float(curve_fn(int(v))) for v in vals], dtype=np.float64)


@njit(cache=True)
def _logaddexp2(a: float, b: float) -> float:
    if a == -np.inf:
        return b
    if b == -np.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


@njit(cache=True)
def _logaddexp3(a: float, b: float, c: float) -> float:
    return _logaddexp2(_logaddexp2(a, b), c)


@njit(cache=True)
def _viterbi_dp_numba(
    s_arr: np.ndarray,
    e_arr: np.ndarray,
    st_arr: np.ndarray,
    tot_arr: np.ndarray,
    max_ov: int,
    log_same: float,
    log_switch: float,
) -> np.ndarray:
    """1D sparse-ORF Viterbi DP over candidates sorted by (end, start). Returns chosen indices."""
    m = len(s_arr)
    best0 = np.zeros(m + 1, dtype=np.float64)
    best1 = np.zeros(m + 1, dtype=np.float64)
    ch0 = np.full(m + 1, -1, dtype=np.int32)
    ch1 = np.full(m + 1, -1, dtype=np.int32)
    cand_prev = np.full(m, -1, dtype=np.int32)

    for i in range(m):
        # Binary search for rightmost k < i with e_arr[k] <= s_arr[i] + max_ov
        target = s_arr[i] + max_ov
        lo = 0
        hi = i
        while lo < hi:
            mid = (lo + hi) >> 1
            if e_arr[mid] <= target:
                lo = mid + 1
            else:
                hi = mid
        j = lo

        s = st_arr[i]
        sc = tot_arr[i]
        opt_first = sc
        if s == 0:
            opt_same = (best0[j] + log_same + sc) if ch0[j] != -1 else -1e300
            opt_switch = (best1[j] + log_switch + sc) if ch1[j] != -1 else -1e300
            if opt_same >= opt_switch and opt_same >= opt_first:
                cur_val = opt_same
                cand_prev[i] = ch0[j]
            elif opt_switch >= opt_first:
                cur_val = opt_switch
                cand_prev[i] = ch1[j]
            else:
                cur_val = opt_first
                cand_prev[i] = -1
            b0 = best0[i]
            c0 = ch0[i]
            if cur_val > b0:
                b0 = cur_val
                c0 = i
            best0[i + 1] = b0
            ch0[i + 1] = c0
            best1[i + 1] = best1[i]
            ch1[i + 1] = ch1[i]
        else:
            opt_same = (best1[j] + log_same + sc) if ch1[j] != -1 else -1e300
            opt_switch = (best0[j] + log_switch + sc) if ch0[j] != -1 else -1e300
            if opt_same >= opt_switch and opt_same >= opt_first:
                cur_val = opt_same
                cand_prev[i] = ch1[j]
            elif opt_switch >= opt_first:
                cur_val = opt_switch
                cand_prev[i] = ch0[j]
            else:
                cur_val = opt_first
                cand_prev[i] = -1
            b1 = best1[i]
            c1 = ch1[i]
            if cur_val > b1:
                b1 = cur_val
                c1 = i
            best1[i + 1] = b1
            ch1[i + 1] = c1
            best0[i + 1] = best0[i]
            ch0[i + 1] = ch0[i]

    idx = ch0[m] if best0[m] >= best1[m] else ch1[m]
    # Backtrack into temporary array then reverse
    out = np.empty(m, dtype=np.int32)
    cnt = 0
    while idx != -1:
        out[cnt] = idx
        cnt += 1
        idx = cand_prev[idx]
    res = np.empty(cnt, dtype=np.int32)
    for k in range(cnt):
        res[k] = out[cnt - 1 - k]
    return res


@njit(cache=True)
def _forward_backward_posteriors_numba(
    s_arr: np.ndarray,
    e_arr: np.ndarray,
    st_arr: np.ndarray,
    tot_arr: np.ndarray,
    start_order: np.ndarray,  # permutation sorting candidates ascending by start
    max_ov: int,
    log_same: float,
    log_switch: float,
    tau: float,
) -> np.ndarray:
    """Exact Forward-Backward marginal posterior P(candidate i in parse) on 1D sparse-ORF DAG.

    Candidates are indexed in `end`-sorted order (0..m-1).
    `start_order` lists those same candidate indices sorted ascending by s_arr[idx].
    """
    m = len(s_arr)
    neg_inf = -np.inf

    # 1. Forward pass (over end-sorted order 0..m-1)
    # fwd0[k] = log-sum-exp of all non-empty parses using candidates in 0..k-1 ending in strand 0
    # fwd1[k] = log-sum-exp of all non-empty parses using candidates in 0..k-1 ending in strand 1
    fwd0 = np.full(m + 1, neg_inf, dtype=np.float64)
    fwd1 = np.full(m + 1, neg_inf, dtype=np.float64)
    in_log = np.empty(m, dtype=np.float64)

    for i in range(m):
        target = s_arr[i] + max_ov
        lo = 0
        hi = i
        while lo < hi:
            mid = (lo + hi) >> 1
            if e_arr[mid] <= target:
                lo = mid + 1
            else:
                hi = mid
        j = lo

        s = st_arr[i]
        if s == 0:
            v_same = fwd0[j] + log_same if fwd0[j] > neg_inf else neg_inf
            v_sw = fwd1[j] + log_switch if fwd1[j] > neg_inf else neg_inf
        else:
            v_same = fwd1[j] + log_same if fwd1[j] > neg_inf else neg_inf
            v_sw = fwd0[j] + log_switch if fwd0[j] > neg_inf else neg_inf

        # 0.0 represents starting a new parse with candidate i as the first gene
        il = _logaddexp3(0.0, v_same, v_sw)
        in_log[i] = il
        cand_w = il + tau * tot_arr[i]

        if s == 0:
            fwd0[i + 1] = _logaddexp2(fwd0[i], cand_w)
            fwd1[i + 1] = fwd1[i]
        else:
            fwd0[i + 1] = fwd0[i]
            fwd1[i + 1] = _logaddexp2(fwd1[i], cand_w)

    log_z = _logaddexp3(0.0, fwd0[m], fwd1[m])

    # 2. Backward pass (over start-sorted order, descending k = m-1 .. 0)
    # s_sorted[k] = s_arr[start_order[k]]
    s_sorted = np.empty(m, dtype=np.int32)
    for k in range(m):
        s_sorted[k] = s_arr[start_order[k]]

    # bwd0[k] = log-sum-exp of all non-empty suffix parses starting in start_order[k..m-1]
    #           whose FIRST gene has strand 0 (excluding the transition from the previous gene)
    # bwd1[k] = same for FIRST gene having strand 1
    bwd0 = np.full(m + 1, neg_inf, dtype=np.float64)
    bwd1 = np.full(m + 1, neg_inf, dtype=np.float64)
    out_log = np.empty(m, dtype=np.float64)

    for k in range(m - 1, -1, -1):
        i = start_order[k]
        # Find leftmost r > k with s_sorted[r] >= e_arr[i] - max_ov
        target = e_arr[i] - max_ov
        lo = k + 1
        hi = m
        while lo < hi:
            mid = (lo + hi) >> 1
            if s_sorted[mid] < target:
                lo = mid + 1
            else:
                hi = mid
        r = lo

        s = st_arr[i]
        if s == 0:
            v_same = bwd0[r] + log_same if bwd0[r] > neg_inf else neg_inf
            v_sw = bwd1[r] + log_switch if bwd1[r] > neg_inf else neg_inf
        else:
            v_same = bwd1[r] + log_same if bwd1[r] > neg_inf else neg_inf
            v_sw = bwd0[r] + log_switch if bwd0[r] > neg_inf else neg_inf

        # 0.0 represents ending the parse right after candidate i
        ol = _logaddexp3(0.0, v_same, v_sw)
        out_log[i] = ol
        cand_bw = tau * tot_arr[i] + ol

        if s == 0:
            bwd0[k] = _logaddexp2(bwd0[k + 1], cand_bw)
            bwd1[k] = bwd1[k + 1]
        else:
            bwd0[k] = bwd0[k + 1]
            bwd1[k] = _logaddexp2(bwd1[k + 1], cand_bw)

    post = np.empty(m, dtype=np.float64)
    for i in range(m):
        lp = in_log[i] + tau * tot_arr[i] + out_log[i] - log_z
        if lp >= 0.0:
            post[i] = 1.0
        elif lp < -700.0:
            post[i] = 0.0
        else:
            post[i] = math.exp(lp)
    return post


def decode_contig_viterbi(
    chrom: str,
    seq: str,
    coding_llr: np.ndarray,
    params: DecoderParams | None = None,
    tis_scores: np.ndarray | None = None,
    length_logp_fn: Callable[[int], float] | None = None,
    slas_plus: SiteTrack | None = None,
    slas_minus: SiteTrack | None = None,
    pas_plus: SiteTrack | None = None,
    pas_minus: SiteTrack | None = None,
    utr5_logp_fn: Callable[[int], float] | None = None,
    utr3_logp_fn: Callable[[int], float] | None = None,
    arr_p: np.ndarray | None = None,
    arr_m: np.ndarray | None = None,
) -> list[PredictedORF]:
    """Decode globally optimal non-overlapping ORFs (+ optional exact Forward-Backward posteriors)."""
    if params is None:
        params = DecoderParams()
    L = len(seq)
    if L < params.min_orf_nt:
        return []

    if arr_p is None:
        arr_p = encode_dna_u8(seq)
    if arr_m is None:
        arr_m = _RC_LUT[arr_p[::-1]]

    starts, ends, strands, prev_up = enumerate_candidate_orfs_arrays(
        arr_p,
        arr_m=arr_m,
        min_orf_nt=params.min_orf_nt,
        max_orf_nt=params.max_orf_nt,
        start_codons=params.start_codons,
        stop_codons=params.stop_codons,
    )
    m_all = len(starts)
    if m_all == 0:
        return []

    # 1. Prefix sums of coding LLR: shape (2, 3, L+1)
    prefix = np.zeros((2, 3, L + 1), dtype=np.float64)
    np.cumsum(coding_llr, axis=2, out=prefix[:, :, 1:])

    frames = np.where(strands == 0, starts % 3, (L - ends) % 3)
    c_scores = prefix[strands, frames, ends] - prefix[strands, frames, starts]

    # 2. TIS / Kozak scores
    if tis_scores is not None:
        tis_idx = np.where(strands == 0, starts, ends - 1)
        t_scores = tis_scores[strands, tis_idx].astype(np.float64)
    else:
        t_scores = np.zeros(m_all, dtype=np.float64)

    # 3. Length prior scores
    lengths = ends - starts
    l_scores = _eval_curve_array(length_logp_fn, lengths)

    # 4. Vectorized SLAS / PAS evidence scoring per strand
    ev_scores = np.zeros(m_all, dtype=np.float64)
    near_slas = np.full(m_all, -1, dtype=np.int32)
    near_pas = np.full(m_all, -1, dtype=np.int32)

    slas_tracks = [slas_plus or SiteTrack.empty(), slas_minus or SiteTrack.empty()]
    pas_tracks = [pas_plus or SiteTrack.empty(), pas_minus or SiteTrack.empty()]
    margin = params.internal_margin_nt

    for s in (0, 1):
        mask = strands == s
        if not np.any(mask):
            continue
        sa = starts[mask]
        sb = ends[mask]
        sprev = prev_up[mask]
        ev_s = np.zeros(len(sa), dtype=np.float64)

        st_tr = slas_tracks[s]
        if len(st_tr.positions) > 0:
            s_pos, s_cs = _prefix_sum_sites(st_tr)
            if params.alpha_internal_slas > 0.0:
                lo = sa + margin
                hi = np.maximum(lo, sb - margin)
                i0 = np.searchsorted(s_pos, lo, side="left")
                i1 = np.searchsorted(s_pos, hi, side="left")
                ev_s -= params.alpha_internal_slas * (s_cs[i1] - s_cs[i0])

            if params.w_utr5 > 0.0 or params.beta_skip_atg_after_slas > 0.0:
                if s == 0:
                    idx_r = np.searchsorted(s_pos, sa, side="right") - 1
                    ok = idx_r >= 0
                    if np.any(ok):
                        dist = sa[ok] - s_pos[idx_r[ok]]
                        in_rng = (dist >= 0) & (dist <= params.max_utr5_nt)
                        if np.any(in_rng):
                            ok_idx = np.flatnonzero(ok)[in_rng]
                            r_idx = idx_r[ok_idx]
                            d_ok = dist[in_rng]
                            slas_p_ok = s_pos[r_idx]
                            near_slas[np.flatnonzero(mask)[ok_idx]] = slas_p_ok
                            w_u = np.minimum(st_tr.weights[r_idx], 5.0) / 5.0
                            if params.w_utr5 > 0.0:
                                lp = (
                                    _eval_curve_array(utr5_logp_fn, d_ok)
                                    if utr5_logp_fn is not None
                                    else (-d_ok.astype(np.float64) / 200.0)
                                )
                                ev_s[ok_idx] += params.w_utr5 * w_u * lp
                            if params.beta_skip_atg_after_slas > 0.0:
                                # Penalize skipping an in-frame ATG that lies downstream of the dominant SLAS
                                # (never boosts non-coding ORFs above gene_penalty!)
                                pu = sprev[ok_idx]
                                skipped = (pu >= 0) & (pu >= slas_p_ok)
                                ev_s[ok_idx] -= np.where(skipped, params.beta_skip_atg_after_slas * w_u, 0.0)
                else:
                    idx_l = np.searchsorted(s_pos, sb - 1, side="left")
                    ok = idx_l < len(s_pos)
                    if np.any(ok):
                        dist = s_pos[idx_l[ok]] - (sb[ok] - 1)
                        in_rng = (dist >= 0) & (dist <= params.max_utr5_nt)
                        if np.any(in_rng):
                            ok_idx = np.flatnonzero(ok)[in_rng]
                            l_idx = idx_l[ok_idx]
                            d_ok = dist[in_rng]
                            slas_p_ok = s_pos[l_idx]
                            near_slas[np.flatnonzero(mask)[ok_idx]] = slas_p_ok
                            w_u = np.minimum(st_tr.weights[l_idx], 5.0) / 5.0
                            if params.w_utr5 > 0.0:
                                lp = (
                                    _eval_curve_array(utr5_logp_fn, d_ok)
                                    if utr5_logp_fn is not None
                                    else (-d_ok.astype(np.float64) / 200.0)
                                )
                                ev_s[ok_idx] += params.w_utr5 * w_u * lp
                            if params.beta_skip_atg_after_slas > 0.0:
                                pu = sprev[ok_idx]
                                skipped = (pu >= 0) & ((pu - 1) <= slas_p_ok)
                                ev_s[ok_idx] -= np.where(skipped, params.beta_skip_atg_after_slas * w_u, 0.0)

        pt_tr = pas_tracks[s]
        if len(pt_tr.positions) > 0:
            p_pos, p_cs = _prefix_sum_sites(pt_tr)
            if params.alpha_internal_pas > 0.0:
                lo = sa + margin
                hi = np.maximum(lo, sb - margin)
                i0 = np.searchsorted(p_pos, lo, side="left")
                i1 = np.searchsorted(p_pos, hi, side="left")
                ev_s -= params.alpha_internal_pas * (p_cs[i1] - p_cs[i0])

            if params.w_utr3 > 0.0:
                if s == 0:
                    idx_l = np.searchsorted(p_pos, sb - 1, side="left")
                    ok = idx_l < len(p_pos)
                    if np.any(ok):
                        dist = p_pos[idx_l[ok]] - (sb[ok] - 1)
                        in_rng = (dist >= 0) & (dist <= params.max_utr3_nt)
                        if np.any(in_rng):
                            ok_idx = np.flatnonzero(ok)[in_rng]
                            l_idx = idx_l[ok_idx]
                            d_ok = dist[in_rng]
                            near_pas[np.flatnonzero(mask)[ok_idx]] = p_pos[l_idx]
                            w_u = np.minimum(pt_tr.weights[l_idx], 5.0) / 5.0
                            lp = (
                                _eval_curve_array(utr3_logp_fn, d_ok)
                                if utr3_logp_fn is not None
                                else (-d_ok.astype(np.float64) / 500.0)
                            )
                            ev_s[ok_idx] += params.w_utr3 * w_u * lp
                else:
                    idx_r = np.searchsorted(p_pos, sa, side="right") - 1
                    ok = idx_r >= 0
                    if np.any(ok):
                        dist = sa[ok] - p_pos[idx_r[ok]]
                        in_rng = (dist >= 0) & (dist <= params.max_utr3_nt)
                        if np.any(in_rng):
                            ok_idx = np.flatnonzero(ok)[in_rng]
                            r_idx = idx_r[ok_idx]
                            d_ok = dist[in_rng]
                            near_pas[np.flatnonzero(mask)[ok_idx]] = p_pos[r_idx]
                            w_u = np.minimum(pt_tr.weights[r_idx], 5.0) / 5.0
                            lp = (
                                _eval_curve_array(utr3_logp_fn, d_ok)
                                if utr3_logp_fn is not None
                                else (-d_ok.astype(np.float64) / 500.0)
                            )
                            ev_s[ok_idx] += params.w_utr3 * w_u * lp

        ev_scores[mask] = ev_s

    totals = (
        c_scores
        + params.w_tis * t_scores
        + params.w_len * l_scores
        + ev_scores
        - params.gene_penalty
    )

    keep = totals > 0.0
    if params.min_llr_per_bp > -1e8:
        keep &= (c_scores / np.maximum(lengths, 1)) >= params.min_llr_per_bp
    if not np.any(keep):
        return []

    k_idx = np.flatnonzero(keep)
    order = np.lexsort((starts[k_idx], ends[k_idx]))
    k_idx = k_idx[order]

    s_np = starts[k_idx].astype(np.int32, copy=False)
    e_np = ends[k_idx].astype(np.int32, copy=False)
    st_np = strands[k_idx].astype(np.uint8, copy=False)
    tot_np = totals[k_idx].astype(np.float64, copy=False)
    c_np = c_scores[k_idx]
    t_np = t_scores[k_idx]
    l_np = l_scores[k_idx]
    ev_np = ev_scores[k_idx]
    ns_np = near_slas[k_idx]
    np_np = near_pas[k_idx]

    p_sw = min(max(params.p_strand_switch, 1e-6), 0.5)
    log_same = math.log(1.0 - p_sw)
    log_switch = math.log(p_sw)

    chosen_idx = _viterbi_dp_numba(s_np, e_np, st_np, tot_np, params.max_overlap_nt, log_same, log_switch)

    # Optional exact Forward-Backward posteriors + 5'->3' start-codon CDF
    cand_post: np.ndarray | None = None
    stop_to_cands: dict[tuple[int, int], list[int]] = {}
    if params.compute_posteriors and len(chosen_idx) > 0:
        start_order = np.argsort(s_np, kind="mergesort").astype(np.int32)
        cand_post = _forward_backward_posteriors_numba(
            s_np, e_np, st_np, tot_np, start_order, params.max_overlap_nt, log_same, log_switch, params.posterior_temp
        )
        # Group all surviving candidates sharing the same (stop_coord, strand)
        for ci in range(len(s_np)):
            st_i = int(st_np[ci])
            stop_c = int(e_np[ci]) if st_i == 0 else int(s_np[ci])
            stop_to_cands.setdefault((stop_c, st_i), []).append(ci)

    out_preds: list[PredictedORF] = []
    for i_raw in chosen_idx.tolist():
        st_i = int(st_np[i_raw])
        gene_p: float | None = None
        start_p: float | None = None
        alts: list[StartAlternative] = []

        if cand_post is not None:
            stop_c = int(e_np[i_raw]) if st_i == 0 else int(s_np[i_raw])
            sibs = stop_to_cands.get((stop_c, st_i), [i_raw])
            # Sort siblings 5' -> 3': ascending start on '+', descending end on '-'
            if st_i == 0:
                sibs_sorted = sorted(sibs, key=lambda idx: int(s_np[idx]))
            else:
                sibs_sorted = sorted(sibs, key=lambda idx: -int(e_np[idx]))
            total_p = sum(float(cand_post[idx]) for idx in sibs_sorted)
            gene_p = min(1.0, total_p)
            cum = 0.0
            for idx in sibs_sorted:
                p_cond = (float(cand_post[idx]) / total_p) if total_p > 1e-12 else (1.0 if idx == i_raw else 0.0)
                cum = min(1.0, cum + p_cond)
                s_pos = int(s_np[idx]) if st_i == 0 else (int(e_np[idx]) - 1)
                alts.append(
                    StartAlternative(
                        start_pos=s_pos,
                        orf_start=int(s_np[idx]),
                        orf_end=int(e_np[idx]),
                        prob=p_cond,
                        cdf=cum,
                        score=float(tot_np[idx]),
                    )
                )
                if idx == i_raw:
                    start_p = p_cond

        out_preds.append(
            PredictedORF(
                chrom=chrom,
                start=int(s_np[i_raw]),
                end=int(e_np[i_raw]),
                strand="+" if st_i == 0 else "-",
                score=float(tot_np[i_raw]),
                coding_score=float(c_np[i_raw]),
                tis_score=float(t_np[i_raw]),
                len_score=float(l_np[i_raw]),
                evidence_score=float(ev_np[i_raw]),
                nearest_slas=int(ns_np[i_raw]) if ns_np[i_raw] >= 0 else None,
                nearest_pas=int(np_np[i_raw]) if np_np[i_raw] >= 0 else None,
                gene_posterior=gene_p,
                start_posterior=start_p,
                start_alternatives=alts,
            )
        )
    return out_preds
