"""Unit tests for the shared trypanosomatid sparse-ORF Viterbi & Forward-Backward decoder."""

from __future__ import annotations

import math

import numpy as np

from kinetoorf.decoder import (
    DecoderParams,
    SiteTrack,
    decode_contig_viterbi,
    enumerate_candidate_orfs,
)
from kinetoorf.decoder.viterbi import _forward_backward_posteriors_numba


def test_enumerate_and_decode_both_strands() -> None:
    plus_orf = "ATG" + ("GCT" * 38) + "TAA"
    minus_orf = "TTA" + ("AGC" * 38) + "CAT"
    seq = ("CCC" * 10) + plus_orf + ("CCC" * 10) + minus_orf
    assert len(seq) == 300

    cands = enumerate_candidate_orfs(seq, min_orf_nt=90)
    assert (30, 150, 0) in cands
    assert (180, 300, 1) in cands

    llr = np.full((2, 3, len(seq)), -0.5, dtype=np.float32)
    llr[0, 30 % 3, 30:150] = 1.0
    llr[1, (len(seq) - 300) % 3, 180:300] = 1.0

    preds = decode_contig_viterbi("chr1", seq, llr, params=DecoderParams(min_orf_nt=90, gene_penalty=5.0))
    assert len(preds) == 2
    assert (preds[0].start, preds[0].end, preds[0].strand) == (30, 150, "+")
    assert (preds[1].start, preds[1].end, preds[1].strand) == (180, 300, "-")


def test_slas_selects_downstream_atg() -> None:
    seq = ("CCC" * 10) + "ATG" + ("GCT" * 19) + "ATG" + ("GCT" * 48) + "TAA" + ("CCC" * 10)
    llr = np.full((2, 3, len(seq)), -0.3, dtype=np.float32)
    llr[0, 0, 30:240] = 0.25

    p_no_slas = decode_contig_viterbi(
        "chr1", seq, llr, params=DecoderParams(min_orf_nt=90, gene_penalty=5.0, beta_skip_atg_after_slas=0.0)
    )
    assert len(p_no_slas) == 1
    assert (p_no_slas[0].start, p_no_slas[0].end) == (30, 240)

    slas_p = SiteTrack.from_pairs([(70, 100.0)], filter_dominant=False)
    p_with_slas = decode_contig_viterbi(
        "chr1",
        seq,
        llr,
        params=DecoderParams(min_orf_nt=90, gene_penalty=5.0, alpha_internal_slas=5.0),
        slas_plus=slas_p,
    )
    assert len(p_with_slas) == 1
    assert (p_with_slas[0].start, p_with_slas[0].end) == (90, 240)
    assert p_with_slas[0].nearest_slas == 70


def test_ptu_strand_persistence_suppresses_shadow_orf() -> None:
    orf1 = "ATG" + ("GCT" * 38) + "TAA"
    minus_orf = "TTA" + ("AGC" * 38) + "CAT"
    seq = orf1 + ("CCC" * 10) + minus_orf + ("CCC" * 10) + orf1
    llr = np.full((2, 3, len(seq)), -0.5, dtype=np.float32)
    llr[0, 0, 0:120] = 1.0
    llr[1, (len(seq) - 270) % 3, 150:270] = 0.06
    llr[0, 0, 300:420] = 1.0

    p_sym = decode_contig_viterbi(
        "chr1", seq, llr, params=DecoderParams(min_orf_nt=90, gene_penalty=5.0, p_strand_switch=0.5)
    )
    assert len(p_sym) == 3

    p_ptu = decode_contig_viterbi(
        "chr1", seq, llr, params=DecoderParams(min_orf_nt=90, gene_penalty=5.0, p_strand_switch=0.02)
    )
    assert len(p_ptu) == 2
    assert all(p.strand == "+" for p in p_ptu)


def test_forward_backward_exact_matches_brute_force() -> None:
    """Verify exact Forward-Backward posteriors against brute-force enumeration over all 2^m subsets."""
    # 6 candidates with overlaps, nested starts, and opposite strands (sorted by end)
    cands = [
        (10, 100, 0, 2.3),
        (30, 100, 0, 1.9),
        (80, 180, 1, 2.7),
        (110, 220, 0, 3.1),
        (150, 220, 0, 2.8),
        (240, 340, 1, 1.5),
    ]
    m = len(cands)
    s_np = np.array([c[0] for c in cands], dtype=np.int32)
    e_np = np.array([c[1] for c in cands], dtype=np.int32)
    st_np = np.array([c[2] for c in cands], dtype=np.uint8)
    tot_np = np.array([c[3] for c in cands], dtype=np.float64)
    start_order = np.argsort(s_np, kind="mergesort").astype(np.int32)

    p_sw = 0.08
    log_same = math.log(1.0 - p_sw)
    log_sw = math.log(p_sw)
    tau = 0.7

    fb_post = _forward_backward_posteriors_numba(s_np, e_np, st_np, tot_np, start_order, 0, log_same, log_sw, tau)

    # Brute force all 2^m subsets
    z = 0.0
    marg = np.zeros(m, dtype=np.float64)
    for mask in range(1 << m):
        chosen = [i for i in range(m) if (mask >> i) & 1]
        chosen.sort(key=lambda i: (s_np[i], e_np[i]))
        ok = True
        for k in range(len(chosen) - 1):
            if e_np[chosen[k]] > s_np[chosen[k + 1]]:
                ok = False
                break
        if not ok:
            continue
        logw = 0.0
        for k, idx in enumerate(chosen):
            logw += tau * tot_np[idx]
            if k > 0:
                logw += log_same if st_np[idx] == st_np[chosen[k - 1]] else log_sw
        w = math.exp(logw)
        z += w
        for idx in chosen:
            marg[idx] += w
    bf_post = marg / z
    assert np.allclose(fb_post, bf_post, atol=1e-9), f"Mismatch:\nFB={fb_post}\nBF={bf_post}"


def test_multistep_start_codon_cdf_with_alternative_slas() -> None:
    """Two alternative SLASs straddling ATG1 produce a clean two-step start-codon CDF."""
    # ATG1 at 30, ATG2 at 90, stop TAA at 237..240
    seq = ("CCC" * 10) + "ATG" + ("GCT" * 19) + "ATG" + ("GCT" * 48) + "TAA" + ("CCC" * 10)
    llr = np.full((2, 3, len(seq)), -0.3, dtype=np.float32)
    # Moderate positive coding between 30 and 90 (+9.0), strong coding 90..240 (+75.0)
    llr[0, 0, 30:90] = 0.15
    llr[0, 0, 90:240] = 0.50

    # Two competing alternative SLASs: SLAS1 at 15 (usage=60) and SLAS2 at 60 (usage=40)
    slas_p = SiteTrack.from_pairs([(15, 60.0), (60, 40.0)], filter_dominant=True, min_usage=5.0, min_rel_dominance=0.2)
    preds = decode_contig_viterbi(
        "chr1",
        seq,
        llr,
        params=DecoderParams(
            min_orf_nt=90,
            gene_penalty=5.0,
            alpha_internal_slas=3.5,
            beta_skip_atg_after_slas=4.0,
            w_utr5=0.0,
            compute_posteriors=True,
            posterior_temp=0.35,
        ),
        slas_plus=slas_p,
    )
    assert len(preds) == 1
    p = preds[0]
    assert p.gene_posterior is not None and p.gene_posterior > 0.99
    assert len(p.start_alternatives) == 2
    a1, a2 = p.start_alternatives
    assert a1.start_pos == 30 and a2.start_pos == 90
    assert 0.05 < a1.prob < 0.95 and 0.05 < a2.prob < 0.95
    assert abs((a1.prob + a2.prob) - 1.0) < 1e-6
    assert abs(a1.cdf - a1.prob) < 1e-6
    assert abs(a2.cdf - 1.0) < 1e-6


if __name__ == "__main__":
    test_enumerate_and_decode_both_strands()
    test_slas_selects_downstream_atg()
    test_ptu_strand_persistence_suppresses_shadow_orf()
    test_forward_backward_exact_matches_brute_force()
    test_multistep_start_codon_cdf_with_alternative_slas()
    print("All Viterbi + exact Forward-Backward CDF tests passed!")
