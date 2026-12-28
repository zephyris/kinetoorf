"""Unit and end-to-end tests for Blastocrithidia context-dependent soft-stop read-through calling."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from kinetoorf import annotate_genome
from kinetoorf.decoder import (
    BLASTOCRITHIDIA_SOFT_STOPS,
    DecoderParams,
    SiteTrack,
    decode_contig_viterbi,
)
from kinetoorf.decoder.viterbi import revcomp
from kinetoorf.io.gff_writer import translate_cds


def test_translate_cds_blastocrithidia_code() -> None:
    # Internal TAA->E, TAG->E, TGA->W; terminal TAA stripped
    dna = "ATG" + "TAA" + "TAG" + "TGA" + "GCG" + "TAA"
    assert translate_cds(dna, stop_codons=frozenset(), genetic_code="blastocrithidia", soft_stop_codons=BLASTOCRITHIDIA_SOFT_STOPS) == "MEEWA"
    # Standard mode remains unchanged
    assert translate_cds("ATGGCGTAA") == "MA"
    assert translate_cds("ATGGCGTAAATTTGA", frozenset({"TGA"})) == "MAXI"


def test_soft_stop_reads_through_internal_taa_tag_tga_both_strands() -> None:
    """Soft-stop decoder reads through internal TAA/TAG/TGA and stops at coding-to-UTR TAA on + and - strands."""
    plus_cds = "ATG" + ("GCT" * 10) + "TGA" + ("GCT" * 10) + "TAA" + ("GCT" * 10) + "TAG" + ("GCT" * 10) + "TAA"
    minus_cds_rc = revcomp(plus_cds)
    pad = "CCC" * 20  # 60 bp
    spacer = "CCC" * 60  # 180 bp intergenic spacer
    seq = pad + plus_cds + spacer + minus_cds_rc + pad

    p_start = len(pad)
    p_end = p_start + len(plus_cds)
    m_start = p_end + len(spacer)
    m_end = m_start + len(minus_cds_rc)

    llr = np.full((2, 3, len(seq)), -0.5, dtype=np.float32)
    llr[0, p_start % 3, p_start:p_end] = 0.8
    llr[1, (len(seq) - m_end) % 3, m_start:m_end] = 0.8

    params = DecoderParams(
        min_orf_nt=90,
        gene_penalty=5.0,
        stop_codons=frozenset(),
        soft_stop_codons=BLASTOCRITHIDIA_SOFT_STOPS,
        compute_posteriors=True,
    )
    preds = decode_contig_viterbi("chr1", seq, llr, params=params)
    assert len(preds) == 2
    assert (preds[0].start, preds[0].end, preds[0].strand) == (p_start, p_end, "+")
    assert (preds[1].start, preds[1].end, preds[1].strand) == (m_start, m_end, "-")
    assert preds[0].gene_posterior is not None and preds[0].gene_posterior > 0.99
    assert preds[1].gene_posterior is not None and preds[1].gene_posterior > 0.99


def test_soft_stop_valley_guard_prevents_same_frame_gene_fusion() -> None:
    """Two adjacent same-frame Blastocrithidia genes separated by an intergenic valley must not fuse."""
    g1 = "ATG" + ("GCT" * 15) + "TGA" + ("GCT" * 25) + "TAA"
    ig = "TTT" * 40  # 120 bp intergenic spacer -> -60 nats drop (> 28 nats valley guard)
    g2 = "ATG" + ("GCT" * 20) + "TGA" + ("GCT" * 20) + "TAA"
    pad = "TTT" * 20
    seq = pad + g1 + ig + g2 + pad

    s1, e1 = len(pad), len(pad) + len(g1)
    s2, e2 = e1 + len(ig), e1 + len(ig) + len(g2)
    assert s1 % 3 == s2 % 3  # deliberately same reading frame!

    llr = np.full((2, 3, len(seq)), -0.5, dtype=np.float32)
    llr[0, s1 % 3, s1:e1] = 0.8
    llr[0, s2 % 3, s2:e2] = 0.8

    params = DecoderParams(
        min_orf_nt=90,
        gene_penalty=5.0,
        stop_codons=frozenset(),
        soft_stop_codons=BLASTOCRITHIDIA_SOFT_STOPS,
    )
    preds = decode_contig_viterbi("chr1", seq, llr, params=params)
    assert len(preds) == 2
    assert (preds[0].start, preds[0].end) == (s1, e1)
    assert (preds[1].start, preds[1].end) == (s2, e2)


def test_soft_stop_pas_proximity_disambiguates_3prime_taa() -> None:
    """A slapquant PAS ~30 nt downstream selects the poly(A)-proximal TAA on both strands."""
    # Two competing terminal TAAs 18 nt apart; flat neutral region between them
    cds_short = "ATG" + ("GCT" * 35) + "TAA"
    extra = ("GCT" * 5) + "TAA"  # +18 nt
    pad = "CCC" * 40
    seq_plus = pad + cds_short + extra + pad
    s0 = len(pad)
    e_short = s0 + len(cds_short)
    e_long = e_short + len(extra)

    llr = np.full((2, 3, len(seq_plus)), -0.5, dtype=np.float32)
    llr[0, s0 % 3, s0:e_short] = 0.8
    llr[0, s0 % 3, e_short:e_long] = 0.0  # tie on coding LLR between e_short and e_long

    # Place PAS 30 nt downstream of e_short (making e_short poly(A)-proximal while e_long is 12 nt)
    # Better yet: place PAS 30 nt downstream of e_long and 48 nt from e_short -> e_long gets higher PAS bonus
    pas_p = SiteTrack.from_pairs([(e_long - 1 + 30, 80.0)], filter_dominant=False)
    params = DecoderParams(
        min_orf_nt=90,
        gene_penalty=5.0,
        w_utr3=0.0,
        stop_codons=frozenset(),
        soft_stop_codons=BLASTOCRITHIDIA_SOFT_STOPS,
        soft_stop_pas_bonus=6.0,
    )
    preds_p = decode_contig_viterbi("chr1", seq_plus, llr, params=params, pas_plus=pas_p)
    assert len(preds_p) == 1
    assert (preds_p[0].start, preds_p[0].end) == (s0, e_long)
    assert preds_p[0].nearest_pas == e_long - 1 + 30

    # Now mirror to '-' strand and verify exact 0-bp RC symmetry
    seq_minus = revcomp(seq_plus)
    L = len(seq_minus)
    llr_m = np.full((2, 3, L), -0.5, dtype=np.float32)
    m_s_long = L - e_long
    m_s_short = L - e_short
    m_e = L - s0
    llr_m[1, (L - m_e) % 3, m_s_short:m_e] = 0.8
    llr_m[1, (L - m_e) % 3, m_s_long:m_s_short] = 0.0
    pas_m_pos = (L - 1) - (e_long - 1 + 30)
    pas_m = SiteTrack.from_pairs([(pas_m_pos, 80.0)], filter_dominant=False)
    preds_m = decode_contig_viterbi("chr1", seq_minus, llr_m, params=params, pas_minus=pas_m)
    assert len(preds_m) == 1
    assert (preds_m[0].start, preds_m[0].end, preds_m[0].strand) == (m_s_long, m_e, "-")
    assert preds_m[0].nearest_pas == pas_m_pos


def test_soft_stop_slas_selects_downstream_atg() -> None:
    """SLAS downstream of ATG1 selects ATG2 in soft-stop mode as well."""
    seq = ("CCC" * 10) + "ATG" + ("GCT" * 19) + "ATG" + ("GCT" * 20) + "TGA" + ("GCT" * 27) + "TAA" + ("CCC" * 40)
    llr = np.full((2, 3, len(seq)), -0.5, dtype=np.float32)
    llr[0, 0, 30:240] = 0.25

    slas_p = SiteTrack.from_pairs([(70, 100.0)], filter_dominant=False)
    params = DecoderParams(
        min_orf_nt=90,
        gene_penalty=5.0,
        alpha_internal_slas=5.0,
        stop_codons=frozenset(),
        soft_stop_codons=BLASTOCRITHIDIA_SOFT_STOPS,
    )
    preds = decode_contig_viterbi("chr1", seq, llr, params=params, slas_plus=slas_p)
    assert len(preds) == 1
    assert (preds[0].start, preds[0].end) == (90, 240)
    assert preds[0].nearest_slas == 70


def _make_synthetic_blasto_genome(path: Path, n_genes: int = 24) -> list[tuple[int, int]]:
    """Create a synthetic Blastocrithidia contig where every gene has internal TAA, TAG, and TGA codons."""
    rng = np.random.default_rng(42)
    # Realistic Blastocrithidia-like coding codons (including XTC + AXX boundaries so antisense
    # frames contain natural TGA stops, and a realistic mix of 0-TGA and multi-TGA genes).
    sense_codons = [
        "GCG", "GCC", "CTG", "CTC", "AAG", "GAG", "GAC", "TTC", "ATC", "ATT",
        "AAT", "AAC", "CGC", "AGC", "ACC", "GTG", "GGC", "TGG", "TCA", "TCT", "AAA", "GAA",
    ]
    ig_bases = list("ATATTTAAATTATATTTAAATATTTAAAAT")

    parts: list[str] = []
    truth: list[tuple[int, int]] = []
    pos = 0
    for gi in range(n_genes):
        ig = "".join(rng.choice(ig_bases, size=300))
        parts.append(ig + "CAACA")
        pos += len(ig) + 5
        # 420 coding codons (1,266 nt): 75% of genes carry 2-3 internal TGAs (Trp),
        # and all genes carry internal TAAs & TAGs (Glu).
        cods = list(rng.choice(sense_codons, size=420))
        if gi % 4 != 0:
            for idx in (140, 260, 350):
                cods[idx] = "TGA"
        for idx in (40, 110, 170, 290, 380):
            cods[idx] = "TAA"
        for idx in (75, 155, 220, 360):
            cods[idx] = "TAG"
        cds = "ATG" + "".join(cods) + "TAA"
        parts.append(cds)
        truth.append((pos, pos + len(cds)))
        pos += len(cds)
    parts.append("".join(rng.choice(ig_bases, size=300)))
    path.write_text(f">chr_blasto_1\n{''.join(parts)}\n", encoding="utf-8")
    return truth


def test_end_to_end_blastocrithidia_ghmm_and_cli(tmp_path: Path) -> None:
    """End-to-end GHMM + CLI test: Blastocrithidia soft-stop recovers full-length read-through genes with internal TGAs."""
    fa = tmp_path / "blasto.fasta"
    truth = _make_synthetic_blasto_genome(fa, n_genes=24)

    out_gff = tmp_path / "blasto.gff3"
    out_faa = tmp_path / "blasto.faa"
    res = annotate_genome(
        fa,
        out_gff,
        output_proteins=out_faa,
        genetic_code="blastocrithidia",
        verbose=False,
    )
    assert res.genetic_code == "blastocrithidia"
    assert len(res.predictions) >= 20
    # Median CDS length must be close to the true 1,266 nt (whereas hard --stop TGA fragments to <=600 nt!)
    med_len = int(np.median([p.end - p.start for p in res.predictions]))
    assert med_len >= 1100, f"Expected full-length read-through CDS (~1,266 nt), got median {med_len} nt"
    # High-confidence gene posteriors must be calibrated (~1.0 on clear synthetic genes)
    high_conf = sum(1 for p in res.predictions if p.gene_posterior is not None and p.gene_posterior >= 0.90)
    assert high_conf >= 18, f"Expected >=18 high-confidence genes, got {high_conf}"

    # Verify translated proteins contain no internal '*' and translate internal TGA->W, TAA/TAG->E
    prots = [ln for ln in out_faa.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith(">")]
    joined = "".join(prots)
    assert "*" not in joined
    assert "W" in joined and "E" in joined
    # Verify exact truth recovery on majority of genes
    pred_set = {(p.start, p.end, p.strand) for p in res.predictions}
    exact_hits = sum(1 for s, e in truth if (s, e, "+") in pred_set)
    assert exact_hits >= 18, f"Expected >=18/24 exact full-length + strand matches, got {exact_hits}"

    # Verify exact CLI invocation works cleanly
    cli_gff = tmp_path / "cli.gff3"
    proc = subprocess.run(
        [sys.executable, "-m", "kinetoorf", str(fa), "-o", str(cli_gff), "--genetic-code", "blastocrithidia", "--quiet"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert "\tCDS\t" in cli_gff.read_text(encoding="utf-8")
