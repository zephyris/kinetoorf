"""End-to-end tests for the turnkey kinetoorf CLI, Python module (`python -m kinetoorf`), and GFF3/protein outputs."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np

from kinetoorf import annotate_genome
from kinetoorf.io.gff import parse_slapquant_gff
from kinetoorf.io.gff_writer import translate_cds


def _make_synthetic_genome(path: Path, n_genes: int = 24) -> None:
    """Create a realistic synthetic trypanosomatid contig with PTU-arranged coding ORFs."""
    rng = np.random.default_rng(123)
    # Preferred trypanosomatid high-GC coding codons (no stops)
    codons = ["GCG", "GCC", "CTG", "CTC", "AAG", "GAG", "GAC", "TTC", "ATC", "CGC", "AGC", "ACC", "GTG", "GGC"]
    ig_bases = list("ATATTTAAATCGCATATAATTTATATCGAT")

    parts = []
    for gi in range(n_genes):
        ig = "".join(rng.choice(ig_bases, size=250))
        # Classic Kozak CAACA + ATG + 200 coding codons + TGA
        body = "".join(rng.choice(codons, size=200))
        parts.append(ig + "CAACA" + "ATG" + body + "TGA")
    parts.append("".join(rng.choice(ig_bases, size=300)))
    seq = "".join(parts)
    path.write_text(f">chr_synth_1\n{seq}\n", encoding="utf-8")


def test_translate_cds_standard_and_custom_stops():
    assert translate_cds("ATGGCGTAA") == "MA"
    assert translate_cds("ATGGCGTAG") == "MA"
    assert translate_cds("ATGGCGTAAATTTGA", frozenset({"TGA"})) == "MAXI"
    assert translate_cds("ATGGCGATTAAA", frozenset({"AAA"})) == "MAI"


def test_annotate_genome_api_and_gff3(tmp_path: Path):
    fa = tmp_path / "synth.fasta"
    out_gff = tmp_path / "synth.gff3"
    out_faa = tmp_path / "synth.faa"
    _make_synthetic_genome(fa, n_genes=24)

    res = annotate_genome(fa, out_gff, output_proteins=out_faa, verbose=False)
    assert res.mode == "ghmm"
    assert res.used_slapquant is False
    assert len(res.predictions) >= 18
    assert out_gff.exists()
    assert out_faa.exists()

    gff_lines = [ln for ln in out_gff.read_text(encoding="utf-8").splitlines() if ln and not ln.startswith("#")]
    # Every gene emits 3 hierarchical lines: gene, mRNA, CDS
    assert len(gff_lines) == 3 * len(res.predictions)
    assert "gene_posterior=" in gff_lines[0]
    assert "start_posterior=" in gff_lines[0]
    assert "\tgene\t" in gff_lines[0]
    assert "\tmRNA\t" in gff_lines[1]
    assert "\tCDS\t" in gff_lines[2]

    faa_headers = [ln for ln in out_faa.read_text(encoding="utf-8").splitlines() if ln.startswith(">")]
    assert len(faa_headers) == len(res.predictions)


def test_cli_python_module_invocation(tmp_path: Path):
    fa = tmp_path / "mini.fa"
    out_gff = tmp_path / "out.gff3"
    _make_synthetic_genome(fa, n_genes=16)

    proc = subprocess.run(
        [sys.executable, "-m", "kinetoorf", str(fa), "-o", str(out_gff), "--stop", "TGA", "--quiet"],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    assert out_gff.exists()
    text = out_gff.read_text(encoding="utf-8")
    assert text.startswith("##gff-version 3\n")
    assert "\tCDS\t" in text


def test_slapquant_strand_offset_normalization(tmp_path: Path):
    """Verify 0-bp RC symmetry for slapquant SLAS/PAS coordinates without altering custom sources."""
    # Construct a 20-bp palindrome-like contig where + and - sites mirror each other:
    # + SLAS AG at 0-based [4, 5] (1-based 5) -> - SLAS CT at [14, 15] (raw slapquant 1-based 15 = C -> norm 0-based 15 = T)
    # + PAS cleavage A at 0-based 2 (raw slapquant 1-based 4 = idx 3 -> norm 0-based 2)
    # - PAS cleavage A (= T on +) at 0-based 17 (raw slapquant 1-based 18 = idx 17 -> norm 0-based 17)
    gff = tmp_path / "sq.gff3"
    gff.write_text(
        "\n".join(
            [
                "##gff-version 3",
                "##sequence-region c1 1 20",
                "c1\tslapquant\tSLAS\t5\t5\t.\t+\t.\tID=s1;usage=50",
                "c1\tslapquant\tSLAS\t15\t15\t.\t-\t.\tID=s2;usage=50",
                "c1\tslapquant\tPAS\t4\t4\t.\t+\t.\tID=p1;usage=50",
                "c1\tslapquant\tPAS\t18\t18\t.\t-\t.\tID=p2;usage=50",
                "c1\tcustom\tSLAS\t15\t15\t.\t-\t.\tID=s3;usage=50",
                "c1\tcustom\tPAS\t4\t4\t.\t+\t.\tID=p3;usage=50",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    ann = parse_slapquant_gff(gff)
    slas_by_id = {s.feature_id: s.pos for s in ann.slas}
    pas_by_id = {p.feature_id: p.pos for p in ann.pas}
    # Normalized slapquant positions are exact mirrors: p_minus == (L - 1) - p_plus
    assert slas_by_id["s1"] == 4
    assert slas_by_id["s2"] == 15  # 19 - 4 == 15
    assert pas_by_id["p1"] == 2
    assert pas_by_id["p2"] == 17   # 19 - 2 == 17
    # Non-slapquant custom source is untouched
    assert slas_by_id["s3"] == 14
    assert pas_by_id["p3"] == 3

    ann_raw = parse_slapquant_gff(gff, normalize_slapquant_offsets=False)
    assert {s.feature_id: s.pos for s in ann_raw.slas}["s2"] == 14
    assert {p.feature_id: p.pos for p in ann_raw.pas}["p1"] == 3


def test_adaptive_gene_penalty_guard_and_relaxation(tmp_path: Path):
    """Verify adaptive gene_penalty guards tiny contigs and relaxes cleanly on low-noise genomes."""
    from kinetoorf.decoder.viterbi import DecoderParams
    from kinetoorf.ghmm import TrypGHMM

    fa = tmp_path / "tiny.fa"
    _make_synthetic_genome(fa, n_genes=16)
    from kinetoorf.io.fasta import read_fasta

    seqs = read_fasta(fa)
    ghmm = TrypGHMM(
        DecoderParams(
            gene_penalty=24.0,
            alpha_internal_slas=0.0,
            alpha_internal_pas=0.0,
            w_utr5=0.0,
            w_utr3=0.0,
            beta_skip_atg_after_slas=0.0,
        ),
        markov_order=5,
    )
    preds = ghmm.fit_iterative(seqs, max_iter=2, adaptive_gene_penalty=True, verbose=False)
    # Below 250 kb default guard -> stays at 24.0
    assert ghmm.params.gene_penalty == 24.0
    # With min_genome_bp lowered -> relaxes cleanly on clean synthetic sequence
    cal_gp = ghmm.calibrate_gene_penalty(seqs, preds, min_genome_bp=1000)
    assert 14.0 <= cal_gp <= 24.0
