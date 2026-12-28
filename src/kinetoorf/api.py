"""High-level turnkey Python API for annotating kinetoplastid genomes with kinetoorf."""

from __future__ import annotations

import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from kinetoorf.decoder.viterbi import (
    BLASTOCRITHIDIA_SOFT_STOPS,
    STANDARD_STOPS,
    DecoderParams,
    PredictedORF,
    SiteTrack,
    decode_contig_viterbi,
)
from kinetoorf.ghmm import TrypGHMM
from kinetoorf.ghmm.model import encode_dna, revcomp_encoded
from kinetoorf.io.fasta import read_fasta
from kinetoorf.io.gff import parse_slapquant_gff
from kinetoorf.io.gff_writer import write_gff3, write_proteins_fasta

DEFAULT_NEURAL_CHECKPOINT = Path.home() / ".cache" / "kinetoorf" / "kinetoorf_unet_v1.pt"


@dataclass
class AnnotationResult:
    """Summary and predictions returned by `annotate_genome`."""

    predictions: list[PredictedORF]
    mode: str
    used_slapquant: bool
    n_contigs: int
    genome_bp: int
    gc_pct: float
    runtime_sec: float
    output_gff: Path | None = None
    output_proteins: Path | None = None
    genetic_code: str = "standard"


def _build_slapquant_tracks(
    slapquant_gff: Path,
) -> tuple[dict[str, tuple[SiteTrack, SiteTrack]], dict[str, tuple[SiteTrack, SiteTrack]]]:
    ann = parse_slapquant_gff(slapquant_gff)
    slas_raw: dict[str, tuple[list, list]] = {}
    pas_raw: dict[str, tuple[list, list]] = {}
    for s in ann.slas:
        if s.strand in ("+", "-"):
            slas_raw.setdefault(s.chrom, ([], []))[0 if s.strand == "+" else 1].append((s.pos, float(s.usage)))
    for p in ann.pas:
        if p.strand in ("+", "-"):
            pas_raw.setdefault(p.chrom, ([], []))[0 if p.strand == "+" else 1].append((p.pos, float(p.usage)))
    slas_t = {
        c: (
            SiteTrack.from_pairs(a, True, 800, 8.0, 0.25),
            SiteTrack.from_pairs(b, True, 800, 8.0, 0.25),
        )
        for c, (a, b) in slas_raw.items()
    }
    pas_t = {
        c: (
            SiteTrack.from_pairs(a, True, 800, 12.0, 0.35),
            SiteTrack.from_pairs(b, True, 800, 12.0, 0.35),
        )
        for c, (a, b) in pas_raw.items()
    }
    return slas_t, pas_t


def parse_stop_codons(
    stop_codons: str | Iterable[str] | None,
    *,
    allow_empty: bool = False,
) -> frozenset[str]:
    """Parse a comma-separated string or iterable of 3-nt stop codons (accepts U or T)."""
    if stop_codons is None:
        return STANDARD_STOPS
    if isinstance(stop_codons, str):
        raw = [tok.strip() for tok in stop_codons.replace(" ", ",").split(",") if tok.strip()]
    else:
        raw = [str(tok).strip() for tok in stop_codons if str(tok).strip()]
    if not raw:
        if allow_empty:
            return frozenset()
        raise ValueError("stop_codons must specify at least one 3-nucleotide codon (e.g., 'TAA,TAG,TGA' or 'TGA').")
    cleaned: set[str] = set()
    for c in raw:
        cu = c.upper().replace("U", "T")
        if len(cu) != 3 or any(b not in "ACGT" for b in cu):
            raise ValueError(f"Invalid stop codon '{c}': must be 3 bases in A/C/G/T/U.")
        cleaned.add(cu)
    return frozenset(cleaned)


def annotate_genome(
    fasta: str | Path,
    output_gff: str | Path | None = None,
    *,
    slapquant_gff: str | Path | None = None,
    mode: Literal["ghmm", "neural", "hybrid"] = "ghmm",
    model_checkpoint: str | Path | None = None,
    stop_codons: str | Iterable[str] | None = None,
    soft_stop_codons: str | Iterable[str] | None = None,
    genetic_code: Literal["standard", "blastocrithidia"] = "standard",
    output_proteins: str | Path | None = None,
    id_prefix: str = "KINETOORF",
    verbose: bool = True,
) -> AnnotationResult:
    """Annotate protein-coding ORFs in a trypanosomatid genome FASTA.

    Parameters
    ----------
    fasta : path
        Input genome assembly in FASTA format (plain or `.gz`).
    output_gff : path, optional
        Output GFF3 file path. If provided, writes IGV/Artemis-ready hierarchical GFF3.
    slapquant_gff : path, optional
        Optional `slapquant` GFF3 file containing experimental `SLAS` and `PAS` features.
    mode : {"ghmm", "neural", "hybrid"}
        - `"ghmm"` (default): Turnkey self-training GHMM (CPU, ~2-4 min/genome, zero prior model needed).
        - `"neural"`: Clade-wide UNet 1D U-Net + Transformer (requires PyTorch + checkpoint).
        - `"hybrid"`: Blends species-adapted GHMM with UNet neural emissions.
    model_checkpoint : path, optional
        Path to trained UNet `.pt` checkpoint (required for `"neural"` / `"hybrid"`).
    stop_codons : str or iterable of str, optional
        Hard stop codons (default: `TAA,TAG,TGA` for `"standard"`, empty for `"blastocrithidia"`).
    soft_stop_codons : str or iterable of str, optional
        Context-dependent soft stop codons allowed internally and terminating at the 3' coding/UTR
        boundary (default: `"TAA"` when `genetic_code="blastocrithidia"`, empty otherwise).
    genetic_code : {"standard", "blastocrithidia"}
        - `"standard"` (default): Standard eukaryotic nuclear genetic code (`TAA,TAG,TGA` hard stops).
        - `"blastocrithidia"`: All-3-stop-reassigned code (`TAA,TAG->E`, `TGA->W` internally) with
          context-dependent `TAA` soft-stop read-through calling (Kachale et al. 2023).
    output_proteins : path, optional
        Optional FASTA path to write translated protein sequences (`.faa`).
    """
    t0 = time.perf_counter()
    if genetic_code not in ("standard", "blastocrithidia"):
        raise ValueError(f"Unsupported genetic_code '{genetic_code}'. Choose 'standard' or 'blastocrithidia'.")

    fasta_p = Path(fasta)
    seqs = read_fasta(fasta_p)
    if not seqs:
        raise ValueError(f"No sequences found in FASTA file: {fasta_p}")

    total_bp = sum(len(s) for s in seqs.values())
    gc_bp = sum(s.count("G") + s.count("C") for s in seqs.values())
    acgt_bp = sum(s.count("A") + s.count("C") + s.count("G") + s.count("T") for s in seqs.values())
    gc_pct = round(100.0 * gc_bp / max(acgt_bp, 1), 2)

    if genetic_code == "blastocrithidia":
        soft_stops = (
            BLASTOCRITHIDIA_SOFT_STOPS
            if soft_stop_codons is None
            else parse_stop_codons(soft_stop_codons, allow_empty=False)
        )
        stops = frozenset() if stop_codons is None else parse_stop_codons(stop_codons, allow_empty=True)
    else:
        soft_stops = (
            frozenset()
            if soft_stop_codons is None
            else parse_stop_codons(soft_stop_codons, allow_empty=True)
        )
        stops = parse_stop_codons(stop_codons, allow_empty=bool(soft_stops))

    if not stops and not soft_stops:
        raise ValueError("At least one hard stop codon or soft stop codon must be specified.")

    stops_lbl = ",".join(sorted(stops)) if stops else "none"
    soft_lbl = ",".join(sorted(soft_stops)) if soft_stops else "none"

    slas_t: dict[str, tuple[SiteTrack, SiteTrack]] | None = None
    pas_t: dict[str, tuple[SiteTrack, SiteTrack]] | None = None
    has_sq = slapquant_gff is not None
    if slapquant_gff is not None:
        slas_t, pas_t = _build_slapquant_tracks(Path(slapquant_gff))

    if verbose:
        soft_tag = f" | soft_stops={soft_lbl}" if soft_stops else ""
        gc_tag = f" | code={genetic_code}" if genetic_code != "standard" else ""
        print(
            f"[kinetoorf] Loaded {len(seqs):,} contigs ({total_bp/1e6:.2f} Mb, {gc_pct:.1f}% GC) | "
            f"mode={mode}{gc_tag} | slapquant={'yes' if has_sq else 'no'} | stops={stops_lbl}{soft_tag}",
            flush=True,
        )

    if mode == "ghmm":
        params = DecoderParams(
            gene_penalty=24.0,
            alpha_internal_slas=5.0 if has_sq else 0.0,
            alpha_internal_pas=3.0 if has_sq else 0.0,
            w_utr5=1.0 if has_sq else 0.0,
            w_utr3=0.5 if has_sq else 0.0,
            beta_skip_atg_after_slas=10.0 if has_sq else 0.0,
            compute_posteriors=False,
            stop_codons=stops,
            soft_stop_codons=soft_stops,
        )
        ghmm = TrypGHMM(decoder_params=params, markov_order=5, learn_ptu_switch=True)
        ghmm.fit_iterative(
            seqs,
            slas_by_chrom=slas_t,
            pas_by_chrom=pas_t,
            max_iter=4,
            adaptive_gene_penalty=True,
            redecode_after_calibration=False,
            verbose=verbose,
        )
        # Final pass with val-calibrated Forward-Backward posteriors
        ghmm.params.compute_posteriors = True
        ghmm.params.posterior_temp = 0.35 if has_sq else 0.50
        preds = ghmm.predict(seqs, slas_by_chrom=slas_t, pas_by_chrom=pas_t)
        source = "kinetoorf_ghmm"
    elif mode in ("neural", "hybrid"):
        try:
            import torch
            from kinetoorf.neural.model import TrypUNetTransformer
            from kinetoorf.neural.predict import logits_to_viterbi_inputs, predict_contig_logits
        except ImportError as exc:
            raise ImportError(
                "PyTorch is required for --mode neural or --mode hybrid. "
                "Install with `pip install kinetoorf[neural]` or use `--mode ghmm` (CPU, zero PyTorch)."
            ) from exc

        ckpt_p = Path(model_checkpoint) if model_checkpoint is not None else DEFAULT_NEURAL_CHECKPOINT
        if not ckpt_p.exists():
            raise FileNotFoundError(
                f"Neural checkpoint not found at {ckpt_p}. Download kinetoorf_unet_v1.pt from the GitHub Release and pass --model <path/to/kinetoorf_unet_v1.pt>, or use --mode ghmm."
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if verbose:
            print(f"[kinetoorf] Loading neural model {ckpt_p} on {device}...", flush=True)
        ckpt = torch.load(ckpt_p, map_location=device, weights_only=False)
        model = TrypUNetTransformer(**ckpt["model_cfg"]).to(device)
        model.load_state_dict(ckpt["model"])
        model.eval()

        ghmm = None
        if mode == "hybrid" or has_sq:
            ghmm_params = DecoderParams(
                gene_penalty=24.0,
                alpha_internal_slas=5.0 if has_sq else 0.0,
                alpha_internal_pas=3.0 if has_sq else 0.0,
                w_utr5=1.0 if has_sq else 0.0,
                w_utr3=0.5 if has_sq else 0.0,
                beta_skip_atg_after_slas=10.0 if has_sq else 0.0,
                stop_codons=stops,
                soft_stop_codons=soft_stops,
            )
            ghmm = TrypGHMM(decoder_params=ghmm_params, markov_order=5, learn_ptu_switch=True)
            ghmm.fit_iterative(
                seqs,
                slas_by_chrom=slas_t,
                pas_by_chrom=pas_t,
                max_iter=4 if mode == "hybrid" else 2,
                adaptive_gene_penalty=False,
                verbose=False,
            )

        # Val-locked decoder parameters
        if mode == "neural":
            dec_params = DecoderParams(
                gene_penalty=14.0,
                w_tis=4.0 if has_sq else 2.0,
                w_len=0.0,
                p_strand_switch=0.025,
                alpha_internal_slas=4.0 if has_sq else 2.0,
                alpha_internal_pas=2.5 if has_sq else 0.0,
                w_utr5=0.8 if has_sq else 0.0,
                w_utr3=0.4 if has_sq else 0.0,
                beta_skip_atg_after_slas=12.0 if has_sq else 6.0,
                compute_posteriors=True,
                posterior_temp=0.35 if has_sq else 0.50,
                stop_codons=stops,
                soft_stop_codons=soft_stops,
            )
            source = "kinetoorf_neural"
        else:
            assert ghmm is not None
            dec_params = DecoderParams(
                gene_penalty=20.0,
                w_tis=1.0,
                w_len=1.0,
                p_strand_switch=ghmm.params.p_strand_switch,
                alpha_internal_slas=5.0 if has_sq else 2.0,
                alpha_internal_pas=3.0 if has_sq else 0.0,
                w_utr5=1.0 if has_sq else 0.0,
                w_utr3=0.5 if has_sq else 0.0,
                beta_skip_atg_after_slas=12.0 if has_sq else 6.0,
                compute_posteriors=True,
                posterior_temp=0.35 if has_sq else 0.50,
                stop_codons=stops,
                soft_stop_codons=soft_stops,
            )
            source = "kinetoorf_hybrid"

        empty = (SiteTrack.empty(), SiteTrack.empty())
        u5 = ghmm.utr5_curve if (ghmm is not None and has_sq and ghmm.utr5_curve.fitted) else None
        u3 = ghmm.utr3_curve if (ghmm is not None and has_sq and ghmm.utr3_curve.fitted) else None
        lfn = ghmm.cds_length_curve if (ghmm is not None and mode == "hybrid" and ghmm.cds_length_curve.fitted) else None

        preds = []
        for chrom, seq in seqs.items():
            if len(seq) < dec_params.min_orf_nt:
                continue
            ap = encode_dna(seq)
            am = revcomp_encoded(ap)
            seg_l, ev_l = predict_contig_logits(model, ap, device=device, batch_size=8, rc_tta=True)
            n_llr, n_tis, n_slas, _ = logits_to_viterbi_inputs(
                seg_l, ev_l, llr_scale=0.12, tis_offset=0.5, use_neural_slas_pas=(not has_sq),
                slas_prob_thresh=0.55,
            )
            if mode == "hybrid":
                assert ghmm is not None
                g_llr, g_tis = ghmm.score_contig(ap, am)
                llr_in = 0.50 * g_llr + 0.50 * n_llr
                tis_in = g_tis + 1.5 * n_tis
            else:
                llr_in, tis_in = n_llr, n_tis

            if has_sq:
                es = slas_t.get(chrom, empty) if slas_t else empty
                ep = pas_t.get(chrom, empty) if pas_t else empty
            else:
                es, ep = n_slas, empty

            preds.extend(
                decode_contig_viterbi(
                    chrom, seq, llr_in, params=dec_params, tis_scores=tis_in, length_logp_fn=lfn,
                    slas_plus=es[0], slas_minus=es[1], pas_plus=ep[0], pas_minus=ep[1],
                    utr5_logp_fn=u5, utr3_logp_fn=u3, arr_p=ap, arr_m=am,
                )
            )
    else:
        raise ValueError(f"Unsupported mode '{mode}'. Choose 'ghmm', 'neural', or 'hybrid'.")

    clens = {c: len(s) for c, s in seqs.items()}
    out_gff_p = Path(output_gff) if output_gff is not None else None
    if out_gff_p is not None:
        write_gff3(preds, out_gff_p, contig_lengths=clens, source=source, id_prefix=id_prefix)

    out_prot_p = Path(output_proteins) if output_proteins is not None else None
    if out_prot_p is not None:
        write_proteins_fasta(
            preds,
            seqs,
            out_prot_p,
            id_prefix=id_prefix,
            stop_codons=stops,
            genetic_code=genetic_code,
            soft_stop_codons=soft_stops,
        )

    dt = time.perf_counter() - t0
    if verbose:
        med_len = int(np.median([p.end - p.start for p in preds])) if preds else 0
        high_conf = sum(1 for p in preds if p.gene_posterior is not None and p.gene_posterior >= 0.90)
        ambig = sum(1 for p in preds if p.start_posterior is not None and p.start_posterior < 0.80)
        print(
            f"[kinetoorf] Done in {dt:.1f}s | {len(preds):,} ORFs (median {med_len:,} nt) | "
            f"high-conf genes (P>=0.9): {100.0*high_conf/max(len(preds),1):.1f}% | "
            f"ambiguous starts (P<0.8): {100.0*ambig/max(len(preds),1):.1f}%",
            flush=True,
        )
        if out_gff_p is not None:
            print(f"[kinetoorf] Wrote GFF3: {out_gff_p}", flush=True)
        if out_prot_p is not None:
            print(f"[kinetoorf] Wrote proteins: {out_prot_p}", flush=True)

    return AnnotationResult(
        predictions=preds,
        mode=mode,
        used_slapquant=has_sq,
        n_contigs=len(seqs),
        genome_bp=total_bp,
        gc_pct=gc_pct,
        runtime_sec=round(dt, 2),
        output_gff=out_gff_p,
        output_proteins=out_prot_p,
        genetic_code=genetic_code,
    )
