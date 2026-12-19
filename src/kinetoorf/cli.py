"""Turnkey parasitologist-friendly command-line interface for kinetoorf."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from kinetoorf import __version__
from kinetoorf.api import annotate_genome


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kinetoorf",
        description=(
            "Turnkey gene & start-codon annotation for kinetoplastid genomes.\n"
            "Default mode (--mode ghmm) self-trains automatically from your genome FASTA on CPU."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  kinetoorf genome.fasta -o genes.gff3\n"
            "  kinetoorf genome.fasta --slapquant slapquant.gff3 -o genes.gff3 --proteins proteins.faa\n"
            "  kinetoorf genome.fasta --mode hybrid --model best.pt -o genes.gff3\n"
        ),
    )
    parser.add_argument("fasta", type=Path, help="Input genome assembly in FASTA format (.fa, .fasta, or .gz).")
    parser.add_argument(
        "-o", "--output", type=Path, default=None,
        help="Output GFF3 file path (default: <input_stem>.kinetoorf.gff3).",
    )
    parser.add_argument(
        "--slapquant", type=Path, default=None,
        help="Optional slapquant GFF3 file with experimental SLAS and PAS sites.",
    )
    parser.add_argument(
        "--mode", choices=["ghmm", "neural", "hybrid"], default="ghmm",
        help="Annotation engine: 'ghmm' (default, fast CPU self-training), 'neural' (UNet), or 'hybrid'.",
    )
    parser.add_argument(
        "--model", type=Path, default=None,
        help="Trained UNet checkpoint (.pt), used only with --mode neural or --mode hybrid.",
    )
    parser.add_argument(
        "--proteins", type=Path, default=None,
        help="Optional output FASTA (.faa) for translated protein sequences.",
    )
    parser.add_argument(
        "--stop", default="TAA,TAG,TGA",
        help="Comma-separated stop codons (default: TAA,TAG,TGA; e.g., --stop TGA for Blastocrithidia nonstop).",
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="Suppress progress messages.")
    parser.add_argument("-V", "--version", action="version", version=f"kinetoorf {__version__}")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.fasta.exists():
        print(f"Error: input FASTA not found: {args.fasta}", file=sys.stderr)
        return 2

    out_gff = args.output
    if out_gff is None:
        stem = args.fasta.name
        for suf in (".gz", ".fasta", ".fna", ".fa"):
            if stem.endswith(suf):
                stem = stem[: -len(suf)]
        out_gff = args.fasta.with_name(f"{stem}.kinetoorf.gff3")

    annotate_genome(
        fasta=args.fasta,
        output_gff=out_gff,
        slapquant_gff=args.slapquant,
        mode=args.mode,
        model_checkpoint=args.model,
        stop_codons=args.stop,
        output_proteins=args.proteins,
        verbose=not args.quiet,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
