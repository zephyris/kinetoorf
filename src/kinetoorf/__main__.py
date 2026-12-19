"""Allow `python -m kinetoorf <genome.fasta> -o <genes.gff3>` execution."""

from kinetoorf.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
