"""Minimal FASTA parser (supports plain and .gz files)."""

from __future__ import annotations

import gzip
from pathlib import Path


def read_fasta(path: Path) -> dict[str, str]:
    """Read a FASTA (or .fa.gz / .fasta.gz) file into {contig_id: uppercase_seq}."""
    opener = gzip.open if path.suffix == ".gz" else open
    seqs: dict[str, str] = {}
    name: str | None = None
    chunks: list[str] = []

    with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if not line:
                continue
            if line.startswith(">"):
                if name is not None:
                    seqs[name] = "".join(chunks).upper()
                name = line[1:].strip().split()[0]
                chunks = []
            else:
                chunks.append(line.strip())
        if name is not None:
            seqs[name] = "".join(chunks).upper()
    return seqs
