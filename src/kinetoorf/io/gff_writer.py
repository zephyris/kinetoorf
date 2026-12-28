"""Standards-compliant GFF3 and translated protein FASTA (.faa) writers for kinetoorf."""

from __future__ import annotations

from pathlib import Path

from kinetoorf.decoder.viterbi import STANDARD_STOPS, PredictedORF, revcomp

_CODON_TABLE_STANDARD: dict[str, str] = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}

_CODON_TABLE_BLASTOCRITHIDIA: dict[str, str] = {
    **_CODON_TABLE_STANDARD,
    "TAA": "E",
    "TAG": "E",
    "TGA": "W",
}


def translate_cds(
    cds_dna: str,
    stop_codons: frozenset[str] | None = None,
    *,
    genetic_code: str = "standard",
    soft_stop_codons: frozenset[str] | None = None,
) -> str:
    """Translate an intronless CDS nucleotide string into a protein sequence (stripping terminal stop).

    In `standard` genetic code:
      - Any codon in `stop_codons` (default: TAA, TAG, TGA) is translated as '*'.
      - Standard stop codons excluded from `stop_codons` are translated as 'X'.
    In `blastocrithidia` genetic code (or when `soft_stop_codons` is specified):
      - Internal TAA/TAG translate as 'E' and internal TGA translates as 'W' (when genetic_code=='blastocrithidia').
      - Only a terminal codon in `stop_codons | soft_stop_codons` is stripped as the translation stop.
    """
    stops = STANDARD_STOPS if stop_codons is None else stop_codons
    soft_stops = frozenset() if soft_stop_codons is None else soft_stop_codons
    table = _CODON_TABLE_BLASTOCRITHIDIA if genetic_code == "blastocrithidia" else _CODON_TABLE_STANDARD

    dna = cds_dna.upper()
    n_codons = len(dna) // 3
    aa: list[str] = []
    for ci in range(n_codons):
        cod = dna[ci * 3 : ci * 3 + 3]
        is_last = ci == n_codons - 1
        if is_last and (cod in stops or cod in soft_stops):
            break
        if cod in stops:
            aa.append("*")
        else:
            res = table.get(cod, "X")
            aa.append("X" if res == "*" else res)
    return "".join(aa)


def write_gff3(
    preds: list[PredictedORF],
    out_path: Path,
    contig_lengths: dict[str, int] | None = None,
    source: str = "kinetoorf",
    id_prefix: str = "KINETOORF",
) -> None:
    """Write hierarchical GFF3 (gene -> mRNA -> CDS) compatible with IGV, Artemis, Apollo, and TriTrypDB."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Sort predictions cleanly by contig order (or alphabetical) then start coordinate
    contig_rank = {c: i for i, c in enumerate(contig_lengths or ())}
    ordered = sorted(preds, key=lambda p: (contig_rank.get(p.chrom, 10**9), p.chrom, p.start, p.end))

    with out_path.open("w", encoding="utf-8") as fh:
        fh.write("##gff-version 3\n")
        if contig_lengths:
            for chrom, clen in contig_lengths.items():
                fh.write(f"##sequence-region {chrom} 1 {clen}\n")

        for idx, p in enumerate(ordered, 1):
            gid = f"{id_prefix}_{idx:06d}"
            tid = f"{gid}.1"
            cid = f"{gid}.1.CDS"
            s1 = p.start + 1
            e1 = p.end

            extra: list[str] = []
            if p.gene_posterior is not None:
                extra.append(f"gene_posterior={p.gene_posterior:.4f}")
            if p.start_posterior is not None:
                extra.append(f"start_posterior={p.start_posterior:.4f}")
            if p.nearest_slas is not None:
                extra.append(f"nearest_slas={p.nearest_slas + 1}")
            if p.nearest_pas is not None:
                extra.append(f"nearest_pas={p.nearest_pas + 1}")
            if len(p.start_alternatives) > 1:
                alt_s = ",".join(
                    f"{a.start_pos + 1}:{a.prob:.3f}:{a.cdf:.3f}"
                    for a in p.start_alternatives[:5]
                    if a.prob >= 0.01
                )
                if alt_s:
                    extra.append(f"alt_starts_cdf={alt_s}")
            extra_str = (";" + ";".join(extra)) if extra else ""

            fh.write(f"{p.chrom}\t{source}\tgene\t{s1}\t{e1}\t{p.score:.2f}\t{p.strand}\t.\tID={gid}{extra_str}\n")
            fh.write(f"{p.chrom}\t{source}\tmRNA\t{s1}\t{e1}\t{p.score:.2f}\t{p.strand}\t.\tID={tid};Parent={gid}\n")
            fh.write(f"{p.chrom}\t{source}\tCDS\t{s1}\t{e1}\t{p.score:.2f}\t{p.strand}\t0\tID={cid};Parent={tid}\n")


def write_proteins_fasta(
    preds: list[PredictedORF],
    seqs: dict[str, str],
    out_path: Path,
    id_prefix: str = "KINETOORF",
    stop_codons: frozenset[str] | None = None,
    *,
    genetic_code: str = "standard",
    soft_stop_codons: frozenset[str] | None = None,
) -> int:
    """Write translated protein sequences (.faa) matching the GFF3 gene IDs."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    contig_rank = {c: i for i, c in enumerate(seqs)}
    ordered = sorted(preds, key=lambda p: (contig_rank.get(p.chrom, 10**9), p.chrom, p.start, p.end))
    n = 0
    with out_path.open("w", encoding="utf-8") as fh:
        for idx, p in enumerate(ordered, 1):
            cseq = seqs.get(p.chrom)
            if not cseq:
                continue
            dna = cseq[p.start : p.end]
            if p.strand == "-":
                dna = revcomp(dna)
            prot = translate_cds(
                dna,
                stop_codons=stop_codons,
                genetic_code=genetic_code,
                soft_stop_codons=soft_stop_codons,
            )
            gid = f"{id_prefix}_{idx:06d}.1"
            post_tag = f" gene_post={p.gene_posterior:.3f}" if p.gene_posterior is not None else ""
            start_tag = f" start_post={p.start_posterior:.3f}" if p.start_posterior is not None else ""
            fh.write(f">{gid} {p.chrom}:{p.start + 1}-{p.end}({p.strand}) len={len(prot)}aa{post_tag}{start_tag}\n")
            for pos in range(0, len(prot), 80):
                fh.write(prot[pos : pos + 80] + "\n")
            n += 1
    return n
