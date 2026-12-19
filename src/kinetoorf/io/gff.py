"""Fast streaming parser for TriTrypDB + slapquant GFF3 annotations."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(slots=True)
class SiteFeature:
    """Single-nucleotide SLAS or PAS feature from slapquant."""

    chrom: str
    pos: int  # 0-based genomic coordinate (GFF 1-based pos - 1)
    strand: str  # '+' or '-'
    usage: int
    parent: str | None = None
    feature_id: str | None = None


@dataclass(slots=True)
class IntervalFeature:
    """Half-open 0-based genomic interval [start, end)."""

    chrom: str
    start: int
    end: int
    strand: str
    feature_type: str
    feature_id: str | None = None
    parent: str | None = None


@dataclass
class TranscriptAnnotation:
    """Grouped protein-coding transcript with CDS and optional slaputrs UTRs."""

    transcript_id: str
    gene_id: str
    chrom: str
    strand: str
    cds_segments: list[tuple[int, int]] = field(default_factory=list)  # 0-based [start, end)
    utr5_segments: list[tuple[int, int]] = field(default_factory=list)
    utr3_segments: list[tuple[int, int]] = field(default_factory=list)
    slas_sites: list[SiteFeature] = field(default_factory=list)
    pas_sites: list[SiteFeature] = field(default_factory=list)

    @property
    def is_single_exon(self) -> bool:
        return len(self.cds_segments) == 1

    @property
    def cds_start(self) -> int:
        return min(s for s, _ in self.cds_segments)

    @property
    def cds_end(self) -> int:
        return max(e for _, e in self.cds_segments)

    @property
    def cds_length(self) -> int:
        return sum(e - s for s, e in self.cds_segments)


@dataclass
class GenomeAnnotation:
    """Complete parsed GFF3 annotation for a single genome."""

    name: str
    contig_lengths: dict[str, int]
    transcripts: dict[str, TranscriptAnnotation]
    slas: list[SiteFeature]
    pas: list[SiteFeature]
    pseudogenes: list[IntervalFeature]
    ncrnas: list[IntervalFeature]


def _parse_attrs(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in raw.split(";"):
        if "=" in item:
            k, v = item.split("=", 1)
            out[k] = v
    return out


def parse_slapquant_gff(
    path: Path,
    *,
    normalize_slapquant_offsets: bool = True,
) -> GenomeAnnotation:
    """Parse a TriTrypDB + slapquant/slaputrs GFF3 file into 0-based coordinates.

    When `normalize_slapquant_offsets=True` (default), records with column-2 source
    ``slapquant`` are normalized to exact 0-bp reverse-complement strand symmetry:
      - Minus-strand ``SLAS`` is shifted by +1 bp so both ``+`` and ``-`` coordinates
        land on the ``A`` nucleotide of the canonical ``AG`` trans-splice acceptor.
      - Plus-strand ``PAS`` is shifted by -1 bp so both ``+`` and ``-`` coordinates
        land on the poly(A) cleavage adenosine.
    """
    contig_lengths: dict[str, int] = {}
    gene_types: dict[str, str] = {}
    mrna_meta: dict[str, tuple[str, str, str]] = {}  # tid -> (gene_id, chrom, strand)
    cds_fallback_meta: dict[str, tuple[str, str, str]] = {}
    cds_by_tid: dict[str, list[tuple[int, int]]] = {}
    utr5_by_tid: dict[str, list[tuple[int, int]]] = {}
    utr3_by_tid: dict[str, list[tuple[int, int]]] = {}
    slas_list: list[SiteFeature] = []
    pas_list: list[SiteFeature] = []
    pseudogenes: list[IntervalFeature] = []
    ncrnas: list[IntervalFeature] = []

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("##FASTA"):
                break
            if line.startswith("##sequence-region"):
                parts = line.strip().split()
                if len(parts) >= 4:
                    try:
                        contig_lengths[parts[1]] = int(parts[3])
                    except ValueError:
                        pass
                continue
            if line.startswith("#") or not line.strip():
                continue

            parts = line.rstrip("\n").split("\t")
            if len(parts) < 9:
                continue

            chrom, source, ftype, start_s, end_s, _, strand, _, attr_s = parts
            start0 = int(start_s) - 1
            end0 = int(end_s)
            attrs = _parse_attrs(attr_s)
            is_sq_src = normalize_slapquant_offsets and source.lower() == "slapquant"

            if ftype == "SLAS":
                usage_s = attrs.get("usage", "1")
                try:
                    usage = int(float(usage_s))
                except ValueError:
                    usage = 1
                pos = start0 + 1 if (is_sq_src and strand == "-") else start0
                clen = contig_lengths.get(chrom)
                if clen is not None and pos >= clen:
                    pos = clen - 1
                slas_list.append(
                    SiteFeature(
                        chrom=chrom,
                        pos=pos,
                        strand=strand,
                        usage=usage,
                        parent=attrs.get("Parent"),
                        feature_id=attrs.get("ID"),
                    )
                )
            elif ftype == "PAS":
                usage_s = attrs.get("usage", "1")
                try:
                    usage = int(float(usage_s))
                except ValueError:
                    usage = 1
                pos = max(0, start0 - 1) if (is_sq_src and strand == "+") else start0
                pas_list.append(
                    SiteFeature(
                        chrom=chrom,
                        pos=pos,
                        strand=strand,
                        usage=usage,
                        parent=attrs.get("Parent"),
                        feature_id=attrs.get("ID"),
                    )
                )
            elif ftype in ("protein_coding_gene", "gene"):
                gid = attrs.get("ID", "")
                if gid:
                    gene_types[gid] = ftype
            elif ftype == "pseudogene":
                gid = attrs.get("ID", "")
                if gid:
                    gene_types[gid] = ftype
                pseudogenes.append(
                    IntervalFeature(chrom, start0, end0, strand, ftype, gid, None)
                )
            elif ftype in ("ncRNA_gene", "tRNA", "rRNA", "snRNA", "snoRNA", "ncRNA"):
                gid = attrs.get("ID", "")
                if ftype == "ncRNA_gene" and gid:
                    gene_types[gid] = ftype
                    ncrnas.append(
                        IntervalFeature(chrom, start0, end0, strand, ftype, gid, None)
                    )
            elif ftype in ("mRNA", "transcript", "pseudogenic_transcript"):
                tid = attrs.get("ID", "")
                pid = attrs.get("Parent", "")
                if tid:
                    mrna_meta[tid] = (pid, chrom, strand)
            elif ftype == "CDS":
                pid = attrs.get("Parent", "")
                if pid:
                    cds_by_tid.setdefault(pid, []).append((start0, end0))
                    if pid not in cds_fallback_meta:
                        cds_fallback_meta[pid] = (attrs.get("gene_id", ""), chrom, strand)
            elif ftype == "five_prime_UTR":
                pid = attrs.get("Parent", "")
                if pid:
                    utr5_by_tid.setdefault(pid, []).append((start0, end0))
            elif ftype == "three_prime_UTR":
                pid = attrs.get("Parent", "")
                if pid:
                    utr3_by_tid.setdefault(pid, []).append((start0, end0))

    transcripts: dict[str, TranscriptAnnotation] = {}
    gene_to_tids: dict[str, list[str]] = {}
    for tid, segs in cds_by_tid.items():
        gid, chrom, strand = mrna_meta.get(tid) or cds_fallback_meta.get(tid, ("", "", "."))
        if gene_types.get(gid) == "pseudogene":
            continue
        segs_sorted = sorted(segs)
        ta = TranscriptAnnotation(
            transcript_id=tid,
            gene_id=gid,
            chrom=chrom,
            strand=strand,
            cds_segments=segs_sorted,
            utr5_segments=sorted(utr5_by_tid.get(tid, [])),
            utr3_segments=sorted(utr3_by_tid.get(tid, [])),
        )
        transcripts[tid] = ta
        if gid:
            gene_to_tids.setdefault(gid, []).append(tid)

    # Link parented SLAS/PAS sites to transcripts
    for site in slas_list:
        if site.parent and site.parent in gene_to_tids:
            for tid in gene_to_tids[site.parent]:
                transcripts[tid].slas_sites.append(site)
    for site in pas_list:
        if site.parent and site.parent in gene_to_tids:
            for tid in gene_to_tids[site.parent]:
                transcripts[tid].pas_sites.append(site)

    return GenomeAnnotation(
        name=path.stem,
        contig_lengths=contig_lengths,
        transcripts=transcripts,
        slas=slas_list,
        pas=pas_list,
        pseudogenes=pseudogenes,
        ncrnas=ncrnas,
    )
