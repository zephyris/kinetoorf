"""Build per-nucleotide multi-task training tracks (with Tier 1/2/3 masking) for UNet."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from kinetoorf.decoder.viterbi import STANDARD_STARTS, STANDARD_STOPS, SiteTrack, encode_dna_u8, revcomp
from kinetoorf.io import GenomeAnnotation, parse_slapquant_gff, read_fasta

# Region segmentation class IDs (per strand)
SEG_IGNORE = -1
SEG_IG = 0
SEG_UTR5 = 1
SEG_CDS_F0 = 2
SEG_CDS_F1 = 3
SEG_CDS_F2 = 4
SEG_UTR3 = 5

# Point event bitmask flags (per strand)
EV_START = 1 << 0
EV_STOP = 1 << 1
EV_SLAS = 1 << 2
EV_PAS = 1 << 3


def normalize_cds_stop(cseq: str, start: int, end: int, strand: str) -> tuple[int, int, bool]:
    """Ensure [start, end) includes a canonical 3-bp stop codon if immediately adjacent.

    Handles TriTrypDB assemblies like LpyrrhocorisH10 whose GFF CDS excludes the stop codon.
    Returns (norm_start, norm_end, is_valid_canonical_orf).
    """
    L = len(cseq)
    if start < 0 or end > L or end <= start:
        return start, end, False

    if strand == "+":
        if (end - start) % 3 != 0:
            return start, end, False
        sub = cseq[start:end]
        if sub[-3:] not in STANDARD_STOPS and end + 3 <= L and cseq[end : end + 3] in STANDARD_STOPS:
            end += 3
            sub = cseq[start:end]
    else:
        if (end - start) % 3 != 0:
            return start, end, False
        sub = revcomp(cseq[start:end])
        if sub[-3:] not in STANDARD_STOPS and start - 3 >= 0 and revcomp(cseq[start - 3 : start]) in STANDARD_STOPS:
            start -= 3
            sub = revcomp(cseq[start:end])

    if len(sub) < 6 or len(sub) % 3 != 0:
        return start, end, False
    if sub[:3] not in STANDARD_STARTS or sub[-3:] not in STANDARD_STOPS:
        return start, end, False
    # Check no internal in-frame stop
    for i in range(3, len(sub) - 3, 3):
        if sub[i : i + 3] in STANDARD_STOPS:
            return start, end, False
    return start, end, True


def build_genome_tracks(
    fasta_path: Path,
    gff_path: Path,
    out_path: Path,
    min_slas_usage: int = 3,
    min_pas_usage: int = 3,
    min_contig_len: int = 2048,
    mask_orphan_transcripts: bool = True,
    orphan_min_slas_usage: float = 15.0,
    orphan_min_pas_usage: float = 15.0,
    orphan_slas_only_usage: float = 25.0,
    orphan_slas_only_span: int = 1000,
) -> dict[str, int]:
    """Convert one (FASTA, slapquant GFF) pair into a compressed NPZ of per-base tracks.

    Stores concatenated contigs (separated by masked N spacers of length 0 — actually
    stored per-contig offsets inside flat 1D arrays for ultra-fast random window slicing!).
    """
    seqs = read_fasta(fasta_path)
    ann: GenomeAnnotation = parse_slapquant_gff(gff_path)

    # Check genome-wide UTR3 coverage: if <15%, PAS RNA-seq is sparse -> mask PAS/UTR3 negatives
    n_pc = sum(1 for t in ann.transcripts.values() if t.is_single_exon)
    n_utr3 = sum(1 for t in ann.transcripts.values() if t.is_single_exon and t.utr3_segments)
    n_utr5 = sum(1 for t in ann.transcripts.values() if t.is_single_exon and t.utr5_segments)
    has_good_utr5 = (n_utr5 / max(n_pc, 1)) >= 0.30
    has_good_utr3 = (n_utr3 / max(n_pc, 1)) >= 0.20

    # Group annotations by contig
    tr_by_chrom: dict[str, list] = {}
    for tr in ann.transcripts.values():
        tr_by_chrom.setdefault(tr.chrom, []).append(tr)
    pg_by_chrom: dict[str, list] = {}
    for pg in ann.pseudogenes:
        pg_by_chrom.setdefault(pg.chrom, []).append(pg)
    nc_by_chrom: dict[str, list] = {}
    for nc in ann.ncrnas:
        nc_by_chrom.setdefault(nc.chrom, []).append(nc)
    slas_by_chrom: dict[str, list] = {}
    for s in ann.slas:
        if s.usage >= min_slas_usage and s.strand in ("+", "-"):
            slas_by_chrom.setdefault(s.chrom, []).append(s)
    pas_by_chrom: dict[str, list] = {}
    for p in ann.pas:
        if p.usage >= min_pas_usage and p.strand in ("+", "-"):
            pas_by_chrom.setdefault(p.chrom, []).append(p)

    # Keep contigs >= min_contig_len
    kept_chroms = [c for c, s in seqs.items() if len(s) >= min_contig_len]
    total_len = sum(len(seqs[c]) for c in kept_chroms)

    dna_all = np.empty(total_len, dtype=np.uint8)
    seg_all = np.zeros((2, total_len), dtype=np.int8)  # default IG (0)
    ev_all = np.zeros((2, total_len), dtype=np.uint8)
    site_mask_all = np.zeros((2, total_len), dtype=np.uint8)  # bit 0 = SLAS ok, bit 1 = PAS ok
    slas_u_all = np.zeros((2, total_len), dtype=np.uint16)
    pas_u_all = np.zeros((2, total_len), dtype=np.uint16)

    offsets = np.zeros(len(kept_chroms) + 1, dtype=np.int64)
    stats = {
        "contigs": len(kept_chroms),
        "total_bp": total_len,
        "valid_cds": 0,
        "masked_cds": 0,
        "orphan_slas_pas": 0,
        "orphan_slas_only": 0,
        "orphan_masked_bp": 0,
    }

    cursor = 0
    for idx, chrom in enumerate(kept_chroms):
        cseq = seqs[chrom]
        L = len(cseq)
        offsets[idx] = cursor
        arr = encode_dna_u8(cseq)
        dna_all[cursor : cursor + L] = arr

        seg = np.zeros((2, L), dtype=np.int8)
        ev = np.zeros((2, L), dtype=np.uint8)
        smask = np.zeros((2, L), dtype=np.uint8)
        su = np.zeros((2, L), dtype=np.uint16)
        pu = np.zeros((2, L), dtype=np.uint16)
        if has_good_utr5:
            smask |= 1
        if has_good_utr3:
            smask |= 2

        # Mask N stretches
        n_mask = arr >= 4
        seg[:, n_mask] = SEG_IGNORE
        smask[:, n_mask] = 0

        # Mask pseudogenes & ncRNAs as Tier 3 ignore
        for pg in pg_by_chrom.get(chrom, ()):
            s0, e0 = max(0, pg.start), min(L, pg.end)
            seg[:, s0:e0] = SEG_IGNORE
            smask[:, s0:e0] = 0
        for nc in nc_by_chrom.get(chrom, ()):
            s0, e0 = max(0, nc.start), min(L, nc.end)
            seg[:, s0:e0] = SEG_IGNORE
            smask[:, s0:e0] = 0

        # First paint Tier-2 unexpressed flanking masks, then paint UTRs & CDSs on top
        valid_trs: list[tuple[int, int, int, object]] = []
        for tr in tr_by_chrom.get(chrom, ()):
            if not tr.is_single_exon or tr.strand not in ("+", "-"):
                for ms, me in tr.cds_segments:
                    seg[:, max(0, ms) : min(L, me)] = SEG_IGNORE
                    smask[:, max(0, ms) : min(L, me)] = 0
                stats["masked_cds"] += 1
                continue
            s0, e0 = tr.cds_segments[0]
            ns, ne, ok = normalize_cds_stop(cseq, s0, e0, tr.strand)
            if not ok:
                seg[:, max(0, s0) : min(L, e0)] = SEG_IGNORE
                smask[:, max(0, s0) : min(L, e0)] = 0
                stats["masked_cds"] += 1
                continue
            st_i = 0 if tr.strand == "+" else 1
            valid_trs.append((ns, ne, st_i, tr))
            stats["valid_cds"] += 1

        # Paint flanking uncertainty mask for unexpressed UTRs (before painting true CDS/UTRs)
        for ns, ne, st_i, tr in valid_trs:
            if not tr.utr5_segments:
                # Mask 400 bp upstream on that strand for UTR/SLAS uncertainty
                if st_i == 0:
                    lo, hi = max(0, ns - 400), ns
                else:
                    lo, hi = ne, min(L, ne + 400)
                seg[st_i, lo:hi] = SEG_IGNORE
                smask[st_i, lo:hi] &= 0xFE
            if not tr.utr3_segments:
                # Mask 500 bp downstream on that strand for UTR/PAS uncertainty
                if st_i == 0:
                    lo, hi = ne, min(L, ne + 500)
                else:
                    lo, hi = max(0, ns - 500), ns
                seg[st_i, lo:hi] = SEG_IGNORE
                smask[st_i, lo:hi] &= 0xFD

        # Paint verified 5' and 3' UTRs
        for ns, ne, st_i, tr in valid_trs:
            for us, ue in tr.utr5_segments:
                u0, u1 = max(0, us), min(L, ue)
                if u1 > u0:
                    seg[st_i, u0:u1] = SEG_UTR5
            for us, ue in tr.utr3_segments:
                u0, u1 = max(0, us), min(L, ue)
                if u1 > u0:
                    seg[st_i, u0:u1] = SEG_UTR3

        # Paint verified CDS frames and Start/Stop events (highest priority)
        for ns, ne, st_i, tr in valid_trs:
            cds_len = ne - ns
            if st_i == 0:
                phases = ((np.arange(cds_len, dtype=np.int32) % 3) + SEG_CDS_F0).astype(np.int8)
                seg[0, ns:ne] = phases
                ev[0, ns] |= EV_START
                ev[0, ne - 1] |= EV_STOP
            else:
                # Minus strand 5'->3' runs from ne-1 down to ns
                phases = ((np.arange(cds_len - 1, -1, -1, dtype=np.int32) % 3) + SEG_CDS_F0).astype(np.int8)
                seg[1, ns:ne] = phases
                ev[1, ne - 1] |= EV_START
                ev[1, ns] |= EV_STOP

        # Paint SLAS & PAS events + raw usage counts (capped at uint16 max)
        for s in slas_by_chrom.get(chrom, ()):
            if 0 <= s.pos < L:
                st_i = 0 if s.strand == "+" else 1
                ev[st_i, s.pos] |= EV_SLAS
                smask[st_i, s.pos] |= 1
                su[st_i, s.pos] = min(65535, int(su[st_i, s.pos]) + int(s.usage))
        for p in pas_by_chrom.get(chrom, ()):
            if 0 <= p.pos < L:
                st_i = 0 if p.strand == "+" else 1
                ev[st_i, p.pos] |= EV_PAS
                smask[st_i, p.pos] |= 2
                pu[st_i, p.pos] = min(65535, int(pu[st_i, p.pos]) + int(p.usage))

        # Tier 3b: Orphan-transcript masking (Positive-Unlabeled hygiene).
        # Mask unannotated same-strand spans bracketed by strong orphan SLAS -> PAS pairs
        # (or strong orphan SLAS in sparse-PAS genomes) as SEG_IGNORE = -1, while keeping
        # EV_SLAS/EV_PAS and raw usage supervision active.
        if mask_orphan_transcripts:
            # Occupied mask = any annotated CDS, UTR, pseudogene, ncRNA, or N stretch on that strand
            ann_occ = np.zeros((2, L), dtype=np.bool_)
            ann_occ |= seg != SEG_IG
            # Add a small 30-bp margin around annotated valid transcripts so normal UTR edges aren't flagged
            for ns, ne, st_i, tr in valid_trs:
                all_segs = tr.cds_segments + tr.utr5_segments + tr.utr3_segments
                lo_t = max(0, min(x[0] for x in all_segs) - 30)
                hi_t = min(L, max(x[1] for x in all_segs) + 30)
                ann_occ[st_i, lo_t:hi_t] = True

            c_slas = [[], []]
            for s in slas_by_chrom.get(chrom, ()):
                if s.usage >= orphan_min_slas_usage and 0 <= s.pos < L:
                    c_slas[0 if s.strand == "+" else 1].append((s.pos, float(s.usage)))
            c_pas = [[], []]
            for p in pas_by_chrom.get(chrom, ()):
                if p.usage >= orphan_min_pas_usage and 0 <= p.pos < L:
                    c_pas[0 if p.strand == "+" else 1].append((p.pos, float(p.usage)))

            for st_i in (0, 1):
                if not c_slas[st_i]:
                    continue
                st_tr = SiteTrack.from_pairs(c_slas[st_i], True, 800, orphan_min_slas_usage, 0.25)
                pt_tr = (
                    SiteTrack.from_pairs(c_pas[st_i], True, 800, orphan_min_pas_usage, 0.30)
                    if c_pas[st_i]
                    else SiteTrack.empty()
                )
                p_pos = pt_tr.positions
                occ = ann_occ[st_i]
                masked_here = np.zeros(L, dtype=np.bool_)

                for sp, su_val in zip(st_tr.positions.tolist(), st_tr.raw_usage.tolist()):
                    if occ[sp]:
                        continue
                    if st_i == 0:
                        if np.any(occ[sp : min(L, sp + 400)]):
                            continue
                        # Look for first downstream dominant PAS in [sp+120, sp+8000] without crossing annotated feature
                        i0 = int(np.searchsorted(p_pos, sp + 120, side="left"))
                        i1 = int(np.searchsorted(p_pos, min(L - 1, sp + 8000), side="right"))
                        paired = False
                        for k in range(i0, i1):
                            pp = int(p_pos[k])
                            if np.any(occ[sp : pp + 1]):
                                break
                            masked_here[sp : pp + 1] = True
                            stats["orphan_slas_pas"] += 1
                            paired = True
                            break
                        if not paired and su_val >= orphan_slas_only_usage:
                            hi_s = min(L, sp + orphan_slas_only_span)
                            # Stop before any annotated feature
                            hits = np.flatnonzero(occ[sp:hi_s])
                            if len(hits) > 0:
                                hi_s = sp + int(hits[0])
                            if hi_s - sp >= 120:
                                masked_here[sp:hi_s] = True
                                stats["orphan_slas_only"] += 1
                    else:
                        if np.any(occ[max(0, sp - 400) : sp + 1]):
                            continue
                        i0 = int(np.searchsorted(p_pos, max(0, sp - 8000), side="left"))
                        i1 = int(np.searchsorted(p_pos, sp - 120, side="right"))
                        paired = False
                        for k in range(i1 - 1, i0 - 1, -1):
                            pp = int(p_pos[k])
                            if np.any(occ[pp : sp + 1]):
                                break
                            masked_here[pp : sp + 1] = True
                            stats["orphan_slas_pas"] += 1
                            paired = True
                            break
                        if not paired and su_val >= orphan_slas_only_usage:
                            lo_s = max(0, sp - orphan_slas_only_span)
                            hits = np.flatnonzero(occ[lo_s : sp + 1])
                            if len(hits) > 0:
                                lo_s = lo_s + int(hits[-1]) + 1
                            if (sp + 1) - lo_s >= 120:
                                masked_here[lo_s : sp + 1] = True
                                stats["orphan_slas_only"] += 1

                # Only overwrite currently-IG positions so annotated features are never touched
                to_mask = masked_here & (seg[st_i] == SEG_IG)
                n_mb = int(np.count_nonzero(to_mask))
                if n_mb > 0:
                    seg[st_i, to_mask] = SEG_IGNORE
                    stats["orphan_masked_bp"] += n_mb

        seg_all[:, cursor : cursor + L] = seg
        ev_all[:, cursor : cursor + L] = ev
        site_mask_all[:, cursor : cursor + L] = smask
        slas_u_all[:, cursor : cursor + L] = su
        pas_u_all[:, cursor : cursor + L] = pu
        cursor += L

    offsets[len(kept_chroms)] = cursor
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        dna=dna_all,
        seg=seg_all,
        ev=ev_all,
        site_mask=site_mask_all,
        slas_usage=slas_u_all,
        pas_usage=pas_u_all,
        offsets=offsets,
        chroms=np.array(kept_chroms),
    )
    return stats
