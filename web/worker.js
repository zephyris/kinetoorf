/* Dedicated Web Worker for kinetoorf (Pyodide + NumPy).
 * Runs self-training GHMM and neural/hybrid Viterbi decoding completely off the main UI thread
 * so full genomes never freeze the browser or trigger "Page Unresponsive" checks.
 */

importScripts("https://cdn.jsdelivr.net/pyodide/v0.26.4/full/pyodide.js");

let pyodide = null;

async function init() {
  try {
    self.postMessage({ type: "log", text: "Initializing Pyodide WebAssembly runtime (off main thread)..." });
    pyodide = await loadPyodide({
      stdout: (line) => self.postMessage({ type: "log", text: line }),
      stderr: (line) => self.postMessage({ type: "log", text: line }),
    });
    self.postMessage({ type: "log", text: "Loading NumPy & micropip..." });
    await pyodide.loadPackage(["numpy", "micropip"]);

    const wheelUrl = new URL("./kinetoorf-1.0.0-py3-none-any.whl", self.location.href).href;
    self.postMessage({ type: "log", text: "Installing pure-Python kinetoorf wheel..." });
    pyodide.globals.set("_wheel_url", wheelUrl);
    const version = await pyodide.runPythonAsync(`
import micropip
await micropip.install(_wheel_url, deps=False)
import kinetoorf
kinetoorf.__version__
    `);
    self.postMessage({ type: "ready", version });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

async function generateDemo() {
  try {
    const fasta = await pyodide.runPythonAsync(`
import numpy as np
rng = np.random.default_rng(7)
codons = ["GCG","GCC","CTG","CTC","AAG","GAG","GAC","TTC","ATC","CGC","AGC","ACC","GTG","GGC"]
ig = list("ATATTTAAATCGCATATAATTTATATCGAT")
parts = []
for _ in range(25):
    parts.append("".join(rng.choice(ig, size=240)) + "CAACAATG" + "".join(rng.choice(codons, size=240)) + "TGA")
">demo_kinetoplastid_contig\\n" + "".join(parts) + "\\n"
    `);
    self.postMessage({ type: "demo_ready", fasta });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

function buildPreviewAndJsonPy() {
  return `
med_len = int(np.median([p.end - p.start for p in preds])) if preds else 0
hi_g = sum(1 for p in preds if p.gene_posterior is not None and p.gene_posterior >= 0.90)
amb_s = sum(1 for p in preds if p.start_posterior is not None and p.start_posterior < 0.80)
preview = []
for idx, p in enumerate(preds[:20], 1):
    alts = ", ".join(f"{a.start_pos+1} ({100*a.prob:.0f}%)" for a in p.start_alternatives[:3] if a.prob >= 0.02)
    preview.append({
        "id": f"KINETOORF_{idx:06d}", "chrom": p.chrom, "start": p.start+1, "end": p.end,
        "strand": p.strand, "len": p.end - p.start,
        "gp": round(p.gene_posterior, 3) if p.gene_posterior is not None else None,
        "sp": round(p.start_posterior, 3) if p.start_posterior is not None else None,
        "alts": alts or "Single start",
    })
genes_meta = []
for idx, p in enumerate(preds[:500], 1):
    genes_meta.append({
        "id": f"KINETOORF_{idx:06d}", "chrom": p.chrom, "start": int(p.start), "end": int(p.end),
        "strand": p.strand,
        "gp": round(p.gene_posterior, 3) if p.gene_posterior is not None else None,
        "sp": round(p.start_posterior, 3) if p.start_posterior is not None else None,
        "alts": [{"pos": int(a.start_pos), "prob": round(float(a.prob), 4), "cdf": round(float(a.cdf), 4)} for a in p.start_alternatives[:12]],
    })
`;
}

async function runAnnotation(payload) {
  try {
    const { faText, sqText, stops } = payload;
    pyodide.FS.writeFile("/input.fasta", faText);
    let sqArg = null;
    if (sqText) {
      pyodide.FS.writeFile("/slapquant.gff3", sqText);
      sqArg = "/slapquant.gff3";
    } else {
      try {
        pyodide.FS.unlink("/slapquant.gff3");
      } catch (_) {}
    }

    pyodide.globals.set("_sq_path", sqArg);
    pyodide.globals.set("_stop_codons", stops || "TAA,TAG,TGA");

    const jsonOut = await pyodide.runPythonAsync(`
import json, numpy as np
from pathlib import Path
from kinetoorf import annotate_genome
from kinetoorf.io.fasta import read_fasta
from kinetoorf.io.gff import parse_slapquant_gff

_LAST_SEQS = read_fasta(Path("/input.fasta"))
_LAST_ANN_SQ = parse_slapquant_gff(Path(_sq_path)) if _sq_path else None

res = annotate_genome(
    "/input.fasta",
    output_gff="/output.gff3",
    slapquant_gff=_sq_path,
    mode="ghmm",
    stop_codons=_stop_codons,
    output_proteins="/proteins.faa",
    verbose=True,
)
preds = res.predictions
_LAST_PREDS = preds
${buildPreviewAndJsonPy()}
json.dumps({
    "mode": "ghmm",
    "n_genes": len(preds), "genome_kb": round(res.genome_bp / 1000, 1),
    "gc_pct": res.gc_pct, "med_len": med_len, "runtime_sec": res.runtime_sec,
    "pct_hi_gene": round(100 * hi_g / max(len(preds), 1), 1),
    "pct_amb_start": round(100 * amb_s / max(len(preds), 1), 1),
    "gff": Path("/output.gff3").read_text(),
    "faa": Path("/proteins.faa").read_text(),
    "preview": preview,
    "genes": genes_meta,
})
    `);
    self.postMessage({ type: "done", data: JSON.parse(jsonOut) });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

async function prepareNeural(payload) {
  try {
    const { faText, sqText, stops, mode } = payload;
    pyodide.FS.writeFile("/input.fasta", faText);
    let sqArg = null;
    if (sqText) {
      pyodide.FS.writeFile("/slapquant.gff3", sqText);
      sqArg = "/slapquant.gff3";
    } else {
      try {
        pyodide.FS.unlink("/slapquant.gff3");
      } catch (_) {}
    }

    pyodide.globals.set("_sq_path", sqArg);
    pyodide.globals.set("_stop_codons", stops || "TAA,TAG,TGA");
    pyodide.globals.set("_neural_mode", mode);

    const metaJson = await pyodide.runPythonAsync(`
import json, time, numpy as np
from pathlib import Path
from kinetoorf.api import _build_slapquant_tracks, parse_stop_codons
from kinetoorf.decoder.viterbi import DecoderParams, SiteTrack
from kinetoorf.ghmm import TrypGHMM
from kinetoorf.ghmm.model import encode_dna, revcomp_encoded
from kinetoorf.io.fasta import read_fasta
from kinetoorf.io.gff import parse_slapquant_gff

_N_T0 = time.perf_counter()
_LAST_SEQS = read_fasta(Path("/input.fasta"))
_N_HAS_SQ = _sq_path is not None
_LAST_ANN_SQ = parse_slapquant_gff(Path(_sq_path)) if _N_HAS_SQ else None
_N_SLAS_T, _N_PAS_T = _build_slapquant_tracks(Path(_sq_path)) if _N_HAS_SQ else (None, None)
_N_STOPS = parse_stop_codons(_stop_codons)
_N_MODE = _neural_mode
_N_PREDS = []

_N_TOTAL_BP = sum(len(s) for s in _LAST_SEQS.values())
_N_GC_BP = sum(s.count("G") + s.count("C") for s in _LAST_SEQS.values())
_N_ACGT_BP = sum(s.count("A") + s.count("C") + s.count("G") + s.count("T") for s in _LAST_SEQS.values())
_N_GC_PCT = round(100.0 * _N_GC_BP / max(_N_ACGT_BP, 1), 2)

_N_GHMM = None
if _N_MODE == "hybrid" or _N_HAS_SQ:
    print(f"[kinetoorf] Fitting GHMM helper for {_N_MODE} mode...", flush=True)
    _gp = DecoderParams(
        gene_penalty=24.0,
        alpha_internal_slas=5.0 if _N_HAS_SQ else 0.0,
        alpha_internal_pas=3.0 if _N_HAS_SQ else 0.0,
        w_utr5=1.0 if _N_HAS_SQ else 0.0,
        w_utr3=0.5 if _N_HAS_SQ else 0.0,
        beta_skip_atg_after_slas=10.0 if _N_HAS_SQ else 0.0,
        stop_codons=_N_STOPS,
    )
    _N_GHMM = TrypGHMM(decoder_params=_gp, markov_order=5, learn_ptu_switch=True)
    _N_GHMM.fit_iterative(
        _LAST_SEQS, slas_by_chrom=_N_SLAS_T, pas_by_chrom=_N_PAS_T,
        max_iter=4 if _N_MODE == "hybrid" else 2,
        adaptive_gene_penalty=False,
        verbose=(_N_MODE == "hybrid"),
    )

if _N_MODE == "neural":
    _N_DEC_PARAMS = DecoderParams(
        gene_penalty=14.0, w_tis=4.0 if _N_HAS_SQ else 2.0, w_len=0.0, p_strand_switch=0.025,
        alpha_internal_slas=4.0 if _N_HAS_SQ else 2.0, alpha_internal_pas=2.5 if _N_HAS_SQ else 0.0,
        w_utr5=0.8 if _N_HAS_SQ else 0.0, w_utr3=0.4 if _N_HAS_SQ else 0.0,
        beta_skip_atg_after_slas=12.0 if _N_HAS_SQ else 6.0,
        compute_posteriors=True, posterior_temp=0.35 if _N_HAS_SQ else 0.50, stop_codons=_N_STOPS,
    )
    _N_SOURCE = "kinetoorf_neural"
else:
    _N_DEC_PARAMS = DecoderParams(
        gene_penalty=20.0, w_tis=1.0, w_len=1.0, p_strand_switch=_N_GHMM.params.p_strand_switch,
        alpha_internal_slas=5.0 if _N_HAS_SQ else 2.0, alpha_internal_pas=3.0 if _N_HAS_SQ else 0.0,
        w_utr5=1.0 if _N_HAS_SQ else 0.0, w_utr3=0.5 if _N_HAS_SQ else 0.0,
        beta_skip_atg_after_slas=12.0 if _N_HAS_SQ else 6.0,
        compute_posteriors=True, posterior_temp=0.35 if _N_HAS_SQ else 0.50, stop_codons=_N_STOPS,
    )
    _N_SOURCE = "kinetoorf_hybrid"

_N_CONTIGS = [{"chrom": c, "length": len(s)} for c, s in _LAST_SEQS.items() if len(s) >= _N_DEC_PARAMS.min_orf_nt]
json.dumps({"contigs": _N_CONTIGS, "total_bp": _N_TOTAL_BP, "gc_pct": _N_GC_PCT})
    `);
    self.postMessage({ type: "neural_prepared", data: JSON.parse(metaJson) });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

async function getContigDna(payload) {
  try {
    pyodide.globals.set("_req_chrom", payload.chrom);
    const pyBuf = await pyodide.runPythonAsync(`
from kinetoorf.ghmm.model import encode_dna
encode_dna(_LAST_SEQS[_req_chrom]).tobytes()
    `);
    const u8 = new Uint8Array(pyBuf.toJs());
    pyBuf.destroy();
    self.postMessage({ type: "contig_dna", chrom: payload.chrom, dna: u8.buffer }, [u8.buffer]);
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

async function decodeContigNeural(payload) {
  try {
    const { chrom, segBuf, evBuf } = payload;
    pyodide.globals.set("_dec_chrom", chrom);
    pyodide.globals.set("_dec_seg_bytes", new Uint8Array(segBuf));
    pyodide.globals.set("_dec_ev_bytes", new Uint8Array(evBuf));

    const nFound = await pyodide.runPythonAsync(`
import numpy as np
from kinetoorf.decoder.viterbi import SiteTrack, decode_contig_viterbi
from kinetoorf.ghmm.model import encode_dna, revcomp_encoded

def _local_peak_positions(probs, thresh, nms_radius):
    cand = np.flatnonzero(probs >= thresh)
    if len(cand) == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float32)
    vals = probs[cand]
    order = np.argsort(-vals)
    kept_pos, kept_val = [], []
    suppressed = np.zeros(len(probs), dtype=np.bool_)
    n = len(probs)
    for idx in order:
        p = int(cand[idx])
        if suppressed[p]:
            continue
        kept_pos.append(p)
        kept_val.append(float(vals[idx]))
        suppressed[max(0, p - nms_radius):min(n, p + nms_radius + 1)] = True
    kp = np.array(kept_pos, dtype=np.int32)
    kv = np.array(kept_val, dtype=np.float32)
    s_ord = np.argsort(kp)
    return kp[s_ord], kv[s_ord]

def _logits_to_viterbi_inputs_np(seg_logits, ev_logits, llr_scale=0.12, tis_offset=0.5, use_neural_slas=True, slas_thresh=0.55):
    L = seg_logits.shape[-1]
    m = np.max(seg_logits, axis=1, keepdims=True)
    ex = np.exp(seg_logits - m)
    probs = ex / np.sum(ex, axis=1, keepdims=True)
    p_non = np.clip(probs[:, 0, :] + probs[:, 1, :] + probs[:, 5, :], 1e-6, 1.0)
    log_non = np.log(p_non)
    p_cds = np.clip(probs[:, 2:5, :], 1e-6, 1.0)
    phase_llr = (np.log(p_cds) - log_non[:, None, :]) * llr_scale
    coding_llr = np.empty((2, 3, L), dtype=np.float32)
    idx = np.arange(L, dtype=np.int32)
    rc_idx = (L - 1) - idx
    for f in range(3):
        coding_llr[0, f] = phase_llr[0, (idx - f) % 3, idx]
        coding_llr[1, f] = phase_llr[1, (rc_idx - f) % 3, idx]
    tis_scores = np.clip(ev_logits[:, 0, :] - tis_offset, -10.0, 15.0).astype(np.float32)
    st = [SiteTrack.empty(), SiteTrack.empty()]
    if use_neural_slas:
        sp_all = 1.0 / (1.0 + np.exp(-np.clip(ev_logits[:, 2, :], -20.0, 20.0)))
        for s in (0, 1):
            kp, kv = _local_peak_positions(sp_all[s], slas_thresh, 15)
            if len(kp) > 0:
                st[s] = SiteTrack(positions=kp, weights=(kv * 4.0).astype(np.float32), raw_usage=kv)
    return coding_llr, tis_scores, (st[0], st[1])

_seq = _LAST_SEQS[_dec_chrom]
_L = len(_seq)
_seg_l = np.frombuffer(bytes(_dec_seg_bytes.to_py()), dtype=np.float32).reshape(2, 6, _L)
_ev_l = np.frombuffer(bytes(_dec_ev_bytes.to_py()), dtype=np.float32).reshape(2, 4, _L)
_ap = encode_dna(_seq)
_am = revcomp_encoded(_ap)
_n_llr, _n_tis, _n_slas = _logits_to_viterbi_inputs_np(
    _seg_l, _ev_l, llr_scale=0.12, tis_offset=0.5, use_neural_slas=(not _N_HAS_SQ), slas_thresh=0.55
)
if _N_MODE == "hybrid":
    _g_llr, _g_tis = _N_GHMM.score_contig(_ap, _am)
    _llr_in = 0.50 * _g_llr + 0.50 * _n_llr
    _tis_in = _g_tis + 1.5 * _n_tis
else:
    _llr_in, _tis_in = _n_llr, _n_tis

_empty = (SiteTrack.empty(), SiteTrack.empty())
if _N_HAS_SQ:
    _es = _N_SLAS_T.get(_dec_chrom, _empty)
    _ep = _N_PAS_T.get(_dec_chrom, _empty)
else:
    _es, _ep = _n_slas, _empty

_u5 = _N_GHMM.utr5_curve if (_N_GHMM is not None and _N_HAS_SQ and _N_GHMM.utr5_curve.fitted) else None
_u3 = _N_GHMM.utr3_curve if (_N_GHMM is not None and _N_HAS_SQ and _N_GHMM.utr3_curve.fitted) else None
_lfn = _N_GHMM.cds_length_curve if (_N_GHMM is not None and _N_MODE == "hybrid" and _N_GHMM.cds_length_curve.fitted) else None

_cp = decode_contig_viterbi(
    _dec_chrom, _seq, _llr_in, params=_N_DEC_PARAMS, tis_scores=_tis_in, length_logp_fn=_lfn,
    slas_plus=_es[0], slas_minus=_es[1], pas_plus=_ep[0], pas_minus=_ep[1],
    utr5_logp_fn=_u5, utr3_logp_fn=_u3, arr_p=_ap, arr_m=_am,
)
_N_PREDS.extend(_cp)
len(_cp)
    `);
    self.postMessage({ type: "contig_decoded", chrom, nGenes: nFound });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

async function finalizeNeural() {
  try {
    const jsonOut = await pyodide.runPythonAsync(`
import json, time, numpy as np
from pathlib import Path
from kinetoorf.io.gff_writer import write_gff3, write_proteins_fasta

preds = _N_PREDS
_LAST_PREDS = preds
clens = {c: len(s) for c, s in _LAST_SEQS.items()}
write_gff3(preds, Path("/output.gff3"), contig_lengths=clens, source=_N_SOURCE, id_prefix="KINETOORF")
write_proteins_fasta(preds, _LAST_SEQS, Path("/proteins.faa"), id_prefix="KINETOORF", stop_codons=_N_STOPS)
dt = round(time.perf_counter() - _N_T0, 2)
${buildPreviewAndJsonPy()}
json.dumps({
    "mode": _N_MODE,
    "n_genes": len(preds), "genome_kb": round(_N_TOTAL_BP / 1000, 1),
    "gc_pct": _N_GC_PCT, "med_len": med_len, "runtime_sec": dt,
    "pct_hi_gene": round(100 * hi_g / max(len(preds), 1), 1),
    "pct_amb_start": round(100 * amb_s / max(len(preds), 1), 1),
    "gff": Path("/output.gff3").read_text(),
    "faa": Path("/proteins.faa").read_text(),
    "preview": preview,
    "genes": genes_meta,
})
    `);
    self.postMessage({ type: "done", data: JSON.parse(jsonOut) });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

async function getLocusData(payload) {
  try {
    const { geneIdx, flankBp } = payload;
    pyodide.globals.set("_loc_idx", geneIdx);
    pyodide.globals.set("_loc_flank", flankBp || 1200);
    const jsonOut = await pyodide.runPythonAsync(`
import json, numpy as np
from kinetoorf.ghmm.model import encode_dna

p = _LAST_PREDS[_loc_idx]
seq = _LAST_SEQS[p.chrom]
L = len(seq)
lo = max(0, p.start - _loc_flank)
hi = min(L, p.end + _loc_flank)
mid = (p.start + p.end) // 2
if (p.end - p.start) > 12000:
    w_lo = max(0, (p.start - 3000) if p.strand == "+" else (p.end + 3000 - 16384))
else:
    w_lo = max(0, mid - 8192)
w_hi = min(L, w_lo + 16384)
sub_u8 = np.full(16384, 4, dtype=np.uint8)
enc = encode_dna(seq[w_lo:w_hi])
sub_u8[:len(enc)] = enc

same_strand = sorted([q for q in _LAST_PREDS if q.chrom == p.chrom and q.strand == p.strand], key=lambda q: q.start)
prev_end = max([q.end for q in same_strand if q.end <= p.start], default=0)
next_start = min([q.start for q in same_strand if q.start >= p.end], default=L)
sq_slas = []
if _LAST_ANN_SQ is not None:
    sq_slas = [[int(s.pos), float(s.usage)] for s in _LAST_ANN_SQ.slas if s.chrom == p.chrom and s.strand == p.strand and w_lo <= s.pos < w_hi]

json.dumps({
    "gene_idx": _loc_idx,
    "id": f"KINETOORF_{_loc_idx + 1:06d}",
    "chrom": p.chrom, "strand": p.strand, "start": int(p.start), "end": int(p.end),
    "gp": round(p.gene_posterior, 3) if p.gene_posterior is not None else None,
    "sp": round(p.start_posterior, 3) if p.start_posterior is not None else None,
    "alts": [{"pos": int(a.start_pos), "prob": float(a.prob), "cdf": float(a.cdf)} for a in p.start_alternatives[:12]],
    "lo": lo, "hi": hi, "w_lo": w_lo, "w_hi": w_hi, "enc_len": len(enc),
    "prev_end": prev_end, "next_start": next_start,
    "sq_slas": sq_slas,
    "dna_u8": sub_u8.tolist(),
})
    `);
    self.postMessage({ type: "locus_data", data: JSON.parse(jsonOut) });
  } catch (err) {
    self.postMessage({ type: "error", message: String(err) });
  }
}

self.onmessage = async (event) => {
  const msg = event.data || {};
  if (msg.type === "init") {
    await init();
  } else if (msg.type === "demo") {
    await generateDemo();
  } else if (msg.type === "run") {
    await runAnnotation(msg);
  } else if (msg.type === "prepare_neural") {
    await prepareNeural(msg);
  } else if (msg.type === "get_contig_dna") {
    await getContigDna(msg);
  } else if (msg.type === "decode_contig_neural") {
    await decodeContigNeural(msg);
  } else if (msg.type === "finalize_neural") {
    await finalizeNeural();
  } else if (msg.type === "get_locus_data") {
    await getLocusData(msg);
  }
};
