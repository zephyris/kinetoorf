/* Dedicated Web Worker for kinetoorf (Pyodide + NumPy).
 * Runs self-training GHMM annotation completely off the main UI thread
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
json.dumps({
    "n_genes": len(preds), "genome_kb": round(res.genome_bp / 1000, 1),
    "gc_pct": res.gc_pct, "med_len": med_len, "runtime_sec": res.runtime_sec,
    "pct_hi_gene": round(100 * hi_g / max(len(preds), 1), 1),
    "pct_amb_start": round(100 * amb_s / max(len(preds), 1), 1),
    "gff": Path("/output.gff3").read_text(),
    "faa": Path("/proteins.faa").read_text(),
    "preview": preview,
})
    `);
    self.postMessage({ type: "done", data: JSON.parse(jsonOut) });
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
  }
};
