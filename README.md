# kinetoorf

Probabilistic gene annotation and mRNA boundary prediction for kinetoplastid genomes (*Leishmania*, *Trypanosoma*, *Crithidia*, *Paratrypanosoma*, *Blastocrithidia*, *Bodo*, and related lineages).

`kinetoorf` annotates intronless protein-coding genes, estimates calibrated confidence scores for competing start codons, and (in UNet/Hybrid mode) predicts 5′- and 3′-UTRs along with spliced leader acceptor site (SLAS) and polyadenylation site (PAS) probability curves directly from genomic DNA. It can optionally use experimental SLAS/PAS maps from [`slapquant`](https://github.com/Wheeler-Lab/slapquant) (or any GFF3 with `SLAS`/`PAS` features and numeric `usage` attributes) to refine start codons.

---

## Quickest ways to run

- **In your web browser (no install, data stays local):** Open the **[kinetoorf Web App](https://zephyris.github.io/kinetoorf/)** (WebAssembly / Pyodide) to annotate a genome in GHMM mode (~6.6 min for a 32 Mb genome).
- **On a free GPU (Google Colab):** Open **[kinetoorf in Google Colab](https://colab.research.google.com/github/zephyris/kinetoorf/blob/main/notebooks/kinetoorf_colab.ipynb)** ([`notebooks/kinetoorf_colab.ipynb`](notebooks/kinetoorf_colab.ipynb)) for UNet/Hybrid annotation and interactive SLAS/PAS/start-codon plots.
- **On your computer (command line):** Install with `pip` as shown below.

---

## Installation

Basic install (GHMM mode, NumPy only):

```bash
pip install git+https://github.com/zephyris/kinetoorf.git
```

Recommended for faster CPU runs (adds Numba acceleration, ~2.4 min per 32 Mb genome):

```bash
pip install "kinetoorf[fast] @ git+https://github.com/zephyris/kinetoorf.git"
```

With deep-learning UNet / Hybrid support (adds PyTorch; also enables retraining):

```bash
pip install "kinetoorf[fast,neural] @ git+https://github.com/zephyris/kinetoorf.git"
```

---

## Basic usage

Annotate a genome FASTA using the default self-training GHMM (no pretrained model or species label needed):

```bash
kinetoorf genome.fasta -o genes.gff3
```

Also write translated protein sequences (`.faa`):

```bash
kinetoorf genome.fasta -o genes.gff3 --proteins proteins.faa
```

Include experimental SLAS and PAS sites (e.g. from `slapquant`) to resolve start codons:

```bash
kinetoorf genome.fasta --slapquant slapquant.gff3 -o genes.gff3
```

*Blastocrithidia* species (e.g. *Blastocrithidia nonstop*, *B. frustrata*), where all three canonical stop codons are reassigned internally (`TAA`/`TAG` → Glu, `TGA` → Trp) and `TAA` acts as a context-dependent soft stop codon at the 3′ end (Kachale et al. 2023, *Nature*):

```bash
kinetoorf genome.fasta --genetic-code blastocrithidia -o genes.gff3 --proteins proteins.faa
```

Add `--slapquant slapquant.gff3` when RNA-seq SLAS/PAS data are available to apply a poly(A)-proximal `TAA` bonus alongside start-codon refinement. You can also specify custom hard or soft stop codons directly via `--stop` and `--soft-stop` (e.g. `--stop TGA` for lineages with a single unconditional stop codon).

UNet or Hybrid mode (requires `pip install "kinetoorf[neural]"` and the pretrained checkpoint `kinetoorf_unet_v1.pt` from the [GitHub Releases](https://github.com/zephyris/kinetoorf/releases) page):

```bash
kinetoorf genome.fasta --mode hybrid --model kinetoorf_unet_v1.pt -o genes.gff3
```

### Which mode should I choose?

| Mode | Best for | Speed (32 Mb) | Needs GPU? |
| :--- | :--- | :--- | :---: |
| `ghmm` (default) | Any kinetoplastid, especially divergent or extreme-GC genomes, or quick first-pass annotation | ~2.4 min (1 CPU core) | No |
| `hybrid` | Lineages related to the training set (*Leishmania*, *Trypanosoma*, *Crithidia*, etc.) when you want highest overall CDS accuracy | ~1.5 min GPU / ~11 min 8-core CPU | Recommended |
| `neural` | *Ab initio* 5′/3′-UTR segmentation and SLAS/PAS cumulative probability curves | ~1.5 min GPU / ~11 min 8-core CPU | Recommended |

---

## Output format

`kinetoorf` writes standard GFF3 files ready to open directly in IGV, Artemis, or JBrowse. Each predicted `mRNA` includes calibrated probability attributes:

- `gene_posterior`: probability that the locus is a genuine protein-coding gene.
- `start_posterior`: probability that the called start `ATG` is correct among competing in-frame `ATG`s sharing the same stop codon.
- `alt_starts`: optional cumulative probability list (5′→3′) across competing candidate start codons when alternative starts carry meaningful probability.

---

## Python API

```python
from kinetoorf import annotate_genome

result = annotate_genome(
    "genome.fasta",
    output_gff="genes.gff3",
    slapquant_gff="slapquant.gff3",  # optional
    mode="ghmm",
    genetic_code="standard",         # or "blastocrithidia"
    output_proteins="proteins.faa",  # optional
)
print(f"Predicted {len(result.predictions)} ORFs in {result.runtime_sec:.1f}s")
```

---

## Retraining the UNet model

The GHMM self-trains automatically on every genome you pass to `kinetoorf`. If you want to reproduce the pretrained UNet checkpoint or fine-tune it on new genomes and RNA-seq boundary maps, see [`training/TRAINING.md`](training/TRAINING.md).

---

## Development history & benchmarks

Full validation benchmarks, ablation studies, AUGUSTUS comparisons, and the technical report live separately in the [`kinetoorf_development`](https://github.com/zephyris/kinetoorf_development) repository so this release repository stays compact and focused.

## License

MIT License. See [`LICENSE`](LICENSE).
