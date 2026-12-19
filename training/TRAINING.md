# Retraining the `kinetoorf` UNet Model

This guide explains how to rebuild training tracks and train (or fine-tune) the `kinetoorf` 1D U-Net + Transformer model from scratch using your own genome FASTAs and GFF3 annotations.

Note that **GHMM mode does not need offline training** — it self-trains automatically on every target genome FASTA.

---

## 1. Install with neural dependencies

Training requires PyTorch (a CUDA GPU is strongly recommended):

```bash
pip install "kinetoorf[fast,neural]"
```

This installs the optional `kinetoorf-train` command-line tool alongside `kinetoorf`.

---

## 2. Prepare a genome manifest

Create either a **TSV** or **JSON** manifest listing your training and validation genomes. Each entry needs:

- `key`: unique short name for the genome (used as the `.npz` filename).
- `fasta`: path to the genome assembly FASTA.
- `gff`: path to the GFF3 annotation (optionally containing `SLAS` and `PAS` features with numeric `usage` attributes, matching [`slapquant`](https://github.com/Wheeler-Lab/slapquant) output).
- `clade`: taxonomic grouping used for inverse-clade-frequency sampling so well-sampled clades (e.g. *Leishmania* or *T. brucei*) do not dominate training.
- `split`: `train` or `val`.

Example `manifest.tsv`:

```tsv
key	fasta	gff	clade	split
Lmajor	data/Lmajor.fasta	data/Lmajor.gff3	Leishmania_Leishmania	train
Tbrucei	data/Tbrucei.fasta	data/Tbrucei.gff3	Trypanosoma_African	train
Cfasciculata	data/Cfasc.fasta	data/Cfasc.gff3	Crithidia	val
```

Equivalent `manifest.json`:

```json
[
  {"key": "Lmajor", "fasta": "data/Lmajor.fasta", "gff": "data/Lmajor.gff3", "clade": "Leishmania_Leishmania", "split": "train"},
  {"key": "Tbrucei", "fasta": "data/Tbrucei.fasta", "gff": "data/Tbrucei.gff3", "clade": "Trypanosoma_African", "split": "train"},
  {"key": "Cfasciculata", "fasta": "data/Cfasc.fasta", "gff": "data/Cfasc.gff3", "clade": "Crithidia", "split": "val"}
]
```

> **Note on `slapquant` strand coordinates:** Records whose GFF3 column 2 (`source`) is `slapquant` are automatically normalized to 0-bp strand symmetry (`+1 bp` on minus-strand `SLAS` and `−1 bp` on plus-strand `PAS`). Records from other sources are left unchanged.

---

## 3. Build per-nucleotide training tracks

Convert each FASTA + GFF3 pair into a masked `.npz` track file:

```bash
kinetoorf-train build-tracks \
  --manifest manifest.tsv \
  --out-dir tracks \
  --workers 8
```

By default, unannotated regions flanked by experimental `SLAS` and `PAS` sites are masked (`SEG_IGNORE = -1`) so missed protein-coding genes and *trans*-spliced lncRNAs are not treated as negative intergenic examples. Pass `--no-mask-orphans` to disable this behavior.

---

## 4. Train from scratch

```bash
kinetoorf-train train \
  --manifest manifest.tsv \
  --track-dir tracks \
  --out-dir unet_run \
  --epochs 25 \
  --samples-per-epoch 2000 \
  --batch-size 8 \
  --grad-accum 2
```

This trains the 7.86M-parameter 1D U-Net + 6-layer Transformer (`window = 16,384 bp`, 50% random reverse-complement augmentation, AdamW with cosine LR schedule) and saves:

- `unet_run/best.pt`: checkpoint with the lowest validation loss.
- `unet_run/history.json`: per-epoch training and validation metrics.

To resume an interrupted run, re-run the same command with `--resume`.

---

## 5. Fine-tune from a released checkpoint

To adapt the released `kinetoorf_unet_v1.pt` model to new species or new RNA-seq boundary maps, pass `--init-checkpoint` with a lower learning rate:

```bash
kinetoorf-train train \
  --manifest manifest.tsv \
  --track-dir tracks \
  --init-checkpoint kinetoorf_unet_v1.pt \
  --out-dir unet_finetuned \
  --epochs 10 \
  --lr 3e-4
```

---

## 6. Run inference with your new checkpoint

```bash
kinetoorf genome.fasta --mode hybrid --model unet_run/best.pt -o genes.gff3
```

---

## Reproducing the released `v1.0.0` checkpoint

The released checkpoint was trained on 29 non-redundant TriTrypDB-71 genomes (1.09 Gb) paired with `slapquant` SLAS/PAS maps (Zenodo DOI `10.5281/zenodo.18759183`), validated on *Crithidia fasciculata*, *Leishmania tarentolae* 2019, and *Trypanosoma congolense* 2019, and evaluated on four held-out clades (*L. braziliensis*, *P. confusum*, *T. theileri*, and *B. saltans*). Exact split definitions and evaluation scripts are archived in [`kinetoorf_development`](https://github.com/zephyris/kinetoorf_development).
