"""Generic training and fine-tuning pipeline for the kinetoorf UNet model.

Requires PyTorch (`pip install "kinetoorf[neural]"`).

Two subcommands:
  - build-tracks: convert genome FASTAs + GFF3 annotations (with optional slapquant SLAS/PAS
    features) into masked per-nucleotide `.npz` training tracks.
  - train: train a TrypUNetTransformer from scratch (or fine-tune from an existing `.pt`
    checkpoint) using clade-balanced sampling and reverse-complement augmentation.

Manifest format (JSON or TSV)
-----------------------------
JSON:
  [
    {"key": "Lmajor", "fasta": "genomes/Lmajor.fa", "gff": "gffs/Lmajor.gff3",
     "clade": "Leishmania_Leishmania", "split": "train"},
    {"key": "Cfasciculata", "fasta": "genomes/Cfasc.fa", "gff": "gffs/Cfasc.gff3",
     "clade": "Crithidia", "split": "val"}
  ]

TSV (header required; `clade` and `split` optional):
  key	fasta	gff	clade	split
  Lmajor	genomes/Lmajor.fa	gffs/Lmajor.gff3	Leishmania_Leishmania	train
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from kinetoorf.neural.tracks import build_genome_tracks

_RC_LUT = np.array([3, 2, 1, 0, 4], dtype=np.uint8)


def load_manifest(path: Path) -> list[dict]:
    """Load a genome manifest from JSON (list or {'genomes': ...}) or TSV."""
    if path.suffix.lower() == ".json":
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, list):
            records = raw
        elif isinstance(raw, dict) and "genomes" in raw:
            gmap = raw["genomes"]
            if isinstance(gmap, dict):
                split_of: dict[str, str] = {}
                for sp, keys in raw.get("primary_splits", {}).items():
                    for k in keys:
                        split_of[k] = sp
                records = []
                for k, v in gmap.items():
                    rec = dict(v)
                    rec.setdefault("key", k)
                    rec.setdefault("gff", rec.get("gff_fixed") or rec.get("gff3"))
                    rec.setdefault("split", split_of.get(k, "train"))
                    records.append(rec)
            else:
                records = list(gmap)
        else:
            raise ValueError(f"Unsupported JSON manifest structure in {path}")
    else:
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh, delimiter="\t")
            records = [dict(row) for row in reader]

    out: list[dict] = []
    for r in records:
        key = str(r["key"]).strip()
        fasta = str(r["fasta"]).strip()
        gff = str(r.get("gff") or r.get("gff_fixed") or r.get("gff3") or "").strip()
        clade = str(r.get("clade") or key).strip()
        split = str(r.get("split") or "train").strip().lower()
        out.append({"key": key, "fasta": fasta, "gff": gff, "clade": clade, "split": split})
    return out


def _build_worker(args_tuple: tuple[str, str, str, str, bool]) -> tuple[str, dict, float]:
    key, fasta_s, gff_s, out_s, mask_orphans = args_tuple
    ts = time.perf_counter()
    st = build_genome_tracks(
        Path(fasta_s), Path(gff_s), Path(out_s), mask_orphan_transcripts=mask_orphans
    )
    return key, st, time.perf_counter() - ts


def cmd_build_tracks(args: argparse.Namespace) -> int:
    records = load_manifest(args.manifest)
    if args.splits:
        allowed = {s.lower() for s in args.splits}
        records = [r for r in records if r["split"] in allowed]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    todo: list[tuple[str, str, str, str, bool]] = []
    skipped = 0
    for rec in records:
        out_p = args.out_dir / f"{rec['key']}.npz"
        if out_p.exists() and not args.overwrite:
            skipped += 1
            continue
        if not rec["gff"]:
            raise ValueError(f"Manifest entry '{rec['key']}' is missing a 'gff' path.")
        todo.append((rec["key"], rec["fasta"], rec["gff"], str(out_p), not args.no_mask_orphans))

    print(
        f"[kinetoorf-train] Building tracks for {len(todo)} genomes "
        f"({skipped} skipped, mask_orphans={not args.no_mask_orphans}) -> {args.out_dir}",
        flush=True,
    )
    t0 = time.perf_counter()
    done = skipped
    if args.workers <= 1 or len(todo) <= 1:
        for item in todo:
            key, st, dt = _build_worker(item)
            done += 1
            print(
                f"[{done:02d}/{len(records)}] {key:32s} "
                f"bp={st['total_bp']/1e6:5.1f}Mb cds={st['valid_cds']:5d} ({dt:.1f}s)",
                flush=True,
            )
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futs = [pool.submit(_build_worker, item) for item in todo]
            for fut in as_completed(futs):
                key, st, dt = fut.result()
                done += 1
                print(
                    f"[{done:02d}/{len(records)}] {key:32s} "
                    f"bp={st['total_bp']/1e6:5.1f}Mb cds={st['valid_cds']:5d} ({dt:.1f}s)",
                    flush=True,
                )
    print(f"[kinetoorf-train] Done in {time.perf_counter() - t0:.1f}s.", flush=True)
    return 0


def cmd_train(args: argparse.Namespace) -> int:
    try:
        import torch
        from torch.utils.data import DataLoader, IterableDataset
    except ImportError as exc:
        raise ImportError(
            'PyTorch is required for kinetoorf-train. Install with `pip install "kinetoorf[neural]"`. '
        ) from exc

    from kinetoorf.neural.model import TrypUNetTransformer, masked_multitask_loss
    from kinetoorf.neural.predict import dna_u8_to_onehot

    class CladeBalancedGenomeDataset(IterableDataset):
        """Samples random genomic windows with inverse-clade-frequency weighting and RC augmentation."""

        def __init__(
            self,
            genome_records: list[dict],
            track_dir: Path,
            window: int = 16384,
            samples_per_epoch: int = 2000,
            seed: int = 42,
        ) -> None:
            super().__init__()
            self.window = window
            self.samples_per_epoch = samples_per_epoch
            self.seed = seed
            self.epoch = 0

            self.genomes: list[dict] = []
            clade_counts: Counter[str] = Counter()
            for rec in genome_records:
                p = track_dir / f"{rec['key']}.npz"
                if not p.exists():
                    continue
                data = np.load(p)
                offsets = data["offsets"]
                lens = offsets[1:] - offsets[:-1]
                valid_c = np.flatnonzero(lens >= window)
                if len(valid_c) == 0:
                    continue
                clade_counts[rec["clade"]] += 1
                self.genomes.append(
                    {
                        "key": rec["key"],
                        "clade": rec["clade"],
                        "dna": data["dna"],
                        "seg": data["seg"],
                        "ev": data["ev"],
                        "site_mask": data["site_mask"],
                        "slas_usage": data["slas_usage"] if "slas_usage" in data else None,
                        "pas_usage": data["pas_usage"] if "pas_usage" in data else None,
                        "offsets": offsets,
                        "valid_c": valid_c,
                        "valid_weights": (lens[valid_c] - window + 1).astype(np.float64),
                    }
                )
            if not self.genomes:
                raise RuntimeError(f"No valid .npz tracks >= {window} bp found in {track_dir}")
            raw_w = np.array([1.0 / clade_counts[g["clade"]] for g in self.genomes], dtype=np.float64)
            self.genome_probs = raw_w / raw_w.sum()
            for g in self.genomes:
                g["valid_probs"] = g["valid_weights"] / g["valid_weights"].sum()

        def set_epoch(self, epoch: int) -> None:
            self.epoch = epoch

        def __iter__(self):
            rng = np.random.default_rng(self.seed + self.epoch * 1009)
            w_len = self.window
            for _ in range(self.samples_per_epoch):
                gi = int(rng.choice(len(self.genomes), p=self.genome_probs))
                g = self.genomes[gi]
                ci = int(rng.choice(g["valid_c"], p=g["valid_probs"]))
                c_start = int(g["offsets"][ci])
                c_end = int(g["offsets"][ci + 1])
                pos = int(rng.integers(c_start, c_end - w_len + 1))

                dna = g["dna"][pos : pos + w_len]
                seg = g["seg"][:, pos : pos + w_len]
                ev_bits = g["ev"][:, pos : pos + w_len]
                smask = g["site_mask"][:, pos : pos + w_len]
                su = (
                    g["slas_usage"][:, pos : pos + w_len]
                    if g["slas_usage"] is not None
                    else np.zeros((2, w_len), dtype=np.uint16)
                )
                pu = (
                    g["pas_usage"][:, pos : pos + w_len]
                    if g["pas_usage"] is not None
                    else np.zeros((2, w_len), dtype=np.uint16)
                )

                if rng.random() < 0.5:
                    dna = _RC_LUT[dna[::-1]]
                    seg = seg[::-1, ::-1].copy()
                    ev_bits = ev_bits[::-1, ::-1].copy()
                    smask = smask[::-1, ::-1].copy()
                    su = su[::-1, ::-1].copy()
                    pu = pu[::-1, ::-1].copy()
                else:
                    seg = seg.copy()
                    ev_bits = ev_bits.copy()
                    smask = smask.copy()
                    su = su.copy()
                    pu = pu.copy()

                x = dna_u8_to_onehot(dna)
                ev = np.empty((2, 4, w_len), dtype=np.float32)
                for b in range(4):
                    ev[:, b, :] = ((ev_bits >> b) & 1).astype(np.float32)

                yield (
                    torch.from_numpy(x),
                    torch.from_numpy(seg.astype(np.int64)),
                    torch.from_numpy(ev),
                    torch.from_numpy(smask),
                    torch.from_numpy(su.astype(np.float32)),
                    torch.from_numpy(pu.astype(np.float32)),
                )

    @torch.no_grad()
    def eval_val(model, val_ds, device, batch_size, crop_flank, w_kl_dist) -> dict[str, float]:
        model.eval()
        loader = DataLoader(val_ds, batch_size=batch_size)
        sums: dict[str, float] = {}
        n_batches = 0
        for x, seg, ev, smask, su, pu in loader:
            out = model(x.to(device, non_blocking=True))
            _, metrics = masked_multitask_loss(
                out,
                seg.to(device, non_blocking=True),
                ev.to(device, non_blocking=True),
                smask.to(device, non_blocking=True),
                slas_usage=su.to(device, non_blocking=True),
                pas_usage=pu.to(device, non_blocking=True),
                crop_flank=crop_flank,
                w_kl_dist=w_kl_dist,
            )
            for k, v in metrics.items():
                sums[k] = sums.get(k, 0.0) + v
            n_batches += 1
        return {k: round(v / max(n_batches, 1), 4) for k, v in sums.items()}

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    records = load_manifest(args.manifest)
    train_recs = [r for r in records if r["split"] == "train"]
    val_recs = [r for r in records if r["split"] == "val"]
    if not train_recs or not val_recs:
        raise ValueError("Manifest must contain at least one 'train' and one 'val' entry.")

    print(
        f"[kinetoorf-train] device={device} | train={len(train_recs)} val={len(val_recs)} genomes",
        flush=True,
    )
    train_ds = CladeBalancedGenomeDataset(
        train_recs, args.track_dir, window=args.window, samples_per_epoch=args.samples_per_epoch, seed=args.seed
    )
    val_ds = CladeBalancedGenomeDataset(
        val_recs, args.track_dir, window=args.window, samples_per_epoch=args.val_samples, seed=args.seed + 9999
    )

    model_cfg = {
        "c0": args.c0,
        "c1": args.c1,
        "c2": args.c2,
        "c3": args.c3,
        "n_transformer_layers": args.layers,
        "n_heads": args.heads,
    }
    if args.init_checkpoint is not None:
        ck_init = torch.load(args.init_checkpoint, map_location=device, weights_only=False)
        model_cfg = ck_init["model_cfg"]
        model = TrypUNetTransformer(**model_cfg).to(device)
        model.load_state_dict(ck_init["model"])
        print(f"[kinetoorf-train] Initialized weights from {args.init_checkpoint}", flush=True)
    else:
        model = TrypUNetTransformer(**model_cfg).to(device)
    print(f"[kinetoorf-train] Parameters: {model.count_parameters():,}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=args.lr * 0.03)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history: list[dict] = []
    start_epoch = 1

    if args.resume and (args.out_dir / "best.pt").exists():
        ck = torch.load(args.out_dir / "best.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        hist_p = args.out_dir / "history.json"
        if hist_p.exists():
            history = json.loads(hist_p.read_text(encoding="utf-8"))
            start_epoch = max(x["epoch"] for x in history) + 1
            best_val = min(x["val"]["total"] for x in history)
            for _ in range(start_epoch - 1):
                sched.step()
        else:
            start_epoch = int(ck.get("epoch", 0)) + 1
            best_val = float(ck.get("val", {}).get("total", float("inf")))
        print(f"[kinetoorf-train] Resumed at epoch {start_epoch} (best_val={best_val:.4f})", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        train_ds.set_epoch(epoch)
        model.train()
        loader = DataLoader(train_ds, batch_size=args.batch_size)
        opt.zero_grad(set_to_none=True)

        tr_sums: dict[str, float] = {}
        n_steps = 0
        for step, (x, seg, ev, smask, su, pu) in enumerate(loader, 1):
            out = model(x.to(device, non_blocking=True))
            loss, metrics = masked_multitask_loss(
                out,
                seg.to(device, non_blocking=True),
                ev.to(device, non_blocking=True),
                smask.to(device, non_blocking=True),
                slas_usage=su.to(device, non_blocking=True),
                pas_usage=pu.to(device, non_blocking=True),
                crop_flank=args.crop_flank,
                w_kl_dist=args.w_kl_dist,
            )
            (loss / args.grad_accum).backward()
            if step % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad(set_to_none=True)
            for k, v in metrics.items():
                tr_sums[k] = tr_sums.get(k, 0.0) + v
            n_steps += 1

        if n_steps % args.grad_accum != 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)

        sched.step()
        tr_avg = {k: round(v / max(n_steps, 1), 4) for k, v in tr_sums.items()}
        val_avg = eval_val(model, val_ds, device, args.batch_size, args.crop_flank, args.w_kl_dist)
        dt = time.perf_counter() - t0
        history.append({"epoch": epoch, "lr": round(sched.get_last_lr()[0], 6), "sec": round(dt, 1), "train": tr_avg, "val": val_avg})
        print(
            f"[Ep {epoch:02d}/{args.epochs}] {dt:5.1f}s | "
            f"tr={tr_avg['total']:.4f} (seg={tr_avg['seg']:.3f} klS={tr_avg['kl_slas']:.2f} klP={tr_avg['kl_pas']:.2f}) | "
            f"val={val_avg['total']:.4f} (seg={val_avg['seg']:.3f} klS={val_avg['kl_slas']:.2f} klP={val_avg['kl_pas']:.2f})",
            flush=True,
        )
        if val_avg["total"] < best_val:
            best_val = val_avg["total"]
            torch.save(
                {"model": model.state_dict(), "model_cfg": model_cfg, "epoch": epoch, "val": val_avg},
                args.out_dir / "best.pt",
            )
        (args.out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    print(f"[kinetoorf-train] Training complete. Best val loss = {best_val:.4f} -> {args.out_dir / 'best.pt'}", flush=True)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kinetoorf-train",
        description="Build masked training tracks and train/fine-tune the kinetoorf UNet model.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_bt = sub.add_parser("build-tracks", help="Build per-nucleotide .npz training tracks from FASTA + GFF3.")
    p_bt.add_argument("--manifest", type=Path, required=True, help="JSON or TSV manifest with key, fasta, gff, clade, split.")
    p_bt.add_argument("--out-dir", type=Path, default=Path("tracks"), help="Output directory for .npz track files.")
    p_bt.add_argument("--splits", nargs="+", default=None, help="Optional subset of splits to build (e.g. train val).")
    p_bt.add_argument("--workers", type=int, default=4, help="Parallel worker processes.")
    p_bt.add_argument("--overwrite", action="store_true", help="Overwrite existing .npz files.")
    p_bt.add_argument("--no-mask-orphans", action="store_true", help="Disable masking of unannotated SLAS->PAS spans.")
    p_bt.set_defaults(func=cmd_build_tracks)

    p_tr = sub.add_parser("train", help="Train or fine-tune a kinetoorf UNet checkpoint (.pt).")
    p_tr.add_argument("--manifest", type=Path, required=True, help="JSON or TSV manifest with train/val splits.")
    p_tr.add_argument("--track-dir", type=Path, required=True, help="Directory containing .npz tracks from build-tracks.")
    p_tr.add_argument("--out-dir", type=Path, default=Path("unet_run"), help="Output directory for best.pt and history.json.")
    p_tr.add_argument("--init-checkpoint", type=Path, default=None, help="Optional .pt checkpoint to fine-tune from.")
    p_tr.add_argument("--window", type=int, default=16384)
    p_tr.add_argument("--crop-flank", type=int, default=1024)
    p_tr.add_argument("--batch-size", type=int, default=8)
    p_tr.add_argument("--grad-accum", type=int, default=2)
    p_tr.add_argument("--samples-per-epoch", type=int, default=2000)
    p_tr.add_argument("--val-samples", type=int, default=240)
    p_tr.add_argument("--epochs", type=int, default=25)
    p_tr.add_argument("--lr", type=float, default=1.2e-3)
    p_tr.add_argument("--w-kl-dist", type=float, default=0.25)
    p_tr.add_argument("--c0", type=int, default=64)
    p_tr.add_argument("--c1", type=int, default=128)
    p_tr.add_argument("--c2", type=int, default=192)
    p_tr.add_argument("--c3", type=int, default=256)
    p_tr.add_argument("--layers", type=int, default=6)
    p_tr.add_argument("--heads", type=int, default=8)
    p_tr.add_argument("--seed", type=int, default=42)
    p_tr.add_argument("--resume", action="store_true", help="Resume training from out-dir/best.pt.")
    p_tr.set_defaults(func=cmd_train)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
