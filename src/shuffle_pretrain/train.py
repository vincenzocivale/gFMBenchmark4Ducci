"""Pretraining on genome windows (docs/shuffle.md, phase 1b and 3).

python -m shuffle_pretrain train --model cnn|cnn-cell|cnn-base|joint-base|kmer-linear|kmer-bag|mlm|mlm-base --k 3 --cell 64 --out results/discriminator/<name> ...
- cnn, cnn-cell, kmer-linear, kmer-bag: shuffle discrimination. Cells of the window are replaced by exact k-mer-preserving
  shuffles with probability --p-shuffle; binary cross-entropy per cell (real / shuffled). Validation: AUROC of shuffled
  vs real cells, also on the cells without soft-masked bases and on the mostly soft-masked ones.
- cnn-base: the discriminator at nucleotide resolution (U-shaped decoder, one logit per base). On cells: every base has
  its cell's label, the cell's logit is the mean of its bases, same validation as cnn. With --segments LO HI: free
  segments instead of cells, labels and validation AUROC per base.
- joint-base: both objectives summed on the same network and decoder: --mask-rate of the single bases hidden and
  predicted (loss on the real stretches only) plus the detection of the shuffled cells or segments per base.
- mlm: the masked twin on the same windows, no shuffle: --mask-rate of the 8 bp tokens are hidden and their bases
  predicted (cross-entropy on the hidden bases). Validation: loss and accuracy on hidden bases, with a fixed mask.
- mlm-base: the usual masked objective: --mask-rate of the single bases are hidden and predicted one by one, through a
  small U-shaped decoder on top of the same network (the decoder is not part of what is evaluated afterwards).
Training windows come from TRAIN_CHROMS, the fixed validation windows from VAL_CHROMS (genome.py); TEST_CHROMS is never
read. Output folder: metrics.json (config, history, final), model.pt (the best validation state: state dict, config,
step; the network is under the keys `net.*`), and for the discrimination models val_scores.npz (logit and label of
every validation cell with its coordinates: the input of shuffle_pretrain.annotate).
"""
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .data import Stream, Windows
from .genome import TRAIN_CHROMS, VAL_CHROMS
from .models import MLM, CellOnly, Discriminator, DiscriminatorBase, JointBase, KmerBag, KmerLinear, MLMBase

NA = lambda v: "NA" if v != v else f"{v:.4f}"                    # never print "nan": watch reads it as an error


def build_model(a):
    kw = dict(de=a.de, layers=a.layers, heads=a.heads, ffn_mult=a.ffn_mult, conv_kernel=a.conv_kernel, pool_stages=a.pool_stages)
    if a.model == "cnn":
        return Discriminator(a.cell, **kw)
    if a.model == "cnn-cell":
        return CellOnly(a.cell, **kw)
    if a.model == "cnn-base":
        return DiscriminatorBase(a.cell, **kw)
    if a.model == "joint-base":
        return JointBase(a.cell, **kw)
    if a.model == "mlm":
        return MLM(a.cell, **kw)
    if a.model == "mlm-base":
        return MLMBase(a.cell, **kw)
    if a.model == "kmer-bag":
        return KmerBag(a.cell, a.k + 1, a.jmax)
    return KmerLinear(a.cell, a.k + 1, a.jmax)


def auc(y, z):
    return float(roc_auc_score(y, z)) if 0 < y.sum() < len(y) else float("nan")


def mlm_loss(model, ids, hide):
    return model.masked_loss(ids, hide)


def is_mlm(a):
    return a.model in ("mlm", "mlm-base")


def joint_loss(model, ids, labels, hide):
    # labels (B, L) or (B, cells): 1 = shuffled. → detection logits, detection loss, masked loss and accuracy (hidden
    # bases of the real stretches only: predicting what a shuffle put somewhere is noise)
    z, m = model(ids, hide)
    y = labels if labels.shape[1] == z.shape[1] else labels.repeat_interleave(z.shape[1] // labels.shape[1], 1)
    det = F.binary_cross_entropy_with_logits(z.float(), y)
    real = hide & (y < 0.5)
    logits, target = m[real].float(), ids[real]
    return z, det, F.cross_entropy(logits, target), (logits.argmax(-1) == target).float().mean()


@torch.no_grad()
def evaluate(model, val, dev, bf16, a):
    # → (cell logits or None, metrics, selection score: higher is better)
    model.eval()
    out, losses, accs = [], [], []
    gen = torch.Generator().manual_seed(20_000 + a.seed)                       # mlm: the same hidden tokens at every evaluation
    for i in range(0, len(val["ids"]), 512):
        ids = torch.from_numpy(val["ids"][i:i + 512]).to(dev).long()
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            if a.model == "joint-base":
                hide = (torch.rand(tuple(ids.shape), generator=gen) < a.mask_rate).to(dev)
                z, _, loss, acc = joint_loss(model, ids, torch.from_numpy(val["labels"][i:i + 512]).to(dev), hide)
                out.append(z.float().cpu())
                losses.append(loss.item())
                accs.append(acc.item())
            elif is_mlm(a):
                hide = (torch.rand(model.hide_shape(ids), generator=gen) < a.mask_rate).to(dev)
                loss, acc = mlm_loss(model, ids, hide)
                losses.append(loss.item())
                accs.append(acc.item())
            else:
                out.append(model(ids).float().cpu())
    if is_mlm(a):
        m = {"val_loss": float(np.mean(losses)), "val_acc": float(np.mean(accs))}
        return None, m, -m["val_loss"]
    z = torch.cat(out).numpy()
    if z.shape[1] != val["labels"].shape[1]:                 # one logit per base, labels per cell: the cell's logit is the mean
        z = z.reshape(len(z), val["labels"].shape[1], -1).mean(-1)
    y, rep, zr = val["labels"].ravel(), val["repeat"].ravel(), z.ravel()
    m = {"val_auc": auc(y, zr), "val_acc": float(((zr > 0) == (y > 0.5)).mean()),
         "val_auc_no_repeat": auc(y[rep == 0], zr[rep == 0]), "val_auc_repeat": auc(y[rep > 0.5], zr[rep > 0.5]),
         "val_cells": int(len(y)), "val_cells_no_repeat": int((rep == 0).sum()), "val_shuffled_frac": float(y.mean())}
    if a.model == "joint-base":                              # the masked half: loss and accuracy on hidden bases of real stretches
        m.update(val_mlm_loss=float(np.mean(losses)), val_mlm_acc=float(np.mean(accs)))
        return z, m, m["val_auc"] + m["val_mlm_acc"]
    return z, m, m["val_auc"]


def run(a):
    out = Path(a.out)
    if (out / "metrics.json").exists() and "final" in json.loads((out / "metrics.json").read_text()):
        print(f"{out}: already finished, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    mlm = is_mlm(a)
    bf16 = a.bf16 and dev == "cuda" and not a.model.startswith("kmer-")
    torch.manual_seed(a.seed)
    segments = getattr(a, "segments", None)
    assert not segments or a.model in ("cnn-base", "joint-base"), "--segments needs a model with one logit per base"
    kw = dict(length=a.length, k=a.k, cell=a.cell, p_shuffle=0.0 if mlm else a.p_shuffle, max_repeat=a.max_repeat,
              segments=None if mlm else segments)
    train_w, val_w = Windows(a.genome_dir, TRAIN_CHROMS, **kw), Windows(a.genome_dir, VAL_CHROMS, **kw)
    val = val_w.batch(a.val_windows, random.Random(10_000 + a.seed))             # fixed validation set
    print(f"windows: {train_w.n_windows} train starts, {val_w.n_windows} validation starts; validation set "
          f"{a.val_windows} windows = {val['labels'].size} cells, {val['labels'].mean():.3f} shuffled", flush=True)
    model = build_model(a).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd if a.model != "kmer-linear" else 0.0)
    loader = torch.utils.data.DataLoader(Stream(train_w, a.bs, a.seed), batch_size=None, num_workers=a.workers,
                                         multiprocessing_context="fork" if a.workers else None, prefetch_factor=4 if a.workers else None)
    history, best, t0, running = [], -float("inf"), time.time(), []
    cfg = {k: v for k, v in vars(a).items() if k != "cmd"}
    model.train()
    for step, b in enumerate(loader, 1):
        for g in opt.param_groups:                                                # linear warm-up, then constant
            g["lr"] = a.lr * min(1.0, step / a.warmup)
        ids = b["ids"].to(dev).long()
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            if mlm:
                hide = torch.rand(model.hide_shape(ids), device=dev) < a.mask_rate
                loss, _ = mlm_loss(model, ids, hide)
            elif a.model == "joint-base":
                hide = torch.rand(tuple(ids.shape), device=dev) < a.mask_rate
                _, det, masked, _ = joint_loss(model, ids, b["labels"].to(dev), hide)
                loss = det + masked
            else:
                z, y = model(ids).float(), b["labels"].to(dev)
                if z.shape[1] != y.shape[1]:                                      # one logit per base, labels per cell
                    y = y.repeat_interleave(z.shape[1] // y.shape[1], 1)
                loss = F.binary_cross_entropy_with_logits(z, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        if step % a.eval_every == 0 or step == a.steps:
            z, m, score = evaluate(model, val, dev, bf16, a)
            model.train()
            row = {"step": step, "train_loss": float(np.mean(running)), **m, "score": score,
                   "minutes": round((time.time() - t0) / 60, 1)}
            running = []
            history.append(row)
            shown = (f"val_loss {m['val_loss']:.4f} acc {m['val_acc']:.4f}" if mlm else
                     f"val_auc {NA(m['val_auc'])} no_repeat {NA(m['val_auc_no_repeat'])} acc {m['val_acc']:.4f}"
                     + (f" mlm_acc {m['val_mlm_acc']:.4f}" if "val_mlm_acc" in m else ""))
            print(f"step {step}/{a.steps} loss {row['train_loss']:.4f} {shown} ({row['minutes']} min)", flush=True)
            if score > best:
                best = score
                torch.save({"model": model.state_dict(), "config": cfg, "step": step}, out / "model.pt")
                if z is not None and not segments:                               # per-cell scores for the annotation analysis
                    np.savez_compressed(out / "val_scores.npz", logits=z.astype(np.float32), labels=val["labels"],
                                        repeat=val["repeat"], chrom=val["chrom"], start=val["start"],
                                        chroms=np.array(val_w.chroms), cell=a.cell, length=a.length, k=a.k)
            (out / "metrics.json").write_text(json.dumps({"config": cfg, "n_params": n_params, "history": history}, indent=1))
        if step >= a.steps:
            break
    final = max(history, key=lambda r: r["score"])
    (out / "metrics.json").write_text(json.dumps({"config": cfg, "n_params": n_params, "history": history, "final": final}, indent=1))
    print(f"{out}: best validation at step {final['step']}: " + (f"loss {final['val_loss']:.4f}, accuracy {final['val_acc']:.4f}" if mlm
          else f"AUROC {NA(final['val_auc'])}") + f", {n_params} parameters", flush=True)
