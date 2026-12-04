"""Training of the shuffle discriminator and of its control (docs/shuffle.md, phase 1b).

python -m shuffle_pretrain train --model cnn|cnn-cell|kmer-linear --k 3 --cell 64 --out results/discriminator/<name> ...
Training windows come from TRAIN_CHROMS, the fixed validation windows from VAL_CHROMS (genome.py); TEST_CHROMS is never
read. Loss: binary cross-entropy per cell. Every --eval-every steps: validation AUROC (shuffled vs real cells), also on
the cells without soft-masked bases and on the cells that are mostly soft-masked. Output folder: metrics.json (config,
history, final), model.pt (best validation AUROC), val_scores.npz (logit and label of every validation cell, with its
coordinates: the input of shuffle_pretrain.annotate).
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
from .models import CellOnly, Discriminator, KmerLinear


def build_model(a):
    kw = dict(de=a.de, layers=a.layers, heads=a.heads, ffn_mult=a.ffn_mult, conv_kernel=a.conv_kernel, pool_stages=a.pool_stages)
    if a.model == "cnn":
        return Discriminator(a.cell, **kw)
    if a.model == "cnn-cell":
        return CellOnly(a.cell, **kw)
    return KmerLinear(a.cell, a.k + 1, a.jmax)


def auc(y, z):
    return float(roc_auc_score(y, z)) if 0 < y.sum() < len(y) else float("nan")


@torch.no_grad()
def evaluate(model, val, dev, bf16):
    model.eval()
    out = []
    for i in range(0, len(val["ids"]), 512):
        ids = torch.from_numpy(val["ids"][i:i + 512]).to(dev).long()
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            out.append(model(ids).float().cpu())
    z = torch.cat(out).numpy()
    y, rep = val["labels"].ravel(), val["repeat"].ravel()
    zr = z.ravel()
    return z, {"val_auc": auc(y, zr), "val_acc": float(((zr > 0) == (y > 0.5)).mean()),
               "val_auc_no_repeat": auc(y[rep == 0], zr[rep == 0]), "val_auc_repeat": auc(y[rep > 0.5], zr[rep > 0.5]),
               "val_cells": int(len(y)), "val_cells_no_repeat": int((rep == 0).sum()), "val_shuffled_frac": float(y.mean())}


def run(a):
    out = Path(a.out)
    if (out / "metrics.json").exists() and "final" in json.loads((out / "metrics.json").read_text()):
        print(f"{out}: already finished, skipped")
        return
    out.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    bf16 = a.bf16 and dev == "cuda" and a.model != "kmer-linear"
    torch.manual_seed(a.seed)
    kw = dict(length=a.length, k=a.k, cell=a.cell, p_shuffle=a.p_shuffle, max_repeat=a.max_repeat)
    train_w, val_w = Windows(a.genome_dir, TRAIN_CHROMS, **kw), Windows(a.genome_dir, VAL_CHROMS, **kw)
    val = val_w.batch(a.val_windows, random.Random(10_000 + a.seed))             # fixed validation set
    print(f"windows: {train_w.n_windows} train starts, {val_w.n_windows} validation starts; validation set "
          f"{a.val_windows} windows = {val['labels'].size} cells, {val['labels'].mean():.3f} shuffled", flush=True)
    model = build_model(a).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd if a.model != "kmer-linear" else 0.0)
    loader = torch.utils.data.DataLoader(Stream(train_w, a.bs, a.seed), batch_size=None, num_workers=a.workers,
                                         multiprocessing_context="fork" if a.workers else None, prefetch_factor=4 if a.workers else None)
    history, best, t0, running = [], -1.0, time.time(), []
    cfg = {k: v for k, v in vars(a).items() if k != "cmd"}
    model.train()
    for step, b in enumerate(loader, 1):
        for g in opt.param_groups:                                                # linear warm-up, then constant
            g["lr"] = a.lr * min(1.0, step / a.warmup)
        ids, y = b["ids"].to(dev).long(), b["labels"].to(dev)
        with torch.autocast("cuda", torch.bfloat16, enabled=bf16):
            z = model(ids)
        loss = F.binary_cross_entropy_with_logits(z.float(), y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running.append(loss.item())
        if step % a.eval_every == 0 or step == a.steps:
            z, m = evaluate(model, val, dev, bf16)
            model.train()
            row = {"step": step, "train_loss": float(np.mean(running)), **m, "minutes": round((time.time() - t0) / 60, 1)}
            running = []
            history.append(row)
            f4 = lambda v: "NA" if v != v else f"{v:.4f}"                          # never print "nan": watch reads it as an error
            print(f"step {step}/{a.steps} loss {row['train_loss']:.4f} val_auc {f4(m['val_auc'])} "
                  f"no_repeat {f4(m['val_auc_no_repeat'])} acc {m['val_acc']:.4f} ({row['minutes']} min)", flush=True)
            if m["val_auc"] > best:
                best = m["val_auc"]
                torch.save({"model": model.state_dict(), "config": cfg, "step": step}, out / "model.pt")
                np.savez_compressed(out / "val_scores.npz", logits=z.astype(np.float32), labels=val["labels"], repeat=val["repeat"],
                                    chrom=val["chrom"], start=val["start"], chroms=np.array(val_w.chroms), cell=a.cell,
                                    length=a.length, k=a.k)
            (out / "metrics.json").write_text(json.dumps({"config": cfg, "n_params": n_params, "history": history}, indent=1))
        if step >= a.steps:
            break
    final = max(history, key=lambda r: r["val_auc"])
    (out / "metrics.json").write_text(json.dumps({"config": cfg, "n_params": n_params, "history": history, "final": final}, indent=1))
    print(f"{out}: best val_auc {final['val_auc']:.4f} at step {final['step']}, {n_params} parameters", flush=True)
