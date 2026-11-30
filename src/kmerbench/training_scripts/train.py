"""Validation runs (docs/param_optim_protocol.md): per dataset and seed one model trained on the fit rows of the frozen
split, early stopping on validation MCC, best state restored, validation metrics reported. The test split is never loaded.
Output: results/<run>/<dataset>__s<seed>.json (resumable) and val_summary.csv."""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

from ..dataset.data import SPLIT_NPZ, list_datasets, load_split, sha256_file
from ..models import registry
from ..models.slkt import channels, featurize, fit_standardizer, get_batch, to_device_if_fits


def metrics(y, prob, n_classes):
    pred = prob.argmax(1)
    auroc = roc_auc_score(y, prob[:, 1]) if n_classes == 2 else roc_auc_score(y, prob, multi_class="ovr", average="macro")
    return {"MCC": matthews_corrcoef(y, pred), "AUROC": auroc, "F1": f1_score(y, pred, average="macro"),
            "Accuracy": accuracy_score(y, pred)}


def fit(epochs, patience, train_epoch, val_mcc, get_state, set_state):
    # Early stopping on validation MCC (strict improvement), best state restored. → best MCC, best epoch, history
    best, best_epoch, best_state, bad, history = -2.0, -1, None, 0, []
    for epoch in range(epochs):
        extra = train_epoch()
        v = val_mcc()
        history.append({"epoch": epoch, **extra, "val_MCC": float(v)})
        if v > best:
            best, best_epoch, bad = v, epoch, 0
            best_state = get_state()
        else:
            bad += 1
            if bad >= patience:
                break
    set_state(best_state)
    return best, best_epoch, history


def batches(feats, y, idx, bs, shuffle, gen, dev):
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=gen).numpy()]
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield get_batch(feats, torch.as_tensor(j, device=feats[0]["feats"].device), dev), torch.as_tensor(y[j])


def use_bf16(a, dev) -> bool:
    # bf16 mixed precision (autocast): weights, optimizer, softmax/LayerNorm/loss stay fp32; only on CUDA
    return a.bf16 and dev == "cuda"


def autocast(a, dev):
    return torch.autocast("cuda", torch.bfloat16, enabled=use_bf16(a, dev))


@torch.no_grad()
def predict(model, feats, y, idx, a, dev):
    model.eval()
    out = []
    for b, _ in batches(feats, y, idx, a.bs, False, None, dev):
        with autocast(a, dev):
            logits = model(b)
        out.append(torch.softmax(logits.float(), -1).cpu())
    return torch.cat(out).numpy()


def default_out(a):
    j = lambda v: "-".join(map(str, dict.fromkeys(v)))          # one value if all channels share it
    return f"results/val_{a.model}_k{j(a.k)}_w{j(a.wins)}_o{j(a.overlap)}_de{a.de}" + ("" if a.bf16 else "_fp32")


def train_one(name, seed, a, chans, data, dev):
    seqs, y, n_classes, fit_idx, val_idx, feats, stats = data
    t0 = time.time()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = registry()[a.model](chans, n_classes, a, feats).to(dev)
    model.frontend.set_standardizer(stats)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)

    def train_epoch():
        model.train()
        for b, yb in batches(feats, y, fit_idx, a.bs, True, gen, dev):
            with autocast(a, dev):
                logits = model(b)
            loss = nn.functional.cross_entropy(logits.float(), yb.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        return {"train_loss_last": loss.item()}

    best, best_epoch, history = fit(a.epochs, a.patience, train_epoch,
                                    lambda: matthews_corrcoef(y[val_idx], predict(model, feats, y, val_idx, a, dev).argmax(1)),
                                    lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}, model.load_state_dict)
    val = metrics(y[val_idx], predict(model, feats, y, val_idx, a, dev), n_classes)
    return {"dataset": name, "seed": seed, **{f"val_{k}": float(v) for k, v in val.items()},
            "best_epoch": best_epoch, "epochs_run": len(history), "n_fit": len(fit_idx), "n_val": len(val_idx),
            "n_classes": n_classes, "n_params": sum(p.numel() for p in model.parameters()),
            "precision": "bf16" if use_bf16(a, dev) else "fp32",
            "seconds": round(time.time() - t0, 1), "split_npz_sha256": sha256_file(SPLIT_NPZ),
            "history": history, "config": {k: v for k, v in vars(a).items() if k != "dry_run"}}


def run_val(a):
    names = a.datasets or list_datasets(a.data_root)
    assert a.datasets or len(names) == 57, f"expected the 57 datasets in {a.data_root}, found {len(names)}"
    out = Path(a.out or default_out(a))
    chans = channels(a.k, a.wins, a.overlap)
    if a.dry_run:
        print(json.dumps(vars(a), indent=1, default=str))
        print(f"datasets ({len(names)}):", names if len(names) < 10 else f"{names[:3]} ...")
        print("channels:", ", ".join(f"k{c.k} w{c.win} o{c.overlap} step {c.step} ({c.nkmers} k-mers)" for c in chans))
        print("output folder:", out)
        return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for step, name in enumerate(names, 1):
        files = {s: out / f"{name.replace('/', '__')}__s{s}.json" for s in a.seeds}
        todo = [s for s, f in files.items() if not f.exists()]
        print(f"[{step}/{len(names)}] {name}", flush=True)
        if todo:
            seqs, y, n_classes, fit_idx, val_idx = load_split(name, a.data_root)
            feats = to_device_if_fits(featurize(seqs, chans, dev), dev)
            stats = fit_standardizer(feats, fit_idx)                                 # training rows only
            data = (seqs, y, n_classes, fit_idx, val_idx, feats, stats)
            for s in todo:
                r = train_one(name, s, a, chans, data, dev)
                tmp = files[s].with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1)); tmp.replace(files[s])
                print(f"  seed {s}: val MCC {r['val_MCC']:.3f}, best epoch {r['best_epoch']}, {r['seconds']}s", flush=True)
            del feats, data
        mcc = [json.loads(f.read_text())["val_MCC"] for f in files.values()]
        rows.append({"dataset": name, **{f"MCC_s{s}": m for s, m in zip(a.seeds, mcc)},
                     "MCC_mean": np.mean(mcc), "MCC_std": np.std(mcc, ddof=1) if len(mcc) > 1 else 0.0})
        print(f"  val MCC {rows[-1]['MCC_mean']:.3f} ± {rows[-1]['MCC_std']:.3f}", flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(out / "val_summary.csv", index=False)
    print(f"\n{out}: mean validation MCC over {len(s)} datasets {s.MCC_mean.mean():.4f} "
          f"(seeds {a.seeds}; mean per-dataset std across seeds {s.MCC_std.mean():.4f})")
