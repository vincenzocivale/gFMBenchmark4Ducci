"""Benchmark of one front-end on the development set (docs/param_optim_protocol.md): per dataset and seed one model
(front-end + downstream model from kmerbench.models) trained on the fit rows of the frozen split, early stopping on
validation MCC, best state restored, validation metrics reported. The test split is never loaded.
Output in results/<run>/: <dataset>__s<seed>.json (resumable), val_summary.csv (one row per dataset) and val_table.csv
(MCC overall and by sequence-length band)."""
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

from .data import N_DEV_DATASETS, SPLIT_NPZ, list_datasets, load_split, sha256_file, subsample_fit
from kmerbench.models import registry
from kmerbench.models import cnn
from kmerbench.models.slkt import channels, featurize, fit_standardizer, get_batch, to_device_if_fits
from kmerbench.shuffle import shuffle_dataset
from .report import length_band, mcc_table


def metrics(y, prob, n_classes):
    pred = prob.argmax(1)
    auroc = roc_auc_score(y, prob[:, 1]) if n_classes == 2 else roc_auc_score(y, prob, multi_class="ovr", average="macro")
    return {"MCC": matthews_corrcoef(y, pred), "AUROC": auroc, "F1": f1_score(y, pred, average="macro"),
            "Accuracy": accuracy_score(y, pred)}


def fit(epochs, patience, train_epoch, val_mcc, get_state, set_state, min_epochs=0):
    # Early stopping on validation MCC (strict improvement), never before min_epochs epochs (a model can sit on an
    # initial plateau, e.g. loss ln 2 and MCC 0, for ~20 epochs before it starts learning); best state restored.
    # → best MCC, best epoch, history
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
            if bad >= patience and epoch + 1 >= min_epochs:
                break
    set_state(best_state)
    return best, best_epoch, history


def epoch_budget(n_fit, a):
    # Minimum training counted in optimizer steps as well as epochs: a small dataset (e.g. 639 rows = 3 steps per
    # epoch) would otherwise get ~100 steps in 30 epochs, too few to leave the initial plateau. → (min, max) epochs
    steps_per_epoch = math.ceil(n_fit / a.bs)
    min_ep = max(a.min_epochs, math.ceil(a.min_steps / steps_per_epoch))
    return min_ep, max(a.epochs, min_ep + a.patience)


def batches(feats, y, idx, bs, shuffle, gen, dev):
    # feats: SLKT features (list of channel dicts), one-hot data (dict, models with INPUT = "onehot") or the pair
    # (SLKT features, one-hot data) of models with INPUT = "both", whose batch is {"slkt": ..., "onehot": ...}
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=gen).numpy()]
    for i in range(0, len(idx), bs):
        rows = idx[i:i + bs]
        if isinstance(feats, tuple):
            b = {"slkt": _batch(feats[0], rows, dev), "onehot": _batch(feats[1], rows, dev)}
        else:
            b = _batch(feats, rows, dev)
        yield b, torch.as_tensor(y[rows])


def _batch(feats, rows, dev):
    onehot = isinstance(feats, dict)
    j = torch.as_tensor(rows, device=feats["ids"].device if onehot else feats[0]["feats"].device)
    return cnn.get_batch(feats, j, dev) if onehot else get_batch(feats, j, dev)


def prepare(mod, seqs, chans, fit_idx, dev):
    # model input for a whole dataset: SLKT features + standardizer stats (training rows only), or one-hot ids
    if mod.INPUT in ("slkt", "both"):
        feats = to_device_if_fits(featurize(seqs, chans, dev), dev)
        stats = fit_standardizer(feats, fit_idx)
        if mod.INPUT == "slkt":
            return feats, stats
    data = cnn.encode(seqs)
    if data["ids"].numel() <= 1.5e9:                                                   # int8: bytes = elements
        data = {k: v.to(dev) for k, v in data.items()}
    return ((feats, data), stats) if mod.INPUT == "both" else (data, None)


def micro_bs(a) -> int:
    # rows per forward pass; gradients are accumulated over a.bs // micro rows, so the optimizer always sees batches of a.bs
    m = a.micro_bs or a.bs
    assert a.bs % m == 0, f"--micro-bs {m} must divide --bs {a.bs}"
    return m


def use_bf16(a, dev) -> bool:
    # bf16 mixed precision (autocast): weights, optimizer, softmax/LayerNorm/loss stay fp32; only on CUDA
    return a.bf16 and dev == "cuda"


def autocast(a, dev):
    return torch.autocast("cuda", torch.bfloat16, enabled=use_bf16(a, dev))


@torch.no_grad()
def predict(model, feats, y, idx, a, dev):
    model.eval()
    out = []
    for b, _ in batches(feats, y, idx, micro_bs(a), False, None, dev):
        with autocast(a, dev):
            logits = model(b)
        out.append(torch.softmax(logits.float(), -1).cpu())
    return torch.cat(out).numpy()


ARCH = ("de", "layers", "heads", "ffn_mult", "conv_kernel", "pool_stages")


def load_init(model, a):
    # pretrained CNN weights (checkpoint of shuffle_pretrain: keys "net.*") into a freshly built cnn, all but the
    # classification head (encoder.head.*), which keeps its initialisation. → the checkpoint's step
    ck = torch.load(a.init_from, map_location="cpu", weights_only=True)
    diff = [f"{k}: run {getattr(a, k)}, checkpoint {ck['config'].get(k)}" for k in ARCH if getattr(a, k) != ck["config"].get(k)]
    assert not diff, f"--init-from {a.init_from}: architecture differs from the checkpoint ({'; '.join(diff)})"
    want = {k: v.shape for k, v in model.state_dict().items() if not k.startswith("encoder.head.")}
    got = {k[4:]: v for k, v in ck["model"].items() if k.startswith("net.") and not k.startswith("net.encoder.head.")}
    bad = [f"{k} missing" for k in want if k not in got] + [f"{k} has shape {tuple(got[k].shape)}, expected {tuple(w)}"
                                                          for k, w in want.items() if k in got and got[k].shape != w]
    assert not bad, f"--init-from {a.init_from}: " + "; ".join(bad)
    model.load_state_dict({k: got[k] for k in want}, strict=False)
    return ck["step"]


def default_out(a):
    j = lambda v: "-".join(map(str, dict.fromkeys(v)))          # one value if all channels share it
    front = f"_k{j(a.k)}_w{j(a.wins)}_o{j(a.overlap)}" if registry()[a.model].INPUT in ("slkt", "both") else ""
    shuf = f"_shufk{a.shuffle_k}" + (f"c{a.shuffle_cell}" if a.shuffle_cell else "") if a.shuffle_k else ""   # docs/shuffle.md
    init = f"_init-{Path(a.init_from).parent.name}" if a.init_from else ""
    init += f"_elr{a.encoder_lr_mult:g}" if getattr(a, "encoder_lr_mult", 1.0) != 1.0 else ""
    few = f"_fit{a.fit_rows}" + (f"s{a.fit_rows_seed}" if a.fit_rows_seed else "") if a.fit_rows else ""
    return f"results/val_{a.model}{front}_de{a.de}" + registry()[a.model].tag(a) + init + few + shuf + ("" if a.bf16 else "_fp32")


def train_one(name, seed, a, chans, data, dev):
    seqs, y, n_classes, fit_idx, val_idx, feats, stats = data
    t0 = time.time()
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = registry()[a.model].build(chans, n_classes, a, feats).to(dev)
    step = load_init(getattr(model, "pre", model), a) if a.init_from else None   # cnndual: only the pretrained copy
    if stats is not None:
        model.frontend.set_standardizer(stats)
    mult = getattr(a, "encoder_lr_mult", 1.0)          # head at lr, everything else at lr * mult (pretrained encoders)
    slow = (lambda n: n.startswith("pre.")) if hasattr(model, "pre") else (lambda n: not n.startswith("encoder.head."))
    head = [p for n, p in model.named_parameters() if not slow(n)]
    rest = [p for n, p in model.named_parameters() if slow(n)]
    opt = torch.optim.AdamW([{"params": rest, "lr": a.lr * mult}, {"params": head, "lr": a.lr}], lr=a.lr, weight_decay=a.wd)

    mb = micro_bs(a)

    def train_epoch():
        # one optimizer step per batch of a.bs rows, gradients accumulated over micro-batches of mb rows
        model.train()
        order = fit_idx[torch.randperm(len(fit_idx), generator=gen).numpy()]
        for i in range(0, len(order), a.bs):
            rows = order[i:i + a.bs]
            opt.zero_grad()
            total = 0.0
            for b, yb in batches(feats, y, rows, mb, False, None, dev):
                with autocast(a, dev):
                    logits = model(b)
                loss = nn.functional.cross_entropy(logits.float(), yb.to(dev)) * (len(yb) / len(rows))
                loss.backward()
                total += loss.item()
            opt.step()
        return {"train_loss_last": total}

    min_ep, max_ep = epoch_budget(len(fit_idx), a)
    best, best_epoch, history = fit(max_ep, a.patience, train_epoch,
                                    lambda: matthews_corrcoef(y[val_idx], predict(model, feats, y, val_idx, a, dev).argmax(1)),
                                    lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}, model.load_state_dict,
                                    min_ep)
    val = metrics(y[val_idx], predict(model, feats, y, val_idx, a, dev), n_classes)
    return {"dataset": name, "seed": seed, **{f"val_{k}": float(v) for k, v in val.items()},
            "median_len": float(np.median([len(x) for x in seqs])),
            "best_epoch": best_epoch, "epochs_run": len(history), "min_epochs_eff": min_ep, "max_epochs_eff": max_ep, "n_fit": len(fit_idx), "n_val": len(val_idx),
            "n_classes": n_classes, "n_params": sum(p.numel() for p in model.parameters()),
            "precision": "bf16" if use_bf16(a, dev) else "fp32",
            "seconds": round(time.time() - t0, 1), "split_npz_sha256": sha256_file(SPLIT_NPZ),
            **({"init_from": {"path": a.init_from, "step": step}} if a.init_from else {}),
            "history": history, "config": {k: v for k, v in vars(a).items() if k != "dry_run"}}


def run_val(a):
    names = a.datasets or list_datasets(a.data_root)
    assert a.datasets or len(names) == N_DEV_DATASETS, f"expected {N_DEV_DATASETS} datasets, found {len(names)}"
    assert not a.init_from or a.model in ("cnn", "cnndual"), f"--init-from is only for --model cnn or cnndual (got {a.model})"
    out = Path(a.out or default_out(a))
    chans = channels(a.k, a.wins, a.overlap)
    if a.dry_run:
        print(json.dumps(vars(a), indent=1, default=str))
        print(f"datasets ({len(names)}):", names if len(names) < 10 else f"{names[:3]} ...")
        if registry()[a.model].INPUT in ("slkt", "both"):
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
            n_fit_full = len(fit_idx)
            fit_idx = subsample_fit(fit_idx, y, a.fit_rows, a.fit_rows_seed, name)
            shuf = None
            if a.shuffle_k:                              # shuffle control: fit and validation rows, one fixed shuffle each
                seqs, shuf = shuffle_dataset(seqs, a.shuffle_k, a.shuffle_cell, a.shuffle_seed, name)
                print(f"  shuffle k{a.shuffle_k} cell {a.shuffle_cell or 'all'}: {shuf['changed_frac']:.3f} of the bases "
                      f"changed, {shuf['unchanged_seqs']:.3f} of the sequences unchanged", flush=True)
            feats, stats = prepare(registry()[a.model], seqs, chans, fit_idx, dev)
            data = (seqs, y, n_classes, fit_idx, val_idx, feats, stats)
            for s in todo:
                r = train_one(name, s, a, chans, data, dev)
                r["n_fit_full"] = n_fit_full
                if shuf:
                    r["shuffle"] = shuf
                tmp = files[s].with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1)); tmp.replace(files[s])
                print(f"  seed {s}: val MCC {r['val_MCC']:.3f}, best epoch {r['best_epoch']}, {r['seconds']}s", flush=True)
            del feats, data
        res = [json.loads(f.read_text()) for f in files.values()]
        mcc = [r["val_MCC"] for r in res]
        rows.append({"dataset": name, "median_len": res[0]["median_len"], "length_band": length_band(res[0]["median_len"]),
                     **{f"MCC_s{s}": m for s, m in zip(a.seeds, mcc)},
                     "MCC_mean": np.mean(mcc), "MCC_std": np.std(mcc, ddof=1) if len(mcc) > 1 else 0.0})
        print(f"  val MCC {rows[-1]['MCC_mean']:.3f} ± {rows[-1]['MCC_std']:.3f}", flush=True)
    s = pd.DataFrame(rows)
    s.to_csv(out / "val_summary.csv", index=False)
    t = mcc_table(s)
    t.to_csv(out / "val_table.csv", index=False)
    print(f"\n{out} (seeds {a.seeds}): validation MCC, mean over datasets; seed_std = mean per-dataset std across seeds")
    print(t.to_string(index=False, float_format="%.4f"))
