"""Shared training protocol and driver: per dataset one model, trained on 90% of train, early stopping on validation MCC,
best state restored, test evaluated once; one JSON per dataset (resumable) and summary.csv at the end.
A model family (models/kmer.py, cnn.py, lora.py) provides setup, run_dataset, default_out and write_summary."""
import json
import time
from pathlib import Path

import torch
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

from .data import load_baselines


def metrics(y, prob, n_classes):  # same metrics as genome-cgr-embedding eval_rf
    pred = prob.argmax(1)
    auroc = roc_auc_score(y, prob[:, 1]) if n_classes == 2 else roc_auc_score(y, prob, multi_class="ovr", average="macro")
    return {"MCC": matthews_corrcoef(y, pred), "AUROC": auroc, "F1": f1_score(y, pred, average="macro"),
            "Accuracy": accuracy_score(y, pred)}


def fit(epochs, patience, train_epoch, val_mcc, get_state, set_state, min_steps=0, log=None):
    # train_epoch() -> (history extras incl. train_loss_last, optimizer steps); val_mcc() -> validation MCC.
    # Early stopping on val MCC (strict improvement), no stop before min_steps optimizer steps, best state restored.
    best, best_state, bad, steps, history = -2.0, None, 0, 0, []
    for epoch in range(epochs):
        extra, n = train_epoch()
        steps += n
        v = val_mcc()
        history.append({"epoch": epoch, **extra, "val_MCC": float(v)})
        if log:
            log(epoch, history[-1], steps)
        if v > best:
            best, bad = v, 0
            best_state = get_state()
        else:
            bad += 1
            if bad >= patience and steps >= min_steps:
                break
    set_state(best_state)
    return best, history


def result(name, a, test, best, history, ytr, yte, n_classes, n_params, t0):
    return {"dataset": name, **{k: float(v) for k, v in test.items()}, "best_val_MCC": float(best),
            "epochs_run": len(history), "n_train": len(ytr), "n_test": len(yte), "n_classes": n_classes,
            "n_params": n_params, "seconds": round(time.time() - t0, 1),
            "history": history, "config": {k: v for k, v in vars(a).items() if k != "dry_run"}}


def families():
    from .models import cnn, kmer, lora
    return {"kmer": kmer, "cnn": cnn, "lora": lora}


def resolve(a):
    # → (family module, output folder, dataset names or None when the paper's 57 are needed, see run)
    fam = families()[a.model]
    return fam, Path(a.out or fam.default_out(a)), a.datasets


def run(a):
    fam, out, names = resolve(a)
    if a.dry_run:
        print(json.dumps({k: v for k, v in vars(a).items()}, indent=1, default=str))
        try:
            names = names or list(load_baselines(a.cgr_root).index)
        except FileNotFoundError:
            pass
        print(f"datasets ({len(names or [])}):", names or "the 57 of camera_ready/results_k6.csv (not found here)")
        print("output folder:", out)
        print("model:", fam.describe(a))
        return
    base = load_baselines(a.cgr_root)
    names = names or list(base.index)
    assert len(names) == 57 or a.datasets, f"expected the paper's 57 datasets, got {len(names)}"
    base = getattr(fam, "baselines", lambda a, b: b)(a, base)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ctx = fam.setup(a, dev)
    out.mkdir(parents=True, exist_ok=True)
    for step, name in enumerate(names, 1):
        print(f"step {step}/{len(names)}: {name}", flush=True)
        f = out / (name.replace("/", "__") + ".json")
        if f.exists():
            continue
        r = fam.run_dataset(name, a, ctx, dev)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1)); tmp.replace(f)
        ref = ", ".join(f"{c} {base.loc[name, c]:.3f}" for c in fam.REF_COLS if c in base)
        print(f"{name}: MCC {r['MCC']:.3f} ({ref}) {r['epochs_run']} ep {r['seconds']}s", flush=True)
    fam.write_summary(out, names, base, a)
