"""One-hot CNN baseline on the 57 classification datasets of the k-mer DNA paper, same protocol as
kmer_attention/bench_supervised.py: one model per dataset, trained end-to-end on the train split (stratified 90/10
split for early stopping on validation MCC), evaluated once on the test split. Design: README.md.

Baselines are joined as in bench_supervised.py (camera_ready/ of genome-cgr-embedding), plus the k-mer attention
results of --kmeratt; summary.csv and comparison.csv are written to --out.
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "kmer_attention"))
from bench_supervised import metrics, load_baselines, write_summary


class CNNClassifier(nn.Module):
    # one-hot: (B, L) base codes, -1 = padding → convs → masked global max → linear head
    def __init__(self, n_classes, de=128, n_bases=5):
        super().__init__()
        self.n_bases = n_bases
        self.convs = nn.ModuleList([nn.Conv1d(n_bases, de, 15, padding=7),
                                    nn.Conv1d(de, de, 5, padding=2),
                                    nn.Conv1d(de, de, 5, padding=2)])
        self.head = nn.Linear(de, n_classes)

    def forward(self, x):
        mask = (x >= 0)[:, None].float()                                    # (B, 1, L)
        h = F.one_hot(x.clamp(min=0), self.n_bases).float().transpose(1, 2) * mask
        for conv in self.convs:
            h = F.relu(conv(h)) * mask                                      # padding stays 0 ≤ any ReLU output
        return self.head(h.amax(-1))                                        # (B, n_classes)


BASES = np.full(256, 4, dtype=np.int8)                                      # A, C, G, T = 0..3, anything else → N
BASES[[ord(c) for c in "ACGT"]] = np.arange(4)


def encode_all(seqs):
    return [torch.from_numpy(BASES[np.frombuffer(s.encode(), np.uint8)]) for s in seqs]


def batches(x, y, idx, bs, shuffle, gen):
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=gen).numpy()]
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield pad_sequence([x[k].long() for k in j], batch_first=True, padding_value=-1), torch.as_tensor(y[j])


@torch.no_grad()
def predict(model, x, y, idx, bs, dev):
    model.eval()
    return torch.cat([torch.softmax(model(b.to(dev)), -1).cpu() for b, _ in batches(x, y, idx, bs, False, None)]).numpy()


def run_dataset(name, a, load_dataset, dev):
    t0 = time.time()
    root = Path(a.data_root) / name
    trs, ytr, tes, yte = load_dataset(str(root / "train.csv"), str(root / "test.csv"))
    n_classes = int(max(ytr.max(), yte.max()) + 1)
    xtr, xte = encode_all(trs), encode_all(tes)
    fit_idx, val_idx = train_test_split(np.arange(len(ytr)), test_size=0.1, stratify=ytr, random_state=a.seed)

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    model = CNNClassifier(n_classes, a.de).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    best, best_state, bad, history = -2.0, None, 0, []
    for epoch in range(a.epochs):
        model.train()
        for b, yb in batches(xtr, ytr, fit_idx, a.bs, True, gen):
            loss = F.cross_entropy(model(b.to(dev)), yb.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        val_mcc = matthews_corrcoef(ytr[val_idx], predict(model, xtr, ytr, val_idx, a.bs, dev).argmax(1))
        history.append({"epoch": epoch, "train_loss_last": loss.item(), "val_MCC": float(val_mcc)})
        if val_mcc > best:
            best, bad = val_mcc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    test = metrics(yte, predict(model, xte, yte, np.arange(len(yte)), a.bs, dev), n_classes)
    return {"dataset": name, **{k: float(v) for k, v in test.items()}, "best_val_MCC": float(best),
            "epochs_run": len(history), "n_train": len(ytr), "n_test": len(yte), "n_classes": n_classes,
            "n_params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - t0, 1),
            "history": history, "config": vars(a)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cgr-root", default="/data2/home/vcivale/genome-cgr-embedding")
    p.add_argument("--data-root", default="/data2/home/vcivale/genome-cgr-embedding/data/dna_foundation_benchmark")
    p.add_argument("--out", default="results/baseline_cnn_s42")
    p.add_argument("--kmeratt", default="results/supervised_k4_w64-256_o0.3/summary.csv",
                   help="k-mer attention summary.csv to compare with; skipped if missing")
    p.add_argument("--datasets", nargs="*", help="default: the 57 datasets of camera_ready/results_k6.csv")
    p.add_argument("--de", type=int, default=128)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    base = load_baselines(a.cgr_root)
    names = a.datasets or list(base.index)
    assert len(names) == 57 or a.datasets, f"expected the paper's 57 datasets, got {len(names)}"
    if Path(a.kmeratt).exists():
        base["KmerAttention"] = pd.read_csv(a.kmeratt).set_index("dataset").MCC

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name in names:
        f = out / (name.replace("/", "__") + ".json")
        if f.exists():
            continue
        sys.path.insert(0, a.cgr_root)
        from src.data.loader import load_dataset
        r = run_dataset(name, a, load_dataset, dev)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1)); tmp.replace(f)
        ref = ", ".join(f"{c} {base.loc[name, c]:.3f}" for c in ("KmerAttention", "MLP 6-mer", "MLP NTv3") if c in base)
        print(f"{name}: MCC {r['MCC']:.3f} ({ref}) {r['epochs_run']} ep {r['seconds']}s", flush=True)

    write_summary(out, names, base)


if __name__ == "__main__":
    main()
