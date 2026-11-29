"""One-hot CNN baseline on the 57 datasets, same protocol as the k-mer attention runs: one model per dataset, trained
end-to-end (stratified 90/10 split for early stopping on validation MCC), evaluated once on the test split.
Design: docs/cnn.md. The k-mer attention results of --kmeratt are added to the baselines of summary.csv if the file exists."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from sklearn.metrics import matthews_corrcoef

from ..data import load_split
from ..report import write_summary as _write_summary
from ..train import fit, metrics, result

REF_COLS = ("KmerAttention", "MLP 6-mer", "MLP NTv3")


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


def default_out(a):
    return "results/baseline_cnn_s42"


def describe(a):
    return f"one-hot CNN de {a.de}"


def baselines(a, base):
    if a.kmeratt and Path(a.kmeratt).exists():
        base["KmerAttention"] = pd.read_csv(a.kmeratt).set_index("dataset").MCC
    return base


def setup(a, dev):
    return None


def run_dataset(name, a, ctx, dev):
    t0 = time.time()
    trs, ytr, tes, yte, n_classes, fit_idx, val_idx = load_split(name, a)
    xtr, xte = encode_all(trs), encode_all(tes)

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    model = CNNClassifier(n_classes, a.de).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    def train_epoch():
        model.train()
        for b, yb in batches(xtr, ytr, fit_idx, a.bs, True, gen):
            loss = F.cross_entropy(model(b.to(dev)), yb.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        return {"train_loss_last": loss.item()}, 0

    best, history = fit(a.epochs, a.patience, train_epoch,
                        lambda: matthews_corrcoef(ytr[val_idx], predict(model, xtr, ytr, val_idx, a.bs, dev).argmax(1)),
                        lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}, model.load_state_dict)
    test = metrics(yte, predict(model, xte, yte, np.arange(len(yte)), a.bs, dev), n_classes)
    return result(name, a, test, best, history, ytr, yte, n_classes, sum(p.numel() for p in model.parameters()), t0)


def write_summary(out, names, base, a):
    _write_summary(out, names, base)
