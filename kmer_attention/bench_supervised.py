"""Supervised k-mer attention on the 57 classification datasets of the k-mer DNA paper (Feng et al. 2025 benchmark).

Per dataset: MultiChannelKmerAttention + mean pooling + linear head, trained end-to-end on the train split
(stratified 90/10 split for early stopping on validation MCC), evaluated once on the test split.
Data loading and label encoding come from genome-cgr-embedding (src.data.loader), so rows and labels are the
same as in the paper's RF results. One JSON per dataset (resumable); summary.csv joins the paper's 6-mer and
NTv3 RF MCC from records_rf.csv (different protocol: frozen features + Random Forest).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, matthews_corrcoef, roc_auc_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ntv3_tokenizer_asHF import NTv3Tokenizer
from custom_tokenizers import SLKT_tokenizer, SLKTargs
from custom_collators import pad_kmer_examples
from kmer_attention import MultiChannelKmerAttention, kmer_att_mean_pooling


class Classifier(nn.Module):
    def __init__(self, nkmers, n_classes, de=128, dk=64):
        super().__init__()
        self.enc = MultiChannelKmerAttention(nkmers, de=de, dk=dk)
        self.head = nn.Linear(de, n_classes)

    def forward(self, feats, attn_mask):
        return self.head(kmer_att_mean_pooling(self.enc(feats, attn_mask), attn_mask))


def encode_all(tok, seqs):
    # one pass in the main process (~1.7 ms/seq; forked DataLoader workers deadlocked on hal), kept in RAM as float16
    return [[f.half() for f in tok.encode_kmers(list(s))["feats"]] for s in seqs]


def batches(feats, y, idx, bs, shuffle, gen):
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=gen).numpy()]
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        b = pad_kmer_examples([{"feats": [f.float() for f in feats[k]], "length": 0} for k in j])
        yield b, torch.as_tensor(y[j])


@torch.no_grad()
def predict(model, feats, y, idx, bs, dev):
    model.eval()
    out = []
    for b, _ in batches(feats, y, idx, bs, False, None):
        out.append(torch.softmax(model([f.to(dev) for f in b["feats"]], [m.to(dev) for m in b["attn_mask"]]), -1).cpu())
    return torch.cat(out).numpy()


def metrics(y, prob, n_classes):  # same metrics as genome-cgr-embedding eval_rf
    pred = prob.argmax(1)
    auroc = roc_auc_score(y, prob[:, 1]) if n_classes == 2 else roc_auc_score(y, prob, multi_class="ovr", average="macro")
    return {"MCC": matthews_corrcoef(y, pred), "AUROC": auroc, "F1": f1_score(y, pred, average="macro"),
            "Accuracy": accuracy_score(y, pred)}


def run_dataset(name, a, tok, nkmers, load_dataset, dev):
    t0 = time.time()
    root = Path(a.data_root) / name
    trs, ytr, tes, yte = load_dataset(str(root / "train.csv"), str(root / "test.csv"))
    n_classes = int(max(ytr.max(), yte.max()) + 1)
    ftr, fte = encode_all(tok, trs), encode_all(tok, tes)
    fit_idx, val_idx = train_test_split(np.arange(len(ytr)), test_size=0.1, stratify=ytr, random_state=a.seed)

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    model = Classifier(nkmers, n_classes, a.de, a.dk).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    best, best_state, bad, history = -2.0, None, 0, []
    for epoch in range(a.epochs):
        model.train()
        for b, yb in batches(ftr, ytr, fit_idx, a.bs, True, gen):
            loss = nn.functional.cross_entropy(model([f.to(dev) for f in b["feats"]], [m.to(dev) for m in b["attn_mask"]]), yb.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        val_mcc = matthews_corrcoef(ytr[val_idx], predict(model, ftr, ytr, val_idx, a.bs, dev).argmax(1))
        history.append({"epoch": epoch, "train_loss_last": loss.item(), "val_MCC": float(val_mcc)})
        if val_mcc > best:
            best, bad = val_mcc, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    test = metrics(yte, predict(model, fte, yte, np.arange(len(yte)), a.bs, dev), n_classes)
    return {"dataset": name, **{k: float(v) for k, v in test.items()}, "best_val_MCC": float(best),
            "epochs_run": len(history), "n_train": len(ytr), "n_test": len(yte), "n_classes": n_classes,
            "n_params": sum(p.numel() for p in model.parameters()), "seconds": round(time.time() - t0, 1),
            "history": history, "config": vars(a)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cgr-root", default="/data2/home/vcivale/genome-cgr-embedding")
    p.add_argument("--data-root", default="/data2/home/vcivale/genome-cgr-embedding/data/dna_foundation_benchmark")
    p.add_argument("--out", default="results/supervised_k4_w64-256_o0.3")
    p.add_argument("--datasets", nargs="*", help="default: the 57 datasets of records_rf.csv")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--wins", type=int, nargs="+", default=[64, 256])
    p.add_argument("--overlap", type=float, default=0.3)
    p.add_argument("--de", type=int, default=128)
    p.add_argument("--dk", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    sys.path.insert(0, a.cgr_root)
    from src.data.loader import load_dataset
    records = pd.read_csv(Path(a.cgr_root) / "results/classification/records_rf.csv")
    records = records[records.kmer_k6_MCC.notna() & records.fm_NTv3_650M_pre_MCC.notna()].set_index("dataset")
    names = a.datasets or list(records.index)
    assert len(names) == 57 or a.datasets, f"expected the paper's 57 datasets, got {len(names)}"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = SLKT_tokenizer(NTv3Tokenizer(), [SLKTargs(k=a.k, win_size=w, overlap=a.overlap) for w in a.wins])
    nkmers = [len(s.kmerfreq.kmers) for s in tok.slkts]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for name in names:
        f = out / (name.replace("/", "__") + ".json")
        if f.exists():
            continue
        r = run_dataset(name, a, tok, nkmers, load_dataset, dev)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1)); tmp.replace(f)
        print(f"{name}: MCC {r['MCC']:.3f} (6-mer RF {records.loc[name, 'kmer_k6_MCC']:.3f}, "
              f"NTv3 RF {records.loc[name, 'fm_NTv3_650M_pre_MCC']:.3f}) {r['epochs_run']} ep {r['seconds']}s", flush=True)

    rows = [json.loads((out / (n.replace("/", "__") + ".json")).read_text()) for n in names]
    s = pd.DataFrame([{k: r[k] for k in ("dataset", "MCC", "AUROC", "F1", "Accuracy", "epochs_run", "seconds")} for r in rows])
    s["kmer_k6_RF_MCC"] = s.dataset.map(records.kmer_k6_MCC)
    s["NTv3_650M_pre_RF_MCC"] = s.dataset.map(records.fm_NTv3_650M_pre_MCC)
    s.to_csv(out / "summary.csv", index=False)
    print("mean MCC  kmer-attention %.3f  6-mer RF %.3f  NTv3 RF %.3f  (n=%d)" %
          (s.MCC.mean(), s.kmer_k6_RF_MCC.mean(), s.NTv3_650M_pre_RF_MCC.mean(), len(s)))


if __name__ == "__main__":
    main()
