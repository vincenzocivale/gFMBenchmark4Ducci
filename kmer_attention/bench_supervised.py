"""Supervised k-mer attention on the 57 classification datasets of the k-mer DNA paper (Feng et al. 2025 benchmark).

Per dataset: MultiChannelKmerAttention + mean pooling + linear head, trained end-to-end on the train split
(stratified 90/10 split for early stopping on validation MCC), evaluated once on the test split.
Data loading and label encoding come from genome-cgr-embedding (src.data.loader), so rows and labels are the
same as in the paper's results. One JSON per dataset (resumable); summary.csv joins the paper's MCC from
camera_ready/ (results_k6.csv: frozen features + Random Forest; probe_standard_mlp_dataset.csv: frozen features + MLP,
3 seeds) and comparison.csv gives mean ΔMCC, wins and paired Wilcoxon against each of them.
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
from fast_features import featurize, to_device_if_fits, get_batch, fit_standardizer
from kmer_attention import MultiChannelKmerAttention, kmer_att_mean_pooling, kmer_att_cls_pooling, clr


class FlatChannel(nn.Module):
    # no attention: window embedding + LayerNorm (as KmerAttention), windows flattened in order, Linear to de
    def __init__(self, nkmers, s_max, de, embed_mlp):
        super().__init__()
        self.s_max = s_max
        self.embed = (nn.Sequential(nn.Linear(nkmers, de), nn.LayerNorm(de), nn.GELU(), nn.Linear(de, de))
                      if embed_mlp else nn.Linear(nkmers, de))
        self.norm = nn.LayerNorm(de)
        self.proj = nn.Linear(s_max * de, de)

    def forward(self, x, attn_mask):
        h = self.norm(self.embed(x)) * attn_mask[:, 0, :, None]            # padding windows zeroed
        h = nn.functional.pad(h, (0, 0, 0, self.s_max - h.shape[1]))       # batch padded to the dataset's S_max
        return self.proj(h.flatten(1))


class Classifier(nn.Module):
    def __init__(self, nkmers, n_classes, de=128, dk=64, pooling="mean", rope=False, freq_transform="none",
                 embed_mlp=False, ffn_mult=0, fusion="mean", s_max=None):
        super().__init__()
        self.pooling, self.fusion = pooling, fusion
        self.freq_transform = freq_transform
        self.flat = s_max is not None            # s_max: windows per channel -> encoder without attention
        self.enc = (nn.ModuleList([FlatChannel(n, s, de, embed_mlp) for n, s in zip(nkmers, s_max)]) if self.flat else
                    MultiChannelKmerAttention(nkmers, de=de, dk=dk, use_cls=pooling == "cls", use_rope=rope,
                                              embed_mlp=embed_mlp, ffn_mult=ffn_mult))
        self.head = nn.Linear(de * (len(nkmers) if fusion == "concat" else 1), n_classes)
        self.std_stats = None

    def set_standardizer(self, stats):
        # stats: per channel (mean, std) over k-mers, from fit_standardizer on the training windows
        dev = self.head.weight.device                  # stats follow the features (CPU if they did not fit on the GPU)
        for c, (mu, sd) in enumerate(stats):
            self.register_buffer(f"mu{c}", mu.to(dev)); self.register_buffer(f"sd{c}", sd.to(dev))
        self.std_stats = len(stats)

    def forward(self, feats, attn_mask):
        if self.freq_transform == "standard":      # StandardScaler per k-mer; padding windows back to 0
            feats = [(f - getattr(self, f"mu{c}")) / getattr(self, f"sd{c}") * m[:, 0, :, None]
                     for c, (f, m) in enumerate(zip(feats, attn_mask))]
        elif self.freq_transform == "clr":
            feats = [clr(f) for f in feats]
        elif self.freq_transform == "scale":       # × number of k-mers: mean 1 per window instead of 1/V^k
            feats = [f * f.shape[-1] for f in feats]
        if self.flat:
            out = [ch(x, m) for ch, x, m in zip(self.enc, feats, attn_mask)]
            return self.head(torch.cat(out, -1) if self.fusion == "concat" else torch.stack(out).mean(0))
        out = self.enc(feats, attn_mask)
        pooled = (kmer_att_cls_pooling(out, self.fusion) if self.pooling == "cls"
                  else kmer_att_mean_pooling(out, attn_mask, self.fusion))
        return self.head(pooled)


def encode_all(tok, seqs, dev):
    # batched k-mer windows on the GPU (fast_features, same values as SLKT.transform), padded once per dataset;
    # kept on the GPU if they fit, else in RAM (float16)
    return to_device_if_fits(featurize(seqs, tok, dev), dev, max_bytes=1.5e9)


def batches(chans, y, idx, bs, shuffle, gen, dev):
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=gen).numpy()]
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield get_batch(chans, torch.as_tensor(j, device=chans[0]["feats"].device), dev), torch.as_tensor(y[j])


@torch.no_grad()
def predict(model, chans, y, idx, bs, dev):
    model.eval()
    out = []
    for b, _ in batches(chans, y, idx, bs, False, None, dev):
        out.append(torch.softmax(model(b["feats"], b["attn_mask"]), -1).cpu())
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
    ftr, fte = encode_all(tok, trs, dev), encode_all(tok, tes, dev)
    fit_idx, val_idx = train_test_split(np.arange(len(ytr)), test_size=0.1, stratify=ytr, random_state=a.seed)

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    model = Classifier(nkmers, n_classes, a.de, a.dk, a.pooling, a.rope, a.freq_transform, a.embed_mlp, a.ffn_mult,
                       a.fusion, [int(max(f["nslices"].max(), g["nslices"].max())) for f, g in zip(ftr, fte)]
                       if a.encoder == "flat" else None).to(dev)
    if a.freq_transform == "standard":            # fitted on the training windows only (fit_idx), as in the paper's probes
        model.set_standardizer(fit_standardizer(ftr, fit_idx))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)
    best, best_state, bad, history = -2.0, None, 0, []
    for epoch in range(a.epochs):
        model.train()
        for b, yb in batches(ftr, ytr, fit_idx, a.bs, True, gen, dev):
            loss = nn.functional.cross_entropy(model(b["feats"], b["attn_mask"]), yb.to(dev))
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
    p.add_argument("--out", help="default: results/supervised_k<k>_w<wins>_o<overlap>[_cls][_rope][_<transform>][_embmlp][_ffn<m>][_noN][_concat]")
    p.add_argument("--encoder", choices=["attention", "flat"], default="attention",
                   help="flat: no attention, per-channel window embedding, windows flattened + Linear (ignores --pooling, --rope)")
    p.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    p.add_argument("--rope", action="store_true", help="RoPE over window positions")
    p.add_argument("--freq-transform", choices=["none", "clr", "scale", "standard"], default="none",
                   help="clr: centered log-ratio per window; scale: frequencies × number of k-mers; "
                        "standard: per-k-mer StandardScaler fitted on the training windows")
    p.add_argument("--no-n", action="store_true", help="drop N bases: k-mers over A, C, G, T only (4^k)")
    p.add_argument("--embed-mlp", action="store_true", help="Linear-LayerNorm-GELU-Linear k-mer embedding")
    p.add_argument("--ffn-mult", type=int, default=0, help="> 0: feed-forward block after the attention, hidden ffn_mult*de")
    p.add_argument("--datasets", nargs="*", help="default: the 57 datasets of camera_ready/results_k6.csv")
    p.add_argument("--k", type=int, nargs="+", default=[4], help="one value for all channels, or one per window")
    p.add_argument("--wins", type=int, nargs="+", default=[64, 256])
    p.add_argument("--overlap", type=float, nargs="+", default=[0.3], help="one value for all channels, or one per window")
    p.add_argument("--fusion", choices=["mean", "concat"], default="mean", help="combine channels by mean or concatenation")
    p.add_argument("--de", type=int, default=128)
    p.add_argument("--dk", type=int, default=64)
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--bs", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    base = load_baselines(a.cgr_root)
    names = a.datasets or list(base.index)
    assert len(names) == 57 or a.datasets, f"expected the paper's 57 datasets, got {len(names)}"

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    per_ch = lambda v: v * len(a.wins) if len(v) == 1 else v
    ks, ovs = per_ch(a.k), per_ch(a.overlap)
    assert len(ks) == len(ovs) == len(a.wins), "--k and --overlap need one value or one per window"
    tok = SLKT_tokenizer(NTv3Tokenizer(), [SLKTargs(k=k, win_size=w, overlap=o) for k, w, o in zip(ks, a.wins, ovs)],
                         skip_tokens=["N"] if a.no_n else [])
    nkmers = [len(s.kmerfreq.kmers) for s in tok.slkts]
    if a.out is None:   # default args → results/supervised_k4_w64-256_o0.3, the original run
        j = lambda v: "-".join(map(str, dict.fromkeys(v)))    # single value if all channels share it
        a.out = f"results/supervised_k{j(ks)}_w{'-'.join(map(str, a.wins))}_o{j(ovs)}" + ("_cls" if a.pooling == "cls" else "") + ("_rope" if a.rope else "") \
                + (f"_{a.freq_transform}" if a.freq_transform != "none" else "") + ("_embmlp" if a.embed_mlp else "") + (f"_ffn{a.ffn_mult}" if a.ffn_mult else "") + ("_noN" if a.no_n else "") + ("_concat" if a.fusion == "concat" else "") + ("_flat" if a.encoder == "flat" else "")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for step, name in enumerate(names, 1):
        print(f"step {step}/{len(names)}: {name}", flush=True)
        f = out / (name.replace("/", "__") + ".json")
        if f.exists():
            continue
        sys.path.insert(0, a.cgr_root)
        from src.data.loader import load_dataset
        r = run_dataset(name, a, tok, nkmers, load_dataset, dev)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1)); tmp.replace(f)
        ref = ", ".join(f"{c} {base.loc[name, c]:.3f}" for c in ("RF 6-mer", "MLP 6-mer", "RF NTv3", "MLP NTv3"))
        print(f"{name}: MCC {r['MCC']:.3f} ({ref}) {r['epochs_run']} ep {r['seconds']}s", flush=True)

    write_summary(out, names, base)


def load_baselines(cgr_root):
    # paper results from camera_ready/ of genome-cgr-embedding → (dataset × "<probe> <representation>") MCC
    cr = Path(cgr_root) / "camera_ready"
    rf = pd.read_csv(cr / "results_k6.csv").pivot(index="dataset", columns="metodo", values="MCC")
    rf = rf.rename(columns=lambda m: "RF " + RF_NAMES.get(m, m))
    mlp = pd.read_csv(cr / "probe_standard_mlp_dataset.csv")
    fm = mlp.pivot(index="dataset", columns="model", values="fm_embedding").rename(columns=lambda m: "MLP " + MLP_NAMES[m])
    kmer = mlp.groupby("dataset").kmer.first().rename("MLP 6-mer")    # same 6-mer run repeated for every model
    return pd.concat([rf, kmer, fm], axis=1)


RF_NAMES = {"NTv3 (650M)": "NTv3", "Evo2 (1B)": "Evo2"}
MLP_NAMES = {"InstaDeepAI/NTv3_650M_pre": "NTv3", "LongSafari/hyenadna-medium-160k-seqlen-hf": "HyenaDNA",
             "evo2_1b_base": "Evo2", "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16": "Caduceus",
             "zhihan1996/DNABERT-2-117M": "DNABERT-2"}


def write_summary(out, names, base):
    # summary.csv: our metrics + paper MCC per dataset; comparison.csv: mean ΔMCC, wins, paired Wilcoxon per baseline
    from scipy.stats import wilcoxon
    rows = [json.loads((out / (n.replace("/", "__") + ".json")).read_text()) for n in names]
    s = pd.DataFrame([{k: r[k] for k in ("dataset", "MCC", "AUROC", "F1", "Accuracy", "epochs_run", "seconds")} for r in rows])
    s = s.join(base.add_suffix(" MCC"), on="dataset")
    s.to_csv(out / "summary.csv", index=False)

    comp = []
    for c in base.columns:
        d = (s.MCC - s[c + " MCC"]).dropna()
        comp.append({"baseline": c, "n": len(d), "baseline_mean_MCC": s[c + " MCC"].mean(), "mean_delta": d.mean(),
                     "wins": int((d > 0).sum()), "wilcoxon_p": wilcoxon(d).pvalue})
    comp = pd.DataFrame(comp).sort_values("baseline_mean_MCC")
    comp.to_csv(out / "comparison.csv", index=False)
    print(f"mean MCC {s.MCC.mean():.3f} (n={len(s)})")
    print(comp.to_string(index=False, float_format="%.3g"))


if __name__ == "__main__":
    main()
