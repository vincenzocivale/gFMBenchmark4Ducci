"""Supervised k-mer attention (or its no-attention flat control) on the 57 datasets: MultiChannelKmerAttention + CLS or
mean pooling + linear head, trained end-to-end. Positional encoding: --pe (pe/ registry), positions --pos-unit."""
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import matthews_corrcoef

from ..data import load_split
from ..pe import REGISTRY
from ..features import featurize, to_device_if_fits, get_batch, fit_standardizer
from ..ntv3_tokenizer import NTv3Tokenizer
from ..tokenizers import SLKT_tokenizer, SLKTargs
from ..train import fit, metrics, result
from .kmer_attention import MultiChannelKmerAttention, kmer_att_mean_pooling, kmer_att_cls_pooling, clr
from ..report import write_summary as _write_summary

REF_COLS = ("RF 6-mer", "MLP 6-mer", "RF NTv3", "MLP NTv3")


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
    def __init__(self, nkmers, n_classes, de=128, dk=64, pooling="mean", pe="none", freq_transform="none",
                 embed_mlp=False, ffn_mult=0, fusion="mean", s_max=None, pe_args=None):
        super().__init__()
        self.pooling, self.fusion = pooling, fusion
        self.freq_transform = freq_transform
        self.flat = s_max is not None            # s_max: windows per channel -> encoder without attention
        if self.flat and pe != "none":
            raise ValueError("--encoder flat has no positional encoding: use --pe none")
        self.enc = (nn.ModuleList([FlatChannel(n, s, de, embed_mlp) for n, s in zip(nkmers, s_max)]) if self.flat else
                    MultiChannelKmerAttention(nkmers, de=de, dk=dk, use_cls=pooling == "cls", pe=pe,
                                              embed_mlp=embed_mlp, ffn_mult=ffn_mult, pe_args=pe_args))
        self.head = nn.Linear(de * (len(nkmers) if fusion == "concat" else 1), n_classes)
        self.std_stats = None

    def set_standardizer(self, stats):
        # stats: per channel (mean, std) over k-mers, from fit_standardizer on the training windows
        dev = self.head.weight.device                  # stats follow the features (CPU if they did not fit on the GPU)
        for c, (mu, sd) in enumerate(stats):
            self.register_buffer(f"mu{c}", mu.to(dev)); self.register_buffer(f"sd{c}", sd.to(dev))
        self.std_stats = len(stats)

    def forward(self, feats, attn_mask, pos_bp=None):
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
        out = self.enc(feats, attn_mask, pos_bp)
        pooled = (kmer_att_cls_pooling(out, self.fusion) if self.pooling == "cls"
                  else kmer_att_mean_pooling(out, attn_mask, self.fusion))
        return self.head(pooled)


def fixed_unit(a):
    if a.pe not in REGISTRY:
        raise ValueError(f"unknown PE '{a.pe}', available: {sorted(REGISTRY)}")
    return REGISTRY[a.pe].unit


def pos_unit(a):
    # PEs that declare unit = "bp" (enformer, helix) always get window centres, the others follow --pos-unit
    return fixed_unit(a) or a.pos_unit


def forward(model, b, a):
    return model(b["feats"], b["attn_mask"], b["pos_bp"] if pos_unit(a) == "bp" else None)


def batches(chans, y, idx, bs, shuffle, gen, dev):
    if shuffle:
        idx = idx[torch.randperm(len(idx), generator=gen).numpy()]
    for i in range(0, len(idx), bs):
        j = idx[i:i + bs]
        yield get_batch(chans, torch.as_tensor(j, device=chans[0]["feats"].device), dev), torch.as_tensor(y[j])


@torch.no_grad()
def predict(model, chans, y, idx, a, dev):
    model.eval()
    return torch.cat([torch.softmax(forward(model, b, a), -1).cpu() for b, _ in batches(chans, y, idx, a.bs, False, None, dev)]).numpy()


def channels(a):
    # per-channel (k, window, overlap) and number of k-mers (V = 4 bases with --no-n, else A, C, G, T, N)
    per_ch = lambda v: v * len(a.wins) if len(v) == 1 else v
    ks, ovs = per_ch(a.k), per_ch(a.overlap)
    assert len(ks) == len(ovs) == len(a.wins), "--k and --overlap need one value or one per window"
    return ks, ovs, [(4 if a.no_n else 5) ** k for k in ks]


def default_out(a):
    # default args → results/supervised_k4_w64-256_o0.3, the original run; the PE name (+ its arguments) replaces the old "_rope" flag
    ks, ovs, _ = channels(a)
    j = lambda v: "-".join(map(str, dict.fromkeys(v)))    # single value if all channels share it
    return (f"results/supervised_k{j(ks)}_w{'-'.join(map(str, a.wins))}_o{j(ovs)}" + ("_cls" if a.pooling == "cls" else "")
            + (f"_{a.pe}" + "".join(f"-{k}-{v}" for k, v in sorted(a.pe_args.items()))
               if a.pe != "none" and a.encoder == "attention" else "") + ("_bp" if a.pos_unit == "bp" and not fixed_unit(a) else "")
            + (f"_{a.freq_transform}" if a.freq_transform != "none" else "") + ("_embmlp" if a.embed_mlp else "")
            + (f"_ffn{a.ffn_mult}" if a.ffn_mult else "") + ("_noN" if a.no_n else "") + ("_concat" if a.fusion == "concat" else "")
            + ("_flat" if a.encoder == "flat" else ""))


def describe(a):
    ks, ovs, nk = channels(a)
    return (f"encoder {a.encoder}, pe {a.pe} {a.pe_args or ''} ({pos_unit(a)}), pooling {a.pooling}, channels "
            + ", ".join(f"k{k} w{w} o{o} ({n} k-mers)" for k, w, o, n in zip(ks, a.wins, ovs, nk)))


def setup(a, dev):
    ks, ovs, nk = channels(a)
    tok = SLKT_tokenizer(NTv3Tokenizer(), [SLKTargs(k=k, win_size=w, overlap=o) for k, w, o in zip(ks, a.wins, ovs)],
                         skip_tokens=["N"] if a.no_n else [])
    nkmers = [len(s.kmerfreq.kmers) for s in tok.slkts]
    assert nkmers == nk, (nkmers, nk)
    return tok, nkmers


def run_dataset(name, a, ctx, dev):
    t0 = time.time()
    tok, nkmers = ctx
    trs, ytr, tes, yte, n_classes, fit_idx, val_idx = load_split(name, a)
    # batched k-mer windows on the GPU (fast_features, same values as SLKT.transform), padded once per dataset;
    # kept on the GPU if they fit, else in RAM (float16)
    ftr, fte = (to_device_if_fits(featurize(s, tok, dev), dev, max_bytes=1.5e9) for s in (trs, tes))

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    model = Classifier(nkmers, n_classes, a.de, a.dk, a.pooling, a.pe, a.freq_transform, a.embed_mlp, a.ffn_mult,
                       a.fusion, [int(max(f["nslices"].max(), g["nslices"].max())) for f, g in zip(ftr, fte)]
                       if a.encoder == "flat" else None, a.pe_args).to(dev)
    if a.freq_transform == "standard":            # fitted on the training windows only (fit_idx), as in the paper's probes
        model.set_standardizer(fit_standardizer(ftr, fit_idx))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.01)

    def train_epoch():
        model.train()
        for b, yb in batches(ftr, ytr, fit_idx, a.bs, True, gen, dev):
            loss = nn.functional.cross_entropy(forward(model, b, a), yb.to(dev))
            opt.zero_grad(); loss.backward(); opt.step()
        return {"train_loss_last": loss.item()}, 0

    best, history = fit(a.epochs, a.patience, train_epoch,
                        lambda: matthews_corrcoef(ytr[val_idx], predict(model, ftr, ytr, val_idx, a, dev).argmax(1)),
                        lambda: {k: v.detach().clone() for k, v in model.state_dict().items()}, model.load_state_dict)
    test = metrics(yte, predict(model, fte, yte, np.arange(len(yte)), a, dev), n_classes)
    return result(name, a, test, best, history, ytr, yte, n_classes, sum(p.numel() for p in model.parameters()), t0)


def write_summary(out, names, base, a):
    _write_summary(out, names, base)
