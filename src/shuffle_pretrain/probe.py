"""Frozen-probe evaluation of a pretrained encoder: how much does its embedding add to 6-mer frequencies?

Per dataset (frozen split of training_scripts.data, test never loaded) and per layer l (0 = mean of the stem tokens, l = mean
of the states after encoder block l, CLS excluded, the last one after the final LayerNorm): a multinomial logistic regression
(fixed settings, no selection on validation) on 6-mer frequencies alone, the embedding alone, and both concatenated; score =
MCC on the validation rows.

    python -m shuffle_pretrain.probe --ckpt model.pt --out DIR [--datasets A B]
    python -m shuffle_pretrain.probe --random-init [--de 128 --layers 4 ...] --out DIR
    python -m shuffle_pretrain.probe compare DIR1 DIR2 ...      # mean gain over 6-mer, per run and layer
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef

from kmerbench.models import cnn
from training_scripts.data import list_datasets, load_split

K = 6
EPOCHS, BATCH, LR, WD = 50, 1024, 1e-3, 1e-4
BASES_PER_BATCH = 262144                      # embedding batch: at most this many bases (and 1024 sequences)


def kmer_features(seqs, k=K, chunk=4096):
    # (N, 4^k) float32: frequency of each k-mer among the k-mers made of A/C/G/T only; zeros if the sequence has none
    out = np.zeros((len(seqs), 4 ** k), np.float32)
    w = 4 ** np.arange(k - 1, -1, -1)
    for s in range(0, len(seqs), chunk):
        ids = cnn.encode(seqs[s:s + chunk])["ids"].numpy().astype(np.int64)          # (n, L), -1 = non-ACGT or padding
        n, L = ids.shape
        if L < k:
            continue
        win = np.lib.stride_tricks.sliding_window_view(ids, k, axis=1)                # (n, L-k+1, k)
        ok = (win >= 0).all(2)
        code = (win.clip(0) * w).sum(2)
        flat = (np.arange(n)[:, None] * 4 ** k + code)[ok]
        cnt = np.bincount(flat, minlength=n * 4 ** k).reshape(n, -1).astype(np.float32)
        out[s:s + n] = cnt / np.maximum(cnt.sum(1, keepdims=True), 1)
    return out


def layer_states(enc, x, pos, valid):
    # the loop of Encoder.states, returning the states after every block (the last one after the final norm), CLS first
    x = torch.cat([enc.cls.expand(len(x), -1, -1), x], 1)
    pos = F.pad(pos.float(), (1, 0))
    valid = F.pad(valid, (1, 0), value=True)
    x = enc.pe.add(x, pos, 1, valid)
    bias = enc.pe.bias(pos, 1)
    if bias is None:
        mask = valid[:, None, None, :]
    else:
        mask = torch.where(valid[:, None, None, :], bias.expand(len(x), -1, -1)[:, None].to(x.dtype), float("-inf"))
    out = []
    for blk in enc.blocks:
        x = blk(x, enc.pe, pos, mask)
        out.append(x)
    out[-1] = enc.norm(out[-1])
    return out


def masked_mean(x, valid):
    v = valid[..., None].float()
    return (x.float() * v).sum(1) / v.sum(1).clamp(min=1)


@torch.no_grad()
def embed(net, seqs, dev):
    # → (N, layers + 1, de) float32 numpy, one vector per layer; sequences sorted by length to limit padding
    net.eval()
    lens = np.array([len(s) for s in seqs])
    order = np.argsort(lens, kind="stable")
    out, i = None, 0
    while i < len(seqs):
        j = min(i + 1024, len(seqs))
        j = i + max(1, min(j - i, BASES_PER_BATCH // max(int(lens[order[j - 1]]), 1)))
        b = cnn.encode(seqs[order[i:j]])
        b = cnn.get_batch(b, torch.arange(j - i), dev)
        with torch.autocast("cuda", torch.bfloat16, enabled=dev.type == "cuda"):
            x, pos, valid = net.tokens(b)
            states = layer_states(net.encoder, x, pos, valid)
        e = torch.stack([masked_mean(x, valid)] + [masked_mean(s[:, 1:], valid) for s in states], 1).cpu().numpy()
        if out is None:
            out = np.zeros((len(seqs),) + e.shape[1:], np.float32)
        out[order[i:j]] = e
        i = j
    return out


def standardise(x, fit):
    # in place, with the mean/std of the fit rows; constant columns (on the fit rows) become 0
    xf = x[fit]
    mean, std = xf.double().mean(0), xf.double().std(0, unbiased=False)
    const = xf.amax(0) == xf.amin(0)
    scale = torch.where(const, 0.0, 1 / std.clamp(min=1e-12).float())
    return x.sub_(mean.float()).mul_(scale)


def fit_probe(feats, y, fit, val, n_classes, dev):
    # multinomial logistic regression on the concatenation of the (standardised) feature tensors → validation MCC
    torch.manual_seed(0)
    lin = nn.Linear(sum(f.shape[1] for f in feats), n_classes).to(dev)
    opt = torch.optim.AdamW(lin.parameters(), lr=LR, weight_decay=WD)
    g = torch.Generator(device=dev).manual_seed(0)
    for _ in range(EPOCHS):
        perm = fit[torch.randperm(len(fit), generator=g, device=dev)]
        for i in range(0, len(perm), BATCH):
            idx = perm[i:i + BATCH]
            loss = F.cross_entropy(lin(torch.cat([f[idx] for f in feats], 1)), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    with torch.no_grad():
        pred = torch.cat([lin(torch.cat([f[val[i:i + 8192]] for f in feats], 1)).argmax(1)
                          for i in range(0, len(val), 8192)])
    return float(matthews_corrcoef(y[val].cpu().numpy(), pred.cpu().numpy()))


def run_dataset(net, name, dev):
    seqs, y, n_classes, fit, val = load_split(name)
    yt = torch.from_numpy(y).long().to(dev)
    fit_t, val_t = torch.from_numpy(fit).to(dev), torch.from_numpy(val).to(dev)
    row = {"dataset": name, "n_fit": len(fit), "n_val": len(val), "median_len": float(np.median([len(s) for s in seqs]))}
    k6 = standardise(torch.from_numpy(kmer_features(seqs)).to(dev), fit_t)
    row["mcc_6mer"] = fit_probe([k6], yt, fit_t, val_t, n_classes, dev)
    emb = embed(net, seqs, dev)
    for l in range(emb.shape[1]):
        e = standardise(torch.from_numpy(emb[:, l]).to(dev), fit_t)
        row[f"mcc_emb_L{l}"] = fit_probe([e], yt, fit_t, val_t, n_classes, dev)
        row[f"mcc_cat_L{l}"] = fit_probe([k6, e], yt, fit_t, val_t, n_classes, dev)
    return row


def num(v, fmt="{:+.4f}"):
    return fmt.format(v) if np.isfinite(v) else "NA"


def layers_of(df):
    return sorted(int(c.rsplit("L", 1)[1]) for c in df.columns if c.startswith("mcc_emb_L"))


def write_md(df, path):
    lines = [f"# Frozen probe: {len(df)} datasets", "", f"6-mer alone: mean MCC {num(df.mcc_6mer.mean(), '{:.4f}')}", "",
             "| layer | mean MCC emb | mean MCC emb+6mer | mean gain over 6-mer | n gain > +0.01 | n gain < -0.01 |",
             "|---|---|---|---|---|---|"]
    for l in layers_of(df):
        g = df[f"mcc_cat_L{l}"] - df.mcc_6mer
        lines.append(f"| {l} | {num(df[f'mcc_emb_L{l}'].mean(), '{:.4f}')} | {num(df[f'mcc_cat_L{l}'].mean(), '{:.4f}')} | "
                     f"{num(g.mean())} | {int((g > 0.01).sum())} | {int((g < -0.01).sum())} |")
    Path(path).write_text("\n".join(lines) + "\n")


def build_net(a, dev):
    if a.random_init:
        torch.manual_seed(a.seed)
        net = cnn.CNN(1, a.de, a.conv_kernel, a.pool_stages, a.layers, a.heads, a.ffn_mult)
    else:
        from shuffle_pretrain.train import build_model
        ck = torch.load(a.ckpt, map_location="cpu")
        model = build_model(argparse.Namespace(**ck["config"]))
        model.load_state_dict(ck["model"])
        net = model.net
    return net.to(dev).eval()


def run(a):
    dev = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.datasets or list_datasets()
    net = None
    for i, name in enumerate(names, 1):
        print(f"step {i}/{len(names)} {name}", flush=True)
        f = out / (name.replace("/", "__") + ".json")
        if f.exists():
            continue
        net = net or build_net(a, dev)
        f.write_text(json.dumps(run_dataset(net, name, dev), allow_nan=False))
    df = pd.DataFrame([json.loads((out / (n.replace("/", "__") + ".json")).read_text()) for n in names])
    df.to_csv(out / "probe.csv", index=False, na_rep="NA")
    write_md(df, out / "probe.md")


def compare(dirs):
    dfs = {d: pd.read_csv(Path(d) / "probe.csv", na_values=["NA"]).set_index("dataset") for d in dirs}
    common = sorted(set.intersection(*(set(df.index) for df in dfs.values())))
    layers = sorted(set().union(*(layers_of(df) for df in dfs.values())))
    lines = [f"Mean gain MCC(emb+6mer) - MCC(6mer) on the {len(common)} datasets common to all runs", "",
             "| run | " + " | ".join(f"L{l}" for l in layers) + " |", "|---|" + "---|" * len(layers)]
    for d, df in dfs.items():
        df = df.loc[common]
        cells = [num((df[f"mcc_cat_L{l}"] - df.mcc_6mer).mean()) if f"mcc_cat_L{l}" in df else "NA" for l in layers]
        lines.append(f"| {Path(d).resolve().name} | " + " | ".join(cells) + " |")
    text = "\n".join(lines) + "\n"
    (Path(dirs[0]).resolve().parent / "compare.md").write_text(text)
    return text


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "compare":
        print(compare(argv[1:]), end="")
        return
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--ckpt")
    src.add_argument("--random-init", action="store_true")
    p.add_argument("--out", required=True)
    p.add_argument("--datasets", nargs="+")
    p.add_argument("--device")
    for k, v in dict(de=128, layers=4, heads=4, ffn_mult=4, conv_kernel=15, pool_stages=3, seed=0).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=v, help="random-init architecture")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
