"""Frozen-probe evaluation of a pretrained encoder: how much does its embedding add to 6-mer frequencies?

Per dataset (frozen split of training_scripts.data, test never loaded) and per layer l (0 = mean of the stem tokens, l = mean
of the states after encoder block l, CLS excluded, the last one after the final LayerNorm): a linear probe on 6-mer frequencies
alone, on the embedding alone, and on both concatenated; score = MCC on the validation rows.

The probe is a ridge classifier: least squares on the one-hot labels with an L2 penalty, solved in closed form (no step
count, no learning rate), features standardised on the fit rows. The penalty lambda (grid LAMBDAS, times the number of
rows) is chosen per feature set by 3-fold cross-validation inside the fit rows (a stratified subsample of CV_ROWS rows
when there are more); the validation rows are never used for a choice.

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
import torch.nn.functional as F
from sklearn.metrics import matthews_corrcoef

from kmerbench.models import cnn
from training_scripts.data import list_datasets, load_split

K = 6
LAMBDAS = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)   # ridge penalty = lambda * rows * I, features standardised
CV_ROWS, FOLDS, CHUNK = 20000, 3, 8192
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


def cv_folds(y, seed=0):
    # y: labels of the fit rows → fold 0..FOLDS-1 of the rows used to choose lambda, -1 for the others (with more than
    # CV_ROWS rows only a stratified subsample is used for the choice); folds are stratified by label
    rng = np.random.default_rng(seed)
    fold = np.full(len(y), -1)
    for c in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == c))
        if len(y) > CV_ROWS:
            idx = idx[:max(FOLDS, round(len(idx) * CV_ROWS / len(y)))]
        fold[idx] = np.arange(len(idx)) % FOLDS
    return fold


def ridge_probe(blocks, y, fit, val, n_classes, dev, fold=None):
    """blocks: standardised feature tensors (N, d_b) on the CPU, used concatenated; y: numpy labels; fit, val: numpy row
    indices. → (validation MCC, chosen lambda)"""
    fold = cv_folds(y[fit]) if fold is None else fold
    d = sum(b.shape[1] for b in blocks)
    prior = torch.from_numpy(np.bincount(y[fit], minlength=n_classes) / len(fit)).float().to(dev)
    get = lambda rows: torch.cat([b[torch.from_numpy(np.asarray(rows))] for b in blocks], 1).to(dev)
    G = torch.zeros(FOLDS + 1, d, d, dtype=torch.float64, device=dev)       # X^T X of every fold; index FOLDS: the rows outside
    B = torch.zeros(FOLDS + 1, d, n_classes, dtype=torch.float64, device=dev)
    for i in range(0, len(fit), CHUNK):
        rows, f = fit[i:i + CHUNK], torch.from_numpy(fold[i:i + CHUNK]).to(dev)
        X = get(rows)
        T = F.one_hot(torch.from_numpy(y[rows]).to(dev), n_classes).float() - prior
        for k in range(-1, FOLDS):
            m = f == k
            if m.any():
                Xm = X[m]
                G[k] += (Xm.T @ Xm).double()                                 # index -1 is the last one
                B[k] += (Xm.T @ T[m]).double()
    eye = torch.eye(d, dtype=torch.float64, device=dev)

    def predict(Gm, Bm, n, lam, rows):
        W = torch.linalg.solve(Gm + lam * n * eye, Bm).float()
        return torch.cat([(get(rows[i:i + CHUNK]) @ W + prior).argmax(1) for i in range(0, len(rows), CHUNK)]).cpu().numpy()

    score = np.zeros((FOLDS, len(LAMBDAS)))
    for k in range(FOLDS):
        test = fit[fold == k]
        n = int(((fold >= 0) & (fold != k)).sum())
        if not len(test) or not n:
            continue
        Gt, Bt = G[:FOLDS].sum(0) - G[k], B[:FOLDS].sum(0) - B[k]
        for j, lam in enumerate(LAMBDAS):
            score[k, j] = matthews_corrcoef(y[test], predict(Gt, Bt, n, lam, test))
    mean = score.mean(0)
    best = max(range(len(LAMBDAS)), key=lambda j: (round(float(mean[j]), 6), j))          # ties: the larger lambda
    lam = LAMBDAS[best]
    return float(matthews_corrcoef(y[val], predict(G.sum(0), B.sum(0), len(fit), lam, val))), lam


def run_dataset(net, name, dev, layers=None):
    seqs, y, n_classes, fit, val = load_split(name)
    y = np.asarray(y)
    row = {"dataset": name, "n_fit": len(fit), "n_val": len(val), "median_len": float(np.median([len(s) for s in seqs]))}
    fit_t, fold = torch.from_numpy(fit), cv_folds(y[fit])
    probe = lambda blocks: ridge_probe(blocks, y, fit, val, n_classes, dev, fold)
    k6 = standardise(torch.from_numpy(kmer_features(seqs)), fit_t)
    row["mcc_6mer"], row["lam_6mer"] = probe([k6])
    emb = embed(net, seqs, dev)
    for l in range(emb.shape[1]):
        if layers and l not in layers:
            continue
        e = standardise(torch.from_numpy(emb[:, l]), fit_t)
        row[f"mcc_emb_L{l}"], row[f"lam_emb_L{l}"] = probe([e])
        row[f"mcc_cat_L{l}"], row[f"lam_cat_L{l}"] = probe([k6, e])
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
    lam = pd.concat([df[c] for c in df.columns if c.startswith("lam_")]).value_counts().sort_index()
    lines += ["", "Chosen ridge penalties (all feature sets): " + ", ".join(f"{k:g}: {v}" for k, v in lam.items())
              + f" (grid {', '.join(f'{x:g}' for x in LAMBDAS)}; many choices at an end of the grid = widen it)"]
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
        f.write_text(json.dumps(run_dataset(net, name, dev, a.probe_layers), allow_nan=False))
    df = pd.DataFrame([json.loads((out / (n.replace("/", "__") + ".json")).read_text()) for n in names])
    df.to_csv(out / "probe.csv", index=False, na_rep="NA")
    write_md(df, out / "probe.md")


def compare(dirs):
    skipped = [d for d in dirs if not (Path(d) / "probe.csv").exists()]            # a probe still running: left out
    dirs = [d for d in dirs if d not in skipped]
    if not dirs:
        return "no finished probe run\n"
    dfs = {d: pd.read_csv(Path(d) / "probe.csv", na_values=["NA"]).set_index("dataset") for d in dirs}
    common = sorted(set.intersection(*(set(df.index) for df in dfs.values())))
    layers = sorted(set().union(*(layers_of(df) for df in dfs.values())))
    lines = [f"Mean gain MCC(emb+6mer) - MCC(6mer) on the {len(common)} datasets common to all runs", "",
             "| run | " + " | ".join(f"L{l}" for l in layers) + " |", "|---|" + "---|" * len(layers)]
    for d, df in dfs.items():
        df = df.loc[common]
        cells = [num((df[f"mcc_cat_L{l}"] - df.mcc_6mer).mean()) if f"mcc_cat_L{l}" in df else "NA" for l in layers]
        lines.append(f"| {Path(d).resolve().name} | " + " | ".join(cells) + " |")
    if skipped:
        lines += ["", "Not finished, left out: " + ", ".join(Path(d).resolve().name for d in skipped)]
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
    p.add_argument("--probe-layers", type=int, nargs="+", help="probe only these layers (0 = stem tokens); default: all")
    for k, v in dict(de=128, layers=4, heads=4, ffn_mult=4, conv_kernel=15, pool_stages=3, seed=0).items():
        p.add_argument("--" + k.replace("_", "-"), type=int, default=v, help="random-init architecture")
    run(p.parse_args(argv))


if __name__ == "__main__":
    main()
