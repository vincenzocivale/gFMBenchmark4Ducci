"""NTv3-650M-pre + LoRA on the 57 classification datasets, same protocol as kmer_attention/bench_supervised.py.

Frozen NTv3 (loaded/tokenized/pooled exactly as genome-cgr-embedding FMEmbedder: bf16, hidden_states[-1], masked mean),
LoRA on the query and value projections of every self-attention block, linear head on the pooled vector.
One JSON per dataset (resumable); summary.csv puts the LoRA MCC next to the collaborator's model and the frozen NTv3 probes.
"""
import argparse, json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import matthews_corrcoef
from sklearn.model_selection import train_test_split

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "kmer_attention"))
from bench_supervised import metrics, load_baselines   # same metrics / paper baselines as the collaborator's script

MODEL = "InstaDeepAI/NTv3_650M_pre"
REF = "results/supervised_k4-3_w256-16_o0.3-0.5_cls_rope_standard_embmlp_noN_concat/summary.csv"


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))   # B = 0: identical to base at init
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))

    def forward(self, x):   # LoRA params in fp32, base stays bf16
        return self.base(x) + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(x.dtype)


def load_ntv3(cgr_root):
    sys.path.insert(0, cgr_root)
    from src.embedders.fm_embedder import FMEmbedder
    return FMEmbedder(MODEL, cache_dir="/nonexistent")   # only its model/tokenizer/_tokenize/pool_hidden are used


def add_lora(model, r, alpha):
    # NTv3 attention: query_head/key_head/value_head = LinearProjectionHeInit(.linear = nn.Linear(1536,1536)); wrap .linear of q and v
    for p in model.parameters():
        p.requires_grad_(False)
    n = 0
    for name, mod in list(model.named_modules()):
        if r and name.endswith(("query_head", "value_head")):   # --rank 0: head-only control
            mod.linear = LoRALinear(mod.linear, r, alpha); n += 1
    return n


def pooled(emb, seqs, dev):
    tok = emb._tokenize(list(seqs))
    ids = tok["input_ids"].to(dev)   # this tokenizer returns no attention_mask: as in FMEmbedder, model sees none, pooling masks pad ids
    h = emb.model(ids, output_hidden_states=True).hidden_states[-1]
    return emb.pool_hidden(h, (ids != emb.tokenizer.pad_token_id).unsqueeze(-1).to(h.dtype), "mean")


class Net(nn.Module):
    def __init__(self, emb, hidden, n_classes, dev):
        super().__init__()
        self.emb, self.dev = emb, dev
        self.head = nn.Linear(hidden, n_classes).to(dev)
        self.register_buffer("mu", torch.zeros(hidden, device=dev)); self.register_buffer("sd", torch.ones(hidden, device=dev))

    def forward(self, seqs, raw=False):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.dev == "cuda"):
            p = pooled(self.emb, seqs, self.dev)
        if raw:
            return p.float()
        return self.head((p.float() - self.mu) / self.sd)   # mu/sd: fixed per-feature standardizer (identity unless fitted)


@torch.no_grad()
def fit_standardizer(net, seqs, idx, bs):
    # per-feature StandardScaler of the pooled frozen features on the training split (as the paper's probes): the raw features
    # have a few outlier dimensions (~1000) that swamp the rest. Computed once at init (LoRA B=0), then fixed.
    f = torch.cat([net(seqs[j], raw=True).cpu() for j in batches(idx, bs)])
    net.mu.copy_(f.mean(0)); net.sd.copy_(f.std(0).clamp_min(1e-6))


def batches(idx, bs, gen=None):   # gen given: shuffled
    if gen is not None:
        idx = idx[torch.randperm(len(idx), generator=gen).numpy()]
    return [idx[i:i + bs] for i in range(0, len(idx), bs)]


@torch.no_grad()
def predict(net, seqs, idx, bs):
    return torch.cat([torch.softmax(net(seqs[j]), -1).cpu() for j in batches(idx, bs)]).numpy()


def run_dataset(name, a, emb, hidden, load_dataset, dev):
    t0 = time.time()
    root = Path(a.data_root) / name
    trs, ytr, tes, yte = load_dataset(str(root / "train.csv"), str(root / "test.csv"))
    trs, tes = np.asarray(trs), np.asarray(tes)
    n_classes = int(max(ytr.max(), yte.max()) + 1)
    fit_idx, val_idx = train_test_split(np.arange(len(ytr)), test_size=0.1, stratify=ytr, random_state=a.seed)

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    for m in [m for m in emb.model.modules() if isinstance(m, LoRALinear)]:   # fresh LoRA for every dataset (same seed)
        nn.init.kaiming_uniform_(m.A, a=math.sqrt(5)); nn.init.zeros_(m.B)
    net = Net(emb, hidden, n_classes, dev)
    fit_standardizer(net, trs, fit_idx, a.bs)
    lora = [p for n, p in emb.model.named_parameters() if p.requires_grad]
    groups = ([{"params": lora, "lr": a.lr}] if lora else []) + [{"params": net.head.parameters(), "lr": a.lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    spe = len(batches(fit_idx, a.bs))
    epochs, step = max(a.epochs, math.ceil(a.target_steps / spe)), 0   # step-aware: small datasets get more epochs
    trainable = {**{n: p for n, p in emb.model.named_parameters() if p.requires_grad}, **{"head." + n: p for n, p in net.head.named_parameters()}}
    n_params = sum(p.numel() for p in trainable.values())
    best, best_state, bad, history = -2.0, None, 0, []
    for epoch in range(epochs):
        te = time.time(); losses = []
        for j in batches(fit_idx, a.bs, gen):
            loss = nn.functional.cross_entropy(net(trs[j]), torch.as_tensor(ytr[j]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item()); step += 1
        if dev == "cuda": torch.cuda.synchronize()
        tt = time.time() - te
        val_mcc = matthews_corrcoef(ytr[val_idx], predict(net, trs, val_idx, a.bs).argmax(1))
        history.append({"epoch": epoch, "train_loss_last": losses[-1], "train_loss": float(np.mean(losses)), "val_MCC": float(val_mcc),
                        "seq_per_s": len(fit_idx) / tt})
        print(f"  epoch {epoch + 1}/{epochs} step {step} loss {np.mean(losses):.4f} val_MCC {val_mcc:.3f} {time.time() - te:.0f}s "
              f"{len(fit_idx) / tt:.1f} seq/s", flush=True)
        if val_mcc > best:
            best, bad = val_mcc, 0
            best_state = {k: v.detach().clone() for k, v in trainable.items()}
        else:
            bad += 1
            if bad >= a.patience and step >= a.min_steps:
                break
    with torch.no_grad():
        for k, v in trainable.items():
            v.copy_(best_state[k])
    test = metrics(yte, predict(net, tes, np.arange(len(yte)), a.bs), n_classes)
    return {"dataset": name, **{k: float(v) for k, v in test.items()}, "best_val_MCC": float(best),
            "epochs_run": len(history), "n_train": len(ytr), "n_test": len(yte), "n_classes": n_classes,
            "n_params": n_params, "seconds": round(time.time() - t0, 1), "history": history, "config": vars(a)}


def write_summary(out, names, a):
    ref = pd.read_csv(Path(a.repo) / REF).set_index("dataset")
    rows = [json.loads((out / (n.replace("/", "__") + ".json")).read_text()) for n in names]
    s = pd.DataFrame({"dataset": names, "LoRA MCC": [r["MCC"] for r in rows]}).set_index("dataset")
    s["collaborator MCC"] = ref["MCC"]
    s["MLP NTv3 MCC"], s["RF NTv3 MCC"] = ref["MLP NTv3 MCC"], ref["RF NTv3 MCC"]
    s.to_csv(out / "summary.csv")
    print(s.to_string(float_format="%.3f")); print(s.mean().to_string(float_format="%.3f"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cgr-root", default="/data2/home/vcivale/genome-cgr-embedding")
    p.add_argument("--data-root", default="/data2/home/vcivale/genome-cgr-embedding/data/dna_foundation_benchmark")
    p.add_argument("--out", default="results/ntv3_lora_r8")
    p.add_argument("--datasets", nargs="*", help="default: the 57 datasets of camera_ready/results_k6.csv")
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--patience", type=int, default=2)
    p.add_argument("--target-steps", type=int, default=1500, help="epochs = max(--epochs, ceil(target_steps / steps_per_epoch))")
    p.add_argument("--min-steps", type=int, default=300, help="early stopping cannot trigger before this many optimizer steps")
    p.add_argument("--bs", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4, help="LoRA")
    p.add_argument("--lr-head", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    a.repo = str(HERE.parent)

    names = a.datasets or list(load_baselines(a.cgr_root).index)
    assert len(names) == 57 or a.datasets, f"expected the paper's 57 datasets, got {len(names)}"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    emb = load_ntv3(a.cgr_root)
    print(f"LoRA on {add_lora(emb.model, a.rank, a.alpha)} projections (query_head, value_head); base training={emb.model.training}", flush=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        hidden = pooled(emb, ["ACGT" * 8], dev).shape[-1]
    from src.data.loader import load_dataset
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for k, name in enumerate(names, 1):
        f = out / (name.replace("/", "__") + ".json")
        if f.exists():
            continue
        print(f"step {k}/{len(names)}: {name}", flush=True)
        r = run_dataset(name, a, emb, hidden, load_dataset, dev)
        tmp = f.with_suffix(".tmp"); tmp.write_text(json.dumps(r, indent=1)); tmp.replace(f)
        print(f"{name}: MCC {r['MCC']:.3f} {r['epochs_run']} ep {r['seconds']}s", flush=True)
    write_summary(out, names, a)


if __name__ == "__main__":
    main()
