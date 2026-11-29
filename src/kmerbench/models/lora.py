"""NTv3-650M-pre + LoRA on the 57 classification datasets, same protocol as the k-mer attention runs (models/kmer.py).

Frozen NTv3 (loaded/tokenized/pooled exactly as genome-cgr-embedding FMEmbedder: bf16, hidden_states[-1], masked mean),
LoRA on the query and value projections of every self-attention block, linear head on the pooled vector.
One JSON per dataset (resumable); summary.csv puts the LoRA MCC next to the collaborator's model and the frozen NTv3 probes.
"""
import json, math, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import matthews_corrcoef

from ..data import load_split
from ..train import fit, metrics, result

REPO = Path(__file__).resolve().parents[3]
REF_COLS = ()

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
def fit_pooled_standardizer(net, seqs, idx, bs):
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


def default_out(a):
    return "results/ntv3_lora_r8"


def describe(a):
    return f"{MODEL} + LoRA rank {a.rank} alpha {a.alpha} on query_head/value_head (rank 0: head only)"


def setup(a, dev):
    emb = load_ntv3(a.cgr_root)
    print(f"LoRA on {add_lora(emb.model, a.rank, a.alpha)} projections (query_head, value_head); base training={emb.model.training}", flush=True)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        hidden = pooled(emb, ["ACGT" * 8], dev).shape[-1]
    return emb, hidden


def run_dataset(name, a, ctx, dev):
    t0 = time.time()
    emb, hidden = ctx
    trs, ytr, tes, yte, n_classes, fit_idx, val_idx = load_split(name, a)
    trs, tes = np.asarray(trs), np.asarray(tes)

    torch.manual_seed(a.seed)
    gen = torch.Generator().manual_seed(a.seed)
    for m in [m for m in emb.model.modules() if isinstance(m, LoRALinear)]:   # fresh LoRA for every dataset (same seed)
        nn.init.kaiming_uniform_(m.A, a=math.sqrt(5)); nn.init.zeros_(m.B)
    net = Net(emb, hidden, n_classes, dev)
    fit_pooled_standardizer(net, trs, fit_idx, a.bs)
    lora = [p for n, p in emb.model.named_parameters() if p.requires_grad]
    groups = ([{"params": lora, "lr": a.lr}] if lora else []) + [{"params": net.head.parameters(), "lr": a.lr_head}]
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    epochs = max(a.epochs, math.ceil(a.target_steps / len(batches(fit_idx, a.bs))))   # step-aware: small datasets get more epochs
    trainable = {**{n: p for n, p in emb.model.named_parameters() if p.requires_grad}, **{"head." + n: p for n, p in net.head.named_parameters()}}
    clock = {}

    def train_epoch():
        clock["t"] = time.time(); losses = []
        for j in batches(fit_idx, a.bs, gen):
            loss = nn.functional.cross_entropy(net(trs[j]), torch.as_tensor(ytr[j]).to(dev))
            opt.zero_grad(); loss.backward(); opt.step(); losses.append(loss.item())
        if dev == "cuda": torch.cuda.synchronize()
        tt = time.time() - clock["t"]
        return {"train_loss_last": losses[-1], "train_loss": float(np.mean(losses)), "seq_per_s": len(fit_idx) / tt}, len(losses)

    def log(epoch, h, steps):
        print(f"  epoch {epoch + 1}/{epochs} step {steps} loss {h['train_loss']:.4f} val_MCC {h['val_MCC']:.3f} "
              f"{time.time() - clock['t']:.0f}s {h['seq_per_s']:.1f} seq/s", flush=True)

    def set_state(state):
        with torch.no_grad():
            for k, v in trainable.items():
                v.copy_(state[k])

    best, history = fit(epochs, a.patience, train_epoch,
                        lambda: matthews_corrcoef(ytr[val_idx], predict(net, trs, val_idx, a.bs).argmax(1)),
                        lambda: {k: v.detach().clone() for k, v in trainable.items()}, set_state, a.min_steps, log)
    test = metrics(yte, predict(net, tes, np.arange(len(yte)), a.bs), n_classes)
    return result(name, a, test, best, history, ytr, yte, n_classes, sum(p.numel() for p in trainable.values()), t0)


def write_summary(out, names, base, a):
    ref = pd.read_csv(REPO / REF).set_index("dataset")
    rows = [json.loads((out / (n.replace("/", "__") + ".json")).read_text()) for n in names]
    s = pd.DataFrame({"dataset": names, "LoRA MCC": [r["MCC"] for r in rows]}).set_index("dataset")
    s["collaborator MCC"] = ref["MCC"]
    s["MLP NTv3 MCC"], s["RF NTv3 MCC"] = ref["MLP NTv3 MCC"], ref["RF NTv3 MCC"]
    s.to_csv(out / "summary.csv")
    print(s.to_string(float_format="%.3f")); print(s.mean().to_string(float_format="%.3f"))
