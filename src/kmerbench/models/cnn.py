"""cnn: convolutional stem on one-hot sequence → tokens every 2^pool_stages bp → common encoder (models/encoder.py:
CLS, pre-LN transformer, RoPE on token centres in bp) → logits. The CNN + PE baseline of docs/workflow.md.

Stem: Conv1d(4 → de, conv_kernel) → GELU, then pool_stages × [Conv1d(de → de, 5) → LayerNorm over channels → GELU →
MaxPool ×2]. No BatchNorm (docs/param_optim_protocol.md: statistics would depend on the micro-batch). Bases other than
A/C/G/T are zero vectors (kept in place, unlike SLKT, which drops them). After every layer the activations past the end
of the sequence are set to zero, so a sequence gives the same tokens whatever the batch padding; a token is valid if its
bin holds at least one base of the sequence. Token position: bin centre in bp.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import encoder

INPUT = "onehot"
ALPHABET = "ACGT"
_LUT = np.full(256, -1, dtype=np.int8)
_LUT[[ord(c) for c in ALPHABET]] = np.arange(4)


def encode(seqs, device="cpu") -> dict:
    # sequences → {"ids": (N, L_max) int8, base index or -1 (non-ACGT and padding), "length": (N,)}
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = _LUT[np.frombuffer(s.upper().encode("latin-1"), np.uint8)]
    return {"ids": torch.from_numpy(ids).to(device), "length": torch.tensor([len(s) for s in seqs], device=device)}


def get_batch(data: dict, idx, device) -> dict:
    n = data["length"][idx]
    return {"ids": data["ids"][idx, :int(n.max())].to(device, non_blocking=True).long(), "length": n.to(device)}


class ChannelNorm(nn.Module):                         # LayerNorm over channels at every position of (B, C, L)
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class CNN(nn.Module):
    def __init__(self, n_classes, de=128, conv_kernel=15, pool_stages=3, layers=2, heads=4, ffn_mult=4, pe="rope",
                 pe_args=None):
        super().__init__()
        self.first = nn.Conv1d(4, de, conv_kernel, padding=conv_kernel // 2)
        self.stages = nn.ModuleList([nn.ModuleList([nn.Conv1d(de, de, 5, padding=2), ChannelNorm(de)])
                                     for _ in range(pool_stages)])
        self.factor = 2 ** pool_stages
        self.encoder = encoder.Encoder(n_classes, de, layers, heads, ffn_mult, pe, pe_args)

    def tokens(self, b):
        ids, n = b["ids"], b["length"]
        x = F.one_hot(ids.clamp(min=0), 4).float() * (ids >= 0)[..., None]                   # (B, L, 4)
        x = x.transpose(1, 2)
        m = (torch.arange(ids.shape[1], device=ids.device)[None] < n[:, None]).float()[:, None]   # (B, 1, L)
        x = F.gelu(self.first(x)) * m
        for conv, norm in self.stages:
            x = F.gelu(norm(conv(x))) * m
            # positions past the end must not enter the max (GELU can be negative): -inf there, 0 again after pooling
            x = F.max_pool1d(x.masked_fill(m == 0, float("-inf")), 2, ceil_mode=True)
            m = F.max_pool1d(m, 2, ceil_mode=True)
            x = x.masked_fill(m == 0, 0.0)
        T = x.shape[2]
        pos = (torch.arange(T, device=x.device) * self.factor + self.factor / 2).float().expand(len(x), -1)
        return x.transpose(1, 2), pos, m[:, 0] > 0

    def forward(self, b):
        return self.encoder(*self.tokens(b))


def build(chans, n_classes, a, feats):
    return CNN(n_classes, a.de, a.conv_kernel, a.pool_stages, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args)


def tag(a):
    return f"_conv{a.conv_kernel}_pool{2 ** a.pool_stages}" + encoder.tag(a)
