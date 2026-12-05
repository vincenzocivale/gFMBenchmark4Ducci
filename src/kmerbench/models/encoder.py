"""The common downstream encoder (docs/workflow.md, step 1): tokens (B, T, de) with positions in bp → CLS + pre-LN
transformer → logits. Shared by every front-end (SLKT, CNN stem, ...), so that only the front-end changes.

Blocks: multi-head self-attention + feed-forward (GELU, hidden ffn_mult * de), pre-LayerNorm, residual; final LayerNorm
on the CLS output, linear head. A learned CLS token at position 0 is prepended. Positions enter through a PE of the
registry (models/pe): absolute PEs are added once to the input tokens, rotary PEs rotate q and k in every layer (per
head), bias PEs add the same bias to every head of every layer. Invalid (padding) tokens are masked as keys.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pe import build_pe


class Block(nn.Module):
    def __init__(self, de, heads, ffn_mult):
        super().__init__()
        assert de % heads == 0, "de must be divisible by heads"
        self.h = heads
        self.n1, self.n2 = nn.LayerNorm(de), nn.LayerNorm(de)
        self.qkv, self.out = nn.Linear(de, 3 * de), nn.Linear(de, de)
        self.ffn = nn.Sequential(nn.Linear(de, ffn_mult * de), nn.GELU(), nn.Linear(ffn_mult * de, de))

    def forward(self, x, pe, pos, mask):
        # x (B, T, de), pos (B, T) in bp, mask (B, 1, T, T) additive float or (B, 1, 1, T) bool (True = attend)
        B, T, de = x.shape
        q, k, v = self.qkv(self.n1(x)).view(B, T, 3, self.h, de // self.h).permute(2, 0, 3, 1, 4)   # (B, H, T, dh) each
        q, k = pe.rotate(q, k, pos[:, None, :])
        h = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(h.transpose(1, 2).reshape(B, T, de))
        return x + self.ffn(self.n2(x))


class Encoder(nn.Module):
    def __init__(self, n_classes, de=128, layers=2, heads=4, ffn_mult=4, pe="rope", pe_args=None):
        super().__init__()
        self.cls = nn.Parameter(torch.randn(1, 1, de) * 0.02)
        self.blocks = nn.ModuleList([Block(de, heads, ffn_mult) for _ in range(layers)])
        self.norm = nn.LayerNorm(de)
        self.head = nn.Linear(de, n_classes)
        self.pe = build_pe(pe, de, de // heads, **(pe_args or {}))
        if not self.pe.supports_bp:
            raise ValueError(f"PE '{pe}' needs integer token indices; the encoder uses positions in bp")

    def states(self, x, pos, valid):
        # x (B, T, de) tokens, pos (B, T) positions in bp, valid (B, T) bool → (B, 1 + T, de): the states after the final
        # LayerNorm, CLS first (token-level heads use the others, e.g. shuffle_pretrain)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        pos = F.pad(pos.float(), (1, 0))                                                   # CLS at position 0
        valid = F.pad(valid, (1, 0), value=True)
        x = self.pe.add(x, pos, 1, valid)
        bias = self.pe.bias(pos, 1)
        if bias is None:
            mask = valid[:, None, None, :]
        else:                                                                               # same bias for every head
            mask = torch.where(valid[:, None, None, :], bias.expand(len(x), -1, -1)[:, None].to(x.dtype), float("-inf"))
        for blk in self.blocks:
            x = blk(x, self.pe, pos, mask)
        return self.norm(x)

    pool = "cls"

    def set_pool(self, pool):
        # what the head reads: "cls" (default), "centre" (mean of the 3 valid tokens around the middle of the sequence),
        # "cls+centre" (both, concatenated). Position-sensitive tasks (splice sites, centred elements) need the centre.
        assert pool in ("cls", "centre", "cls+centre"), pool
        self.pool = pool
        if pool == "cls+centre":
            self.head = nn.Linear(2 * self.head.in_features, self.head.out_features)

    def forward(self, x, pos, valid):
        # → logits (B, n_classes)
        return self.head(self.features(x, pos, valid))

    def features(self, x, pos, valid):
        # → what the head reads (B, de or 2 de), following self.pool
        h = self.states(x, pos, valid)
        if self.pool == "cls":
            return h[:, 0]
        n = valid.sum(1)                                                   # valid tokens are a prefix (no N inside)
        idx = 1 + (n // 2)[:, None] + torch.arange(-1, 2, device=h.device)[None]          # +1: CLS first
        idx = torch.minimum(idx.clamp(min=1), n[:, None].clamp(min=1))
        centre = torch.gather(h, 1, idx[..., None].expand(-1, -1, h.shape[2])).mean(1)
        return centre if self.pool == "centre" else torch.cat([h[:, 0], centre], 1)


def from_args(n_classes, a):
    return Encoder(n_classes, a.de, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args)


def tag(a):
    # output-folder suffix for the encoder options
    args = "".join(f"-{k}-{v}" for k, v in sorted((a.pe_args or {}).items()))
    return f"_L{a.layers}_H{a.heads}_ffn{a.ffn_mult}_{a.pe}{args}"
