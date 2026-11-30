"""transformer: SLKT front-end → joint tokens → pre-LN transformer encoder → CLS → linear head.

Joint tokens (option (a) of future_kernel_designs): the windows of every channel form one sequence, each token gets a
learned scale (channel) embedding, positions are the window centres in bp so all scales share one coordinate system; a
learned CLS token at position 0 is prepended. Encoder: `layers` blocks of multi-head self-attention + feed-forward
(GELU, hidden ffn_mult * de), pre-LayerNorm, residual; final LayerNorm on the CLS output. Positions enter through a PE
of the registry (models/pe): absolute PEs are added once to the input tokens, rotary PEs rotate q and k in every layer
(per head), bias PEs add the same bias to every head of every layer. Padding windows are masked as keys.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .pe import build_pe
from .slkt import SLKTFrontend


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


class Transformer(nn.Module):
    def __init__(self, chans, n_classes, de=128, layers=2, heads=4, ffn_mult=4, pe="rope", pe_args=None):
        super().__init__()
        self.frontend = SLKTFrontend(chans, de)
        self.scale = nn.Parameter(torch.randn(len(chans), de) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, de) * 0.02)
        self.blocks = nn.ModuleList([Block(de, heads, ffn_mult) for _ in range(layers)])
        self.norm = nn.LayerNorm(de)
        self.head = nn.Linear(de, n_classes)
        self.pe = build_pe(pe, de, de // heads, **(pe_args or {}))
        if not self.pe.supports_bp:
            raise ValueError(f"PE '{pe}' needs integer window indices; joint tokens use positions in bp")

    def forward(self, b):
        toks = self.frontend(b["feats"], b["attn_mask"])
        x = torch.cat([t + self.scale[c] for c, t in enumerate(toks)], 1)                 # (B, S_total, de)
        x = torch.cat([self.cls.expand(len(x), -1, -1), x], 1)
        pos = F.pad(torch.cat(b["pos_bp"], 1), (1, 0))                                     # CLS at position 0
        valid = F.pad(torch.cat([m[:, 0] for m in b["attn_mask"]], 1), (1, 0), value=True)   # (B, T)
        x = self.pe.add(x, pos, 1, valid)
        bias = self.pe.bias(pos, 1)
        if bias is None:
            mask = valid[:, None, None, :]
        else:                                                                               # same bias for every head
            mask = torch.where(valid[:, None, None, :], bias.expand(len(x), -1, -1)[:, None].to(x.dtype), float("-inf"))
        for blk in self.blocks:
            x = blk(x, self.pe, pos, mask)
        return self.head(self.norm(x[:, 0]))


def build(chans, n_classes, a, feats):
    return Transformer(chans, n_classes, a.de, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args)


def tag(a):
    # output-folder suffix for this model's options
    args = "".join(f"-{k}-{v}" for k, v in sorted((a.pe_args or {}).items()))
    return f"_L{a.layers}_H{a.heads}_ffn{a.ffn_mult}_{a.pe}{args}"
