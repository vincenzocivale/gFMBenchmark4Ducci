"""transformer: SLKT front-end → tokens of all channels concatenated along the sequence → common encoder
(models/encoder.py: CLS, pre-LN transformer, RoPE on window centres in bp) → logits.

No channel (scale) embedding: each channel has its own embedding MLP, whose last bias already plays that role. The
windows of all channels share one coordinate system (centres in bp), so the PE relates any two windows by their
distance in bp, whatever their channel.
"""
import torch
import torch.nn as nn

from . import encoder
from .slkt import SLKTFrontend

INPUT = "slkt"


class Transformer(nn.Module):
    def __init__(self, chans, n_classes, de=128, layers=2, heads=4, ffn_mult=4, pe="rope", pe_args=None):
        super().__init__()
        self.frontend = SLKTFrontend(chans, de)
        self.encoder = encoder.Encoder(n_classes, de, layers, heads, ffn_mult, pe, pe_args)

    def forward(self, b):
        x = torch.cat(self.frontend(b["feats"], b["attn_mask"]), 1)                       # (B, S_total, de)
        pos = torch.cat(b["pos_bp"], 1)
        valid = torch.cat([m[:, 0] for m in b["attn_mask"]], 1)
        return self.encoder(x, pos, valid)


def build(chans, n_classes, a, feats):
    return Transformer(chans, n_classes, a.de, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args)


def tag(a):
    return encoder.tag(a)
