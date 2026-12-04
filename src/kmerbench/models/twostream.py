"""twostream: composition stream + arrangement stream in one common encoder (docs: direction-proposal.md).
- composition: SLKT front-end tokens, built as in models/transformer.py (channels concatenated along the sequence,
  window centres in bp, window validity masks). Sees only k-mer counts per window; non-ACGT bases are dropped, so its
  positions are in the coordinates of the sequence with those bases removed.
- arrangement: the CNN stem tokens (models/cnn.py: CNN.tokens), one per 2^pool_stages bp, position = bin centre in bp.
  Non-ACGT bases stay in place (zero vectors), so these positions are in the original coordinates.
Each stream has its own positions (they differ only when the sequence has non-ACGT bases). A learned stream embedding
is added to the tokens of each stream, the two token sets are concatenated along the sequence and go through one
Encoder (CLS, RoPE in bp, linear head). INPUT = "both": the batch is {"slkt": SLKT batch, "onehot": CNN batch}.
"""
import torch
import torch.nn as nn

from . import encoder
from .cnn import CNN
from .slkt import SLKTFrontend

INPUT = "both"


class TwoStream(nn.Module):
    def __init__(self, chans, n_classes, de=128, conv_kernel=15, pool_stages=3, layers=2, heads=4, ffn_mult=4,
                 pe="rope", pe_args=None, block="simple", width=None, stage_blocks=1):
        super().__init__()
        self.frontend = SLKTFrontend(chans, de)
        self.stem = CNN(n_classes, de, conv_kernel, pool_stages, layers, heads, ffn_mult, pe, pe_args, block, width,
                        stage_blocks)
        del self.stem.encoder                                   # only its tokens are used; one shared encoder below
        self.stream = nn.Parameter(torch.randn(2, de) * 0.02)   # composition, arrangement
        self.encoder = encoder.Encoder(n_classes, de, layers, heads, ffn_mult, pe, pe_args)

    def forward(self, b):
        s, o = b["slkt"], b["onehot"]
        xc = torch.cat(self.frontend(s["feats"], s["attn_mask"]), 1)
        pc = torch.cat(s["pos_bp"], 1)
        vc = torch.cat([m[:, 0] for m in s["attn_mask"]], 1)
        xa, pa, va = self.stem.tokens(o)
        return self.encoder(torch.cat([xc + self.stream[0], xa + self.stream[1]], 1), torch.cat([pc, pa], 1),
                            torch.cat([vc, va], 1))


def build(chans, n_classes, a, feats):
    return TwoStream(chans, n_classes, a.de, a.conv_kernel, a.pool_stages, a.layers, a.heads, a.ffn_mult, a.pe,
                     a.pe_args, a.cnn_block, a.cnn_width, a.stage_blocks)


def tag(a):
    from . import cnn
    return cnn.tag(a)                                           # CNN options, then the encoder options
