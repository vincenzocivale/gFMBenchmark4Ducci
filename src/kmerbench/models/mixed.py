"""mixed: CNN stem on one-hot + SLKT front-end, fused before the common encoder (models/encoder.py: CLS, pre-LN
transformer, RoPE on positions in bp) → logits. Two variants, chosen by the SLKT channels (--wins):

- global only (wins 0): CNN tokens (one every 2^pool_stages bp, models/cnn.py) + the global k-mer token at position 0
  (like the CLS, not rotated by RoPE: it has no position) → encoder. The CNN + global k-mer baseline.
- fine + coarse window channels (+ global), e.g. w16 / w256 o0.5 (+ global): the nested regions of models/nested.py
  (token_r = e_coarse(r) + Agg1(fine windows of r)), combined with the CNN in one of two ways (--mix-fusion):
  * seq (default): all tokens in one sequence, [global (position 0) ; CNN tokens (bin centres) ; region tokens (region
    centres)], CNN stem of width --cnn-width projected to de as in models/cnn.py, plus a learned type embedding (CNN /
    SLKT) on the CNN and region tokens. The attention sees every CNN bin, so the path of the CNN alone is kept.
  * region: the CNN tokens of each region are fused into its token before the attention:
      token_r = token_r + Agg2([token_r ; cnn(s r) ; cnn(s r + 1) ; ... ; cnn(s r + n_cnn - 1)])
  s = coarse step / CNN bin, n_cnn = coarse window / CNN bin (16 and 32 for w256 o0.5 and tokens every 8 bp); the CNN
  tokens are concatenated in bin order, Agg2 = Linear → LayerNorm → GELU → Linear(de → de), shared by all regions.
  Regions: enough to
  cover every fine window and every CNN bin. The CNN tokens enter with width p (--fine-dim), like the fine windows:
  stem width --cnn-width (default p), linearly projected to p per bin if different (e.g. the ntv3 x8 stem of width 128
  → 32). The global token (if any) enters at position 0 as in nested.
  Order: channel fusion → CNN fusion → PE → attention.
  All aggregators keep the standard initialization (unlike nested alone, whose Agg1 starts at zero): a zero last layer
  in front of a branch blocks its gradient at the start while the other branch learns at full speed.

Per-branch learning rate (--kmer-lr-mult m, training_scripts/train.py): the k-mer branch (kmer_parameters) trains at
lr * m, the CNN, the type embedding, the CNN aggregator and the encoder at lr. With m < 1 the k-mer branch, which fits
small training sets within a few epochs, no longer leaves the CNN without a gradient signal (greedy learning).
SLKT drops non-ACGT bases and the CNN keeps them as zero vectors, so with N in a sequence the two coordinate systems
in bp shift by the number of dropped bases before a point (as for the models alone).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import cnn, encoder, nested
from .slkt import SLKTFrontend

INPUT = "both"
FUSIONS = ("seq", "region")


def mlp(n_in, de):
    # aggregator: Linear → LayerNorm → GELU → Linear (standard initialization)
    return nn.Sequential(nn.Linear(n_in, de), nn.LayerNorm(de), nn.GELU(), nn.Linear(de, de))


class Mixed(nn.Module):
    def __init__(self, chans, n_classes, de=128, p=32, cnn_block="ntv3", cnn_width=None, conv_kernel=15, pool_stages=3,
                 stage_blocks=1, layers=2, heads=4, ffn_mult=4, pe="rope", pe_args=None, fusion="seq"):
        super().__init__()
        assert fusion in FUSIONS, f"--mix-fusion must be one of {FUSIONS}"
        wins = [c.win for c in chans]
        self.local = any(w > 0 for w in wins)
        self.fusion = fusion if self.local else None
        if self.fusion == "seq":
            self.nested = nested.Nested(chans, n_classes, de, p, layers, heads, ffn_mult, pe, pe_args)
            del self.nested.encoder
            self.nested.agg[-1].reset_parameters()
            self.frontend = self.nested.frontend
            self.cnn = cnn.CNN(n_classes, de, conv_kernel, pool_stages, block=cnn_block, width=cnn_width,
                               stage_blocks=stage_blocks)
            self.type_emb = nn.Parameter(torch.randn(2, de) * 0.02)                   # CNN, SLKT
        elif self.local:
            self.nested = nested.Nested(chans, n_classes, de, p, layers, heads, ffn_mult, pe, pe_args)
            del self.nested.encoder
            self.nested.agg[-1].reset_parameters()            # standard init (nested alone starts it at zero)
            self.frontend = self.nested.frontend              # train.py sets the standardizer on model.frontend
            self.cnn = cnn.CNN(n_classes, p, conv_kernel, pool_stages, block=cnn_block, width=cnn_width or p,
                               stage_blocks=stage_blocks)                 # tokens of width p (projected if stem ≠ p)
            c, f = chans[self.nested.ci], self.cnn.factor
            assert c.step % f == 0 and c.win % f == 0, f"mixed: coarse window {c.win} / step {c.step} not on the CNN grid ({f} bp)"
            self.cs, self.n_cnn = c.step // f, c.win // f
            self.agg2 = mlp(de + self.n_cnn * p, de)
        else:
            assert wins == [0], "mixed: SLKT channels must be [global] or fine + coarse (+ global)"
            self.frontend = SLKTFrontend(chans, de)
            self.cnn = cnn.CNN(n_classes, de, conv_kernel, pool_stages, block=cnn_block, width=cnn_width,
                               stage_blocks=stage_blocks)
        del self.cnn.encoder                                  # only the stem (cnn.tokens) is used
        self.encoder = encoder.Encoder(n_classes, de, layers, heads, ffn_mult, pe, pe_args)

    def fused(self, b):
        # batch → tokens (B, T, de), positions in bp (B, T), valid (B, T), CNN tokens per region (B, R, n_cnn, p) or None
        x, _, xv = self.cnn.tokens(b)
        x = x * xv[..., None]                                                          # bins past the end → 0
        if not self.local:                                                             # CNN + global
            g = self.frontend(b["feats"], b["attn_mask"])[0][:, :1]
            pos = (torch.arange(x.shape[1], device=x.device) * self.cnn.factor + self.cnn.factor / 2).float()
            return (torch.cat([g, x], 1), torch.cat([torch.zeros(len(x), 1, device=x.device), pos.expand(len(x), -1)], 1),
                    torch.cat([torch.ones_like(xv[:, :1]), xv], 1), None)
        if self.fusion == "seq":                                                        # all tokens in one sequence
            tok, rpos, rvalid, emb = self.nested.regions(b)
            cpos = (torch.arange(x.shape[1], device=x.device) * self.cnn.factor + self.cnn.factor / 2).float()
            parts = [(x + self.type_emb[0], cpos.expand(len(x), -1), xv), (tok + self.type_emb[1], rpos, rvalid)]
            if self.nested.gi is not None:
                g = emb[self.nested.gi][:, :1]
                parts.insert(0, (g, torch.zeros(len(x), 1, device=x.device), torch.ones_like(xv[:, :1])))
            return (torch.cat([q[0] for q in parts], 1), torch.cat([q[1] for q in parts], 1),
                    torch.cat([q[2] for q in parts], 1), None)
        nb = xv.sum(1)                                                                 # CNN bins per row
        nr_cnn = torch.div((nb - self.n_cnn).clamp(min=0) + self.cs - 1, self.cs, rounding_mode="floor") + 1
        tok, pos, valid, emb = self.nested.regions(b, nr_cnn)
        B, R, _ = tok.shape
        x = F.pad(x, (0, 0, 0, max(0, (R - 1) * self.cs + self.n_cnn - x.shape[1])))
        xr = x.unfold(1, self.n_cnn, self.cs).permute(0, 1, 3, 2)[:, :R]               # (B, R, n_cnn, p), bin order kept
        tok = tok + self.agg2(torch.cat([tok, xr.reshape(B, R, -1)], -1))
        if self.nested.gi is not None:                                                 # global token at position 0
            tok = torch.cat([emb[self.nested.gi][:, :1], tok], 1)
            pos = torch.cat([torch.zeros_like(pos[:, :1]), pos], 1)
            valid = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        return tok, pos, valid, xr

    def kmer_parameters(self):
        # parameters of the k-mer branch (SLKT embeddings and the fine-window aggregator), for --kmer-lr-mult
        return list(self.frontend.parameters()) + (list(self.nested.agg.parameters()) if self.local else [])

    def forward(self, b):
        tok, pos, valid, _ = self.fused(b)
        return self.encoder(tok, pos, valid)


def build(chans, n_classes, a, feats):
    return Mixed(chans, n_classes, a.de, a.fine_dim, a.cnn_block, a.cnn_width, a.conv_kernel, a.pool_stages,
                 a.stage_blocks, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args, a.mix_fusion)


def tag(a):
    local = any(w > 0 for w in a.wins)
    w = a.cnn_width or (a.fine_dim if local and a.mix_fusion == "region" else None)
    return (f"_p{a.fine_dim}_{a.mix_fusion}" if local else "") + f"_conv{a.conv_kernel}_pool{2 ** a.pool_stages}_{a.cnn_block}" \
        + (f"_width{w}" if w else "") + ("" if a.stage_blocks == 1 else f"_x{a.stage_blocks}blocks") + encoder.tag(a) \
        + (f"_kmerlr{a.kmer_lr_mult:g}" if a.kmer_lr_mult != 1 else "")
