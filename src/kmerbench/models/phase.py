"""phase: the nested SLKT (models/nested.py, unchanged) + the base-level information of each region ("phase", what the
k-mer frequencies lose: order and exact position of the bases inside a window), read by cross-attention:

  for region r (bp [s r, s r + win) of the coarse channel, e.g. [128 r, 128 r + 256) for w256 o0.5):
    queries: the one-hot of the region cut in patches of --phase-patch bp (32 patches of 8 bp), each patch flattened
             (8 x 4) → Linear → dq (--phase-dim), + a learned embedding of the patch index;
    keys / values: the region's SLKT token (aggregated as in nested) → LayerNorm → Linear → m x dq (--phase-keys m) each;
    out_j = q_j + W_o Attn(W_q LN(q_j), k, v)        (4 heads), j = 1 ... patches;
    token_r = token_r + Linear(concat(out_1 ... out_patches))   (patches in order: their position is kept)
  then the encoder (global token at position 0, RoPE on region centres) as in nested.

The one-hot window of region r is cut from the sequence itself (bases past the end are zero vectors), and the number of
regions also covers every base. Non-ACGT bases are zero vectors here and are dropped by SLKT, so with N in a sequence
the two coordinate systems in bp shift (as for the models alone).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import encoder, nested

INPUT = "both"


class Phase(nn.Module):
    def __init__(self, chans, n_classes, de=128, p=32, layers=2, heads=4, ffn_mult=4, pe="rope", pe_args=None,
                 patch=8, dq=32, m=8, phase_heads=4):
        super().__init__()
        self.nested = nested.Nested(chans, n_classes, de, p, layers, heads, ffn_mult, pe, pe_args)
        self.frontend = self.nested.frontend                  # train.py sets the standardizer on model.frontend
        self.encoder = self.nested.encoder
        c = chans[self.nested.ci]
        assert c.win % patch == 0, f"phase: coarse window {c.win} not a multiple of the patch {patch}"
        self.win, self.step, self.patch, self.np = c.win, c.step, patch, c.win // patch
        self.dq, self.m, self.h = dq, m, phase_heads
        assert dq % phase_heads == 0
        self.patch_emb = nn.Linear(4 * patch, dq)
        self.patch_pos = nn.Parameter(torch.randn(self.np, dq) * 0.02)
        self.nq, self.nkv = nn.LayerNorm(dq), nn.LayerNorm(de)
        self.q, self.out = nn.Linear(dq, dq), nn.Linear(dq, dq)
        self.k, self.v = nn.Linear(de, m * dq), nn.Linear(de, m * dq)
        self.read = nn.Linear(self.np * dq, de)

    def onehot_regions(self, b, R):
        # one-hot (B, L) ids → (B, R, patches, 4 * patch): region r = bp [step r, step r + win), patches in order
        ids = b["ids"]
        x = F.one_hot(ids.clamp(min=0), 4).float() * (ids >= 0)[..., None]          # (B, L, 4), past the end → 0
        x = F.pad(x, (0, 0, 0, max(0, (R - 1) * self.step + self.win - x.shape[1])))
        x = x.unfold(1, self.win, self.step)[:, :R]                                 # (B, R, 4, win)
        return x.permute(0, 1, 3, 2).reshape(len(ids), R, self.np, self.patch * 4)

    def regions(self, b):
        n = b["length"]
        nr_oh = torch.div((n - self.win).clamp(min=0) + self.step - 1, self.step, rounding_mode="floor") + 1
        tok, pos, valid, emb = self.nested.regions(b, nr_oh)
        B, R, de = tok.shape
        oh = self.onehot_regions(b, R)
        q = self.patch_emb(oh) + self.patch_pos                                      # (B, R, P, dq)
        kv = self.nkv(tok)
        k = self.k(kv).view(B * R, self.m, self.h, -1).transpose(1, 2)               # (BR, H, m, dh)
        v = self.v(kv).view(B * R, self.m, self.h, -1).transpose(1, 2)
        qq = self.q(self.nq(q)).view(B * R, self.np, self.h, -1).transpose(1, 2)     # (BR, H, P, dh)
        a = F.scaled_dot_product_attention(qq, k, v).transpose(1, 2).reshape(B, R, self.np, self.dq)
        out = q + self.out(a)
        tok = tok + self.read(out.reshape(B, R, -1))
        return tok, pos, valid, emb, oh

    def forward(self, b):
        tok, pos, valid, emb, _ = self.regions(b)
        if self.nested.gi is not None:                                               # global token at position 0
            tok = torch.cat([emb[self.nested.gi][:, :1], tok], 1)
            pos = torch.cat([torch.zeros_like(pos[:, :1]), pos], 1)
            valid = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        return self.encoder(tok, pos, valid)


def build(chans, n_classes, a, feats):
    return Phase(chans, n_classes, a.de, a.fine_dim, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args,
                 a.phase_patch, a.phase_dim, a.phase_keys)


def tag(a):
    return f"_p{a.fine_dim}_phase{a.phase_patch}bp-d{a.phase_dim}-k{a.phase_keys}" + encoder.tag(a)
