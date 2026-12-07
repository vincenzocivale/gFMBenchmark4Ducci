"""nested: SLKT front-end with the scales fused per region before attention, then the common encoder
(models/encoder.py: CLS, pre-LN transformer, RoPE on positions in bp) → logits. Round 2 of the SLKT search (channel
fusion), the alternative to transformer.py, which concatenates the tokens of all channels along the sequence.

Channels: one fine and one coarse window channel (e.g. w16 / k3 / overlap 0.5 and w256 / k4 / overlap 0.5), optionally a
global one (win 0). The coarse windows must lie on the fine grid: coarse step and (coarse win - fine win) multiples of
the fine step (w16 o0.5 → step 8, w256 o0.5 → step 128: m = 16 fine steps per region step, n_in = 31 fine windows per
region).

One token per region (coarse window):
  token_r = e_coarse(r) + Agg([e_fine(16r) ; e_fine(16r + 1) ; ... ; e_fine(16r + 30)])
- e_fine: the fine channel's embedding MLP with output width p (--fine-dim, default 32) instead of de;
- the n_in fine embeddings of the region are concatenated in window order, so the aggregator sees where each fine
  window lies inside the region (position inside the composition); Agg = Linear(n_in * p → de) → LayerNorm → GELU →
  Linear(de → de), shared by all regions, last layer initialized to zero (the model starts as coarse + global only);
- e_coarse: the coarse channel's embedding (width de), added as the base of the token.
Regions: enough to cover every fine window (a last coarse window extended to the sequence end can contain more fine
windows than n_in; the regions past the last coarse window reuse it as their base). Fine slots past the sequence end are
zero. Region position: centre in bp of the span of its fine windows.
The global token (if any) enters the encoder as a token at position 0, like the CLS (not rotated by RoPE: it has no
position), and attends to and is attended by every region.
"""
import torch
import torch.nn as nn

from . import encoder
from .slkt import SLKTFrontend

INPUT = "slkt"


def layout(chans):
    # (fine, coarse, global or None) channel indices, fine steps per region step m, fine windows per region n_in
    wins = [c.win for c in chans]
    g = [i for i, w in enumerate(wins) if w == 0]
    loc = sorted((i for i, w in enumerate(wins) if w > 0), key=lambda i: wins[i])
    assert len(loc) == 2 and len(g) <= 1, "nested: one fine and one coarse window channel, optionally a global one"
    fi, ci = loc
    f, c = chans[fi], chans[ci]
    assert c.step % f.step == 0 and (c.win - f.win) % f.step == 0, \
        f"nested: coarse step {c.step} and window {c.win} must lie on the fine grid (step {f.step}); use overlap 0.5"
    return fi, ci, (g[0] if g else None), c.step // f.step, (c.win - f.win) // f.step + 1


class Nested(nn.Module):
    def __init__(self, chans, n_classes, de=128, p=32, layers=2, heads=4, ffn_mult=4, pe="rope", pe_args=None):
        super().__init__()
        self.fi, self.ci, self.gi, self.m, self.n_in = layout(chans)
        self.fine_step = chans[self.fi].step
        self.frontend = SLKTFrontend(chans, de, out_dims=[p if i == self.fi else de for i in range(len(chans))])
        self.agg = nn.Sequential(nn.Linear(self.n_in * p, de), nn.LayerNorm(de), nn.GELU(), nn.Linear(de, de))
        nn.init.zeros_(self.agg[-1].weight)
        nn.init.zeros_(self.agg[-1].bias)
        self.encoder = encoder.Encoder(n_classes, de, layers, heads, ffn_mult, pe, pe_args)

    def regions(self, b, nr_min=None):
        # batch → region tokens (B, R, de), centres in bp (B, R), valid (B, R), and the per-channel embeddings;
        # nr_min (B,): at least this many regions per row (model mixed: enough to cover every CNN bin too)
        emb = self.frontend(b["feats"], b["attn_mask"])
        f = emb[self.fi] * b["attn_mask"][self.fi][:, 0, :, None]                 # padding fine windows → 0
        nf, nc = b["nslices"][self.fi], b["nslices"][self.ci]
        B, Sf, _ = f.shape
        nr = torch.div((nf - self.n_in).clamp(min=0) + self.m - 1, self.m, rounding_mode="floor") + 1
        if nr_min is not None:
            nr = torch.maximum(nr, nr_min.to(nr.dtype))
        R = int(nr.max())
        f = nn.functional.pad(f, (0, 0, 0, max(0, (R - 1) * self.m + self.n_in - Sf)))
        g = f.unfold(1, self.n_in, self.m).permute(0, 1, 3, 2)                  # (B, R, n_in, p), window order kept
        r = torch.arange(R, device=f.device)
        ci = torch.minimum(r[None], nc[:, None] - 1)
        c = emb[self.ci].gather(1, ci[..., None].expand(-1, -1, emb[self.ci].shape[-1]))
        tok = c + self.agg(g[:, :R].reshape(B, R, -1))
        # fine window j starts at j * step and ends at 2 * centre - start (the last one may extend to the sequence end)
        cf = b["pos_bp"][self.fi]
        first = (r * self.m)[None].expand(B, -1)
        last = torch.minimum(first + self.n_in, nf[:, None]) - 1
        first = torch.minimum(first, nf[:, None] - 1)
        end = 2 * cf.gather(1, last) - last * self.fine_step
        pos = (first * self.fine_step + end) / 2
        return tok, pos, r[None] < nr[:, None], emb

    def forward(self, b):
        tok, pos, valid, emb = self.regions(b)
        if self.gi is not None:                                                    # global token at position 0
            tok = torch.cat([emb[self.gi][:, :1], tok], 1)
            pos = torch.cat([torch.zeros_like(pos[:, :1]), pos], 1)
            valid = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        return self.encoder(tok, pos, valid)


def build(chans, n_classes, a, feats):
    return Nested(chans, n_classes, a.de, a.fine_dim, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args)


def tag(a):
    return f"_p{a.fine_dim}" + encoder.tag(a)
