import math

import torch
import torch.nn as nn

from . import register
from .base import PE, zero_cls


class _BasisBias(torch.autograd.Function):
    # out = sum_i w_i * feat_i(x) without keeping the (.., T, T, n_feat) features: recomputed one by one in backward
    @staticmethod
    def forward(ctx, x, w, feat):
        ctx.feat = feat
        ctx.save_for_backward(x, w)
        return sum(w[i] * feat(x, i) for i in range(len(w)))

    @staticmethod
    def backward(ctx, g):
        x, w = ctx.saved_tensors
        return None, torch.stack([(g * ctx.feat(x, i)).sum() for i in range(len(w))]), None


@register("enformer")
class Enformer(PE):
    """Enformer/Borzoi-style relative basis bias (Avsec et al. 2021): features of the distance x = pos_k - pos_q in bp
    (window centres): n_basis exponential decays (half-lives geometric from 8 bp to max_dist/2) and n_basis central masks
    (1 if |x| < width, widths geometric from 8 bp to max_dist), each symmetric f(|x|) and signed sign(x) f(|x|), i.e.
    4 * n_basis features, mapped by a learned linear layer to one scalar bias (one head), zero init (NoPE at the start).
    Always uses bp positions (--pos-unit is ignored). Zero CLS bias (default): inert with one layer + CLS pooling, see alibi."""
    unit = "bp"

    def __init__(self, de, dk, n_basis=8, max_dist=4096.0, cls_bias=False):
        super().__init__(de, dk)
        self.n, self.cls_bias = n_basis, cls_bias
        self.register_buffer("half_life", torch.logspace(math.log10(8), math.log10(max_dist / 2), n_basis), persistent=False)
        self.register_buffer("width", torch.logspace(math.log10(8), math.log10(max_dist), n_basis), persistent=False)
        self.w = nn.Parameter(torch.zeros(4 * n_basis))

    def _feat(self, x, i):
        j = i % (2 * self.n)                                    # first 2n: symmetric, last 2n: signed
        a = x.abs()
        f = (torch.exp(-math.log(2) * a / self.half_life[j]) if j < self.n else (a < self.width[j - self.n]).to(x.dtype))
        return f if i < 2 * self.n else torch.sign(x) * f

    def bias(self, pos, n_cls=0):
        pos = pos.float()
        b = _BasisBias.apply(pos[..., None, :] - pos[..., :, None], self.w, self._feat)   # (T, T) or (B, T, T)
        return b if self.cls_bias else zero_cls(b, pos, n_cls)
