import torch
import torch.nn as nn

from . import register
from .base import PE, zero_cls


@register("fire")
class FIRE(PE):
    """Li et al. 2023: bias = MLP(psi(x) / psi(L)), psi(x) = log(c|x| + 1), c and the threshold L learned (init 0.1, 512),
    MLP 1-32-1 with ReLU. Bidirectional: the input is signed, sign(x) psi(|x|)/psi(L), x = pos_k - pos_q.
    Simplification: the normaliser is psi(L), not psi(max(L, i)): the same whenever positions <= L (512 >= 376 tokens in
    index mode; in bp mode set L above the longest sequence) and exactly shift invariant. Follows --pos-unit; in bp mode
    the (B, T, T, 32) hidden layer is large, use index. Zero CLS bias (default): inert with one layer + CLS pooling."""

    def __init__(self, de, dk, hidden=32, c=0.1, L=512.0, cls_bias=False):
        super().__init__(de, dk)
        self.cls_bias = cls_bias
        self.c, self.L = nn.Parameter(torch.tensor(float(c))), nn.Parameter(torch.tensor(float(L)))
        self.mlp = nn.Sequential(nn.Linear(1, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def bias(self, pos, n_cls=0):
        x = pos.float()[..., None, :] - pos.float()[..., :, None]
        psi = lambda v: torch.log(self.c.abs() * v + 1)
        b = self.mlp((torch.sign(x) * psi(x.abs()) / psi(self.L.abs()))[..., None]).squeeze(-1)
        return b if self.cls_bias else zero_cls(b, pos, n_cls)
