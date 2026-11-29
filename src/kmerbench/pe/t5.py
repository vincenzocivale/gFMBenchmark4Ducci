import math

import torch
import torch.nn as nn

from . import register
from .base import PE, zero_cls


@register("t5")
class T5(PE):
    """Raffel et al. 2020: learned scalar bias per bucket of the relative position (key - query), bidirectional:
    half of the buckets per sign, the first half exact, the rest logarithmic up to max_distance (windows in index mode,
    bp in bp mode: set max_distance accordingly). One head, so one scalar per bucket; zero init (= NoPE at the start).
    Zero CLS bias (default) with CLS pooling: the table gets no gradient, identical to `none` (see alibi); cls_bias=True
    treats the CLS as a token at position 0, so its row learns a bucketed function of the window position."""

    def __init__(self, de, dk, num_buckets=32, max_distance=128, cls_bias=False):
        super().__init__(de, dk)
        self.nb, self.max_distance, self.cls_bias = num_buckets, max_distance, cls_bias
        self.table = nn.Embedding(num_buckets, 1)
        nn.init.zeros_(self.table.weight)

    def bucket(self, rel):
        n = self.nb // 2
        out = (rel > 0).long() * n
        rel = rel.abs()
        exact = n // 2
        large = exact + (torch.log(rel.clamp(min=1).float() / exact) / math.log(self.max_distance / exact)
                         * (n - exact)).long()
        return out + torch.where(rel < exact, rel.long(), large.clamp(max=n - 1))

    def bias(self, pos, n_cls=0):
        b = self.table(self.bucket(pos[..., None, :] - pos[..., :, None])).squeeze(-1)  # (T, T) or (B, T, T)
        return b if self.cls_bias else zero_cls(b, pos, n_cls)
