import torch.nn as nn

from . import register
from .base import PE


@register("cpe")
class CPE(PE):
    """Conditional PE (CPVT, Chu et al. 2021) in 1D: x + depthwise Conv1d(kernel 3, zero padding) over the window
    embeddings, before attention. The CLS is not convolved and gets nothing; padding windows are zeroed first, so the last
    real window sees zero padding. Translation-equivariant: position only enters through the sequence ends."""

    def __init__(self, de, dk, kernel=3):
        super().__init__(de, dk)
        self.conv = nn.Conv1d(de, de, kernel, padding=kernel // 2, groups=de)

    def add(self, x, pos, n_cls=0, valid=None):
        w = x[:, n_cls:]
        if valid is not None:
            w = w * valid[:, n_cls:, None]
        return x + nn.functional.pad(self.conv(w.transpose(1, 2)).transpose(1, 2), (0, 0, n_cls, 0))
