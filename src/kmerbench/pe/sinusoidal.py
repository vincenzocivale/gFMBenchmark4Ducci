import torch

from . import register
from .base import PE, not_cls


@register("sinusoidal")
class Sinusoidal(PE):
    """Vaswani et al. 2017: [sin(pos w_i), cos(pos w_i)], w_i = base^(-2i/de), added to the window embeddings."""

    def __init__(self, de, dk, base=10000.0):
        super().__init__(de, dk)
        assert de % 2 == 0, "sinusoidal PE needs an even de"
        self.register_buffer("freq", base ** (-torch.arange(0, de, 2, dtype=torch.float32) / de), persistent=False)

    def add(self, x, pos, n_cls=0, valid=None):
        ang = pos.float()[..., None] * self.freq                                    # (T or B, T, de/2)
        pe = torch.cat([ang.sin(), ang.cos()], -1).to(x.dtype)
        return x + pe * not_cls(pos, n_cls)[:, None]
