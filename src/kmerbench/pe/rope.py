import torch

from . import register
from .base import PE


def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0) -> torch.Tensor:
    # x: (B, T, d) queries or keys, pos: (T,) or (B, T) → same shape (rotate-half RoPE, Su et al. 2021)
    d = x.shape[-1]
    assert d % 2 == 0, "RoPE needs an even dimension"
    inv_freq = base ** (-torch.arange(0, d, 2, device=x.device, dtype=torch.float32) / d)    # (d/2,)
    ang = pos.float()[..., None] * inv_freq                                                   # (T or B, T, d/2)
    ang = torch.cat([ang, ang], -1)
    cos, sin = ang.cos().to(x.dtype), ang.sin().to(x.dtype)                                  # (T or B, T, d)
    x1, x2 = x[..., :d // 2], x[..., d // 2:]
    return x * cos + torch.cat([-x2, x1], -1) * sin


@register("rope")
class RoPE(PE):
    """Rotary PE on q and k. The CLS sits at position 0 and is not rotated, so its scores see the absolute window
    position and window-window scores the relative one. Same numbers as the original kmer_attention.rope."""

    def __init__(self, de, dk, base=10000.0):
        super().__init__(de, dk)
        self.base = base

    def rotate(self, q, k, pos):
        return rope(q, pos, self.base), rope(k, pos, self.base)
