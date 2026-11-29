import math

import torch
import torch.nn as nn

from . import register
from .base import PE, not_cls


@register("helix")
class Helix(PE):
    """HelixPR-style periodic phase (Shi et al. 2026): [sin, cos](2 pi pos_bp / period), period 10 bp, linearly projected
    (2 -> de, no bias) and added to the window embeddings; CLS gets nothing. Always bp positions (window centres)."""
    unit = "bp"

    def __init__(self, de, dk, period=10.0):
        super().__init__(de, dk)
        self.period = float(period)
        self.proj = nn.Linear(2, de, bias=False)

    def add(self, x, pos, n_cls=0, valid=None):
        ang = 2 * math.pi * pos.float() / self.period
        return x + self.proj(torch.stack([ang.sin(), ang.cos()], -1)) * not_cls(pos, n_cls)[:, None]


@register("helix_random")
class HelixRandom(Helix):
    """Control of `helix`: same feature and projection, but a fixed random period drawn once from U(low, high) with a
    seeded generator (default seed 0) and redrawn until it is at least 1 bp away from 10 bp. Same value in every channel
    and every run of that seed; it is stored in .period."""

    def __init__(self, de, dk, seed=0, low=6.0, high=14.0):
        g = torch.Generator().manual_seed(seed)
        while True:
            period = low + (high - low) * torch.rand(1, generator=g).item()
            if abs(period - 10.0) >= 1.0:
                break
        super().__init__(de, dk, period)
