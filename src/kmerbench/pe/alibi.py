from . import register
from .base import PE, not_cls


@register("alibi")
class ALiBi(PE):
    """Press et al. 2022: logit bias -slope * |pos_q - pos_k| (symmetric, the encoder is bidirectional).
    The model has one head, so the slope is Press's geometric sequence for n = 1 head: 2^(-8/1) = 1/256, nearly flat
    for the 10-20 windows of most datasets. `slope` overrides it (units: per index, or per bp in bp mode)."""

    def __init__(self, de, dk, slope=2.0 ** -8):
        super().__init__(de, dk)
        self.slope = slope

    def bias(self, pos, n_cls=0):
        b = -self.slope * (pos[..., None, :] - pos[..., :, None]).abs()               # (T, T) or (B, T, T)
        m = not_cls(pos, n_cls)
        return b * (m[:, None] & m[None, :])
