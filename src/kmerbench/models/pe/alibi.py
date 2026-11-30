from . import register
from .base import PE, zero_cls


@register("alibi")
class ALiBi(PE):
    """Press et al. 2022 in the symmetric bidirectional form of DNABERT-2: logit bias -slope * |pos_q - pos_k| (symmetric, the encoder is bidirectional).
    Per-head slopes are Press's geometric sequence 2^(-8h/H); the model has one head (H = 1), so the single slope: 2^(-8/1) = 1/256, nearly flat
    for the 10-20 windows of most datasets. `slope` overrides it (units: per index, or per bp in bp mode).
    With zero CLS bias (default) and CLS pooling the bias never reaches the output of a one-layer model (only the CLS row is
    read): identical to `none`. cls_bias=True treats the CLS as a token at position 0: its row biases towards low positions."""

    def __init__(self, de, dk, slope=2.0 ** -8, cls_bias=False):
        super().__init__(de, dk)
        self.slope, self.cls_bias = slope, cls_bias

    def bias(self, pos, n_cls=0):
        b = -self.slope * (pos[..., None, :] - pos[..., :, None]).abs()               # (T, T) or (B, T, T)
        return b if self.cls_bias else zero_cls(b, pos, n_cls)
