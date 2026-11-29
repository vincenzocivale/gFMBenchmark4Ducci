from . import register
from .base import PE


@register("none")
class NoPE(PE):
    """No positional information: window attention is permutation-equivariant."""
