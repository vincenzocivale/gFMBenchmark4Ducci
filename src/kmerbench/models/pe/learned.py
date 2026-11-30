import torch.nn as nn

from . import register
from .base import PE, not_cls


@register("learned")
class Learned(PE):
    """One learned vector per token index (BERT-style), added to the window embeddings.
    max_positions 512 >= 376 tokens (3 kb, w16 overlap 0.5: 374 windows + CLS); a longer input raises."""
    supports_bp = False

    def __init__(self, de, dk, max_positions=512):
        super().__init__(de, dk)
        self.table = nn.Embedding(max_positions, de)
        nn.init.normal_(self.table.weight, std=0.02)

    def add(self, x, pos, n_cls=0, valid=None):
        idx = pos.long()
        if int(idx.max()) >= self.table.num_embeddings:
            raise ValueError(f"learned PE: position {int(idx.max())} >= max_positions {self.table.num_embeddings}")
        return x + self.table(idx) * not_cls(pos, n_cls)[:, None]
