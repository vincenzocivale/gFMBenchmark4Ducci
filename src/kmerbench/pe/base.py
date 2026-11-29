"""Interface of a positional encoding (PE) for the window tokens of a k-mer attention layer.

A PE belongs to one of three families, and a subclass overrides the hook(s) of its family only:
  absolute  add(x, pos, n_cls, valid)  x + f(pos) on the window embeddings (before the layer norm, so it enters the residual)
  rotary    rotate(q, k, pos)       rotates the queries and keys
  bias      bias(pos, n_cls)        additive attention logits (B or 1, T, T), query row x key column
`pos` is the position of every token of the sequence including the n_cls leading CLS tokens: (T,) or (B, T), float.
In index mode (default) it is the token index along the sequence (CLS = 0, first window = 1 with a CLS, else 0); in bp mode
it is 0 for the CLS and the window centre in bp for the windows (see features.window_centres).
CLS handling: absolute PEs add nothing to the CLS, bias PEs give the CLS row and column zero bias (option cls_bias=True: the CLS is an ordinary token at position 0), rotary PEs rotate the
CLS by its position 0, i.e. not at all.
"""
import torch
import torch.nn as nn


class PE(nn.Module):
    supports_bp = True        # False: needs integer window indices (learned table)
    unit = None               # "bp": always uses the window centres in bp, whatever --pos-unit says

    def __init__(self, de: int, dk: int):
        super().__init__()
        self.de, self.dk = de, dk

    def add(self, x, pos, n_cls=0, valid=None):
        # valid: (B, T) bool, False on padding windows (only PEs that mix neighbouring windows need it)
        return x

    def rotate(self, q, k, pos):
        return q, k

    def bias(self, pos, n_cls=0):
        return None


def not_cls(pos, n_cls):
    # (T,) bool, False on the leading CLS tokens
    return torch.arange(pos.shape[-1], device=pos.device) >= n_cls


def zero_cls(b, pos, n_cls):
    # zero the rows and columns of the n_cls leading CLS tokens of a bias (T, T) or (B, T, T)
    m = not_cls(pos, n_cls)
    return b * (m[:, None] & m[None, :])
