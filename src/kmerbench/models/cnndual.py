"""cnndual: two copies of the cnn model side by side, `pre` (loaded from a pretrained checkpoint with --init-from) and
`fresh` (random initialisation); the head reads both pooled representations, concatenated. The fresh copy keeps what
a randomly initialised network learns easily (exact position, e.g. splice sites); the pretrained copy brings what
pretraining learned. With --encoder-lr-mult, only `pre` gets the lower rate. --pool applies to both copies.
"""
import torch
import torch.nn as nn

from . import cnn

INPUT = "onehot"


class CNNDual(nn.Module):
    def __init__(self, n_classes, a):
        super().__init__()
        self.pre, self.fresh = cnn.build(None, n_classes, a, None), cnn.build(None, n_classes, a, None)
        width = self.pre.encoder.head.in_features
        del self.pre.encoder.head, self.fresh.encoder.head
        self.head = nn.Linear(2 * width, n_classes)

    def forward(self, b):
        z = [m.encoder.features(*m.tokens(b)) for m in (self.pre, self.fresh)]
        return self.head(torch.cat(z, 1))


def build(chans, n_classes, a, feats):
    return CNNDual(n_classes, a)


def tag(a):
    return cnn.tag(a)
