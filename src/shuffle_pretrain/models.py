"""Models of the shuffle-discrimination experiment: ids (B, L) with values 0..3 → one logit per cell (B, L / cell).

Discriminator: the CNN stem of the benchmark (tokens every 8 bp) + the common encoder; the token states go through a
linear head and are averaged inside each cell. It sees the whole window, so the cells around a cell are its context.
CellOnly: the same network run on every cell by itself (no context): what the inside of a cell gives a network.
MLM: the masked twin, same network and same windows without any shuffle: a fraction of the 8 bp tokens has its bases
hidden and the state of a hidden token predicts them. The comparison objective for the pretraining (docs/shuffle.md).
MLMBase: the usual masked objective at nucleotide resolution: single bases are hidden and predicted one by one. The
network is the same; a small U-shaped decoder (used only in pretraining) brings the token states back to one state per base.
DiscriminatorBase: the shuffle discriminator with the same decoder: one logit per base.
JointBase: both objectives at once (hidden bases predicted, shuffled stretches detected) on the same network and decoder.
Every pretrained model keeps the network in the attribute `net` (a kmerbench CNN: stem + encoder).
KmerLinear: the "longer words" control, a linear model on the counts of the j-mers (j = jmin..jmax) inside the cell and
nothing else. A shuffle that keeps k-mers changes the counts of longer words; whatever this model reaches needs no network.
KmerBag: the same words through a learned vector per word, a sum over the cell and an MLP (non-linear, still no positions).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from kmerbench.models import cnn


class Discriminator(nn.Module):
    def __init__(self, cell, de=128, layers=4, heads=4, ffn_mult=4, conv_kernel=15, pool_stages=3, pe="rope"):
        super().__init__()
        self.net = cnn.CNN(1, de, conv_kernel, pool_stages, layers, heads, ffn_mult, pe)
        assert cell % self.net.factor == 0, f"cell must be a multiple of {self.net.factor} bp (one token)"
        self.per_cell = cell // self.net.factor

    def token_states(self, ids):
        # → (B, 1 + T, de): CLS state, then one state per token of 2^pool_stages bp
        b = {"ids": ids, "length": torch.full((len(ids),), ids.shape[1], device=ids.device)}
        return self.net.encoder.states(*self.net.tokens(b))

    def forward(self, ids):
        z = self.net.encoder.head(self.token_states(ids)[:, 1:]).squeeze(-1)          # (B, T)
        return z.view(len(ids), -1, self.per_cell).mean(-1)


def jmer_codes(x, j):
    # x (..., cell) values 0..3 → (..., cell - j + 1): the index of the j-mer starting at every position inside the cell
    n = x.shape[-1] - j + 1
    code = torch.zeros_like(x[..., :n])
    for i in range(j):
        code = code * 4 + x[..., i:i + n]
    return code


class KmerLinear(nn.Module):
    def __init__(self, cell, jmin, jmax):
        super().__init__()
        self.cell, self.js = cell, list(range(jmin, jmax + 1))
        self.w = nn.ModuleList([nn.Embedding(4 ** j, 1) for j in self.js])
        for e in self.w:
            nn.init.zeros_(e.weight)
        self.b = nn.Parameter(torch.zeros(()))

    def forward(self, ids):
        x = ids.view(len(ids), -1, self.cell)                                          # (B, cells, cell)
        out = self.b.expand(x.shape[:2])
        for j, emb in zip(self.js, self.w):
            out = out + emb(jmer_codes(x, j)).squeeze(-1).sum(-1)                      # j-mers fully inside the cell
        return out


class KmerBag(nn.Module):
    # the non-linear "longer words" control: a learned vector per j-mer, summed over the cell (a bag: where the words
    # are, and in which order, is lost), then an MLP. Above KmerLinear = interactions between words; a network above
    # this one uses the arrangement of the words, not only which words are there.
    def __init__(self, cell, jmin, jmax, dim=64):
        super().__init__()
        self.cell, self.js = cell, list(range(jmin, jmax + 1))
        self.emb = nn.ModuleList([nn.Embedding(4 ** j, dim) for j in self.js])
        for e in self.emb:
            nn.init.normal_(e.weight, std=0.1)
        self.mlp = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, 1))

    def forward(self, ids):
        x = ids.view(len(ids), -1, self.cell)
        h = sum(emb(jmer_codes(x, j)).sum(-2) for j, emb in zip(self.js, self.emb))    # (B, cells, dim)
        return self.mlp(h).squeeze(-1)


class CellOnly(nn.Module):
    def __init__(self, cell, **kw):
        super().__init__()
        self.cell, self.d = cell, Discriminator(cell, **kw)

    def forward(self, ids):
        return self.d(ids.reshape(-1, self.cell)).view(len(ids), -1)


class MLM(nn.Module):
    def __init__(self, cell, de=128, **kw):
        super().__init__()
        self.net = Discriminator(cell, de=de, **kw).net
        self.span = self.net.factor                                  # bases per token
        self.mlm_head = nn.Linear(de, self.span * 4)

    def hide_shape(self, ids):
        return len(ids), ids.shape[1] // self.span                  # one decision per token

    def forward(self, ids, hide):
        # ids (B, L) values 0..3, hide (B, L / span) bool: tokens whose bases are hidden → logits (B, T, span, 4)
        x = ids.masked_fill(hide.repeat_interleave(self.span, 1), -1)            # -1 = zero vector, as N
        b = {"ids": x, "length": torch.full((len(ids),), ids.shape[1], device=ids.device)}
        h = self.net.encoder.states(*self.net.tokens(b))[:, 1:]
        return self.mlm_head(h).view(len(ids), -1, self.span, 4)

    def masked_loss(self, ids, hide):
        # → cross-entropy and accuracy on the hidden bases
        logits = self(ids, hide)[hide].float().reshape(-1, 4)
        target = ids.view(len(ids), -1, self.span)[hide].reshape(-1)
        return F.cross_entropy(logits, target), (logits.argmax(-1) == target).float().mean()


def add_decoder(model, de):
    # the U-shaped decoder: one convolution per stage of the stem, merging the upsampled states with the stem's feature map
    stages = len(model.net.stages)
    model.up = nn.ModuleList([nn.Conv1d(2 * de, de, 5, padding=2) for _ in range(stages)])
    model.up_norm = nn.ModuleList([cnn.ChannelNorm(de) for _ in range(stages)])


def base_states(model, ids):
    # model with .net (kmerbench CNN, simple blocks of width de), .up, .up_norm; ids (B, L) values 0..3, or -1 for a zero
    # vector (hidden base); L a multiple of the token size, no padding → one state per base (B, L, de).
    # The stem is run step by step to keep its feature maps at every resolution (the skips); the token states of the
    # encoder are upsampled and merged with them, back to one state per base.
    net = model.net
    x = (F.one_hot(ids.clamp(min=0), 4).float() * (ids >= 0)[..., None]).transpose(1, 2)        # (B, 4, L)
    m = torch.ones(len(ids), 1, ids.shape[1], device=ids.device)
    x = F.gelu(net.first(x)) * m
    skips = []
    for stage in net.stages:
        for blk in stage:
            x = blk(x, m)
        skips.append(x)
        x, m = net.downsample(x, m)
    pos = (torch.arange(x.shape[2], device=x.device) * net.factor + net.factor / 2).float().expand(len(x), -1)
    y = net.encoder.states(net.proj(x.transpose(1, 2)), pos, m[:, 0] > 0)[:, 1:].transpose(1, 2)   # (B, de, T)
    for conv, norm, skip in zip(model.up, model.up_norm, reversed(skips)):
        y = F.interpolate(y, size=skip.shape[2], mode="nearest")
        y = F.gelu(norm(conv(torch.cat([y, skip], 1))))
    return y.transpose(1, 2)


class MLMBase(nn.Module):
    # hide (B, L): single bases. A hidden base is a zero vector at the input, so a skip at its position only carries
    # what the convolutions read from its neighbours.
    def __init__(self, cell, de=128, **kw):
        super().__init__()
        self.net = Discriminator(cell, de=de, **kw).net
        add_decoder(self, de)
        self.base_head = nn.Linear(de, 4)

    def hide_shape(self, ids):
        return tuple(ids.shape)                                      # one decision per base

    def forward(self, ids, hide):
        return self.base_head(base_states(self, ids.masked_fill(hide, -1)))          # logits (B, L, 4)

    def masked_loss(self, ids, hide):
        logits, target = self(ids, hide)[hide].float(), ids[hide]
        return F.cross_entropy(logits, target), (logits.argmax(-1) == target).float().mean()


class DiscriminatorBase(nn.Module):
    # the shuffle discriminator at nucleotide resolution: the same network, the U-shaped decoder, one logit per base
    # (B, L): is this base inside a shuffled stretch? With cells, every base of a cell has the cell's label and the cell's
    # logit is the mean of its bases; with free segments (Windows(segments=...)) the labels are per base.
    def __init__(self, cell, de=128, **kw):
        super().__init__()
        self.net = Discriminator(cell, de=de, **kw).net
        add_decoder(self, de)
        self.base_head = nn.Linear(de, 1)

    def forward(self, ids):
        return self.base_head(base_states(self, ids)).squeeze(-1)


class JointBase(nn.Module):
    # the two objectives summed on the same network and decoder: some single bases are hidden, some stretches are
    # shuffled; one head says per base whether it lies in a shuffled stretch (base_head, as DiscriminatorBase), the other
    # predicts the hidden bases (mlm_head). The masked loss is taken on the real stretches only (train.py).
    def __init__(self, cell, de=128, **kw):
        super().__init__()
        self.net = Discriminator(cell, de=de, **kw).net
        add_decoder(self, de)
        self.base_head = nn.Linear(de, 1)
        self.mlm_head = nn.Linear(de, 4)

    def forward(self, ids, hide=None):
        # → detection logits (B, L), base logits (B, L, 4)
        h = base_states(self, ids if hide is None else ids.masked_fill(hide, -1))
        return self.base_head(h).squeeze(-1), self.mlm_head(h)
