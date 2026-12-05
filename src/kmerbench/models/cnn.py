"""cnn: convolutional stem on one-hot sequence → tokens every 2^pool_stages bp → common encoder (models/encoder.py:
CLS, pre-LN transformer, RoPE on token centres in bp) → logits. The CNN + PE baseline of docs/workflow.md.

Two stems (--cnn-block), both with pool_stages stages, each halving the length:
- simple (default): Conv1d(4 → width, conv_kernel) → GELU, then per stage stage_blocks × [Conv1d(width → width, 5) →
  LayerNorm over channels → GELU] → MaxPool ×2. Constant width.
- ntv3: the stem of Nucleotide Transformer v3 (ConvTowerBlock): Conv1d(4 → c0, conv_kernel) → GELU, then per stage
  stage_blocks × [LayerNorm → Conv1d(5) → GELU, then a residual LayerNorm → Conv1d(1) → GELU] → AvgPool ×2. Channels
  grow linearly from c0 = width / 4 to width over the stages (the length shrinks, the channels grow); only the first
  block of a stage changes the channel count.
width (--cnn-width, default de) ≠ de: a linear projection width → de before the encoder.

No BatchNorm (docs/param_optim_protocol.md: statistics would depend on the micro-batch). Bases other than A/C/G/T are
zero vectors (kept in place, unlike SLKT, which drops them). After every layer the activations past the end of the
sequence are set to zero and pooling ignores them (max: -inf there; average: over the valid positions only), so a
sequence gives the same tokens whatever the batch padding; a token is valid if its bin holds at least one base of the
sequence. Token position: bin centre in bp.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from . import encoder

INPUT = "onehot"
ALPHABET = "ACGT"
BLOCKS = ("simple", "ntv3")
_LUT = np.full(256, -1, dtype=np.int8)
_LUT[[ord(c) for c in ALPHABET]] = np.arange(4)


def encode(seqs, device="cpu") -> dict:
    # sequences → {"ids": (N, L_max) int8, base index or -1 (non-ACGT and padding), "length": (N,)}
    L = max(len(s) for s in seqs)
    ids = np.full((len(seqs), L), -1, dtype=np.int8)
    for i, s in enumerate(seqs):
        ids[i, :len(s)] = _LUT[np.frombuffer(s.upper().encode("latin-1"), np.uint8)]
    return {"ids": torch.from_numpy(ids).to(device), "length": torch.tensor([len(s) for s in seqs], device=device)}


def get_batch(data: dict, idx, device) -> dict:
    n = data["length"][idx]
    return {"ids": data["ids"][idx, :int(n.max())].to(device, non_blocking=True).long(), "length": n.to(device)}


class ChannelNorm(nn.Module):                         # LayerNorm over channels at every position of (B, C, L)
    def __init__(self, c):
        super().__init__()
        self.ln = nn.LayerNorm(c)

    def forward(self, x):
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


class SimpleBlock(nn.Module):                         # conv 5 → LayerNorm → GELU
    def __init__(self, c_in, c_out):
        super().__init__()
        self.conv, self.norm = nn.Conv1d(c_in, c_out, 5, padding=2), ChannelNorm(c_out)

    def forward(self, x, m):
        return F.gelu(self.norm(self.conv(x))) * m


class NTv3Block(nn.Module):                           # LN → conv 5 → GELU, then x + GELU(conv 1(LN(x)))
    def __init__(self, c_in, c_out):
        super().__init__()
        self.n1, self.conv = ChannelNorm(c_in), nn.Conv1d(c_in, c_out, 5, padding=2)
        self.n2, self.pw = ChannelNorm(c_out), nn.Conv1d(c_out, c_out, 1)

    def forward(self, x, m):
        x = F.gelu(self.conv(self.n1(x))) * m
        return (x + F.gelu(self.pw(self.n2(x)))) * m


def ntv3_channels(width, stages):
    # c0 = width / 4 → width, linearly over the stages (NTv3: linspace(conv_init_embed_dim, embed_dim)), multiples of 8
    return [max(8, int(round(c / 8)) * 8) for c in np.linspace(width // 4, width, stages + 1)]


class CNN(nn.Module):
    def __init__(self, n_classes, de=128, conv_kernel=15, pool_stages=3, layers=2, heads=4, ffn_mult=4, pe="rope",
                 pe_args=None, block="simple", width=None, stage_blocks=1):
        super().__init__()
        assert block in BLOCKS, f"--cnn-block must be one of {BLOCKS}"
        width = width or de
        if block == "simple":
            ch, Block, self.pool = [width] * (pool_stages + 1), SimpleBlock, "max"
        else:
            ch, Block, self.pool = ntv3_channels(width, pool_stages), NTv3Block, "avg"
        self.first = nn.Conv1d(4, ch[0], conv_kernel, padding=conv_kernel // 2)
        self.stages = nn.ModuleList([nn.ModuleList([Block(ch[i] if j == 0 else ch[i + 1], ch[i + 1])
                                                    for j in range(stage_blocks)]) for i in range(pool_stages)])
        self.proj = nn.Linear(width, de) if width != de else nn.Identity()
        self.factor = 2 ** pool_stages
        self.encoder = encoder.Encoder(n_classes, de, layers, heads, ffn_mult, pe, pe_args)

    def downsample(self, x, m):
        # pool ×2 over the valid positions only → (x, m); positions past the end are 0 again afterwards
        if self.pool == "max":                        # GELU can be negative: -inf past the end, so it never wins
            x = F.max_pool1d(x.masked_fill(m == 0, float("-inf")), 2, ceil_mode=True)
            m = F.max_pool1d(m, 2, ceil_mode=True)
        else:                                         # mean of the valid positions of the bin
            n = F.avg_pool1d(m, 2, ceil_mode=True)
            x = F.avg_pool1d(x * m, 2, ceil_mode=True) / n.clamp(min=1e-6)
            m = (n > 0).float()
        return x.masked_fill(m == 0, 0.0), m

    def tokens(self, b):
        ids, n = b["ids"], b["length"]
        x = F.one_hot(ids.clamp(min=0), 4).float() * (ids >= 0)[..., None]                   # (B, L, 4)
        x = x.transpose(1, 2)
        m = (torch.arange(ids.shape[1], device=ids.device)[None] < n[:, None]).float()[:, None]   # (B, 1, L)
        x = F.gelu(self.first(x)) * m
        for stage in self.stages:
            for blk in stage:
                x = blk(x, m)
            x, m = self.downsample(x, m)
        T = x.shape[2]
        pos = (torch.arange(T, device=x.device) * self.factor + self.factor / 2).float().expand(len(x), -1)
        return self.proj(x.transpose(1, 2)), pos, m[:, 0] > 0

    def forward(self, b):
        return self.encoder(*self.tokens(b))


def build(chans, n_classes, a, feats):
    m = CNN(n_classes, a.de, a.conv_kernel, a.pool_stages, a.layers, a.heads, a.ffn_mult, a.pe, a.pe_args,
            a.cnn_block, a.cnn_width, a.stage_blocks)
    if getattr(a, "pool", "cls") != "cls":
        m.encoder.set_pool(a.pool)
    return m


def tag(a):
    # defaults (simple block, width de, 1 block per stage) leave the folder name of the first CNN run unchanged
    extra = ("" if a.cnn_block == "simple" else f"_{a.cnn_block}") \
        + ("" if a.cnn_width in (None, a.de) else f"_width{a.cnn_width}") \
        + ("" if a.stage_blocks == 1 else f"_x{a.stage_blocks}blocks")
    extra += "" if getattr(a, "pool", "cls") == "cls" else f"_read-{a.pool}"
    return f"_conv{a.conv_kernel}_pool{2 ** a.pool_stages}{extra}" + encoder.tag(a)
