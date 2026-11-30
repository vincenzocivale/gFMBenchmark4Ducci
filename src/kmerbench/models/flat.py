"""flat: SLKT front-end, then per channel the window tokens are flattened in order (LayerNorm, padding windows zeroed)
and projected to de by one Linear; the channel vectors are concatenated into a linear head. No attention: the window
position is the slot in the flattened vector. Same model as the earlier R2 run (encoder flat, concat fusion)."""
import torch
import torch.nn as nn

from .slkt import SLKTFrontend

INPUT = "slkt"


class Flat(nn.Module):
    def __init__(self, chans, n_classes, de, s_max: list[int]):
        super().__init__()
        self.frontend = SLKTFrontend(chans, de)
        self.s_max = s_max
        self.norm = nn.ModuleList([nn.LayerNorm(de) for _ in chans])
        self.proj = nn.ModuleList([nn.Linear(s * de, de) for s in s_max])
        self.head = nn.Linear(de * len(chans), n_classes)

    def forward(self, b):
        out = []
        for c, (t, m) in enumerate(zip(self.frontend(b["feats"], b["attn_mask"]), b["attn_mask"])):
            h = self.norm[c](t) * m[:, 0, :, None]                                   # padding windows zeroed
            h = nn.functional.pad(h, (0, 0, 0, self.s_max[c] - h.shape[1]))         # batch padded to the dataset's S_max
            out.append(self.proj[c](h.flatten(1)))
        return self.head(torch.cat(out, -1))


def build(chans, n_classes, a, feats):
    # feats: featurized training set; S_max per channel = most windows of any training sequence
    return Flat(chans, n_classes, a.de, [int(f["nslices"].max()) for f in feats])


def tag(a):
    return ""
