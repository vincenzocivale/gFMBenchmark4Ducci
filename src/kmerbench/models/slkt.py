"""SLKT front-end (short-length k-mer transform): DNA sequence → one token per window, per channel.

Pipeline, one channel = (k, window, overlap):
  sequence → indices over the alphabet (other characters dropped) → windows of `win` bp every `step` bp
  → frequency of every k-mer in each window → per-k-mer StandardScaler (fitted on training windows only)
  → embedding MLP (Linear → LayerNorm → GELU → Linear, shared by all windows of the channel) → tokens (B, S, de)
plus the centre of every window in bp (positions for a PE).

Window 0 (`win = 0` on the command line) = a global channel: one window spanning the whole sequence, centre L/2.

Windows: window j covers [j*step, j*step + win), the last one [(n-1)*step, L): a tail shorter than win/2 extends it, a
longer one gets its own window (n_slices). A k-mer starting at p belongs to window j if j*step <= p and p + k <= end_j.
Same values as the original SLKT.transform and as the batched kmerbench.features (commit 446dcb8), with the k-mer order of
the NTv3 vocabulary (A, T, C, G), so features and results of the earlier runs are unchanged.
"""
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
from torch.nn.utils.rnn import pad_sequence

ALPHABET = "ATCG"              # k-mer code order as in the NTv3 vocabulary used by the earlier runs; N and anything else dropped
V = len(ALPHABET)
GLOBAL_SPAN = 2 ** 40          # span of the global channel (win 0): one window covering any sequence


@dataclass(frozen=True)
class Channel:
    k: int
    win: int
    overlap: float

    def __post_init__(self):
        assert self.win == 0 or self.win >= self.k, "a window has to contain at least one k-mer"

    @property
    def span(self) -> int:
        # window length in bp; win 0 (global channel) = longer than any sequence, hence one window per sequence
        return self.win or GLOBAL_SPAN

    @property
    def step(self) -> int:
        return self.span - round(self.overlap * self.span)

    @property
    def nkmers(self) -> int:
        return V ** self.k


def channels(k, wins, overlap) -> list[Channel]:
    # one value of k / overlap for all windows, or one per window
    per = lambda v: list(v) * len(wins) if len(v) == 1 else list(v)
    ks, ovs = per(k), per(overlap)
    assert len(ks) == len(ovs) == len(wins), "k and overlap need one value or one per window"
    return [Channel(k, w, o) for k, w, o in zip(ks, wins, ovs)]


def n_slices(lengths: torch.Tensor, win: int, overlap: float) -> torch.Tensor:
    # number of windows per sequence length
    step = win - round(overlap * win)
    n_full = torch.clamp(lengths - win, min=0) // step + 1
    last_end = (n_full - 1) * step + win
    return n_full + ((lengths - last_end) >= win / 2).long()


_LUT = np.full(256, -1, dtype=np.int64)
_LUT[[ord(c) for c in ALPHABET]] = np.arange(V)


def encode(seqs) -> list[torch.Tensor]:
    # strings → alphabet indices, characters outside the alphabet (N, ...) removed (as SLKT did with skip_tokens=["N"])
    out = []
    for s in seqs:
        ids = _LUT[np.frombuffer(s.upper().encode("latin-1"), np.uint8)]
        out.append(torch.from_numpy(ids[ids >= 0]))
    return out


def window_freqs(x: torch.Tensor, lengths: torch.Tensor, ch: Channel) -> tuple[torch.Tensor, torch.Tensor]:
    # x: (B, L_max) alphabet indices padded with -1, lengths: (B,) → (B, S_max, V^k) frequencies, nslices (B,)
    dev, k, step, win = x.device, ch.k, ch.step, ch.span
    lengths = lengths.to(dev)
    B, L = x.shape
    nsl = n_slices(lengths, win, ch.overlap)
    S, P = int(nsl.max()), win + win // 2 - k + 1                                   # windows, k-mer starts per window
    P = min(P, max(L, k) - k + 1)                                                    # no start beyond the longest sequence

    # k-mer code at every start position, -1 if it runs past the sequence end
    Lp = max(L, k)
    x = nn.functional.pad(x, (0, Lp - L), value=-1)
    pos_ok = torch.arange(Lp - k + 1, device=dev)[None] + k <= lengths[:, None]       # (B, Lp-k+1)
    idx = x.unfold(1, k, 1)                                                          # (B, Lp-k+1, k)
    pw = V ** torch.arange(k - 1, -1, -1, device=dev)
    codes = torch.where(pos_ok & (idx >= 0).all(-1), (idx.clamp(min=0) * pw).sum(-1), -1)

    j = torch.arange(S, device=dev)
    start = j[None, :, None] * step + torch.arange(P, device=dev)[None, None]        # (1, S, P)
    end = torch.where(j[None] == nsl[:, None] - 1, lengths[:, None], j[None] * step + win)   # (B, S)
    keep = (j[None] < nsl[:, None])[..., None] & (start + k <= end[..., None])       # (B, S, P)
    c = codes.gather(1, start.clamp(max=codes.shape[1] - 1).expand(B, -1, -1).reshape(B, -1)).view(B, S, P)
    keep &= c >= 0

    counts = torch.zeros(B, S, ch.nkmers, device=dev)
    counts.scatter_add_(2, c.clamp(min=0), keep.float())
    return counts / counts.sum(-1, keepdim=True).clamp(min=1), nsl


def window_centres(nsl: torch.Tensor, lengths: torch.Tensor, win: int, step: int, S: int) -> torch.Tensor:
    # (N, S) centre in bp of every window (the last real window ends at the sequence end), 0 on padding windows
    j = torch.arange(S)[None]
    start = j * step
    end = torch.where(j == nsl[:, None] - 1, lengths[:, None], start + win)
    return (start + end).float() / 2 * (j < nsl[:, None])


def _chunks(nsl: torch.Tensor, row_bytes: int, budget: float, max_rows: int):
    # consecutive [i, j) ranges whose padded counts tensor (rows × S_chunk × row_bytes) stays within budget bytes
    i, N = 0, len(nsl)
    while i < N:
        j, S = i, 0
        while j < N and j - i < max_rows and (j - i + 1) * max(S, int(nsl[j])) * row_bytes <= budget:
            S = max(S, int(nsl[j])); j += 1
        j = max(j, i + 1)
        yield i, j
        i = j


def featurize(seqs, chans: list[Channel], device="cuda", budget=64e6, max_rows=4096) -> list[dict]:
    # all sequences of a dataset → one dict per channel: feats (N, S_max, V^k) float16 on CPU, nslices (N,),
    # centre (N, S_max) window centres in bp. budget: bytes of one chunk's float32 counts (peak GPU memory ~4-8x this)
    ids = encode(seqs)
    lengths = torch.tensor([len(x) for x in ids])
    out = []
    for ch in chans:
        parts, nsl = [], []
        for i, j in _chunks(n_slices(lengths, ch.span, ch.overlap), 4 * ch.nkmers, budget, max_rows):
            x = pad_sequence(ids[i:j], batch_first=True, padding_value=-1).to(device)
            f, n = window_freqs(x, lengths[i:j], ch)
            parts.append(f.half().cpu()); nsl.append(n.cpu())
        S = max(p.shape[1] for p in parts)
        nsl = torch.cat(nsl)
        out.append({"feats": torch.cat([nn.functional.pad(p, (0, 0, 0, S - p.shape[1])) for p in parts]),
                    "nslices": nsl, "centre": window_centres(nsl, lengths, ch.span, ch.step, S)})
    return out


def to_device_if_fits(chans: list[dict], device, max_bytes=3e9) -> list[dict]:
    # move a featurized dataset to the GPU if its features fit in max_bytes (batches ~20x faster), else keep it on CPU
    if sum(ch["feats"].numel() * ch["feats"].element_size() for ch in chans) > max_bytes:
        return chans
    return [{k: v.to(device) for k, v in ch.items()} for ch in chans]


@torch.no_grad()
def fit_standardizer(chans: list[dict], idx, chunk=1024) -> list[tuple[torch.Tensor, torch.Tensor]]:
    # per-k-mer mean and std over the real windows of rows idx (as sklearn StandardScaler: population std, 0 → 1)
    stats = []
    for ch in chans:
        f, nsl = ch["feats"], ch["nslices"]
        idx_t = torch.as_tensor(idx, device=f.device)
        s1 = torch.zeros(f.shape[-1], dtype=torch.float64, device=f.device); s2 = torch.zeros_like(s1); cnt = 0
        for i in range(0, len(idx_t), chunk):
            j = idx_t[i:i + chunk]
            x = f[j].double()
            m = (torch.arange(f.shape[1], device=f.device)[None] < nsl[j][:, None])[..., None]
            x = x * m
            s1 += x.sum((0, 1)); s2 += (x * x).sum((0, 1)); cnt += int(m.sum())
        mean = s1 / cnt
        std = (s2 / cnt - mean * mean).clamp(min=0).sqrt()
        std = torch.where(std < 10 * torch.finfo(torch.float64).eps, torch.ones_like(std), std)
        stats.append((mean.float(), std.float()))
    return stats


def get_batch(chans: list[dict], idx, device) -> dict:
    # rows idx of a featurized dataset → feats (float32), attn_mask (B, 1, S) bool, nslices, pos_bp (window centres) on device
    feats, masks, nsl, pos = [], [], [], []
    for ch in chans:
        n = ch["nslices"][idx]
        S = int(n.max())
        feats.append(ch["feats"][idx, :S].to(device, non_blocking=True).float())
        pos.append(ch["centre"][idx, :S].to(device))
        n = n.to(device)
        masks.append((torch.arange(S, device=device)[None] < n[:, None])[:, None, :])
        nsl.append(n)
    return {"feats": feats, "attn_mask": masks, "nslices": nsl, "pos_bp": pos}


class SLKTFrontend(nn.Module):
    """Standardized window frequencies → per-channel embedding MLP → list of (B, S_c, de) tokens (padding windows are
    zero on input). Call set_standardizer(fit_standardizer(train features, training rows)) before training."""

    def __init__(self, chans: list[Channel], de: int = 128, out_dims: list[int] | None = None):
        # out_dims: token width per channel (default de for all; the nested fusion uses a smaller one for the fine channel)
        super().__init__()
        self.chans, self.de = chans, de
        out_dims = out_dims or [de] * len(chans)
        self.embed = nn.ModuleList([nn.Sequential(nn.Linear(c.nkmers, de), nn.LayerNorm(de), nn.GELU(), nn.Linear(de, o))
                                    for c, o in zip(chans, out_dims)])
        for c, ch in enumerate(chans):
            self.register_buffer(f"mu{c}", torch.zeros(ch.nkmers)); self.register_buffer(f"sd{c}", torch.ones(ch.nkmers))

    def set_standardizer(self, stats):
        for c, (mu, sd) in enumerate(stats):
            getattr(self, f"mu{c}").copy_(mu); getattr(self, f"sd{c}").copy_(sd)

    def forward(self, feats: list[torch.Tensor], attn_mask: list[torch.Tensor]) -> list[torch.Tensor]:
        out = []
        for c, (f, m) in enumerate(zip(feats, attn_mask)):
            f = (f - getattr(self, f"mu{c}")) / getattr(self, f"sd{c}") * m[:, 0, :, None]   # padding windows back to 0
            out.append(self.embed[c](f))
        return out
