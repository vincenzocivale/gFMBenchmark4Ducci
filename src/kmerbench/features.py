"""Batched k-mer window features on GPU and pre-padded datasets, equivalent to SLKT.transform + pad_kmer_examples.

Window j covers [j*step, j*step + win), the last one [(n-1)*step, L) (extended or truncated tail, as in SLKT);
a k-mer starting at p belongs to window j if j*step <= p and p + k <= end_j.
"""
import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from .tokenizers import n_slices


def token_lut(tokenizer) -> np.ndarray:
    # byte → token id as convert_tokens_to_ids on single characters (anything unknown → unk)
    lut = np.full(256, tokenizer.unk_token_id, dtype=np.int64)
    for tok, i in tokenizer.get_vocab().items():
        if len(tok) == 1 and ord(tok) < 256:
            lut[ord(tok)] = i
    return lut


def encode_ids(seqs, slkt_tok) -> list[torch.Tensor]:
    # strings → token ids with the ids removed by SLKT (PAD, specials, unk) already dropped
    lut, removed = token_lut(slkt_tok.base_tokenizer), slkt_tok.slkts[0].removed_ids.numpy()
    out = []
    for s in seqs:
        ids = lut[np.frombuffer(s.encode("latin-1"), np.uint8)]
        out.append(torch.from_numpy(ids[~np.isin(ids, removed)]))
    return out


def transform_batch(slkt, ids : torch.Tensor, lengths : torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    # ids: (B, L_max) kept token ids padded with anything, lengths: (B,) → (B, S_max, V^k) frequencies, nslices (B,)
    dev, k, step, win = ids.device, slkt.k, slkt.step, slkt.win_size
    lengths = lengths.to(dev)
    B, L = ids.shape
    nsl = n_slices(lengths, win, slkt.overlap)                                       # (B,)
    S, P = int(nsl.max()), win + win // 2 - k + 1                                    # windows, k-mer starts per window
    P = min(P, max(L, k) - k + 1)                                                    # no start lies beyond the longest sequence (huge windows)

    # k-mer code at every start position, -1 if it runs past the sequence end
    Lp = max(L, k)
    ids = torch.nn.functional.pad(ids, (0, Lp - L), value=slkt.pad_token_id)
    pos_ok = torch.arange(Lp - k + 1, device=dev)[None] + k <= lengths[:, None]        # (B, Lp-k+1)
    idx = slkt.lut.to(dev)[ids].unfold(1, k, 1)                                      # (B, Lp-k+1, k)
    codes = torch.where(pos_ok & (idx >= 0).all(-1), (idx.clamp(min=0) * slkt.pow.to(dev)).sum(-1), -1)

    j = torch.arange(S, device=dev)
    start = j[None, :, None] * step + torch.arange(P, device=dev)[None, None]        # (1, S, P)
    end = torch.where(j[None] == nsl[:, None] - 1, lengths[:, None], j[None] * step + win)   # (B, S)
    keep = (j[None] < nsl[:, None])[..., None] & (start + k <= end[..., None])       # (B, S, P)
    c = codes.gather(1, start.clamp(max=codes.shape[1] - 1).expand(B, -1, -1).reshape(B, -1)).view(B, S, P)
    keep &= c >= 0

    counts = torch.zeros(B, S, slkt.V ** k, device=dev)
    counts.scatter_add_(2, c.clamp(min=0), keep.float())
    return counts / counts.sum(-1, keepdim=True).clamp(min=1), nsl


def window_centres(nsl : torch.Tensor, lengths : torch.Tensor, win : int, step : int, S : int) -> torch.Tensor:
    # (N, S) centre in bp of every window (the last real window ends at the sequence end), 0 on padding windows
    j = torch.arange(S)[None]
    start = j * step
    end = torch.where(j == nsl[:, None] - 1, lengths[:, None], start + win)
    return (start + end).float() / 2 * (j < nsl[:, None])


def chunks(nsl : torch.Tensor, row_bytes : int, budget : float, max_rows : int):
    # consecutive [i, j) ranges whose padded counts tensor (rows × S_chunk × row_bytes) stays within budget bytes
    i, N = 0, len(nsl)
    while i < N:
        j, S = i, 0
        while j < N and j - i < max_rows and (j - i + 1) * max(S, int(nsl[j])) * row_bytes <= budget:
            S = max(S, int(nsl[j])); j += 1
        j = max(j, i + 1)
        yield i, j
        i = j


def featurize(seqs, slkt_tok, device="cuda", budget=64e6, max_rows=4096) -> list[dict]:
    # all sequences of a dataset → one dict per channel: feats (N, S_max, V^k) float16 on CPU, nslices (N,), centre (N, S_max) window centres in bp
    # budget: bytes for one chunk's float32 counts; measured peak GPU memory up to ~4-8x this (64 MB → < 0.5 GB)
    ids = encode_ids(seqs, slkt_tok)
    lengths = torch.tensor([len(x) for x in ids])
    out = []
    for slkt in slkt_tok.slkts:
        parts, nsl = [], []
        for i, j in chunks(n_slices(lengths, slkt.win_size, slkt.overlap), 4 * slkt.V ** slkt.k, budget, max_rows):
            x = pad_sequence(ids[i:j], batch_first=True, padding_value=slkt.pad_token_id).to(device)
            f, n = transform_batch(slkt, x, lengths[i:j])
            parts.append(f.half().cpu()); nsl.append(n.cpu())
        S = max(p.shape[1] for p in parts)
        nsl = torch.cat(nsl)
        out.append({"feats": torch.cat([torch.nn.functional.pad(p, (0, 0, 0, S - p.shape[1])) for p in parts]),
                    "nslices": nsl, "centre": window_centres(nsl, lengths, slkt.win_size, slkt.step, S)})
    return out


def to_device_if_fits(chans : list[dict], device, max_bytes=2e9) -> list[dict]:
    # move a featurized dataset to the GPU if its features fit in max_bytes (batches ~20x faster), else keep it on CPU
    if sum(ch["feats"].numel() * ch["feats"].element_size() for ch in chans) > max_bytes:
        return chans
    return [{k: v.to(device) for k, v in ch.items()} for ch in chans]


@torch.no_grad()
def fit_standardizer(chans : list[dict], idx, chunk=1024) -> list[tuple[torch.Tensor, torch.Tensor]]:
    # per-k-mer mean and std over the real windows of rows idx (as StandardScaler: population std, 0 → 1)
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


def get_batch(chans : list[dict], idx, device) -> dict:
    # rows idx of a featurized dataset → same keys as pad_kmer_examples (feats float32, attn_mask, nslices) + pos_bp (window centres in bp) on device
    # idx on the same device as the features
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
