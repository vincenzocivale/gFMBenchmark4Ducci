import torch
import torch.nn as nn
import torch.nn.functional as F

from ..pe import build_pe


def clr(f : torch.Tensor, eps : float | None = None) -> torch.Tensor:
    # f: (..., nkmers) frequencies → centered log-ratio over the last dim; eps defaults to 1/nkmers (uniform frequency)
    eps = 1.0 / f.shape[-1] if eps is None else eps
    lf = torch.log(f + eps)
    return lf - lf.mean(-1, keepdim=True)


class KmerAttention(nn.Module):
    def __init__(self, nkmers : int, de : int, dk : int, use_cls : bool = False, pe : str = "none",
                 embed_mlp : bool = False, ffn_mult : int = 0, pe_args : dict | None = None):
        super().__init__()
        self.de = de
        # embed_mlp: Linear → LayerNorm → GELU → Linear instead of a single Linear
        self.embed = (nn.Sequential(nn.Linear(nkmers, de), nn.LayerNorm(de), nn.GELU(), nn.Linear(de, de))
                      if embed_mlp else nn.Linear(nkmers, de))
        self.norm = nn.LayerNorm(de)
        self.Wq = nn.Linear(de, dk)
        self.Wk = nn.Linear(de, dk)
        self.Wv = nn.Linear(de, dk)
        self.Wo = nn.Linear(dk, de)
        # learned token prepended to the embedded windows; created last so the other inits are unchanged
        self.cls = nn.Parameter(torch.randn(1, 1, de) * 0.02) if use_cls else None
        # ffn_mult > 0: pre-LN feed-forward block after the attention, hidden size ffn_mult * de
        self.ffn = (nn.Sequential(nn.LayerNorm(de), nn.Linear(de, ffn_mult * de), nn.GELU(), nn.Linear(ffn_mult * de, de))
                    if ffn_mult else None)
        with torch.random.fork_rng(devices=[]):                # PE params must not shift the RNG of the head init: same init for every PE
            self.pe = build_pe(pe, de, dk, **(pe_args or {}))

    def forward(self, x : torch.Tensor, attn_mask : torch.Tensor, pos_bp : torch.Tensor | None = None) -> torch.Tensor:
        # x: (B, S, nkmers), attn_mask: (B, 1, S) bool, True = real window, pos_bp: (B, S) window centres in bp or None
        # → (B, S, de), or (B, 1 + S, de) with the CLS output at index 0 if use_cls
        # positions (pe/base.py): token index along the sequence (CLS = 0), or with pos_bp 0 for the CLS and the centre in bp
        x = self.embed(x)                                   # (B, S, de)
        n_cls = 0
        if self.cls is not None:
            x = torch.cat([self.cls.expand(x.shape[0], -1, -1), x], 1)
            attn_mask = F.pad(attn_mask, (1, 0), value=True)
            n_cls = 1
        if pos_bp is None and self.pe.unit == "bp":
            raise ValueError(f"{type(self.pe).__name__} needs pos_bp (window centres in bp)")
        if pos_bp is None:
            pos = torch.arange(x.shape[1], device=x.device, dtype=torch.float32)
        else:
            if not self.pe.supports_bp:
                raise ValueError(f"{type(self.pe).__name__} needs integer window indices: use --pos-unit index")
            pos = F.pad(pos_bp, (n_cls, 0))
        x = self.pe.add(x, pos, n_cls, attn_mask[:, 0])
        h = self.norm(x)
        q, k = self.pe.rotate(self.Wq(h), self.Wk(h), pos)
        bias = self.pe.bias(pos, n_cls)
        if bias is not None:                                # bool mask → additive: bias on real keys, -inf on padding
            attn_mask = torch.where(attn_mask, bias, float("-inf"))
        h = F.scaled_dot_product_attention(q, k, self.Wv(h), attn_mask=attn_mask)
        x = x + self.Wo(h)
        return x + self.ffn(x) if self.ffn is not None else x


class MultiChannelKmerAttention(nn.Module):
    def __init__(self, nkmers : list[int], de : int, dk : int, use_cls : bool = False, pe : str = "none",
                 embed_mlp : bool = False, ffn_mult : int = 0, pe_args : dict | None = None):
        super().__init__()
        self.channels = nn.ModuleList([KmerAttention(n, de, dk, use_cls, pe, embed_mlp, ffn_mult, pe_args) for n in nkmers])

    def forward(self, feats : list[torch.Tensor], attn_mask : list[torch.Tensor],
                pos_bp : list[torch.Tensor] | None = None) -> list[torch.Tensor]:
        if len(feats) != len(self.channels):
            raise ValueError(f"got {len(feats)} channels, model has {len(self.channels)}")
        pos_bp = pos_bp or [None] * len(feats)
        return [channel(x, m, p) for channel, x, m, p in zip(self.channels, feats, attn_mask, pos_bp)]


def kmer_att_mean_pooling(out : torch.Tensor | list[torch.Tensor], 
                          attn_mask : torch.Tensor | list[torch.Tensor], fusion : str = "mean") -> torch.Tensor:
    # out: (B, S, de) or list of them (one per channel); attn_mask: (B, 1, S) bool or list of them
    # → (B, de) with the per-channel means averaged (fusion="mean"), or (B, n_channels * de) concatenated
    if not isinstance(out, list):
        out, attn_mask = [out], [attn_mask]

    pooled = []
    for x, mask in zip(out, attn_mask):
        valid = mask[:, 0, :, None].to(x.dtype)                         # (B, S, 1)
        pooled.append((x * valid).sum(1) / valid.sum(1).clamp(min=1))   # (B, de)

    return torch.cat(pooled, -1) if fusion == "concat" else torch.stack(pooled).mean(0)


def kmer_att_cls_pooling(out : torch.Tensor | list[torch.Tensor], fusion : str = "mean") -> torch.Tensor:
    # out: (B, 1 + S, de) from KmerAttention(use_cls=True) or list of them → CLS outputs,
    # averaged over channels (B, de) or concatenated (B, n_channels * de) as in kmer_att_mean_pooling
    if not isinstance(out, list):
        out = [out]
    cls = [x[:, 0] for x in out]
    return torch.cat(cls, -1) if fusion == "concat" else torch.stack(cls).mean(0)


def windows_to_positions(logits : torch.Tensor, nslices : torch.Tensor, length : torch.Tensor,
                         win : int, step : int) -> torch.Tensor:
    # logits: (B, S, P, V) per inner window position → (B, L_max, V), averaged over the windows covering each position
    # window j starts at j*step; non-last windows cover win tokens, the last real window always ends at length
    B, S, P, V = logits.shape
    dev = logits.device
    nslices, length = nslices.to(dev), length.to(dev)
    L_max = int(length.max())

    j = torch.arange(S, device=dev)
    i = torch.arange(P, device=dev)
    pos = j[:, None] * step + i[None, :]                                                # (S, P)

    is_last = j[None, :] == nslices[:, None] - 1                                        # (B, S)
    win_len = torch.where(is_last, length[:, None] - j[None, :] * step, win)            # (B, S)
    valid = (j[None, :] < nslices[:, None])[..., None] & (i[None, None, :] < win_len[..., None])   # (B, S, P)

    flat = (torch.arange(B, device=dev)[:, None, None] * L_max + pos[None])[valid]
    summed = torch.zeros(B * L_max, V, device=dev, dtype=logits.dtype).index_add_(0, flat, logits[valid])
    count = torch.zeros(B * L_max, device=dev, dtype=logits.dtype).index_add_(0, flat, torch.ones_like(flat, dtype=logits.dtype))
    return (summed / count.clamp(min=1)[:, None]).view(B, L_max, V)


class KmerAttentionMLMHead(nn.Module):
    # to be stacked after a KmerAttention: kmer_att is only read for de, it is not stored
    def __init__(self, kmer_att : KmerAttention, slkt_args, vocab_size : int):
        # slkt_args: the SLKTargs used by the tokenizer for this channel (win_size, overlap)
        super().__init__()
        self.win = slkt_args.win_size
        self.step = slkt_args.win_size - round(slkt_args.overlap * slkt_args.win_size)
        self.P = self.win + self.win // 2                   # extended last window is < 1.5 * win
        self.vocab_size = vocab_size
        self.head = nn.Linear(kmer_att.de, self.P * vocab_size)

    def forward(self, out : torch.Tensor, nslices : torch.Tensor, length : torch.Tensor) -> torch.Tensor:
        # out: (B, S, de) KmerAttention output → (B, L_max, V)
        logits = self.head(out).view(*out.shape[:2], self.P, self.vocab_size)   # (B, S, P, V)
        return windows_to_positions(logits, nslices, length, self.win, self.step)


class MultiChannelMLMHead(nn.Module):
    # to be stacked after a MultiChannelKmerAttention: one head per channel, logits averaged over channels
    def __init__(self, mc_kmer_att : MultiChannelKmerAttention, slkts_args : list, vocab_size : int):
        super().__init__()
        if len(slkts_args) != len(mc_kmer_att.channels):
            raise ValueError(f"got {len(slkts_args)} SLKTargs, model has {len(mc_kmer_att.channels)} channels")
        self.heads = nn.ModuleList([KmerAttentionMLMHead(ch, a, vocab_size)
                                    for ch, a in zip(mc_kmer_att.channels, slkts_args)])

    def forward(self, outs : list[torch.Tensor], nslices : list[torch.Tensor], length : torch.Tensor) -> torch.Tensor:
        # outs: MultiChannelKmerAttention output, list of (B, S_c, de) → (B, L_max, V)
        logits = [h(o, n, length) for h, o, n in zip(self.heads, outs, nslices)]
        return torch.stack(logits).mean(0)
