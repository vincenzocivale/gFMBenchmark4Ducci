> Note (2026-11-29): the code moved into the `kmerbench` package (`src/kmerbench/`); paths and commands below name the old scripts, see README.md for the new ones.

# K-mer attention

Attention over windows of a sequence, where each window is represented by its k-mer frequency vector.
Full example: [example_kmeratt.py](example_kmeratt.py).

## Pipeline

```
sequence → SLKTCollator (calls SLKT_tokenizer.encode_kmers) → (MultiChannel)KmerAttention → kmer_att_mean_pooling
```

| Component | File | Input → output |
|---|---|---|
| `NTv3Tokenizer` | `ntv3_tokenizer_asHF.py` | HF tokenizer, same vocab and ids as NTv3 |
| `SLKTargs` | `custom_tokenizers.py` | one channel config: `k`, `win_size`, `overlap` |
| `SLKT_tokenizer` | `custom_tokenizers.py` | wraps a HF tokenizer; one example → per-channel k-mer frequencies |
| `SLKTCollator` | `custom_collators.py` | list of raw token lists → encoded, padded batch + masks |
| `KmerAttention` | `kmer_attention.py` | one channel: `(B, S, nkmers)` → `(B, S, de)` |
| `MultiChannelKmerAttention` | `kmer_attention.py` | list of channels → list of `(B, S_c, de)` |
| `kmer_att_mean_pooling` | `kmer_attention.py` | masked mean over windows (and channels) → `(B, de)` |
| `kmer_att_cls_pooling` | `kmer_attention.py` | CLS output (averaged over channels) → `(B, de)`, needs `use_cls=True` |

## Tokenizer

```python
tokenizer = SLKT_tokenizer(NTv3Tokenizer(), [SLKTargs(k=4, win_size=64, overlap=0), SLKTargs(k=3, win_size=256, overlap=0.5)])
ex = tokenizer.encode_kmers(list("ACGT..."))
# ex["feats"]:  list, one (nslices, V^k) tensor per channel; each row sums to 1
# ex["length"]: tokens left after removing PAD and special tokens
```

- Any HF tokenizer can be wrapped; everything not defined by `SLKT_tokenizer` is delegated to it.
- PAD and all special tokens are removed before windowing; the k-mer vocab is built from the remaining tokens (`V` = 5 for `NTv3Tokenizer`: A, T, C, G, N).
- Windows: full windows with step `win_size * (1 - overlap)`, plus a tail window if the remainder is ≥ `win_size / 2`.
- k-mer order: `tokenizer.slkts[c].kmerfreq.kmers`.
- `SLKT_tokenizer(..., skip_tokens=["N"])`: N bases are dropped like special tokens and the k-mers run over A, C, G, T
  only (`4^k`, 256 for k=4), as in the FCGR of genome-cgr-embedding.

**Notes**
- Without `include_softmasked_tokens`, lowercase bases become `<unk>` (as in NTv3) and SLKT drops them, since `<unk>` is a special token. E.g. a length-700 sequence with half lowercase characters gave `length` 335. If your data has lowercase bases, either enable soft-masked tokens or uppercase the sequences first.
- `all_special_ids` includes CLS, BOS and EOS, so SLKT drops them even if enabled. This is the intended behaviour for k-mer frequencies.

## Collator

```python
loader = DataLoader(dataset, batch_size=64, collate_fn=SLKTCollator(tokenizer))   # dataset returns raw token lists
```

Output (lists have one element per channel):

| Key | Shape | Content |
|---|---|---|
| `feats` | list of `(B, S_max_c, nkmers_c)` | frequencies; padding windows are all zeros |
| `attn_mask` | list of `(B, 1, S_max_c)` bool | `True` = real window (masks keys) |
| `nslices` | list of `(B,)` | real windows per example |
| `length` | `(B,)` | tokens per example after removals |

Move lists to the device element by element.

`DataCollatorMLMforKmerAttention(tokenizer, mlm_probability=0.15)` returns the same keys plus `labels` `(B, L_max)` (BERT-style 80/10/10 token masking, `-100` where nothing to predict, in the same coordinates as the windows). It requires `SLKT_tokenizer(..., with_masking=True)`.

## Model

```python
model = MultiChannelKmerAttention(nkmers=[625, 125], de=128, dk=64)
out = model(batch["feats"], batch["attn_mask"])           # list of (B, S_c, de)
x = kmer_att_mean_pooling(out, batch["attn_mask"])        # (B, de)
```

- `KmerAttention`: linear embedding `nkmers → de`, then a pre-LN single-head self-attention block over windows with a residual connection.
- `nkmers` per channel: `len(tokenizer.slkts[c].kmerfreq.kmers)`.
- Outputs on padding windows are meaningless: ignore them via `attn_mask` / `nslices`.
- `kmer_att_mean_pooling` averages real windows per channel, then averages channels (quick solution for tests; all channels weigh the same).
- `use_cls=True` (in `KmerAttention` and `MultiChannelKmerAttention`): a learned token is prepended to the embedded windows, always visible in the attention mask; the output becomes `(B, 1 + S, de)` with the CLS at index 0, read by `kmer_att_cls_pooling`. With the default `use_cls=False` the model is unchanged. Without RoPE the CLS summary is invariant to the order of the windows.
- `use_rope=True`: RoPE (rotate-half, base 10000) on queries and keys, position = window index; no extra parameters. With the CLS, the CLS is at position 0 (unrotated) and the windows at 1…S, so CLS-window scores see the absolute window position and window-window scores the relative one. Positions count from the start of the sequence.
- `embed_mlp=True`: the k-mer embedding is `Linear → LayerNorm → GELU → Linear` instead of a single `Linear`.
- `ffn_mult=m` (> 0): pre-LN feed-forward block after the attention, `x + FFN(LN(x))`, hidden size `m * de`.
- `kmer_att_mean_pooling(..., fusion="concat")` / `kmer_att_cls_pooling(..., fusion="concat")`: channels concatenated, `(B, n_channels * de)`, instead of averaged.
- `clr(f)`: centered log-ratio of the frequencies per window, `log(f + eps) - mean`, `eps = 1/nkmers` by default.

## Fast features

[fast_features.py](fast_features.py): same values as `SLKT.transform` + `pad_kmer_examples`, computed in batches on the
GPU and padded once per dataset.

```python
chans = featurize(seqs, tokenizer)                 # one dict per channel: feats (N, S_max, nkmers) float16, nslices (N,)
chans = to_device_if_fits(chans, "cuda")           # on the GPU if it fits, else kept in RAM
batch = get_batch(chans, idx, "cuda")              # same keys as pad_kmer_examples
stats = fit_standardizer(chans, train_idx)         # per-k-mer mean and std over the real training windows
```

`fit_standardizer` matches sklearn's `StandardScaler` (population std, zero variance → scale 1) on the real windows.

Checked bit-identical to `SLKT.transform` on samples of all 57 benchmark datasets and edge cases (lengths 0…k, around
`win` and `win/2`, non-ACGT characters), for k = 3–5, windows 16–256, overlap 0–0.5. `budget` (bytes per chunk, default
64 MB) bounds the GPU memory: measured peak below 1 GB.

## Benchmark

Supervised comparison with 6-mer frequencies and NTv3 on the 57 k-mer DNA paper datasets: [benchmark_supervised.md](benchmark_supervised.md).
