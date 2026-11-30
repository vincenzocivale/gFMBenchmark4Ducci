# Future kernel designs

Sketches for combining window scales **before** the summary, instead of concatenating one CLS per scale at the end.
Nothing here is implemented yet. Parameter counts are exact for the stated configuration (binary task, `de = 128`,
`dk = 64`, single-head attention, embedding MLP, no N: 256 4-mers and 64 3-mers), computed with the same PyTorch
modules as `kmer_attention.py`.

Building blocks:

| block | params |
|---|---|
| embedding MLP, k=4 (`Linear 256→128 → LN → GELU → Linear 128→128`) | 49,664 |
| embedding MLP, k=3 (`Linear 64→128 → …`) | 25,088 |
| pre-LN attention block (`LN`, `Wq Wk Wv 128→64`, `Wo 64→128`, residual) | 33,344 |
| CLS token | 128 |
| head `Linear(128 → 2)` / `Linear(256 → 2)` | 258 / 514 |

## Current best (MCC 0.589 on the 57 datasets, 142,210 params)

```
sequence ──┬─ windows 256 bp, step 179 ─ 4-mer freqs (256) ─ StandardScaler ─ embMLP ─┐
           │                                                                          ├─ [CLS₂₅₆, w₁ … w_S] ─ attention + RoPE ─ CLS₂₅₆ (128) ─┐
           │                                                                                                                                ├─ concat (256) ─ Linear ─ logits
           └─ windows 16 bp, step 8 ──── 3-mer freqs (64) ── StandardScaler ─ embMLP ─ [CLS₁₆, w₁ … w_S] ─ attention + RoPE ─ CLS₁₆ (128) ─┘
```

What it actually computes, with one attention layer:

- The CLS query is the same for every sequence (`Wq · LN(cls)`, nothing before it), so each CLS is **attention
  pooling with a learned query**: one softmax over windows, weights from window content and absolute position
  (RoPE on keys, CLS at position 0 unrotated).
- Window-to-window attention is computed but its outputs are discarded: **windows never interact**, and the two
  scales meet only in the linear head, each already reduced to 128 numbers.

## Option (a) — joint tokens

All windows of both scales in one token sequence, a scale embedding, RoPE on positions **in bp** (window centre) so
tokens of different scales are comparable in space; one shared attention stack and a single CLS.

```
windows 256 bp ─ embMLP₄ ─ + scale_emb[0] ─┐
                                           ├─ [CLS, t₁ … t_{S256 + S16}] ─ L × attention + RoPE(pos in bp) ─ CLS ─ Linear ─ logits
windows 16 bp ── embMLP₃ ─ + scale_emb[1] ─┘
```

| layers | params |
|---|---|
| 1 | 108,738 |
| 2 | 142,082 |

- Fine tokens see coarse context and vice versa; with 2 layers windows contextualize each other before the CLS.
- Cost grows with `S₂₅₆ + S₁₆` tokens (about `L/180 + L/8`): fine up to a few kb, too heavy for 100 kb inputs.

## Option (b) — parent context

Each 16 bp window receives the embedding of the 256 bp window that contains it (aligned by position), then attention
over the fine tokens only.

```
windows 256 bp ─ embMLP₄ ─────────────── gather parent of each fine window ─┐
                                                                            ├─ sum (or concat → Linear 256→128)
windows 16 bp ── embMLP₃ ───────────────────────────────────────────────────┘
                 → [CLS, f₁ … f_{S16}] ─ L × attention + RoPE ─ CLS ─ Linear ─ logits
```

| fusion | 1 layer | 2 layers |
|---|---|---|
| sum | 108,482 | 141,826 |
| concat + `Linear 256→128` | 141,378 | 174,722 |

- "This fine region, in this context": cheap, position-aligned fusion, as in hierarchical / U-Net-style models.
- Still one token per fine window, so the same cost as the current fine channel.

## Option (c) — bottom-up hierarchy

Fine windows are summarized **inside** each coarse window (local attention with a learned local query), the summary is
fused with the coarse k-mer embedding, then global attention and CLS over the coarse tokens only.

```
windows 16 bp ── embMLP₃ ─ group by parent 256 bp window ─ local attention (local query) ─ s_j (128) ─┐
                                                                                                     ├─ sum (or concat → Linear) ─ c_j
windows 256 bp ─ embMLP₄ ────────────────────────────────────────────────────────────────── e_j (128) ┘
                 → [CLS, c₁ … c_{S256}] ─ L × attention + RoPE ─ CLS ─ Linear ─ logits
```

| fusion | global 1 layer | global 2 layers |
|---|---|---|
| sum | 141,954 | 175,298 |
| concat + `Linear 256→128` | 174,850 | 208,194 |

(local block: 1 attention layer, 33,344, plus a 128-d local query)

- Global attention runs on `S₂₅₆` tokens only (about `L/180`): this is the design that scales to the Long-Range
  Benchmark (100 kb → ~640 coarse tokens).
- Most complex to implement (grouping fine windows by parent, variable group size at sequence ends).

## Cheap fixes to the summary bottleneck (orthogonal to a/b/c)

| change | extra params | what it addresses |
|---|---|---|
| multi-head CLS (e.g. 4 heads of 16, same total `dk`) | 0 | several queries → the summary can attend to several regions at once |
| K = 4 summary tokens, concatenated to the head | +1,152 | wider summary than one 128-d vector |
| second attention layer (per channel) | +33,344 per channel | windows contextualize each other (relative positions via RoPE) before pooling |

For reference: current best 142,210; one-hot CNN 174,082; CNN + attention control 163,138.

## Notes from the 2026-11-30 discussion

The current best's fusion (one encoder per channel, CLS outputs concatenated) is set aside: the channels never talk to
each other. The candidates are (a) and (b); (c) is kept for long inputs.

- **(a) and (b) in STFT terms.** The channels are spectrograms at two resolutions (w256 = good k-mer statistics, poor
  position; w16 = good position, sparse statistics). (b) stacks them on the fine time axis, as multi-resolution
  spectrograms aligned on a common hop; (a) puts both frame sequences in one sequence and lets attention align them.
- **(b), interpolated parent.** Besides "the 256 bp window that contains the fine window", a variant mixes the two
  nearest coarse windows, weighted by the distance between their centres and the fine window's centre. Coarse windows
  overlap (step 179 bp), so a fine window often lies in two of them.
- **Shared coordinates.** In both options the PE uses the window centre in bp (`pos_bp` from `slkt.get_batch`), so the
  two scales share one coordinate system and the model knows which fine window lies inside which coarse one.
- **Token count** is set by the fine channel: about L/8 tokens (step 8), against L/2 for a CNN with pooling ×2 and L
  for nucleotide tokens. Worth reporting next to MCC for long sequences.
- **Ablation, window function.** Frequencies are counted with a rectangular window. Weighting the k-mers by a Hann (or
  similar) window inside each window softens the borders between overlapping windows and reintroduces some
  intra-window position.
