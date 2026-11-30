# Workflow

The plan from development to paper (target: main track of a major ML conference). Rules for every run: [param_optim_protocol.md](param_optim_protocol.md).

Central question: **when and why is a fixed bank of k-mer frequencies over windows the right inductive bias before the attention?**

## 0. Rules (done)

- Frozen train/validation split, saved with hashes and checked on every run.
- Development set: the 57 benchmark datasets + GUE+ virus species (5 kb, official dev split as validation).
- 3 seeds (42, 43, 44); validation MCC only; the validation script never loads the test split.
- Batch of 256 rows per optimizer step for every method; `--micro-bs` (gradient accumulation) when memory is short;
  no BatchNorm in any model.
- bf16 mixed precision for every method and every run (default of `kmerbench val`).
- Still to fill in when the steps below start:
  - the search space and number of trials of each method (budget, see below);
  - a script that compares several validation runs and picks the global configuration of a method;
  - the external evaluation: GUE+ fungi species (10 kb, 20 classes) is held out already; any further cohort must not
    overlap the development set, and its labels must not come from NTv3 post-training data (we compare with NTv3 pre);
  - a separate command for the final evaluation (test and external cohort), used once.

## 1. Common encoder

A small standard transformer, the same for every front-end, in optimization and benchmark alike:

- **2 layers**, pre-LayerNorm, 4 heads, de = 128, FFN 4×, CLS token, linear head on the CLS output.
- Fixed **before** any optimization, so that the front-end is optimized for the encoder it will be benchmarked with
  (the best windows for a flat head, which reads position from the slot, need not be the best for an attention
  encoder, which reads it from a PE).
- Why 2 layers: sequences are short (at most about 210 SLKT tokens at 1.6 kb), many training sets are small, and two
  layers already let window-to-window interactions reach the CLS (with one layer the bias PEs were inert).
- Robustness check at the end: rerun the best configuration of each method with 4 layers and check that the ranking
  holds.

Measured cost on an RTX 3070 Laptop (57 datasets × 3 seeds × about 25 epochs, batch 256, bf16): SLKT about 1.2 h,
CNN stem pooled ×8 (same compression, L/8 tokens) about 2.5 h, CNN stem pooled ×2 (L/2 tokens) about 4.6 h.
Peak memory below 1.3 GB for SLKT. The GUE+ virus task adds about 3 min (SLKT), 5 min (CNN ×8), 12 min (CNN ×2, with
micro-batches of 64). GUE+ fungi (10 kb) would take about 10 min, 17 min and 1 h.

## 2. Optimize the SLKT front-end with that encoder (validation only)

- k, window and overlap of each channel; channel fusion: options (a) joint tokens and (b) parent context
  ([future_kernel_designs](../future_kernel_designs/README.md)).
- The flat head stays as a quick check and as the "no attention" baseline.
- Budget: about 10 configurations.

## 3. Optimize the baselines with the same budget

Same encoder downstream, same number of trials (about 10 each), search spaces of comparable size:

- tokens + PE (sinusoidal, RoPE, ALiBi, …; see [PEs.md](PEs.md));
- CNN → attention, and CNN → PE → attention (Enformer style);
- NTv3 + LoRA as an external reference (`legacy/lora`, to be adapted to the frozen split).

**Budget.** A budget is the amount of optimization a method receives before the comparison, and the tuning of our own
front-end in step 2 counts too. Keep track of how many configurations each method gets (one results folder per
configuration does it). If our front-end gets far more trials than a baseline, the comparison is unfair; then either
give the baselines more trials or re-optimize ours within the common budget.

## 4. Experiments that answer the central question

- SLKT front-end vs a learned convolutional stem **at the same compression** (tokens per bp).
- Learning curves: performance as the amount of training data grows.
- Channel ablation (w16 only, w256 only, both) per biological category of task, with the expected pattern written
  down before running (TFBS, methylation, splice sites → fine channel; histone marks, open chromatin → coarse channel;
  promoters, enhancers → both).
- If possible, a long-sequence benchmark, for the compute/performance trade-off (about L/8 tokens).

## 5. Final evaluation, once

Test split of the development datasets, GUE+ fungi (10 kb, held out) and any further independent cohort, with every
configuration frozen.

## 6. Writing

Theory (STFT analogy, the window histogram as a sufficient statistic, Deep Sets ρ(Σφ), choice of k vs window) plus
results and analysis.

## Later (not in this paper)

Self-supervised pretraining of a model with the SLKT front-end. The key comparison is a twin with the same size, data
and compute but nucleotide tokens (or a CNN stem); NTv3 + LoRA stays as an external reference, reported with parameters
and compute. The self-supervised objective is open: masked nucleotides, or the k-mer frequencies of masked windows.
