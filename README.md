# kmerbench: positional encodings for DNA inside k-mer attention

Purpose: benchmark the positional encodings (PEs) of the literature inside Tommaso Ducci's k-mer attention (self-attention
over windows, each window a k-mer frequency vector), supervised per dataset on the 57 classification datasets of the k-mer DNA
paper (Feng et al. 2025 benchmark, official splits, test MCC). They are the baselines for a PE designed for DNA. Each PE is one
command; nothing else changes between runs.

## Layout

```
src/kmerbench/
  data.py              loader wrapper (genome-cgr-embedding), 90/10 stratified split, paper baselines
  features.py          GPU k-mer window features (+ window centres in bp), standardizer
  tokenizers.py, ntv3_tokenizer.py, mlm.py   SLKT window tokenizer (Tommaso), NTv3 vocabulary
  pe/                  PE registry: base.py (interface), one file per PE
  models/              kmer_attention.py (layers), kmer.py (classifier + flat control), cnn.py, lora.py (NTv3 + LoRA)
  train.py             shared protocol (early stopping on val MCC, test once, JSON per dataset) and driver
  report.py            summary.csv / comparison.csv
  cli.py               python -m kmerbench run|pes
configs/               reference.yaml (k-mer attention), flat.yaml (R2), cnn.yaml, lora.yaml
scripts/compare_runs.py   table of run folders: mean MCC, length groups, wins, Wilcoxon p
tests/                 CPU tests, no data download
docs/                  Tommaso's write-ups (benchmark_supervised.md, kmeratt.md, cnn.md) and lora.md; they cite the old script paths
legacy/                frozen-probe package gfm_benchmark (Italian README, configs, docs, tests), unused collator/example scripts
results/               one folder per run: <dataset>.json, summary.csv, comparison.csv
```

## Run

Needs torch, transformers, pandas, scipy, scikit-learn, PyYAML (env `cgr_bench` on hal). From the repo root, without installing:

```bash
export PYTHONNOUSERSITE=1 PYTHONPATH=src
python -m kmerbench pes                                                    # list the PEs
python -m kmerbench run --config configs/reference.yaml --pe alibi --dry-run   # resolved config, datasets, output folder
python -m kmerbench run --config configs/reference.yaml --pe alibi             # the 57 datasets
python -m kmerbench run --config configs/reference.yaml --pe rope --datasets iDNA_ABF/5mC splice/donors --out /tmp/x
```

Precedence: defaults < `--config` YAML < command line. `--pe-arg key=value` sets a PE constructor argument (e.g. `slope=0.5`),
`--pos-unit index|bp` the position given to the PE (default index, the window index; bp = window centre in bp), `--datasets` a subset.
Runs are resumable (a dataset with an existing JSON is skipped). The default output folder encodes the config; with
`--pe rope` on `reference.yaml` it is the existing reference folder, so that run resumes instead of repeating.
`pip install -e .` also gives a `kmerbench` command. Heavy commands on hal: prefix `nice -n 19 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4`, A100 shared (guard on free memory).

The old entry points are removed (not wrapped): `kmer_attention/bench_supervised.py` = `run --config configs/reference.yaml`
(`--rope` is now `--pe rope`), `baseline_cnn/bench_cnn.py` = `--config configs/cnn.yaml`, `ntv3_lora/bench_lora.py` =
`--config configs/lora.yaml`; the other old flags have the same names. Old result folders stay as they are.

## PEs

One interface (`pe/base.py`), three families, every attention layer calls it: absolute `add` (on the window embeddings, before the
layer norm), rotary `rotate` (q, k), bias `bias` (additive logits). Positions are given for every token including the CLS
(index mode: token index, CLS = 0; bp mode: CLS 0, windows at their centre in bp). CLS rules: absolute PEs add nothing to the CLS, bias
PEs give the CLS row and column zero bias, RoPE rotates the CLS by position 0 (not at all). PE parameters are created after all other
parameters, inside a forked RNG: every PE starts from the same initialisation of everything else.

| PE | Family | Position | Reference |
|---|---|---|---|
| `none` | none | | NoPE: window attention is permutation-equivariant |
| `sinusoidal` | absolute | index | Vaswani 2017 |
| `learned` | absolute | index (512 positions >= 376 tokens for 3 kb, w16, overlap 0.5; longer input raises) | BERT |
| `rope` | rotary | index | Su 2021; identical to the original code path |
| `alibi` | bias | index | Press 2021, symmetric form of DNABERT-2; one head, so slope 2^-8 (nearly flat); `slope` overrides |
| `t5` | bias | index | Raffel 2019, bidirectional buckets (32, max distance 128), zero init |
| `enformer` | bias | bp (always) | Enformer/Borzoi bases: exp. decay + central mask, symmetric and signed, linear map to one scalar |
| `cpe` | implicit | | CPVT: depthwise Conv1d (k 3, zero padding) on the window embeddings, residual, CLS excluded |
| `helix`, `helix_random` | absolute | bp (always) | HelixPR: sin/cos(2 pi bp / 10) projected to d_e; control with a fixed seeded random period (seed 0, U(6,14), at least 1 bp from 10) |
| `fire` | bias | index | Li 2023: MLP over log-scaled relative distance, normaliser psi(L) (not psi(max(L, i))) |

Caveat that matters for interpretation: the model has one attention layer and the CLS output is the only thing read. With zero CLS
bias, `alibi`, `t5`, `enformer` and `fire` therefore cannot change the output: they are bit-identical to `none` (checked: 5mC 0.484,
Promoter_Hela-S3 0.864 for none, alibi, t5, enformer, fire). `cls_bias=true` (`--pe-arg cls_bias=true`) treats the CLS as an ordinary
token at position 0, so its row sees the window position; that is the version that can differ from `none`. Absolute PEs, `cpe`, RoPE and
`helix` act without it.

### Add a PE

Create `src/kmerbench/pe/<name>.py` with a subclass of `PE` decorated `@register("<name>")` that overrides the hook of its family
(`add`, `rotate` or `bias`; set `unit = "bp"` if it only makes sense on bp positions), then add the module name to the one import line at
the bottom of `pe/__init__.py`. Constructor `(de, dk, **kwargs)`; kwargs come from `--pe-arg`. Add it to the loops of `tests/test_pe.py`.

## Protocol

Same for every PE and baseline: official train/test splits via the paper's loader; 10% of train held out (stratified, seed 42) for early
stopping on validation MCC (patience 10, max 100 epochs), best epoch restored, test MCC once; AdamW lr 1e-3, wd 0.01, batch 256;
single seed 42; same head (linear on the CLS outputs of the 2 channels, concatenated), same features (no N, per-k-mer StandardScaler
fitted on the training windows), same hyperparameters as the reference config, only `--pe` (and its arguments) changes. No selection
on test: a PE variant is fixed before it is run. The paper's 6-mer and NTv3 numbers are frozen features + RF/MLP, a different protocol,
declared in every comparison. GPU runs are not bit-deterministic across machines: a rerun on hal reproduces hal's earlier results
exactly, the stored reference folder (run elsewhere) to 1e-4 on `splice/donors` and exactly on the others tested.

`python scripts/compare_runs.py <ref_run> <run>...` prints mean test MCC over the common datasets, by median sequence length (< 60 bp, 60-400
bp, >= 400 bp), wins against the reference and the paired Wilcoxon p.

## Existing result folders (`results/`, 57 datasets, seed 42, mean test MCC)

| Folder | What | MCC |
|---|---|---|
| `supervised_k4-3_w256-16_o0.3-0.5_cls_rope_standard_embmlp_noN_concat` | **reference**: 2 channels (w256 k4, w16 k3), CLS + RoPE, embedding MLP, concat | 0.589 |
| `supervised_k4-3_w256-16_o0.3-0.5_standard_embmlp_noN_concat_flat` | R2: same windows, no attention (flatten + Linear) | 0.597 |
| `supervised_k4-3_w100000-100000_o0.0_standard_embmlp_noN_concat_flat` | R1: global 4-mer + 3-mer, no windows | 0.515 |
| `supervised_k4-3_w256-32_o0.3-0.5_cls_rope_standard_embmlp_noN_concat` | reference with w32 instead of w16 | 0.554 |
| `baseline_cnn_s42` | one-hot CNN (174k parameters) | 0.595 |
| `supervised_k4_w64-256_o0.3` | first run (EXP-001): 2 channels w64 + w256, mean pooling, no PE, raw frequencies | 0.511 |
| `supervised_k4_w256_o0.3_cls`, `..._cls_rope` | single channel w256, CLS without / with RoPE | 0.505 / 0.515 |
| `supervised_k4_w64_o0.3_cls`, `..._cls_rope` | single channel w64, CLS without / with RoPE | 0.494 / 0.514 |
| `supervised_k4_w256_o0.3_cls_rope_{clr,embmlp,ffn2}` | w256 + CLS + RoPE with CLR, embedding MLP, FFN | 0.501 / 0.518 / 0.500 |
| `supervised_k4_w256_o0.3_cls_rope_standard_{noN,embmlp_noN,ffn2_noN,embmlp_ffn2_noN}` | same with StandardScaler and no N (paper-aligned preprocessing) | 0.511 / 0.524 / 0.521 / 0.526 |

`ntv3_lora_r8` (NTv3-650M + LoRA, `configs/lora.yaml`) has no results in this checkout (the 57-dataset run was not launched). Narrative and tables: `docs/benchmark_supervised.md`.
