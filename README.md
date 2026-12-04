# kmerbench: the SLKT front-end for DNA models

Purpose: a front-end for DNA sequence models, proposed as an alternative to what usually comes before the attention (tokens +
positional encoding, or a CNN stem). SLKT (short-length k-mer transform, Tommaso Ducci): every sequence becomes, per channel, a
sequence of windows; each window is the vector of its k-mer frequencies, standardized and embedded by a small MLP shared by all
windows of the channel. Development on the 57 classification datasets of the DNA foundation-model benchmark (Feng et al. 2025) plus GUE+ virus species (5 kb)
under [docs/param_optim_protocol.md](docs/param_optim_protocol.md): frozen train/validation split, 3 seeds, validation MCC only,
every parameter (k, windows, overlap included) chosen on validation; claims on an external cohort.

Branch `mission/shuffle-two-stream`: a second line of work in parallel (exact k-mer-preserving shuffles, shuffle ceilings,
two-stream model, shuffle discrimination as pretraining). Everything about it is in [docs/shuffle.md](docs/shuffle.md);
it adds files and options and leaves the SLKT search as it is.

## Layout

```
src/kmerbench/         the SLKT front-end and the models, no data access
  models/              slkt.py: the front-end (encoding, window k-mer frequencies batched on the GPU, window centres in bp,
                         StandardScaler on training windows, SLKTFrontend = embedding MLP per channel)
                       transformer.py: front-end → tokens of all channels concatenated along the sequence (positions
                         in bp) → encoder (default 2 layers, 4 heads, FFN 4×, RoPE)
                       encoder.py: the common encoder (CLS, pre-LN transformer, PE on positions in bp), shared by all
                       cnn.py: one-hot → conv 15 → 3 × (conv 5, LayerNorm, GELU, maxpool 2) → tokens every 8 bp → encoder
                       flat.py: front-end + windows flattened + Linear per channel, concatenated ("no attention" control)
                       pe/: positional-encoding registry for encoders after the front-end (docs/PEs.md)
                       __init__.py: model registry
src/training_scripts/  data.py: train.csv loader (test never read), make_splits / load_split with hash checks
                       train.py: benchmark of one front-end (`val`): early stopping on validation MCC, seeds, JSON per
                         dataset and seed, val_summary.csv, val_table.csv (MCC overall and by length band)
                       aggregate.py: one table over all runs in results/ (`aggregate`)
                       report.py: length bands (<60, 60-400, 400-2000, >=2000 bp) and the MCC table
                       cli.py: python -m training_scripts val | queue | aggregate | splits | pes
data/splits/           val_idx.npz + splits.json: the frozen validation split and its manifest (hashes), in git;
                       the datasets themselves in data/ are git-ignored
configs/               slkt_transformer.yaml (front-end + common encoder), slkt_flat.yaml (no-attention control)
                       window_search/: round 1 of the SLKT search (10 window sets 16/64/256/global)
                       cnn_search/: round 1 of the CNN-stem search (simple / ntv3 blocks, pooling ×8/32/128)
hpc/                   SLURM scripts for Leonardo (round1.slurm: round 1, 4 queues on one node)
results/               old_protocol/ (runs before the min-steps protocol), protocol_checks/
tests/                 CPU tests, no data download (front-end vs a naive k-mer count, split checks, PEs)
docs/                  workflow.md, param_optim_protocol.md, PEs.md
legacy/                frozen-probe package gfm_benchmark (FM_probing_protocol.md) and NTv3 + LoRA (legacy/lora), for later
future_kernel_designs/ sketches for combining the window scales: options (a), (b), (c)
```

## Run

Needs torch, numpy, pandas, scipy, scikit-learn, PyYAML. Data (git-ignored), development set = 57 + 1 datasets:

- the 57 benchmark datasets: `data/dna_foundation_benchmark/<category>/<task>/train.csv`, from
  [hfeng3/dna_foundation_benchmark_dataset](https://huggingface.co/datasets/hfeng3/dna_foundation_benchmark_dataset)
  (`data_processed.zip`);
- GUE+ (DNABERT-2), from the official GUE archive `GUE_v2.zip` ([Google Drive](https://drive.google.com/file/d/1uOrwlf07qGQuruXqGXWMpPn8avBoW7T-/view),
  linked from the [DNABERT-2 README](https://github.com/MAGICS-LAB/DNABERT_2); 298 MB, SHA-256 `581ba5a69843769f4cbc34470e2fe970f8ee371280914bd66574af01ee60cd79`).
  Copy `GUE/virus/species_40/` to `data/gue_plus/virus_species_40/` (development: 5,000 bp, 25 classes) and
  `GUE/fungi/species_20/` to `data/gue_plus/fungi_species_20/` (held out: 10,000 bp, 20 classes). In the archive the
  folder names do not match the paper's GUE+ table, which swaps the two tasks; the files are what counts.

```bash
export PYTHONNOUSERSITE=1 PYTHONPATH=src
python -m training_scripts val --config configs/slkt_transformer.yaml --dry-run              # resolved config, output folder
python -m training_scripts val --config configs/slkt_transformer.yaml                        # 58 datasets × seeds 42, 43, 44
python -m training_scripts val --config configs/slkt_transformer.yaml --k 4 3 --wins 128 16 --overlap 0.3 0.5   # another front-end
python -m training_scripts val --config configs/slkt_transformer.yaml --micro-bs 64          # same training, less memory
python -m training_scripts val --config configs/slkt_flat.yaml                               # no-attention control
python -m training_scripts queue configs/window_search/*.yaml                               # window search + CNN, in a row
python -m training_scripts aggregate                                                         # results/aggregate.{csv,md}
python -m training_scripts pes                                                               # list the PEs
```

Precedence: defaults < `--config` YAML < command line. bf16 mixed precision by default (`--no-bf16` for fp32). Each run
writes `results/val_<model>_k<k>_w<wins>_o<overlap>_de<de><encoder options>/`: one JSON per dataset and seed (resumable:
an existing JSON is skipped), `val_summary.csv` (one row per dataset: median length, length band, MCC per seed, mean, std)
and `val_table.csv` (mean validation MCC overall and per length band). `aggregate` reads every run folder and writes
`results/aggregate.csv` and `results/aggregate.md`, one row per run. The test split is never loaded.

The split is in `data/splits/`; `python -m training_scripts splits` only adds datasets missing from it (`--overwrite` rebuilds it). A new model: one file in
`models/` with `build(chans, n_classes, a, feats)` (returns a module with a `frontend` attribute) and `tag(a)` (suffix of
the output folder), plus one line in `models/__init__.py`. Tests: `pytest -q`.
