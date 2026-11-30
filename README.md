# kmerbench: the SLKT front-end for DNA models

Purpose: a front-end for DNA sequence models, proposed as an alternative to what usually comes before the attention (tokens +
positional encoding, or a CNN stem). SLKT (short-length k-mer transform, Tommaso Ducci): every sequence becomes, per channel, a
sequence of windows; each window is the vector of its k-mer frequencies, standardized and embedded by a small MLP shared by all
windows of the channel. Development on the 57 classification datasets of the DNA foundation-model benchmark (Feng et al. 2025)
under [docs/param_optim_protocol.md](docs/param_optim_protocol.md): frozen train/validation split, 3 seeds, validation MCC only,
every parameter (k, windows, overlap included) chosen on validation; claims on an external cohort.

## Layout

```
src/kmerbench/
  dataset/             data.py: train.csv loader (test never read), make_splits / load_split with hash checks
                       val_idx.npz + splits.json: the frozen validation split and its manifest (hashes)
  models/              slkt.py: the front-end (encoding, window k-mer frequencies batched on the GPU, window centres in bp,
                         StandardScaler on training windows, SLKTFrontend = embedding MLP per channel)
                       flat.py: front-end + windows flattened + Linear per channel, concatenated, linear head
                       pe/: positional-encoding registry for encoders after the front-end (docs/PEs.md)
                       __init__.py: model registry
  training_scripts/    train.py: validation runs (early stopping on validation MCC, seeds, JSON per dataset and seed)
                       cli.py: python -m kmerbench splits | val | pes
configs/slkt_flat.yaml front-end + flat head (channels w256/k4/0.3 and w16/k3/0.5 as defaults)
tests/                 CPU tests, no data download (front-end vs a naive k-mer count, split checks, PEs)
docs/                  workflow.md, param_optim_protocol.md, PEs.md
legacy/                frozen-probe package gfm_benchmark (FM_probing_protocol.md) and NTv3 + LoRA (legacy/lora), for later
future_kernel_designs/ sketches for combining the window scales: options (a), (b), (c)
```

## Run

Needs torch, numpy, pandas, scipy, scikit-learn, PyYAML. Data: `data/dna_foundation_benchmark/<category>/<task>/train.csv`
([hfeng3/dna_foundation_benchmark_dataset](https://huggingface.co/datasets/hfeng3/dna_foundation_benchmark_dataset), git-ignored).

```bash
export PYTHONNOUSERSITE=1 PYTHONPATH=src
python -m kmerbench val --config configs/slkt_flat.yaml --dry-run                     # resolved config, output folder
python -m kmerbench val --config configs/slkt_flat.yaml                               # 57 datasets × seeds 42, 43, 44
python -m kmerbench val --config configs/slkt_flat.yaml --k 4 --wins 128 --overlap 0.3   # another front-end setting
python -m kmerbench val --config configs/slkt_flat.yaml --datasets splice/donors --seeds 42 --out /tmp/x
python -m kmerbench pes                                                               # list the PEs
```

Precedence: defaults < `--config` YAML < command line. bf16 mixed precision by default (`--no-bf16` for fp32). Output in
`results/val_<model>_k<k>_w<wins>_o<overlap>_de<de>/`: one JSON
per dataset and seed (resumable: an existing JSON is skipped) and `val_summary.csv`. The test split is never loaded.

The split is in the package; `python -m kmerbench splits` rebuilds it only with `--overwrite`. A new model: one file in
`models/` with `build(chans, n_classes, a, feats)` returning a module with a `frontend` attribute, plus one line in
`models/__init__.py`. Tests: `pytest -q`.
