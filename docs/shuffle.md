# Exact k-mer-preserving shuffles

Branch `mission/shuffle-two-stream` (Vincenzo's line of work, in parallel with the SLKT search). Code: `src/kmerbench/shuffle.py`,
tests: `tests/test_shuffle.py`.

## What the shuffle is

`euler_shuffle(seq, k, rng)` draws a sequence uniformly from all sequences that have the same k-mer counts as `seq` and the
same first (k-1)-mer (they then end with the same (k-1)-mer). Under any Markov model of order k-1 all those sequences are
equally likely, so the shuffle is an exact sample of that null model given the counts: what a model can read from the
k-mer counts is kept, the arrangement beyond them is destroyed. Words shorter than k are kept as well.

`shuffle_cells(seq, k, cell, rng)` does it inside consecutive cells of `cell` bp (`cell = 0`: the whole sequence). A cell
keeps its first and last (k-1)-mer, so the k-mers across cell borders are kept too, and with them the counts of the whole
sequence and of any union of cells.

Consequence for SLKT: a channel whose windows are unions of cells, with words no longer than k, gets exactly the same
input before and after the shuffle (tested). A model on that channel cannot tell a sequence from its shuffle.

Algorithm: the sequence is an Eulerian trail of the graph of its (k-1)-mers; a uniform trail is a uniform spanning
arborescence towards the last (k-1)-mer (Wilson's algorithm) plus a uniform order of the other exits of every vertex
(Kandel et al. 1996; uShuffle, Jiang et al. 2008). The tests compare the sampler with the brute-force list of all
sequences with the same counts. The shuffle of the k-mer DNA paper (randomized Hierholzer, retried until the sequence
changes) keeps the counts but is not uniform; this one replaces it here.

How much a shuffle can move depends on k and on the cell: with many distinct (k-1)-mers and a short cell there is little
or no freedom (6-mers on 41 bp: almost every sequence comes back unchanged). Every run reports `changed_frac` (mean
fraction of bases that changed) and `unchanged_seqs`.

## Shuffle ceilings (phase 1a)

Question: how much of each task can composition at a given (k, cell) explain, and how much needs the arrangement?

`python -m training_scripts val --config <cfg> --shuffle-k K --shuffle-cell C` trains and validates a model on the shuffled
sequences (fit and validation rows, one fixed shuffle per row, seed `--shuffle-seed`). No model can do better on the
shuffled data than the best model on the (k, cell) counts, so the validation MCC of a strong model on the shuffled data
estimates, from below, the ceiling of composition at that (k, cell). Read per dataset:

- **ceiling(k, cell)** = MCC of the CNN on the shuffled data;
- **arrangement gap** = MCC of the CNN on the real data − ceiling: what composition at (k, cell) cannot give;
- **learnability gap** = ceiling − MCC of an SLKT model whose channel matches (k, cell): information that is in the counts
  but that the SLKT model does not extract.

Configs: `configs/ceilings/` (CNN x8 baseline, one seed, output in `results/ceilings/`): `cnn_real` (reference),
whole-sequence shuffles `k1`, `k2`, `k4`, `k6`, cell shuffles `k3_c16`, `k3_c64`, `k4_c64`, `k4_c256`.

```bash
export PYTHONNOUSERSITE=1 PYTHONPATH=src
python -m training_scripts val --config configs/ceilings/cnn_k3_c64.yaml --dry-run
bash scripts/run_ceilings.sh                      # all nine, three at a time on one GPU, resumable; then the table
python -m training_scripts aggregate --results results/ceilings
python scripts/ceiling_table.py                   # per-dataset table: real, ceilings, gaps (results/ceilings/ceilings.csv)
```

Limits: one fixed shuffle per row (fresh shuffles every epoch would act as augmentation and could raise the ceiling
estimate); one seed; the ceiling is as good as the CNN is.

## Shuffle discrimination on the genome (phase 1b)

Question: is there structure in real DNA, beyond the k-mer counts of a cell, that a network can find? It is the gate of
the pretraining idea: if a network cannot tell real cells from shuffled ones, there is nothing to pretrain on.

Package `src/shuffle_pretrain/`. Data: hg38 (UCSC, soft-masked) as arrays, `python -m shuffle_pretrain genome --fasta
data/genome/hg38.fa.gz --out data/genome/hg38`. Training windows from every chromosome except chr8 (validation) and chr9
(test, never read). A window is 1024 bp; every cell of `--cell` bp is replaced with probability 0.5 by a shuffle that
keeps its k-mer counts; the model gives one logit per cell (real / shuffled). `--max-repeat 0` uses only windows without
soft-masked bases (repeats are the easy shortcut), `1` any window.

Models (`--model`), all on the same task:

| model | what it can use |
|---|---|
| `kmer-linear` | counts of the longer words ((k+1)-mers up to `--jmax`) inside the cell, linearly |
| `kmer-bag` | the same words, non-linearly (a learned vector per word, summed, MLP); no positions |
| `cnn-cell` | the network (CNN stem + encoder) on each cell alone: words and their arrangement inside the cell |
| `cnn` | the network on the whole window: the cell and its context |

`joint-base` sums the two objectives on the same network and decoder: some single bases are hidden and predicted (loss on the
real stretches only), and the shuffled stretches are detected per base. It tests whether shuffle detection adds to masking.

`cnn-base` is the discriminator at nucleotide resolution: the same network plus a small U-shaped decoder (upsampling with
skip connections from the stem), one logit per base. On cells it is the same task as `cnn` (the cell's logit is the mean of
its bases). With `--segments LO HI` there are no cells: real stretches and shuffled segments of LO to HI bp alternate, the
labels are per base (1 from the first to the last base the shuffle changed) and the validation AUROC is per base. `mlm-base`
is the masked objective through the same decoder. In both, only the network without the decoder (`net`) is evaluated afterwards.

Reading: `kmer-linear` is what needs no network. `kmer-bag` minus `kmer-linear` = interactions between words.
`cnn-cell` minus `kmer-bag` = arrangement inside the cell. `cnn` minus `cnn-cell` = context. Gate: `cnn` clearly above
0.5 and above the word controls on repeat-free windows.

```bash
bash scripts/run_discriminator.sh        # five (k, cell) settings x cnn, cnn-cell, kmer-linear
bash scripts/run_discriminator_bag.sh    # the same settings with kmer-bag
python -m shuffle_pretrain table results/discriminator
python -m shuffle_pretrain.annotate analyse --scores results/discriminator/cnn_k3_c64/val_scores.npz \
    --annot data/genome/annot/annot_blocks.npz --out results/discriminator/cnn_k3_c64/annotation   # AUROC by annotation
```

`annotate build` made `data/genome/annot/annot_blocks.npz` from GENCODE 50, the ENCODE cCRE registry V4 and UCSC
phastCons 100-way elements (`data/genome/annot/SOURCES.md` on ekko): bases of every 64 bp block covered by coding
sequence, UTR, non-coding exons, introns, promoters, cCRE classes, conserved elements.

## Twin comparison (phase 3, first small version)

Question: does shuffle discrimination, used as a pretraining objective, give an encoder that helps downstream, more than
the usual masked objective at the same cost?

- `--model mlm` is the masked twin: same network, windows, batch, steps and learning rate; no shuffle; 30% of the
  8 bp tokens have their bases hidden and predicted.
- A checkpoint (`model.pt`) holds the network under the keys `net.*`.
- Frozen probes: `python -m shuffle_pretrain.probe --ckpt model.pt --out results/probes/<name>` (or `--random-init`):
  per dataset and per layer (0 = stem tokens, l = after encoder block l, mean over the tokens), a ridge classifier on
  6-mer frequencies, on the embedding, and on both. The ridge classifier is least squares on the one-hot labels with an
  L2 penalty, solved in closed form; the penalty is chosen per feature set by 3-fold cross-validation inside the fit
  rows, never on the validation rows. The gain of "both" over "6-mer" is the incremental utility of the k-mer DNA paper,
  here with a linear probe and the validation rows. `python -m shuffle_pretrain.probe compare DIR...` puts several
  encoders in one table. `probe.md` lists the chosen penalties: many at an end of the grid means the grid must be widened.
- Fine-tuning: `python -m training_scripts val --config configs/finetune/<cfg>.yaml` (`--init-from model.pt` loads the
  pretrained network into the `cnn` model, 4-layer encoder; the head is new). `--fit-rows N` trains on N labels
  (a fixed stratified subsample per dataset, the same for every model).
  The few-label scripts use batches of 32 rows instead of the protocol's 256 (the same for every model): with 500 rows
  and 256 per batch the minimum of 3000 steps would be 1500 epochs, each with a validation pass.
- Learning rate: the benchmark protocol trains at a constant 1e-3 without warm-up. That is high for a pretrained
  encoder and may erase what it learned, so `scripts/run_finetune_lowlr.sh` repeats the fine-tuning comparison at 1e-4
  (the same for random weights, shuffle and masked; all labels, 500 and 5000 labels; results in `results/finetune_lr1e-4`
  and `results/fewlabels_lr1e-4`).
- Stuck runs: the CNN + RoPE model sometimes stays at validation MCC 0 for a whole run (seen on EMP/Yeast_H3K79me3,
  seed 42). Such a run is not a result. `scripts/ceiling_table.py` and `scripts/compare_runs.py` leave it out and count
  it; `scripts/rerun_stuck.sh <results folder>` reruns it with seed 43 once the job that owns the folder has finished.

```bash
bash scripts/run_twin_eval.sh    # waits for cnn_k3_c64 and mlm_r30, then probes, fine-tuning, few labels
bash scripts/run_mlm_base.sh     # the nucleotide-level masked comparator: train, probe, fine-tuning after the others
bash scripts/run_base_decoder.sh # the nucleotide-resolution discriminator (cells and free segments): train, probe, fine-tuning
bash scripts/run_joint.sh        # masked bases + shuffle detection summed (joint-base), and mlm-base beside it: train, probe
```

The first version is small on purpose (1 M parameters, 50k steps, one seed): it says whether the direction is alive,
not how large the effect is.

## Reading the state and the results

```bash
bash scripts/status.sh                                             # what runs, how far, failures, GPU
PYTHON=~/envs/kmer-attention/bin/python bash scripts/report.sh     # every table, finished or not, in results/REPORT.md
python scripts/compare_runs.py RUN1 RUN2 ...                       # run folders side by side on their common datasets
```

Scripts and what they produce:

| script | runs | output |
|---|---|---|
| `run_ceilings.sh` | CNN on real sequences and on 8 shuffles | `results/ceilings/cnn_*`, `ceilings.md`, `ceilings.csv` |
| `run_ceilings_slkt.sh` | six SLKT models matched to the shuffles | `results/ceilings/slkt_*` (columns `slkt_matched`, `learn_gap`) |
| `run_twostream.sh` | the two-stream model, two configs | `results/twostream/` |
| `run_discriminator.sh`, `run_discriminator_bag.sh` | shuffle discrimination and its controls on hg38 | `results/discriminator/`, `table.md` |
| `run_twin_eval.sh` | probes, fine-tuning, few labels for random / shuffle / masked | `results/probes/`, `results/finetune/`, `results/fewlabels/` |
| `rerun_stuck.sh` | seed 43 for the runs stuck at MCC 0 | extra `*__s43.json` next to the stuck ones |

Everything is resumable: a script skips what is finished. One seed everywhere so far: every number is provisional.
