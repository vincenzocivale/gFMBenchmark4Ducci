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
