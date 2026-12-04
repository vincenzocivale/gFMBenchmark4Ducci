"""Genome windows with shuffled cells.

Windows.batch: `bs` windows of `length` bp drawn uniformly from the allowed windows of the given chromosomes; every
cell of `cell` bp is replaced, with probability p_shuffle, by an exact shuffle that keeps its k-mer counts
(kmerbench.shuffle). Label of a cell: 1 if it was replaced by a different sequence, else 0 (a shuffle that returns the
same sequence stays 0). Also returned: the fraction of soft-masked bases of every cell, the chromosome index and start.

With segments=(lo, hi) there is no grid: the window alternates real stretches and shuffled segments, each of a random
length between lo and hi bp (about half of the window is shuffled), and the labels are per base: 1 from the first to
the last base that the shuffle changed (the ends of a segment keep their k-1 bases, and a shuffle may leave more of
them in place). The k-mer counts of the whole window are still those of the real one.
"""
import random
from pathlib import Path

import numpy as np
import torch

from kmerbench.shuffle import euler_shuffle
from .genome import LETTERS, window_starts

_BACK = np.zeros(256, dtype=np.int8)
_BACK[LETTERS] = np.arange(4)


class Windows:
    def __init__(self, genome_dir, chroms, length=1024, k=3, cell=64, p_shuffle=0.5, max_repeat=0.0, segments=None):
        assert length % cell == 0, "length must be a multiple of cell"
        self.dir, self.length, self.k, self.cell, self.p = Path(genome_dir), length, k, cell, p_shuffle
        self.segments = tuple(segments) if segments else None           # (lo, hi): free segments, labels per base
        with np.load(self.dir / "blocks.npz") as blocks:                 # chromosomes missing from the genome folder are skipped
            starts = {c: window_starts(blocks, c, length, max_repeat) for c in chroms if f"{c}_n" in blocks.files}
        self.chroms = [c for c in chroms if c in starts and len(starts[c])]
        assert self.chroms, f"no allowed window on {chroms} in {genome_dir}"
        self.starts = [starts[c] for c in self.chroms]
        n = np.array([len(s) for s in self.starts], dtype=np.float64)
        self.n_windows, self.weights = int(n.sum()), (n / n.sum()).tolist()
        self.arrays = {}                                     # opened lazily, once per process

    def array(self, i):
        if i not in self.arrays:
            self.arrays[i] = np.load(self.dir / f"{self.chroms[i]}.npy", mmap_mode="r")
        return self.arrays[i]

    def window(self, rng: random.Random):
        i = rng.choices(range(len(self.chroms)), self.weights)[0]
        start = int(self.starts[i][rng.randrange(len(self.starts[i]))])
        x = np.asarray(self.array(i)[start:start + self.length])
        seq = LETTERS[x & 3].tobytes().decode()
        if self.segments:
            parts, labels = self.shuffle_segments(seq, rng)
            ids = _BACK[np.frombuffer("".join(parts).encode(), dtype=np.uint8)]
            return ids, labels, (x >= 8).astype(np.float32), i, start
        cells, labels = [], []
        for j in range(0, self.length, self.cell):
            c = seq[j:j + self.cell]
            t = euler_shuffle(c, self.k, rng) if rng.random() < self.p else c
            cells.append(t)
            labels.append(t != c)
        ids = _BACK[np.frombuffer("".join(cells).encode(), dtype=np.uint8)]
        repeat = (x >= 8).reshape(-1, self.cell).mean(1)
        return ids, np.array(labels, dtype=np.float32), repeat.astype(np.float32), i, start

    def shuffle_segments(self, seq, rng):
        # → (pieces of the new sequence, labels per base)
        lo, hi = self.segments
        parts, labels, pos, real = [], np.zeros(len(seq), dtype=np.float32), 0, rng.random() < 0.5
        while pos < len(seq):
            end = min(len(seq), pos + rng.randint(lo, hi))
            piece = seq[pos:end]
            if not real:
                new = euler_shuffle(piece, self.k, rng)
                diff = [j for j in range(len(piece)) if new[j] != piece[j]]
                if diff:
                    labels[pos + diff[0]:pos + diff[-1] + 1] = 1
                piece = new
            parts.append(piece)
            pos, real = end, not real
        return parts, labels

    def batch(self, bs, rng: random.Random) -> dict:
        rows = [self.window(rng) for _ in range(bs)]
        return {"ids": np.stack([r[0] for r in rows]), "labels": np.stack([r[1] for r in rows]),
                "repeat": np.stack([r[2] for r in rows]), "chrom": np.array([r[3] for r in rows]),
                "start": np.array([r[4] for r in rows])}


class Stream(torch.utils.data.IterableDataset):
    # endless stream of training batches; every DataLoader worker has its own random stream
    def __init__(self, windows: Windows, bs: int, seed: int):
        self.windows, self.bs, self.seed = windows, bs, seed

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(self.seed * 1000 + (info.id if info else 0))
        while True:
            yield self.windows.batch(self.bs, rng)
