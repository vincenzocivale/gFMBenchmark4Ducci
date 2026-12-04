"""Exact k-mer-preserving shuffles (docs/shuffle.md).

euler_shuffle(seq, k, rng) draws a sequence uniformly from all sequences that have the same k-mer counts as seq and
start with the same (k-1)-mer (they then also end with the same (k-1)-mer). Under any Markov model of order k-1 all
these sequences have the same probability, so the output is an exact sample of that null model given the k-mer counts:
everything a model can read from the k-mer counts is kept, the arrangement beyond them is destroyed.

Algorithm (Kandel et al. 1996; uShuffle, Jiang et al. 2008): the sequence is an Eulerian trail of the multigraph whose
vertices are its (k-1)-mers and whose edges are its k-mers. A uniform Eulerian trail = a uniform spanning arborescence
towards the last vertex (it fixes the last exit of every other vertex; sampled with Wilson's loop-erased random walks)
plus a uniform order of the remaining exits of every vertex.

shuffle_cells applies it inside consecutive cells of `cell` bp. A cell keeps its first and last (k-1)-mer, so the k-mers
across cell borders, and with them the k-mer counts of the whole sequence and of any union of cells, are kept as well.
Every character is a symbol (N included); case is kept as given.
"""
import hashlib
import multiprocessing as mp
import random

import numpy as np


def kmer_counts(seq: str, k: int) -> dict:
    out = {}
    for i in range(len(seq) - k + 1):
        w = seq[i:i + k]
        out[w] = out.get(w, 0) + 1
    return out


def euler_shuffle(seq: str, k: int, rng: random.Random) -> str:
    # → uniform draw among the sequences with the k-mer counts and the first (k-1)-mer of seq
    if k < 1:
        raise ValueError("k must be >= 1")
    n = len(seq)
    if k == 1:                                            # plain permutation of the symbols
        s = list(seq)
        rng.shuffle(s)
        return "".join(s)
    if n <= k:                                            # at most one k-mer: nothing to permute
        return seq
    m = k - 1
    verts = [seq[i:i + m] for i in range(n - m + 1)]      # vertex visited at step i
    out = {}                                              # vertex → successor vertices, one per exit (= k-mer)
    for a, b in zip(verts, verts[1:]):
        out.setdefault(a, []).append(b)
    root = verts[-1]
    # Wilson's algorithm: a loop-erased random walk from every vertex to the tree; last[v] = index of the last exit of v
    in_tree, last = {root}, {}
    for u in out:
        w = u
        while w not in in_tree:
            j = rng.randrange(len(out[w]))
            last[w] = j
            w = out[w][j]
        w = u
        while w not in in_tree:
            in_tree.add(w)
            w = out[w][last[w]]
    for u, exits in out.items():                          # the last exit stays last, the others in uniform order
        if u == root:
            rng.shuffle(exits)
        else:
            e = exits.pop(last[u])
            rng.shuffle(exits)
            exits.append(e)
    pos = dict.fromkeys(out, 0)
    w = verts[0]
    res = [w]
    for _ in range(n - m):                                # one step per k-mer
        i = pos[w]
        pos[w] = i + 1
        w = out[w][i]
        res.append(w[-1])
    return "".join(res)


def shuffle_cells(seq: str, k: int, cell: int, rng: random.Random) -> str:
    # cell = 0 (or >= len): one shuffle of the whole sequence; else independent shuffles of consecutive cells of `cell` bp
    if not cell or cell >= len(seq):
        return euler_shuffle(seq, k, rng)
    return "".join(euler_shuffle(seq[i:i + cell], k, rng) for i in range(0, len(seq), cell))


def row_seed(name: str, row: int, k: int, cell: int, seed: int) -> int:
    # one seed per (dataset, row, k, cell, seed): the shuffle of a row does not depend on the other rows or on the workers
    h = hashlib.blake2b(f"{name}|{row}|{k}|{cell}|{seed}".encode(), digest_size=8).digest()
    return int.from_bytes(h, "little")


def _work(args):
    name, start, seqs, k, cell, seed = args
    out, changed, same = [], 0.0, 0
    for i, s in enumerate(seqs, start):
        t = shuffle_cells(s, k, cell, random.Random(row_seed(name, i, k, cell, seed)))
        out.append(t)
        if t == s:
            same += 1
        else:
            changed += sum(a != b for a, b in zip(s, t)) / len(s)
    return out, changed, same


def shuffle_dataset(seqs, k: int, cell: int = 0, seed: int = 0, name: str = "", workers: int = 16, chunk: int = 2000):
    """Shuffle every sequence once (deterministic per row). → (object array of sequences, stats)
    stats: changed_frac = mean fraction of positions whose base changed, unchanged_seqs = fraction of sequences returned
    identical (a small cell or a large k leaves little or no freedom)."""
    seqs = list(seqs)
    jobs = [(name, i, seqs[i:i + chunk], k, cell, seed) for i in range(0, len(seqs), chunk)]
    if workers > 1 and len(jobs) > 1:
        with mp.get_context("fork").Pool(min(workers, len(jobs))) as pool:   # fork: the workers never touch torch
            parts = pool.map(_work, jobs)
    else:
        parts = [_work(j) for j in jobs]
    out = np.empty(len(seqs), dtype=object)
    out[:] = [t for p in parts for t in p[0]]
    n = max(len(seqs), 1)
    stats = {"k": k, "cell": cell, "seed": seed, "changed_frac": sum(p[1] for p in parts) / n,
             "unchanged_seqs": sum(p[2] for p in parts) / n}
    return out, stats
