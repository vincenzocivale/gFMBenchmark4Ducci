import functools
import itertools
import random

import pytest
import torch

from training_scripts.cli import main
from kmerbench.models.slkt import Channel, featurize
from kmerbench.shuffle import euler_shuffle, kmer_counts, shuffle_cells, shuffle_dataset


def rand_seq(n, alphabet="ACGT", seed=0):
    r = random.Random(seed)
    return "".join(r.choice(alphabet) for _ in range(n))


@pytest.mark.parametrize("k", [1, 2, 3, 4, 6])
def test_shuffle_keeps_kmer_counts_and_ends(k):
    rng = random.Random(1)
    for n, alphabet in ((1, "ACGT"), (k, "ACGT"), (k + 1, "ACGT"), (41, "ACGT"), (300, "ACGT"), (300, "AC"), (200, "ACGTN")):
        s = rand_seq(n, alphabet, seed=n + k)
        t = euler_shuffle(s, k, rng)
        assert len(t) == len(s) and kmer_counts(t, k) == kmer_counts(s, k)
        assert t[:k - 1] == s[:k - 1] and (k == 1 or t[len(t) - k + 1:] == s[len(s) - k + 1:])
        for j in range(1, k):                                     # shorter words are kept as well
            assert kmer_counts(t, j) == kmer_counts(s, j)
    assert euler_shuffle(rand_seq(300), 2, random.Random(3)) != rand_seq(300)      # and it does move things


@functools.lru_cache(None)
def fiber_of(seq, k):
    # the fiber by brute force: every string over the same alphabet with the same k-mer counts and the same first (k-1)-mer
    target, alphabet = kmer_counts(seq, k), sorted(set(seq))
    return tuple(sorted("".join(p) for p in itertools.product(alphabet, repeat=len(seq))
                        if "".join(p[:k - 1]) == seq[:k - 1] and kmer_counts("".join(p), k) == target))


RICH = [("AACACCAACCACA", 2), ("ACCABCABBA", 2), ("AACAACACAACAAC", 3), ("AACCACCAACACCA", 3)]


@pytest.mark.parametrize("seq,k", RICH + [("AAAAC", 2), ("ACGTACGT", 4)])
def test_shuffle_is_uniform_over_the_fiber(seq, k):
    fiber = fiber_of(seq, k)
    assert seq in fiber
    rng, n = random.Random(0), 400 * len(fiber)
    hits = dict.fromkeys(fiber, 0)
    for _ in range(n):
        hits[euler_shuffle(seq, k, rng)] += 1                     # KeyError = a sequence outside the fiber
    expected = n / len(fiber)
    chi2 = sum((h - expected) ** 2 / expected for h in hits.values())
    df = max(len(fiber) - 1, 1)
    assert min(hits.values()) > 0
    assert chi2 < df + 6 * (2 * df) ** 0.5 + 10, (len(fiber), chi2)        # loose bound: fails for a biased sampler


def test_the_brute_force_fibers_are_not_trivial():
    sizes = [len(fiber_of(seq, k)) for seq, k in RICH]
    assert all(n >= 4 for n in sizes), sizes


def test_cells_keep_cell_counts_borders_and_global_counts():
    s, k, cell = rand_seq(203, seed=5), 3, 16
    t = shuffle_cells(s, k, cell, random.Random(2))
    assert t != s and len(t) == len(s) and kmer_counts(t, k) == kmer_counts(s, k)     # k-mers across the borders included
    for i in range(0, len(s), cell):
        a, b = s[i:i + cell], t[i:i + cell]
        assert kmer_counts(a, k) == kmer_counts(b, k) and a[:k - 1] == b[:k - 1] and a[-(k - 1):] == b[-(k - 1):]
    assert shuffle_cells(s, k, 0, random.Random(2)) == euler_shuffle(s, k, random.Random(2))   # cell 0 = whole sequence
    assert shuffle_cells(s, 6, 4, random.Random(2)) == s                              # cells shorter than k: nothing moves


@pytest.mark.parametrize("ch,k,cell", [(Channel(3, 16, 0.0), 3, 16), (Channel(3, 32, 0.5), 3, 16), (Channel(2, 16, 0.0), 3, 16),
                                       (Channel(4, 64, 0.0), 4, 64), (Channel(4, 0, 0.0), 4, 0), (Channel(3, 64, 0.0), 4, 16)])
def test_slkt_features_do_not_see_the_shuffle(ch, k, cell):
    # an SLKT channel whose windows are unions of cells, with words no longer than the shuffle's k, gets the same input
    seqs = [rand_seq(n, seed=n) for n in (64, 100, 257, 600, 1000)]
    rng = random.Random(4)
    shuffled = [shuffle_cells(s, k, cell, rng) for s in seqs]
    assert shuffled != seqs                                        # at least one sequence moved
    (f,), (g,) = featurize(seqs, [ch], device="cpu"), featurize(shuffled, [ch], device="cpu")
    assert torch.equal(f["nslices"], g["nslices"]) and torch.allclose(f["feats"].float(), g["feats"].float(), atol=1e-6)


def test_slkt_features_see_a_shuffle_that_does_not_match_them():
    seqs = [rand_seq(600, seed=7)]
    shuffled = [shuffle_cells(seqs[0], 3, 64, random.Random(4))]
    (f,), (g,) = (featurize(x, [Channel(3, 16, 0.5)], device="cpu") for x in (seqs, shuffled))   # finer windows than the cells
    assert not torch.allclose(f["feats"].float(), g["feats"].float(), atol=1e-6)


def test_shuffle_dataset_is_deterministic_and_reports_freedom():
    seqs = [rand_seq(41 + i % 7, seed=i) for i in range(50)]
    a, sa = shuffle_dataset(seqs, 2, 0, seed=0, name="d", workers=1)
    b, sb = shuffle_dataset(seqs, 2, 0, seed=0, name="d", workers=4, chunk=7)          # rows do not depend on the workers
    assert a.tolist() == b.tolist() and sa == sb and a.dtype == object and len(a) == 50
    assert shuffle_dataset(seqs, 2, 0, seed=1, name="d", workers=1)[0].tolist() != a.tolist()
    assert 0.2 < sa["changed_frac"] < 0.8 and sa["unchanged_seqs"] < 0.2
    _, s6 = shuffle_dataset(seqs, 6, 0, name="d", workers=1)                          # 6-mers on 41 bp: almost no freedom
    assert s6["unchanged_seqs"] > 0.9 and s6["changed_frac"] < 0.02


def test_shuffle_dry_run_and_configs(capsys):
    main(["val", "--config", "configs/ceilings/cnn_k3_c64.yaml", "--datasets", "x", "--dry-run"])
    out = capsys.readouterr().out
    assert "output folder: results/ceilings/cnn_k3_c64\n" in out and '"shuffle_k": 3' in out and '"shuffle_cell": 64' in out
    main(["val", "--config", "configs/cnn_search/1_simple_x8.yaml", "--datasets", "x", "--dry-run", "--shuffle-k", "4",
          "--shuffle-cell", "256"])
    assert "results/val_cnn_de128_conv15_pool8_L2_H4_ffn4_rope_shufk4c256\n" in capsys.readouterr().out
    main(["val", "--config", "configs/slkt_transformer.yaml", "--datasets", "x", "--dry-run", "--shuffle-k", "6"])
    assert "_rope_shufk6\n" in capsys.readouterr().out
