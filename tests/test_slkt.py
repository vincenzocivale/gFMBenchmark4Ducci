import itertools
import json
import random

import numpy as np
import pytest
import torch

from kmerbench.training_scripts.cli import main
from kmerbench.dataset.data import load_split, make_splits
from kmerbench.models import registry
from kmerbench.models.slkt import (ALPHABET, Channel, SLKTFrontend, channels, encode, featurize, fit_standardizer, get_batch,
                            n_slices, window_centres)


def naive_freqs(seq, ch):
    # reference: windows and k-mers counted one by one with Python strings
    s = "".join(c for c in seq.upper() if c in ALPHABET)
    L, step = len(s), ch.step
    n = int(n_slices(torch.tensor([L]), ch.win, ch.overlap))
    kmers = ["".join(p) for p in itertools.product(ALPHABET, repeat=ch.k)]
    out = []
    for j in range(n):
        start, end = j * step, (L if j == n - 1 else j * step + ch.win)
        c = [s[p:p + ch.k] for p in range(start, end - ch.k + 1)]
        out.append([c.count(km) / max(len(c), 1) for km in kmers])
    return torch.tensor(out)


@pytest.mark.parametrize("ch", [Channel(3, 16, 0.5), Channel(4, 256, 0.3), Channel(2, 10, 0.0), Channel(3, 12, 0.25)])
def test_window_freqs_match_naive_count(ch):
    random.seed(0)
    lengths = [ch.k, ch.win - 1, ch.win, ch.win + ch.step // 2, 3 * ch.win + 7, 41, 600]
    seqs = ["".join(random.choice("ACGT") for _ in range(L)) for L in lengths]
    seqs.append(seqs[-1][:200] + "NNNacgtX" + seqs[-1][200:300])                      # N and others dropped, lowercase kept
    (f,) = featurize(seqs, [ch], device="cpu")
    for i, s in enumerate(seqs):
        ref = naive_freqs(s, ch)
        assert int(f["nslices"][i]) == len(ref)
        assert torch.allclose(f["feats"][i, :len(ref)].float(), ref, atol=1e-3)     # float16 storage
        assert f["feats"][i, len(ref):].abs().sum() == 0


def test_n_slices_tail_rule():
    # w16 step 8: a tail shorter than win/2 extends the last window, a longer one gets its own window
    assert n_slices(torch.tensor([16, 23, 24, 31, 32]), 16, 0.5).tolist() == [1, 1, 2, 2, 3]


def test_window_centres():
    nsl = torch.tensor([4, 2])
    c = window_centres(nsl, torch.tensor([41, 20]), 16, 8, 5)
    assert c[0].tolist() == [8.0, 16.0, 24.0, 32.5, 0.0]
    assert c[1].tolist() == [8.0, 14.0, 0.0, 0.0, 0.0]


def test_encode_drops_non_acgt():
    assert encode(["AcGtN-T"])[0].tolist() == [ALPHABET.index(c) for c in "ACGTT"]


def test_frontend_standardizes_and_ignores_padding():
    chans = channels([3], [16], [0.5])
    seqs = ["ACGT" * 20, "TTGCA" * 5]
    feats = featurize(seqs, chans, device="cpu")
    stats = fit_standardizer(feats, np.array([0, 1]))
    fe = SLKTFrontend(chans, de=8)
    fe.set_standardizer(stats)
    b = get_batch(feats, torch.tensor([0, 1]), "cpu")
    out = fe(b["feats"], b["attn_mask"])[0]
    assert out.shape == (2, b["feats"][0].shape[1], 8)
    b["feats"][0][1, int(b["nslices"][0][1]):] = 7.0                                  # garbage in padding windows
    assert torch.allclose(fe(b["feats"], b["attn_mask"])[0], out)


def test_flat_model_forward_backward():
    chans = channels([4, 3], [256, 16], [0.3, 0.5])
    feats = featurize(["ACGT" * 100, "GATTACA" * 20], chans, device="cpu")
    a = type("A", (), {"de": 16})()
    m = registry()["flat"](chans, 3, a, feats)
    m.frontend.set_standardizer(fit_standardizer(feats, np.array([0, 1])))
    logits = m(get_batch(feats, torch.tensor([0, 1]), "cpu"))
    assert logits.shape == (2, 3)
    logits.sum().backward()


def toy_data(root):
    rng = random.Random(0)
    for name in ("cat/a", "cat/b"):
        d = root / name
        d.mkdir(parents=True)
        rows = [("".join(rng.choice("ACGT") for _ in range(30)), rng.choice(["neg", "pos"])) for _ in range(50)]
        (d / "train.csv").write_text("sequence,label\n" + "".join(f"{s},{l}\n" for s, l in rows))
        (d / "test.csv").write_text("sequence,label\nACGT,neg\n")


def test_splits_frozen_and_checked(tmp_path):
    toy_data(tmp_path / "data")
    npz, man = tmp_path / "val_idx.npz", tmp_path / "splits.json"
    assert make_splits(tmp_path / "data", npz, man) == ["cat/a", "cat/b"]
    with pytest.raises(FileExistsError):
        make_splits(tmp_path / "data", npz, man)
    seqs, y, n_classes, fit, val = load_split("cat/a", tmp_path / "data", npz, man)
    assert len(val) == 5 and len(fit) == 45 and not set(fit) & set(val) and n_classes == 2
    assert json.loads(man.read_text())["datasets"]["cat/a"]["n_val"] == 5
    f = tmp_path / "data/cat/a/train.csv"
    f.write_text(f.read_text() + "ACGT,neg\n")                                        # data changed after the split
    with pytest.raises(ValueError):
        load_split("cat/a", tmp_path / "data", npz, man)


def test_dry_run(capsys):
    main(["val", "--config", "configs/slkt_flat.yaml", "--datasets", "iDNA_ABF/5mC", "--dry-run"])
    out = capsys.readouterr().out
    assert "output folder: results/val_flat_k4-3_w256-16_o0.3-0.5_de128" in out
    assert "k4 w256 o0.3 step 179 (256 k-mers)" in out and "k3 w16 o0.5 step 8 (64 k-mers)" in out
    main(["val", "--config", "configs/slkt_flat.yaml", "--datasets", "x", "--no-bf16", "--dry-run"])
    assert "output folder: results/val_flat_k4-3_w256-16_o0.3-0.5_de128_fp32" in capsys.readouterr().out
    main(["pes"])
    assert "rope" in capsys.readouterr().out
