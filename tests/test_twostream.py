import numpy as np
import torch

from kmerbench.models import cnn
from kmerbench.models.slkt import channels, featurize, fit_standardizer
from kmerbench.models.twostream import TwoStream
from training_scripts.cli import main
from training_scripts.train import batches, prepare
from kmerbench.models import registry

SEQS = ["ACGT" * 150, "GATTACA" * 30, "TTGCAAC" * 12]
CH = channels([4, 3], [256, 16], [0.3, 0.5])


def setup(seqs, de=16):
    feats = featurize(seqs, CH, device="cpu")
    torch.manual_seed(0)
    m = TwoStream(CH, 3, de=de, conv_kernel=7, pool_stages=3, layers=2, heads=4, ffn_mult=2).eval()
    m.frontend.set_standardizer(fit_standardizer(feats, np.arange(len(seqs))))
    return m, (feats, cnn.encode(seqs))


def batch(data, rows):
    return next(batches(data, np.zeros(10, int), np.asarray(rows), len(rows), False, None, "cpu"))[0]


def test_forward_backward():
    m, data = setup(SEQS)
    out = m(batch(data, [0, 1, 2]))
    assert out.shape == (3, 3) and torch.isfinite(out).all()
    m.train(); m(batch(data, [0, 1, 2])).sum().backward()
    assert m.stream.grad is not None and m.frontend.embed[0][0].weight.grad is not None
    assert m.stem.first.weight.grad is not None and not hasattr(m.stem, "encoder")


def test_padding_invariance():
    m, data = setup(SEQS)
    both = m(batch(data, [0, 1, 2]))
    for i in range(3):
        assert torch.allclose(m(batch(data, [i]))[0], both[i], atol=1e-5)


def test_non_acgt_runs():
    seqs = ["ACGTNNNNNNNNACGT" * 20, "NNNNNNNNNNNN", SEQS[1][:150] + "RYacgtn" + SEQS[1][150:]]
    m, data = setup(seqs)
    out = m(batch(data, [0, 1, 2]))
    assert torch.isfinite(out).all()
    m.train(); m(batch(data, [0, 1, 2])).sum().backward()


def test_prepare_and_dry_run(capsys):
    mod = registry()["twostream"]
    (feats, data), stats = prepare(mod, SEQS, CH, np.arange(3), "cpu")
    assert len(stats) == 2 and data["ids"].shape[0] == 3 and len(feats) == 2
    for cfg, folder in [("ts_k4_w64", "results/twostream/ts_k4_w64"), ("ts_w16-64-256", "results/twostream/ts_w16-64-256")]:
        main(["val", "--config", f"configs/twostream/{cfg}.yaml", "--datasets", "x", "--dry-run"])
        assert f"output folder: {folder}\n" in capsys.readouterr().out
    main(["val", "--config", "configs/twostream/ts_k4_w64.yaml", "--out", "", "--datasets", "x", "--dry-run"])
    assert "output folder: results/val_twostream_k4_w64_o0.0_de128_conv15_pool8_L2_H4_ffn4_rope\n" in capsys.readouterr().out
