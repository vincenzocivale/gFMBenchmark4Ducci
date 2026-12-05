import re
from argparse import Namespace

import pytest
import torch
import yaml

from kmerbench.models import cnn
from training_scripts.cli import main, parse
from training_scripts.train import default_out, load_init

ARCH = dict(de=16, layers=2, heads=2, ffn_mult=2, conv_kernel=7, pool_stages=3)


def toy_ckpt(path, **over):
    cfg = {**ARCH, **over}
    torch.manual_seed(1)
    net = cnn.CNN(1, cfg["de"], cfg["conv_kernel"], cfg["pool_stages"], cfg["layers"], cfg["heads"], cfg["ffn_mult"])
    sd = {"net." + k: v for k, v in net.state_dict().items()}
    sd["other_head.weight"] = torch.zeros(3)
    torch.save({"model": sd, "config": cfg, "step": 77}, path)
    return sd


def args(path, **over):
    return Namespace(**{**ARCH, "init_from": str(path), **over})


def fresh(n_classes=3):
    torch.manual_seed(2)
    return cnn.CNN(n_classes, **{k: v for k, v in ARCH.items() if k != "layers"}, layers=ARCH["layers"])


def test_load_weights_not_head(tmp_path):
    sd = toy_ckpt(tmp_path / "model.pt")
    m = fresh()
    head = m.encoder.head.weight.clone()
    assert load_init(m, args(tmp_path / "model.pt")) == 77
    for k, v in m.state_dict().items():
        if not k.startswith("encoder.head."):
            assert torch.equal(v, sd["net." + k]), k
    assert torch.equal(m.encoder.head.weight, head)


@pytest.mark.parametrize("opt", ["layers", "de"])
def test_architecture_mismatch_refused(tmp_path, opt):
    toy_ckpt(tmp_path / "model.pt")
    with pytest.raises(AssertionError, match=opt):
        load_init(fresh(), args(tmp_path / "model.pt", **{opt: ARCH[opt] * 2}))


def test_missing_key_refused(tmp_path):
    toy_ckpt(tmp_path / "model.pt")
    ck = torch.load(tmp_path / "model.pt", weights_only=True)
    del ck["model"]["net.first.weight"]
    torch.save(ck, tmp_path / "model.pt")
    with pytest.raises(AssertionError, match="first.weight missing"):
        load_init(fresh(), args(tmp_path / "model.pt"))


def dry(capsys, *argv):
    main(["val", "--dry-run", "--datasets", "x", *argv])
    return re.search(r"output folder: (\S+)", capsys.readouterr().out).group(1)


def test_dry_run_configs(tmp_path, capsys):
    assert dry(capsys, "--config", "configs/finetune/cnn_L4_shuffle_k3_c64.yaml") == "results/finetune/cnn_L4_shuffle_k3_c64"
    cfg = yaml.safe_load(open("configs/finetune/cnn_L4_mlm.yaml"))
    del cfg["out"]
    (tmp_path / "c.yaml").write_text(yaml.dump(cfg))
    out = dry(capsys, "--config", str(tmp_path / "c.yaml"))
    assert "_init-mlm_r30" in out and out.endswith("_init-mlm_r30")
    assert dry(capsys, "--model", "cnn", "--init-from", "x/y/model.pt", "--shuffle-k", "3").endswith("_init-y_shufk3")


def test_init_from_only_for_cnn():
    with pytest.raises(AssertionError, match="only for --model cnn"):
        main(["val", "--dry-run", "--datasets", "x", "--model", "transformer", "--init-from", "x/model.pt"])


def test_default_out_unchanged_without_init():
    a = parse(["val", "--model", "cnn"])
    assert a.init_from is None and "_init" not in default_out(a)


def test_encoder_lr_mult_groups_and_folder(capsys):
    from training_scripts.cli import parse
    from training_scripts.train import default_out
    a = parse(["val", "--model", "cnn", "--encoder-lr-mult", "0.1"])
    assert a.encoder_lr_mult == 0.1 and default_out(a).endswith("_elr0.1")
    assert "_elr" not in default_out(parse(["val", "--model", "cnn"]))


def test_centre_pooling_reads_the_middle_and_ignores_padding():
    import torch
    from kmerbench.models import cnn
    torch.manual_seed(0)
    m = cnn.CNN(2, 32, 5, 2, 1, 2, 2).eval()
    m.encoder.set_pool("cls+centre")
    assert m.encoder.head.in_features == 64
    seqs = ["ACGT" * 40, "GATTACA" * 10]
    data = cnn.encode(seqs)
    both = m(cnn.get_batch(data, torch.arange(2), "cpu"))
    alone = m(cnn.get_batch(cnn.encode(seqs[1:]), torch.arange(1), "cpu"))
    assert torch.allclose(both[1], alone[0], atol=1e-5)


def test_cnndual_loads_only_the_pretrained_copy(tmp_path):
    import argparse, torch
    from kmerbench.models import cnndual
    from shuffle_pretrain.models import Discriminator
    from training_scripts.cli import parse
    from training_scripts.train import load_init
    a = parse(["val", "--model", "cnndual", "--layers", "1", "--de", "32", "--heads", "2", "--pool", "cls+centre"])
    torch.manual_seed(0)
    d = Discriminator(64, de=32, layers=1, heads=2)
    cfg = {k: getattr(a, k) for k in ("de", "layers", "heads", "ffn_mult", "conv_kernel", "pool_stages")}
    torch.save({"model": d.state_dict(), "config": cfg, "step": 7}, tmp_path / "model.pt")
    a.init_from = str(tmp_path / "model.pt")
    m = cnndual.build(None, 2, a, None)
    assert load_init(m.pre, a) == 7
    assert torch.equal(m.pre.first.weight, d.net.first.weight) and not torch.equal(m.fresh.first.weight, d.net.first.weight)
    assert m.head.in_features == 4 * 32
    data = __import__("kmerbench.models.cnn", fromlist=["cnn"]).encode(["ACGT" * 30])
    from kmerbench.models.cnn import get_batch
    assert m(get_batch(data, torch.arange(1), "cpu")).shape == (1, 2)
