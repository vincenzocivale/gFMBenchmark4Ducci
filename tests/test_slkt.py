import itertools
import json
import random

import numpy as np
import pytest
import torch

from training_scripts.cli import main
from training_scripts.data import load_split, make_splits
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


def test_global_channel_counts_whole_sequence():
    # win 0: one window per sequence, frequencies over all its k-mers, centre at L/2
    random.seed(1)
    seqs = ["".join(random.choice("ACGT") for _ in range(L)) for L in (3, 41, 600, 5000)]
    ch = Channel(3, 0, 0.0)
    (f,) = featurize(seqs, [ch], device="cpu")
    assert f["feats"].shape[1] == 1 and f["nslices"].tolist() == [1, 1, 1, 1]
    assert f["centre"][:, 0].tolist() == [len(s) / 2 for s in seqs]
    kmers = ["".join(p) for p in itertools.product(ALPHABET, repeat=3)]
    for i, s in enumerate(seqs):
        c = [s[p:p + 3] for p in range(len(s) - 2)]
        ref = torch.tensor([c.count(km) / len(c) for km in kmers])
        assert torch.allclose(f["feats"][i, 0].float(), ref, atol=1e-3)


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
    m = registry()["flat"].build(chans, 3, a, feats)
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


def toy_extra(d, n_train=40, n_dev=10):
    rng = random.Random(1)
    d.mkdir(parents=True)
    for split, n in (("train", n_train), ("dev", n_dev)):
        rows = [("".join(rng.choice("ACGT") for _ in range(30)), ["x", "y", "z"][i % 3]) for i in range(n)]
        (d / f"{split}.csv").write_text("sequence,label\n" + "".join(f"{s},{l}\n" for s, l in rows))


def test_splits_frozen_and_checked(tmp_path):
    toy_data(tmp_path / "data")
    npz, man = tmp_path / "val_idx.npz", tmp_path / "splits.json"
    assert make_splits(tmp_path / "data", npz, man, extra={}) == ["cat/a", "cat/b"]
    assert make_splits(tmp_path / "data", npz, man, extra={}) == []                    # nothing new: unchanged
    seqs, y, n_classes, fit, val = load_split("cat/a", tmp_path / "data", npz, man, extra={})
    assert len(val) == 5 and len(fit) == 45 and not set(fit) & set(val) and n_classes == 2
    assert json.loads(man.read_text())["datasets"]["cat/a"]["n_val"] == 5
    f = tmp_path / "data/cat/a/train.csv"
    f.write_text(f.read_text() + "ACGT,neg\n")                                        # data changed after the split
    with pytest.raises(ValueError):
        load_split("cat/a", tmp_path / "data", npz, man, extra={})


def test_extra_task_uses_official_dev_and_keeps_frozen_entries(tmp_path):
    toy_data(tmp_path / "data")
    npz, man = tmp_path / "val_idx.npz", tmp_path / "splits.json"
    make_splits(tmp_path / "data", npz, man, extra={})
    before = json.loads(man.read_text())["datasets"]
    extra = {"plus/t": str(tmp_path / "plus_t")}
    toy_extra(tmp_path / "plus_t")
    assert make_splits(tmp_path / "data", npz, man, extra=extra) == ["plus/t"]       # only the new task is added
    after = json.loads(man.read_text())["datasets"]
    assert all(after[k] == v for k, v in before.items())
    seqs, y, n_classes, fit, val = load_split("plus/t", tmp_path / "data", npz, man, extra=extra)
    assert len(seqs) == 50 and fit.tolist() == list(range(40)) and val.tolist() == list(range(40, 50)) and n_classes == 3
    assert after["plus/t"]["validation"] == "official dev.csv" and "dev_csv_sha256" in after["plus/t"]


def test_dry_run(capsys):
    main(["val", "--config", "configs/slkt_transformer.yaml", "--datasets", "iDNA_ABF/5mC", "--dry-run"])
    assert "output folder: results/val_transformer_k4-3_w256-16_o0.3-0.5_de128_L2_H4_ffn4_rope\n" in capsys.readouterr().out
    main(["val", "--config", "configs/slkt_flat.yaml", "--datasets", "iDNA_ABF/5mC", "--dry-run"])
    out = capsys.readouterr().out
    assert "output folder: results/val_flat_k4-3_w256-16_o0.3-0.5_de128" in out
    assert "k4 w256 o0.3 step 179 (256 k-mers)" in out and "k3 w16 o0.5 step 8 (64 k-mers)" in out
    main(["val", "--config", "configs/slkt_flat.yaml", "--datasets", "x", "--no-bf16", "--dry-run"])
    assert "output folder: results/val_flat_k4-3_w256-16_o0.3-0.5_de128_fp32" in capsys.readouterr().out
    main(["pes"])
    assert "rope" in capsys.readouterr().out


def tiny_batch(chans):
    feats = featurize(["ACGT" * 150, "GATTACA" * 30, "TTGCAAC" * 12], chans, device="cpu")
    return feats, get_batch(feats, torch.tensor([0, 1, 2]), "cpu")


@pytest.mark.parametrize("pe", ["none", "sinusoidal", "rope", "alibi", "t5", "enformer", "cpe", "helix", "fire"])
def test_transformer_forward_backward_and_padding(pe):
    from kmerbench.models.transformer import Transformer
    chans = channels([4, 3], [256, 16], [0.3, 0.5])
    feats, b = tiny_batch(chans)
    torch.manual_seed(0)
    m = Transformer(chans, 3, de=16, layers=2, heads=4, ffn_mult=2, pe=pe).eval()
    m.frontend.set_standardizer(fit_standardizer(feats, np.array([0, 1, 2])))
    out = m(b)
    assert out.shape == (3, 3) and torch.isfinite(out).all()
    n = int(b["nslices"][1][2])                                                       # shortest sequence, fine channel
    b["feats"][1][2, n:] = 5.0                                                        # garbage in its padding windows
    assert torch.allclose(m(b), out, atol=1e-5)
    m.train(); m(b).sum().backward()


def test_transformer_rejects_index_only_pe():
    from kmerbench.models.transformer import Transformer
    with pytest.raises(ValueError):
        Transformer(channels([3], [16], [0.5]), 2, de=16, pe="learned")


def test_length_bands_and_table():
    import pandas as pd
    from training_scripts.report import length_band, mcc_table
    assert [length_band(x) for x in (41, 101, 500, 5000)] == ["<60 bp", "60-400 bp", "400-2000 bp", ">=2000 bp"]
    s = pd.DataFrame({"MCC_mean": [0.2, 0.4, 0.9], "MCC_std": [0.01, 0.03, 0.02],
                      "length_band": ["<60 bp", "<60 bp", ">=2000 bp"]})
    t = mcc_table(s).set_index("band")
    assert t.loc["all", "n_datasets"] == 3 and abs(t.loc["<60 bp", "MCC"] - 0.3) < 1e-9 and t.loc["60-400 bp", "n_datasets"] == 0


def test_aggregate_reads_runs(tmp_path):
    import pandas as pd
    from training_scripts.aggregate import aggregate
    for run, mcc in (("val_a", 0.5), ("val_b", 0.7)):
        d = tmp_path / run
        d.mkdir()
        pd.DataFrame({"dataset": ["x/y", "GUE_plus/virus_species_40"], "median_len": [41.0, 5000.0],
                      "length_band": ["<60 bp", ">=2000 bp"], "MCC_s42": [mcc, mcc], "MCC_mean": [mcc, mcc],
                      "MCC_std": [0.0, 0.0]}).to_csv(d / "val_summary.csv", index=False)
        cfg = {"model": "transformer", "k": [4, 3], "wins": [256, 16], "overlap": [0.3, 0.5], "de": 128, "layers": 2,
               "heads": 4, "ffn_mult": 4, "pe": "rope"}
        (d / "x__y__s42.json").write_text(json.dumps({"precision": "bf16", "config": cfg}))
    t = aggregate(tmp_path)
    assert t.run.tolist() == ["val_b", "val_a"] and not t.complete.any() and t.seeds.tolist() == [1, 1]
    assert (tmp_path / "aggregate.csv").exists() and "| run |" in (tmp_path / "aggregate.md").read_text()


@pytest.mark.parametrize("pe", ["rope", "none", "alibi"])
def test_cnn_forward_and_padding_invariance(pe):
    from kmerbench.models import cnn
    torch.manual_seed(0)
    m = cnn.CNN(3, de=16, conv_kernel=7, pool_stages=3, layers=2, heads=4, ffn_mult=2, pe=pe).eval()
    seqs = ["ACGTNACGTTGCA" * 3, "GATTACA" * 40]
    data = cnn.encode(seqs)
    both = m(cnn.get_batch(data, torch.tensor([0, 1]), "cpu"))
    alone = m(cnn.get_batch(cnn.encode(seqs[:1]), torch.tensor([0]), "cpu"))
    assert both.shape == (2, 3) and torch.allclose(both[0], alone[0], atol=1e-5)    # batch padding does not matter
    x, pos, valid = m.tokens(cnn.get_batch(data, torch.tensor([0, 1]), "cpu"))
    assert x.shape[1] == -(-280 // 8) and valid[0].sum() == -(-39 // 8) and pos[0, 0] == 4.0
    m.train(); m(cnn.get_batch(data, torch.tensor([0, 1]), "cpu")).sum().backward()


@pytest.mark.parametrize("block,width,stage_blocks,stages", [("simple", 24, 2, 3), ("ntv3", None, 1, 3),
                                                                ("ntv3", 32, 2, 5), ("ntv3", None, 1, 7)])
def test_cnn_blocks_padding_invariance(block, width, stage_blocks, stages):
    from kmerbench.models import cnn
    torch.manual_seed(0)
    m = cnn.CNN(2, de=16, conv_kernel=7, pool_stages=stages, layers=1, heads=4, ffn_mult=2, block=block, width=width,
                stage_blocks=stage_blocks).eval()
    seqs = ["ACGTNACGTTGCA" * 3, "GATTACA" * 40, "ACG"]
    data = cnn.encode(seqs)
    both = m(cnn.get_batch(data, torch.tensor([0, 1, 2]), "cpu"))
    for i in range(3):
        alone = m(cnn.get_batch(cnn.encode(seqs[i:i + 1]), torch.tensor([0]), "cpu"))
        assert torch.allclose(both[i], alone[0], atol=1e-5)                          # batch padding does not matter
    f = 2 ** stages
    x, pos, valid = m.tokens(cnn.get_batch(data, torch.tensor([0, 1, 2]), "cpu"))
    assert x.shape == (3, -(-280 // f), 16) and valid[0].sum() == -(-39 // f) and valid[2].sum() == 1
    assert pos[0, 0] == f / 2
    m.train(); m(cnn.get_batch(data, torch.tensor([0, 1]), "cpu")).sum().backward()


def test_cnn_ntv3_channels_and_avgpool_ignores_padding():
    from kmerbench.models import cnn

    ch = cnn.ntv3_channels(128, 7)
    assert len(ch) == 8 and ch[0] == 32 and ch[-1] == 128 and ch == sorted(ch)
    m = cnn.CNN(2, de=16, pool_stages=1, layers=1, heads=4, block="ntv3")
    x = torch.tensor([[[1.0, 3.0, 5.0, 0.0]]]); mask = torch.tensor([[[1.0, 1.0, 1.0, 0.0]]])
    y, my = m.downsample(x, mask)
    assert torch.allclose(y, torch.tensor([[[2.0, 5.0]]])) and my.tolist() == [[[1.0, 1.0]]]   # 5, not (5 + 0) / 2


def test_cnn_dry_run_and_queue_configs(capsys):
    main(["val", "--config", "configs/cnn_search/1_simple_x8.yaml", "--datasets", "x", "--dry-run"])
    assert "output folder: results/val_cnn_de128_conv15_pool8_L2_H4_ffn4_rope_warmup1000\n" in capsys.readouterr().out
    main(["val", "--config", "configs/cnn_search/1_simple_x8.yaml", "--datasets", "x", "--dry-run", "--cnn-block",
          "ntv3", "--pool-stages", "7", "--cnn-width", "256", "--stage-blocks", "2", "--warmup-steps", "0"])
    assert "results/val_cnn_de128_conv15_pool128_ntv3_width256_x2blocks_L2_H4_ffn4_rope\n" in capsys.readouterr().out
    main(["val", "--config", "configs/window_search/7_w16-64-256.yaml", "--datasets", "x", "--dry-run"])
    out = capsys.readouterr().out
    assert "results/val_transformer_k3-4_w16-64-256_o0.5-0.3_de128_L2_H4_ffn4_rope" in out and "k3 w64 o0.5 step 32" in out


def test_warmup_schedule_ramps_then_constant():
    # train_one's schedule: lr grows linearly over warmup_steps optimizer steps, then stays at lr
    import torch
    opt = torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))], lr=1e-3)
    warm = 4
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda step: min(1.0, (step + 1) / warm) if warm else 1.0)
    lrs = []
    for _ in range(6):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step()
        sched.step()
    assert [round(v / 1e-3, 2) for v in lrs] == [0.25, 0.5, 0.75, 1.0, 1.0, 1.0]


def test_fit_waits_min_epochs_on_a_plateau():
    from training_scripts.train import fit
    curve = iter([0.0] * 20 + [0.5, 0.6] + [0.6] * 50)                                  # plateau, then learning
    best, best_epoch, hist = fit(100, 10, lambda: {}, lambda: next(curve), lambda: None, lambda s: None, min_epochs=30)
    assert best == 0.6 and best_epoch == 21 and len(hist) == 32                       # patience counts after the plateau
    curve = iter([0.0] * 100)
    best, best_epoch, hist = fit(100, 10, lambda: {}, lambda: next(curve), lambda: None, lambda s: None)
    assert len(hist) == 11                                                            # without it: stops on the plateau
