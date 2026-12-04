import json
import random

import numpy as np
import torch

from kmerbench.shuffle import kmer_counts
from shuffle_pretrain.__main__ import main
from shuffle_pretrain.data import Stream, Windows
from shuffle_pretrain.genome import BLOCK, LETTERS, encode, prepare, window_starts
from shuffle_pretrain.models import Discriminator, KmerLinear


def toy_genome(tmp_path, n=64 * 400):
    r = random.Random(0)
    seqs = {c: "".join(r.choice("ACGT") for _ in range(n)) for c in ("chr1", "chr8")}
    s = seqs["chr1"]
    s = s[:640] + "N" * 64 + s[704:1280] + s[1280:1920].lower() + s[1920:]          # an N block and a soft-masked stretch
    seqs["chr1"] = s
    fa = tmp_path / "g.fa"
    fa.write_text("".join(f">{c} extra\n" + "\n".join(v[i:i + 50] for i in range(0, len(v), 50)) + "\n" for c, v in seqs.items())
                  + ">chrUn_x\nACGT\n")
    prepare(fa, tmp_path / "g", chroms=["chr1", "chr8"])
    return seqs, tmp_path / "g"


def test_genome_arrays_blocks_and_window_starts(tmp_path):
    seqs, g = toy_genome(tmp_path)
    x = np.load(g / "chr1.npy")
    assert len(x) == len(seqs["chr1"]) and x.dtype == np.uint8
    assert LETTERS[x[:640] & 3].tobytes().decode() == seqs["chr1"][:640]
    assert (x[640:704] == 4).all() and (x[1280:1920] >= 8).all() and (x[1920:2000] < 8).all()
    assert encode(b"ACGTacgtNn\nX").tolist() == [0, 1, 2, 3, 8, 9, 10, 11, 4, 12, 4]
    blocks = np.load(g / "blocks.npz")
    assert blocks["chr1_n"][10] == 64 and blocks["chr1_n"].sum() == 64 and blocks["chr1_low"][20:30].tolist() == [64] * 10
    L = 4 * BLOCK
    clean = window_starts(blocks, "chr1", L, 0.0)
    assert not any(s < 1920 and s + L > 1280 for s in clean) and not any(s < 704 and s + L > 640 for s in clean)
    anyrep = window_starts(blocks, "chr1", L, 1.0)
    assert len(anyrep) > len(clean) and not any(s < 704 and s + L > 640 for s in anyrep)      # N never allowed
    assert 1280 in anyrep and 1280 not in clean and (clean % BLOCK == 0).all()


def test_windows_labels_match_the_cells(tmp_path):
    seqs, g = toy_genome(tmp_path)
    w = Windows(g, ["chr8"], length=256, k=3, cell=64, p_shuffle=0.5, max_repeat=0.0)
    b = w.batch(40, random.Random(1))
    assert b["ids"].shape == (40, 256) and b["labels"].shape == (40, 4) and b["repeat"].shape == (40, 4)
    assert 0.2 < b["labels"].mean() < 0.8 and b["ids"].min() >= 0 and b["ids"].max() <= 3
    for ids, lab, start in zip(b["ids"], b["labels"], b["start"]):
        got = LETTERS[ids.astype(np.uint8)].tobytes().decode()
        ref = seqs["chr8"][start:start + 256]
        for c in range(4):
            a, t = ref[c * 64:(c + 1) * 64], got[c * 64:(c + 1) * 64]
            assert (a != t) == bool(lab[c]) and kmer_counts(a, 3) == kmer_counts(t, 3)
            assert a[:2] == t[:2] and a[-2:] == t[-2:]
    assert w.batch(3, random.Random(1))["ids"].tolist() == w.batch(3, random.Random(1))["ids"].tolist()
    it = iter(Stream(w, 5, seed=0))
    assert next(it)["ids"].shape == (5, 256)


def test_kmer_linear_counts_longer_words():
    m = KmerLinear(cell=16, jmin=4, jmax=5)
    with torch.no_grad():
        m.w[0].weight[int("0123", 4)] = 1.0                              # the 4-mer ACGT
        m.w[1].weight[int("00000", 4)] = 10.0                            # the 5-mer AAAAA
    seq = "ACGTACGTTTTTTTTT" + "AAAAAAGGGGGGACGT"
    ids = torch.tensor([["ACGT".index(c) for c in seq]])
    assert m(ids).tolist() == [[2.0, 21.0]]                               # words across the cell border are not counted


def test_kmer_bag_ignores_where_the_words_are():
    from shuffle_pretrain.models import KmerBag, jmer_codes
    torch.manual_seed(0)
    m = KmerBag(cell=16, jmin=4, jmax=4, dim=8).eval()
    a = torch.tensor([["ACGT".index(c) for c in "AAAACCCCGGGGTTTT"]])
    assert jmer_codes(a.view(1, 1, 16), 4)[0, 0, :2].tolist() == [0, 1]              # AAAA, AAAC
    words = [a[0, i:i + 4] for i in range(0, 16, 4)]
    b = torch.cat([words[2], words[0], words[3], words[1]])[None]                    # same four 4-mers at 0, 4, 8, 12 only if
    assert m(a).shape == (1, 1)                                                       # we count aligned words: check the bag
    bag = lambda x: sorted(jmer_codes(x.view(1, 1, 16), 4).flatten().tolist())
    c = a.flip(-1)                                                                    # another sequence, another bag
    assert bag(a) != bag(c) and not torch.allclose(m(a), m(c))
    x = torch.randint(0, 4, (2, 32))
    y = x.clone()
    y[0, :16], y[0, 16:] = x[0, 16:], x[0, :16]                                       # swap the two cells of row 0
    assert torch.allclose(m(x)[0].flip(0), m(y)[0], atol=1e-6)                        # a cell's logit depends on that cell only


def test_discriminator_shapes_and_gradient():
    torch.manual_seed(0)
    m = Discriminator(cell=64, de=32, layers=1, heads=2)
    ids = torch.randint(0, 4, (3, 256))
    z = m(ids)
    assert z.shape == (3, 4)
    z.sum().backward()
    assert all(p.grad is not None for n, p in m.named_parameters() if "cls" not in n)
    assert m.token_states(ids).shape == (3, 1 + 32, 32)
    from shuffle_pretrain.models import CellOnly
    c = CellOnly(cell=64, de=32, layers=1, heads=2).eval()
    other = ids.clone()
    other[:, 64:] = torch.randint(0, 4, (3, 192))                        # change every cell but the first
    assert c(ids).shape == (3, 4) and torch.allclose(c(ids)[:, 0], c(other)[:, 0], atol=1e-5)   # a cell does not see the others
    m.eval()
    assert not torch.allclose(m(ids)[:, 0], m(other)[:, 0], atol=1e-5)   # the full model does


def test_train_cli_runs_and_is_resumable(tmp_path, capsys):
    _, g = toy_genome(tmp_path)
    args = ["train", "--genome-dir", str(g), "--length", "256", "--steps", "4", "--eval-every", "2", "--val-windows", "16",
            "--bs", "8", "--workers", "0", "--warmup", "2"]
    small = ["--de", "32", "--layers", "1", "--heads", "2"]
    for model, extra in (("kmer-linear", ["--jmax", "5", "--lr", "0.01"]), ("kmer-bag", ["--jmax", "5"]), ("cnn", small), ("cnn-cell", small),
                         ("cnn-base", small), ("mlm", small), ("mlm-base", small + ["--mask-rate", "0.15"])):
        out = tmp_path / "runs" / model
        main(args + ["--model", model, "--out", str(out)] + extra)
        m = json.loads((out / "metrics.json").read_text())
        assert m["final"]["step"] in (2, 4) and len(m["history"]) == 2 and (out / "model.pt").exists()
        ck = torch.load(out / "model.pt", weights_only=False)
        assert ck["config"]["model"] == model and (model.startswith("kmer-") or any(k.startswith("net.") or k.startswith("d.net.") for k in ck["model"]))
        if model.startswith("mlm"):
            assert 0.0 < m["final"]["val_acc"] < 1.0 and not (out / "val_scores.npz").exists()
            continue
        s = np.load(out / "val_scores.npz")
        assert s["logits"].shape == s["labels"].shape == (16, 4) and int(s["cell"]) == 64 and s["chroms"].tolist() == ["chr8"]
        main(args + ["--model", model, "--out", str(out)] + extra)
        assert "already finished" in capsys.readouterr().out
    main(["table", str(tmp_path / "runs")])
    assert "kmer-linear" in (tmp_path / "runs" / "table.md").read_text()


def test_mlm_hides_tokens_and_predicts_their_bases():
    from shuffle_pretrain.models import MLM
    from shuffle_pretrain.train import mlm_loss
    torch.manual_seed(0)
    m = MLM(cell=64, de=32, layers=1, heads=2).eval()
    ids = torch.randint(0, 4, (2, 256))
    hide = torch.zeros(2, 32, dtype=torch.bool)
    hide[:, 5] = True
    out = m(ids, hide)
    assert out.shape == (2, 32, 8, 4)
    other = ids.clone()
    other[:, 40:48] = (other[:, 40:48] + 1) % 4                          # the hidden token's own bases: must not matter
    assert torch.allclose(out, m(other, hide), atol=1e-5)
    seen = ids.clone()
    seen[:, 48:56] = (seen[:, 48:56] + 1) % 4                            # a visible neighbour: must matter
    assert not torch.allclose(out[:, 5], m(seen, hide)[:, 5], atol=1e-5)
    loss, acc = mlm_loss(m, ids, hide)
    assert loss.item() > 0 and 0 <= acc.item() <= 1


def test_mlm_base_predicts_single_bases_without_seeing_them():
    from shuffle_pretrain.models import MLMBase, Discriminator
    torch.manual_seed(0)
    m = MLMBase(cell=64, de=32, layers=1, heads=2).eval()
    ids = torch.randint(0, 4, (2, 256))
    hide = torch.zeros(2, 256, dtype=torch.bool)
    hide[:, 100] = True
    out = m(ids, hide)
    assert out.shape == (2, 256, 4) and m.hide_shape(ids) == (2, 256)
    other = ids.clone()
    other[:, 100] = (other[:, 100] + 1) % 4                              # the hidden base itself: must not matter anywhere
    assert torch.allclose(out, m(other, hide), atol=1e-5)
    seen = ids.clone()
    seen[:, 101] = (seen[:, 101] + 1) % 4                                # its neighbour: must matter
    assert not torch.allclose(out[:, 100], m(seen, hide)[:, 100], atol=1e-5)
    loss, acc = m.masked_loss(ids, hide)
    loss.backward()
    assert loss.item() > 0 and 0 <= acc.item() <= 1 and m.up[0].weight.grad is not None
    d = Discriminator(cell=64, de=32, layers=1, heads=2)
    assert set(m.net.state_dict()) == set(d.net.state_dict())           # the evaluated network is the same CNN


def test_discriminator_base_gives_one_logit_per_base():
    from shuffle_pretrain.models import DiscriminatorBase, MLMBase
    torch.manual_seed(0)
    m = DiscriminatorBase(cell=64, de=32, layers=1, heads=2)
    ids = torch.randint(0, 4, (2, 256))
    z = m(ids)
    assert z.shape == (2, 256)
    z.sum().backward()
    assert m.up[0].weight.grad is not None and m.base_head.weight.grad is not None and m.net.first.weight.grad is not None
    assert set(m.net.state_dict()) == set(Discriminator(cell=64, de=32, layers=1, heads=2).net.state_dict())
    assert set(m.state_dict()) == set(MLMBase(cell=64, de=32, layers=1, heads=2).state_dict())   # same network, same decoder
    m.eval()
    other = ids.clone()
    other[:, 200:] = torch.randint(0, 4, (2, 56))                        # a change far away still reaches a base (the encoder)
    assert not torch.allclose(m(ids)[:, 10], m(other)[:, 10], atol=1e-6)


def test_segments_give_labels_per_base(tmp_path):
    seqs, g = toy_genome(tmp_path)
    w = Windows(g, ["chr8"], length=512, k=3, cell=64, max_repeat=0.0, segments=(32, 128))
    b = w.batch(30, random.Random(2))
    assert b["ids"].shape == (30, 512) and b["labels"].shape == (30, 512) and b["repeat"].shape == (30, 512)
    assert 0.2 < b["labels"].mean() < 0.7
    for ids, lab, start in zip(b["ids"], b["labels"], b["start"]):
        got, ref = LETTERS[ids.astype(np.uint8)].tobytes().decode(), seqs["chr8"][start:start + 512]
        assert kmer_counts(got, 3) == kmer_counts(ref, 3)                 # the whole window keeps its 3-mer counts
        diff = np.array([a != c for a, c in zip(got, ref)])
        assert not diff[lab == 0].any() and diff[lab == 1].mean() > 0.3   # nothing changed outside the labelled spans
    assert not w.batch(5, random.Random(2))["labels"].tolist() == w.batch(5, random.Random(3))["labels"].tolist()


def test_train_cli_with_segments(tmp_path):
    _, g = toy_genome(tmp_path)
    out = tmp_path / "seg"
    args = ["train", "--genome-dir", str(g), "--length", "256", "--steps", "4", "--eval-every", "2", "--val-windows", "16",
            "--bs", "8", "--workers", "0", "--warmup", "2", "--de", "32", "--layers", "1", "--heads", "2", "--out", str(out)]
    main(args + ["--model", "cnn-base", "--segments", "32", "96"])
    m = json.loads((out / "metrics.json").read_text())
    assert m["final"]["val_cells"] == 16 * 256 and 0 < m["final"]["val_auc"] < 1 and not (out / "val_scores.npz").exists()
    main(["table", str(tmp_path)])
    assert "segments 32-96" in (tmp_path / "table.md").read_text()
    try:
        main(args[:-1] + [str(tmp_path / "bad"), "--model", "cnn", "--segments", "32", "96"])
        raise RuntimeError("cnn with --segments must be refused")
    except AssertionError:
        pass


def test_joint_base_sums_the_two_objectives(tmp_path):
    from shuffle_pretrain.models import JointBase
    from shuffle_pretrain.train import joint_loss
    torch.manual_seed(0)
    m = JointBase(cell=64, de=32, layers=1, heads=2).eval()
    ids = torch.randint(0, 4, (2, 256))
    hide = torch.zeros(2, 256, dtype=torch.bool)
    hide[:, 100] = True
    hide[:, 200] = True
    labels = torch.zeros(2, 256)
    labels[:, 180:230] = 1                                               # position 200 is hidden inside a shuffled stretch
    z, det, masked, acc = joint_loss(m, ids, labels, hide)
    assert z.shape == (2, 256) and det.item() > 0 and masked.item() > 0 and 0 <= acc.item() <= 1
    other = ids.clone()
    other[:, 200] = (other[:, 200] + 1) % 4                              # its target is not in the masked loss
    assert torch.allclose(joint_loss(m, other, labels, hide)[2], masked, atol=1e-6)
    other = ids.clone()
    other[:, 100] = (other[:, 100] + 1) % 4                              # this one is (and the input does not show it)
    assert not torch.allclose(joint_loss(m, other, labels, hide)[2], masked, atol=1e-6)
    assert torch.allclose(m(other, hide)[1], m(ids, hide)[1], atol=1e-5)
    (det + masked).backward()
    assert m.mlm_head.weight.grad is not None and m.base_head.weight.grad is not None and m.net.first.weight.grad is not None
    _, g = toy_genome(tmp_path)
    out = tmp_path / "joint"
    main(["train", "--genome-dir", str(g), "--length", "256", "--steps", "4", "--eval-every", "2", "--val-windows", "16", "--bs", "8",
          "--workers", "0", "--warmup", "2", "--de", "32", "--layers", "1", "--heads", "2", "--model", "joint-base", "--segments",
          "32", "96", "--mask-rate", "0.15", "--out", str(out)])
    f = json.loads((out / "metrics.json").read_text())["final"]
    assert 0 < f["val_auc"] < 1 and 0 <= f["val_mlm_acc"] <= 1 and (out / "model.pt").exists()
