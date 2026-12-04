import itertools

import numpy as np
import pandas as pd
import torch

from kmerbench.models import cnn
from shuffle_pretrain import probe


def naive(s, k=6):
    c = {"".join(m): 0 for m in itertools.product("ACGT", repeat=k)}
    for i in range(len(s) - k + 1):
        if s[i:i + k] in c:
            c[s[i:i + k]] += 1
    v = np.array(list(c.values()), np.float32)
    return v / max(v.sum(), 1)


def test_kmer_features_match_naive():
    r = np.random.default_rng(0)
    seqs = np.array(["".join(r.choice(list("ACGTN"), n, p=[.24, .24, .24, .24, .04])) for n in (50, 7, 6, 5, 1, 120)])
    assert np.allclose(probe.kmer_features(seqs, chunk=2), np.stack([naive(s) for s in seqs]))
    assert probe.kmer_features(np.array(["ACG"])).sum() == 0


def test_last_layer_equals_encoder_states():
    torch.manual_seed(0)
    net = cnn.CNN(1, 32, 5, 2, 3, 2, 2).eval()
    seqs = np.array(["ACGTNACGT" * 4, "ACG" * 3, "GGTTACACAGT" * 5])
    b = cnn.get_batch(cnn.encode(seqs), torch.arange(3), "cpu")
    with torch.no_grad():
        x, pos, valid = net.tokens(b)
        st = probe.layer_states(net.encoder, x, pos, valid)
        assert len(st) == 3 and torch.allclose(st[-1], net.encoder.states(x, pos, valid), atol=1e-6)
        e = probe.embed(net, seqs, torch.device("cpu"))
    assert e.shape == (3, 4, 32)
    assert np.allclose(e[:, -1], probe.masked_mean(st[-1][:, 1:], valid).numpy(), atol=1e-5)


def toy(n, signal):
    g = torch.Generator().manual_seed(1)
    y = torch.randint(0, 3, (n,), generator=g)
    x = torch.randn(n, 20, generator=g)
    if signal:
        x[:, :3] += 3 * torch.nn.functional.one_hot(y, 3)
    return x, y


def test_probe_learns_and_ignores_noise():
    dev = torch.device("cpu")
    for n in (300, 3000):                                             # few rows (more columns than rows per class) and many
        for signal, check in ((True, lambda m: m > 0.9), (False, lambda m: abs(m) < 0.15)):
            x, y = toy(n + 2000, signal)
            fit, val = np.arange(n), np.arange(n, n + 2000)
            x = probe.standardise(x, torch.from_numpy(fit))
            mcc, lam = probe.ridge_probe([x[:, :8], x[:, 8:]], y.numpy(), fit, val, 3, dev)
            assert check(mcc) and lam in probe.LAMBDAS, (n, signal, mcc)


def test_ridge_matches_the_closed_form_and_cv_uses_fit_rows_only():
    x, y = toy(900, True)
    y = y.numpy()
    fit, val = np.arange(600), np.arange(600, 900)
    x = probe.standardise(x.clone(), torch.from_numpy(fit))
    fold = probe.cv_folds(y[fit])
    assert sorted(set(fold)) == [0, 1, 2] and abs((fold == 0).sum() - 200) <= 2
    mcc, lam = probe.ridge_probe([x], y, fit, val, 3, torch.device("cpu"), fold)
    X = x[fit].double().numpy()
    T = np.eye(3)[y[fit]] - np.bincount(y[fit], minlength=3) / 600
    W = np.linalg.solve(X.T @ X + lam * 600 * np.eye(20), X.T @ T)
    pred = (x[val].double().numpy() @ W + np.bincount(y[fit], minlength=3) / 600).argmax(1)
    from sklearn.metrics import matthews_corrcoef
    assert abs(mcc - matthews_corrcoef(y[val], pred)) < 1e-6
    y2 = y.copy()
    y2[val] = (y2[val] + 1) % 3                                       # other validation labels: the chosen lambda must not move
    assert probe.ridge_probe([x], y2, fit, val, 3, torch.device("cpu"), fold)[1] == lam
    big = probe.cv_folds(np.random.default_rng(0).integers(0, 2, 50000))
    assert (big >= 0).sum() in range(19990, 20011) and (big == -1).sum() > 0


def test_run_resumes_and_compare(tmp_path, monkeypatch):
    calls = []

    def fake(name):
        calls.append(name)
        r = np.random.default_rng(len(name))
        seqs = np.array(["".join(r.choice(list("ACGT"), 30)) for _ in range(60)])
        return seqs, r.integers(0, 2, 60), 2, np.arange(40), np.arange(40, 60)

    monkeypatch.setattr(probe, "load_split", fake)
    args = ["--random-init", "--device", "cpu", "--de", "16", "--layers", "2", "--heads", "2", "--conv-kernel", "5",
            "--pool-stages", "2", "--datasets", "a/x", "b/yy", "--out", str(tmp_path / "r1")]
    probe.main(args)
    assert calls == ["a/x", "b/yy"]
    probe.main(args)
    assert calls == ["a/x", "b/yy"]                                   # everything skipped
    df = pd.read_csv(tmp_path / "r1" / "probe.csv")
    assert list(df.columns[:5]) == ["dataset", "n_fit", "n_val", "median_len", "mcc_6mer"] and len(df) == 2
    assert "mcc_cat_L2" in df and "mcc_emb_L0" in df and "lam_6mer" in df
    md = (tmp_path / "r1" / "probe.md").read_text()
    assert "nan" not in md and "Chosen ridge penalties" in md

    r2 = tmp_path / "r2"
    r2.mkdir()
    df.iloc[:1].to_csv(r2 / "probe.csv", index=False)
    probe.main(["compare", str(tmp_path / "r1"), str(r2)])
    t = (tmp_path / "compare.md").read_text()
    assert "1 datasets common" in t and "| r1 |" in t and "| r2 |" in t
