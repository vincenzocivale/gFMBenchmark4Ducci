import numpy as np
import pytest

from training_scripts.cli import parse
from training_scripts.data import subsample_fit
from training_scripts.train import default_out

# 3000 rows, 3 imbalanced classes (70/25/5 %), rows 0..299 are "validation" rows
Y = np.random.default_rng(0).choice(3, 3000, p=[0.7, 0.25, 0.05])
VAL = np.arange(300)
FIT = np.arange(300, 3000)


def sub(n=500, seed=0, name="a/b"):
    return subsample_fit(FIT, Y, n, seed, name)


def test_same_for_two_calls_and_every_model():
    assert np.array_equal(sub(), sub())             # the function has no model argument: all models share it


def test_changes_with_seed_and_dataset_name():
    assert not np.array_equal(sub(), sub(seed=1))
    assert not np.array_equal(sub(), sub(name="a/c"))


def test_keeps_classes_proportions_and_excludes_validation():
    s = sub()
    assert len(s) == 500 and len(set(s)) == 500 and set(s) <= set(FIT) and not set(s) & set(VAL)
    full = np.bincount(Y[FIT], minlength=3) / len(FIT)
    got = np.bincount(Y[s], minlength=3)
    assert (got > 0).all() and np.all(np.abs(got - 500 * full) <= 1.5)


def test_rare_class_keeps_one_row():
    y = np.array([0] * 999 + [1])
    assert (y[subsample_fit(np.arange(1000), y, 10, 0, "x")] == 1).sum() == 1


def test_whole_fit_set_when_n_is_large_or_zero():
    assert np.array_equal(sub(5000), FIT) and np.array_equal(sub(len(FIT)), FIT) and np.array_equal(sub(0), FIT)


def test_dry_run_folder_suffix(capsys):
    from training_scripts.cli import main
    base = ["val", "--model", "cnn", "--dry-run", "--datasets", "x"]
    for extra, suffix in [(["--fit-rows", "500"], "_fit500"), (["--fit-rows", "500", "--fit-rows-seed", "2"], "_fit500s2"),
                          (["--fit-rows", "500", "--shuffle-k", "3", "--no-bf16"], "_fit500_shufk3_fp32")]:
        main(base + extra)
        assert capsys.readouterr().out.strip().splitlines()[-1].endswith(suffix)


def test_without_fit_rows_nothing_changes():
    a = parse(["val", "--model", "cnn"])
    assert a.fit_rows == 0 and "fit" not in default_out(a)
    assert np.array_equal(subsample_fit(FIT, Y, a.fit_rows, a.fit_rows_seed, "a/b"), FIT)
