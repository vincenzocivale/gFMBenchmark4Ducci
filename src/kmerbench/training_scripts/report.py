"""MCC tables of a run: global and by sequence-length band (median length of the dataset's training rows)."""
import pandas as pd

BANDS = [("<60 bp", 0, 60), ("60-400 bp", 60, 400), ("400-2000 bp", 400, 2000), (">=2000 bp", 2000, float("inf"))]


def length_band(median_len: float) -> str:
    return next(name for name, lo, hi in BANDS if lo <= median_len < hi)


def mcc_table(summary: pd.DataFrame) -> pd.DataFrame:
    # summary: one row per dataset with MCC_mean, MCC_std, length_band → rows "all" + one per band:
    # number of datasets, mean of the per-dataset mean MCC, mean of the per-dataset std across seeds
    rows = [("all", summary)] + [(name, summary[summary.length_band == name]) for name, _, _ in BANDS]
    return pd.DataFrame([{"band": b, "n_datasets": len(s), "MCC": s.MCC_mean.mean() if len(s) else float("nan"),
                          "seed_std": s.MCC_std.mean() if len(s) else float("nan")} for b, s in rows])
