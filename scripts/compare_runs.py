#!/usr/bin/env python
"""Compare run folders (per-dataset JSON, as written by `python -m kmerbench run`) on test MCC.

    python scripts/compare_runs.py results/<ref_run> results/<run> ... [--ref results/<ref_run>] [--csv out.csv]

Means are over the datasets present in every run. Length groups by median sequence length (scripts/dataset_lengths.csv):
< 60 bp, 60-400 bp, >= 400 bp. Wins and the paired two-sided Wilcoxon p are against the reference run (default: the first).
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from scipy.stats import wilcoxon

LENGTHS = Path(__file__).with_name("dataset_lengths.csv")
GROUPS = [("<60", 0, 60), ("60-400", 60, 400), (">=400", 400, 1e9)]


def load(run):
    rows = {}
    for f in Path(run).glob("*.json"):
        d = json.loads(f.read_text())
        rows[d["dataset"]] = d["MCC"]
    if not rows:
        raise SystemExit(f"{run}: no per-dataset JSON")
    return pd.Series(rows, name=Path(run).name)


def compare(runs, ref=None):
    mcc = pd.concat([load(r) for r in runs], axis=1, join="inner")
    ref = Path(ref or runs[0]).name
    length = pd.read_csv(LENGTHS).set_index("dataset").median_len.reindex(mcc.index)
    out = []
    for run in mcc.columns:
        row = {"run": run, "n": len(mcc), "mean MCC": mcc[run].mean()}
        for g, lo, hi in GROUPS:
            m = (length >= lo) & (length < hi)
            row[f"{g} (n={int(m.sum())})"] = mcc.loc[m, run].mean()
        d = mcc[run] - mcc[ref]
        row["wins"] = f"{int((d > 0).sum())}/{len(d)}" if run != ref else "-"
        row["Wilcoxon p"] = wilcoxon(d).pvalue if run != ref and d.any() else float("nan")
        out.append(row)
    return pd.DataFrame(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--ref", help="reference run folder (default: the first)")
    p.add_argument("--csv")
    a = p.parse_args()
    t = compare(a.runs, a.ref)
    print(f"reference: {Path(a.ref or a.runs[0]).name}")
    print(t.to_string(index=False, float_format="%.3f"))
    if a.csv:
        t.to_csv(a.csv, index=False)
