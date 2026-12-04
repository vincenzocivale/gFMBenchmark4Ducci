"""Compare run folders of `training_scripts val` side by side (finished or not).

    python scripts/compare_runs.py RUN1 RUN2 ... [--out DIR]

RUN1 is the reference. Per dataset: validation MCC of every run (mean over its seeds). A run that never left the initial
plateau (validation MCC 0 at every epoch) is not a result: it is left out and counted in `stuck`. The summary uses only
the datasets on which every run has a result, so the means are comparable. Writes compare.csv (per dataset) and
compare.md (summary) in --out (default: the parent folder of RUN1) and prints the summary.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from training_scripts.report import BANDS, length_band  # noqa: E402


def load(folder):
    rows = []
    for f in Path(folder).glob("*__s*.json"):
        x = json.loads(f.read_text())
        rows.append({"dataset": x["dataset"], "MCC": x["val_MCC"], "median_len": x["median_len"],
                     "stuck": x["val_MCC"] <= 0 and x["best_epoch"] == 0})
    j = pd.DataFrame(rows, columns=["dataset", "MCC", "median_len", "stuck"])
    j.loc[j.stuck.astype(bool), "MCC"] = float("nan")
    return j.groupby("dataset").agg(MCC=("MCC", "mean"), median_len=("median_len", "first")), int(j.stuck.sum())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--out")
    a = p.parse_args()
    names = [Path(r).name for r in a.runs]
    data = [load(r) for r in a.runs]
    t = pd.concat([d[0].MCC.rename(n) for d, n in zip(data, names)], axis=1)
    t.insert(0, "median_len", pd.concat([d[0].median_len for d in data]).groupby(level=0).first())
    t.insert(1, "length_band", t.median_len.map(length_band))
    out = Path(a.out or Path(a.runs[0]).parent)
    t.to_csv(out / "compare.csv")
    common = t.dropna(subset=names)
    ref = names[0]
    rows = []
    for n, d in zip(names, data):
        diff = common[n] - common[ref]
        rows.append({"run": n, "datasets_done": int(t[n].notna().sum()), "stuck": d[1], "common": len(common),
                     "MCC_common": common[n].mean(), "diff_vs_first": diff.mean(),
                     "better>0.01": int((diff > 0.01).sum()), "worse>0.01": int((diff < -0.01).sum()),
                     **{f"MCC {b}": common[common.length_band == b][n].mean() for b, _, _ in BANDS}})
    m = pd.DataFrame(rows)
    cell = lambda v: ("NA" if v != v else f"{v:.4f}") if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(m.columns) + " |", "|" + "---|" * len(m.columns)]
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in m.itertuples(index=False)]
    (out / "compare.md").write_text(
        f"# Runs compared (reference: {ref})\n\nValidation MCC. `common`: datasets on which every run has a result; the "
        "means and the differences use only those. `stuck`: (dataset, seed) runs that never left the initial plateau, left "
        "out. Per dataset: compare.csv.\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
