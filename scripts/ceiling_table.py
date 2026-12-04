"""Per-dataset table of the shuffle ceilings (docs/shuffle.md): validation MCC of the CNN on the real sequences and on
every (k, cell) shuffle, the arrangement gap (real - ceiling) and the fraction of bases the shuffle changed.
Reads <root>/<run>/ (val_summary.csv and the JSONs), writes <root>/ceilings.csv (one row per dataset) and
<root>/ceilings.md (means overall and by length band). Usage: python scripts/ceiling_table.py [results/ceilings]"""
import json
import sys
from pathlib import Path

import pandas as pd

ORDER = ["<60 bp", "60-400 bp", "400-2000 bp", ">=2000 bp"]


def load(root):
    runs = {}
    for d in sorted(p.parent for p in Path(root).glob("*/val_summary.csv")):
        s = pd.read_csv(d / "val_summary.csv").set_index("dataset")
        js = [json.loads(f.read_text()) for f in d.glob("*__s*.json")]
        c = js[0]["config"]
        if c["model"] != "cnn":                              # SLKT run with one channel matched to a shuffle (slkt_*.yaml)
            key = f"slkt_k{c['k'][0]}_" + (f"c{c['wins'][0]}" if c["wins"][0] else "whole")
        else:
            key = "real" if not c.get("shuffle_k") else \
                f"k{c['shuffle_k']}_" + (f"c{c['shuffle_cell']}" if c.get("shuffle_cell") else "whole")
        changed = pd.Series({j["dataset"]: j.get("shuffle", {}).get("changed_frac") for j in js}, dtype=float)
        runs[key] = (s, changed)
    return runs


def main(root="results/ceilings"):
    runs = load(root)
    if "real" not in runs:
        sys.exit(f"no run on real sequences (configs/ceilings/cnn_real.yaml) in {root}")
    real = runs.pop("real")[0]
    t = real[["median_len", "length_band"]].copy()
    t["real"] = real.MCC_mean
    keys = sorted((k for k in runs if not k.startswith("slkt_")), key=lambda k: (k.endswith("whole"), k))
    for key in keys:
        s, changed = runs[key]
        t[key] = s.MCC_mean                                # NaN where the shuffled run has not reached the dataset yet
        t[f"{key}_gap"] = t.real - t[key]
        t[f"{key}_changed"] = changed
        if f"slkt_{key}" in runs:                          # the SLKT model that sees exactly these counts
            t[f"slkt_{key}"] = runs[f"slkt_{key}"][0].MCC_mean
            t[f"{key}_learn_gap"] = t[key] - t[f"slkt_{key}"]
    t.to_csv(Path(root) / "ceilings.csv")
    rows = []
    for key in keys:
        done = t[t[key].notna()]
        for band in ["all"] + ORDER:
            b = done if band == "all" else done[done.length_band == band]
            if len(b):
                rows.append({"shuffle": key, "band": band, "n_datasets": len(b), "real": b.real.mean(), "ceiling": b[key].mean(),
                             "gap": b[f"{key}_gap"].mean(), "datasets_gap>0.05": int((b[f"{key}_gap"] > 0.05).sum()),
                             "bases_changed": b[f"{key}_changed"].mean(),
                             "slkt_matched": b[f"slkt_{key}"].mean() if f"slkt_{key}" in b else float("nan"),
                             "learn_gap": b[f"{key}_learn_gap"].mean() if f"{key}_learn_gap" in b else float("nan")})
    m = pd.DataFrame(rows)
    cell = lambda v: f"{v:.3f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(m.columns) + " |", "|" + "---|" * len(m.columns)] if len(m) else []
    lines += ["| " + " | ".join(cell(v) for v in r) + " |" for r in m.itertuples(index=False)]
    Path(root, "ceilings.md").write_text(
        "# Shuffle ceilings\n\nValidation MCC of the CNN x8 baseline, one seed. `real`: real sequences; `ceiling`: sequences "
        "replaced by a shuffle that keeps the k-mer counts of each cell (`kK_cC`) or of the whole sequence (`kK_whole`); "
        "`gap` = real - ceiling, the part composition at that (k, cell) cannot give; `bases_changed`: mean fraction of "
        "positions the shuffle changed (near 0 = the shuffle had no freedom and the ceiling says nothing); `slkt_matched`: "
        "the SLKT model whose single channel sees exactly those counts, `learn_gap` = ceiling - slkt_matched (in the counts, "
        "not extracted). Means over the datasets each shuffled run has finished (`n_datasets`). Per dataset: ceilings.csv.\n\n" + "\n".join(lines) + "\n")
    print(m.to_string(index=False, float_format="%.3f") if len(m) else "only the real run so far")


if __name__ == "__main__":
    main(*sys.argv[1:2])
