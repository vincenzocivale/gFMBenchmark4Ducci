"""Probe comparison while the probes are still running: reads the per-dataset JSONs of every folder of results/probes
(probe.csv exists only when a probe has finished) and compares the encoders on the datasets all of them have done.

    python scripts/probe_interim.py [results/probes] [encoder folders to include ...]

Per encoder and layer: mean gain of (6-mer + embedding) over 6-mer alone, mean MCC of the embedding alone, and how many
datasets gain or lose more than 0.01. Then the best-layer gain per group of datasets (by category of the benchmark)."""
import json
import sys
from pathlib import Path

import pandas as pd


def main(root="results/probes", *only):
    runs = {}
    for d in sorted(p for p in Path(root).iterdir() if p.is_dir() and (not only or p.name in only)):
        rows = [json.loads(f.read_text()) for f in d.glob("*.json")]
        if rows:
            runs[d.name] = pd.DataFrame(rows).set_index("dataset")
    if not runs:
        sys.exit(f"no probe result in {root}")
    common = sorted(set.intersection(*(set(r.index) for r in runs.values())))
    layers = sorted(int(c.rsplit("L", 1)[1]) for c in next(iter(runs.values())).columns if c.startswith("mcc_cat_L"))
    print(f"{len(common)} datasets done by all of: {', '.join(f'{n} ({len(r)})' for n, r in runs.items())}")
    ref = next(iter(runs.values())).loc[common]
    print(f"6-mer alone, mean MCC on them: {ref.mcc_6mer.mean():.4f}\n")
    rows = []
    for n, r in runs.items():
        r = r.loc[common]
        for l in layers:
            g = r[f"mcc_cat_L{l}"] - r.mcc_6mer
            rows.append({"encoder": n, "layer": l, "gain_over_6mer": g.mean(), "emb_alone": r[f"mcc_emb_L{l}"].mean(),
                         "gain>0.01": int((g > 0.01).sum()), "gain<-0.01": int((g < -0.01).sum())})
    t = pd.DataFrame(rows)
    print(t.to_string(index=False, float_format="%.4f"))
    best = t.loc[t.groupby("encoder").gain_over_6mer.idxmax()].set_index("encoder")
    print("\nbest layer of each encoder (chosen on these same datasets: optimistic):")
    print(best[["layer", "gain_over_6mer", "emb_alone"]].to_string(float_format="%.4f"))
    cat = pd.Series([c.split("/")[0] for c in common], index=common)
    by = pd.DataFrame({n: (runs[n].loc[common, f"mcc_cat_L{int(best.loc[n, 'layer'])}"] - runs[n].loc[common, "mcc_6mer"]).groupby(cat).mean()
                       for n in runs})
    by.insert(0, "n", cat.value_counts())
    print("\ngain over 6-mer at each encoder's best layer, by benchmark category:")
    print(by.to_string(float_format="%.4f", na_rep="NA"))


if __name__ == "__main__":
    main(*sys.argv[1:])
