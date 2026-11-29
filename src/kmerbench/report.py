"""summary.csv / comparison.csv of a run folder (k-mer attention, flat, CNN)."""
import json

import pandas as pd


def write_summary(out, names, base):
    # summary.csv: our metrics + paper MCC per dataset; comparison.csv: mean ΔMCC, wins, paired Wilcoxon per baseline
    from scipy.stats import wilcoxon
    rows = [json.loads((out / (n.replace("/", "__") + ".json")).read_text()) for n in names]
    s = pd.DataFrame([{k: r[k] for k in ("dataset", "MCC", "AUROC", "F1", "Accuracy", "epochs_run", "seconds")} for r in rows])
    s = s.join(base.add_suffix(" MCC"), on="dataset")
    s.to_csv(out / "summary.csv", index=False)

    comp = []
    for c in base.columns:
        d = (s.MCC - s[c + " MCC"]).dropna()
        comp.append({"baseline": c, "n": len(d), "baseline_mean_MCC": s[c + " MCC"].mean(), "mean_delta": d.mean(),
                     "wins": int((d > 0).sum()), "wilcoxon_p": wilcoxon(d).pvalue})
    comp = pd.DataFrame(comp).sort_values("baseline_mean_MCC")
    comp.to_csv(out / "comparison.csv", index=False)
    print(f"mean MCC {s.MCC.mean():.3f} (n={len(s)})")
    print(comp.to_string(index=False, float_format="%.3g"))
