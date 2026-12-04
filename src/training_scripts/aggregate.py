"""One table over all benchmark runs: reads every results/<run>/val_summary.csv (written by `kmerbench val`) and the
configuration stored in its JSONs, writes results/aggregate.csv and results/aggregate.md (one row per run, sorted by
overall validation MCC) and prints it. Columns: front-end and downstream model, number of datasets and seeds, mean
validation MCC overall and by sequence-length band, mean per-dataset std across seeds, MCC of the long GUE+ task."""
import json
import re
from pathlib import Path

import pandas as pd

from .data import EXTRA, N_DEV_DATASETS
from .report import BANDS, mcc_table


def run_row(folder: Path) -> dict:
    s = pd.read_csv(folder / "val_summary.csv")
    cfg = json.loads(next(folder.glob("*__s*.json")).read_text())
    c, first = cfg["config"], cfg
    t = mcc_table(s).set_index("band")
    j = lambda v: "-".join(map(str, v))
    row = {"run": folder.name, "model": c["model"],
           "front_end": (f"one-hot conv{c['conv_kernel']} pool x{2 ** c['pool_stages']} de{c['de']}" if c["model"] == "cnn"
                         else f"k{j(c['k'])} w{j(c['wins'])} o{j(c['overlap'])} + one-hot conv{c['conv_kernel']} pool x{2 ** c['pool_stages']} de{c['de']}"
                         if c["model"] == "twostream" else f"k{j(c['k'])} w{j(c['wins'])} o{j(c['overlap'])} de{c['de']}"),
           "encoder": (f"L{c['layers']} H{c['heads']} ffn{c['ffn_mult']} {c['pe']}" if c["model"] in ("transformer", "cnn", "twostream")
                       else ""),
           "init": Path(c["init_from"]).parent.name if c.get("init_from") else "",
           "shuffle": f"k{c['shuffle_k']} cell {c.get('shuffle_cell') or 'all'}" if c.get("shuffle_k") else "",
           "fit_rows": c.get("fit_rows") or "",
           "precision": first.get("precision", ""), "n_datasets": len(s), "complete": len(s) == N_DEV_DATASETS,
           "seeds": len([col for col in s.columns if re.fullmatch(r"MCC_s\d+", col)]),
           "MCC_all": t.loc["all", "MCC"], **{f"MCC {b}": t.loc[b, "MCC"] for b, _, _ in BANDS},
           "seed_std": t.loc["all", "seed_std"]}
    if c.get("shuffle_k"):                               # mean over the JSONs of the fraction of bases the shuffle changed
        ch = [json.loads(f.read_text()).get("shuffle", {}).get("changed_frac") for f in folder.glob("*__s*.json")]
        row["bases_changed"] = sum(x for x in ch if x is not None) / max(1, sum(x is not None for x in ch))
    for name in EXTRA:
        hit = s[s.dataset == name]
        row[f"MCC {name}"] = hit.MCC_mean.iloc[0] if len(hit) else float("nan")
    return row


def markdown(t: pd.DataFrame) -> str:
    cell = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)
    lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
    return "\n".join(lines + ["| " + " | ".join(cell(v) for v in r) + " |" for r in t.itertuples(index=False)])


def aggregate(results="results"):
    folders = sorted(p.parent for p in Path(results).glob("*/val_summary.csv"))
    if not folders:
        print(f"no run with val_summary.csv in {results}/")
        return None
    t = pd.DataFrame([run_row(f) for f in folders]).sort_values("MCC_all", ascending=False)
    t.to_csv(Path(results) / "aggregate.csv", index=False)
    Path(results, "aggregate.md").write_text(
        "# Validation MCC over all runs\n\nMean over datasets of the mean validation MCC across seeds; `seed_std` = mean "
        "per-dataset std across seeds; length bands by median training sequence length. Incomplete runs "
        f"(fewer than {N_DEV_DATASETS} datasets) are marked `complete = False` and are not comparable.\n\n"
        + markdown(t) + "\n")
    print(t.to_string(index=False, float_format="%.4f"))
    return t
