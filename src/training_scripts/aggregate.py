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


def cnn_label(c: dict) -> str:
    # stem block, kernel, downsampling, width and blocks per stage (options absent from older runs = their defaults)
    width = c.get("cnn_width") or c["de"]
    return (f"one-hot {c.get('cnn_block', 'simple')} conv{c['conv_kernel']} pool x{2 ** c['pool_stages']} de{c['de']}"
            + (f" width{width}" if width != c["de"] else "")
            + (f" x{c['stage_blocks']}blocks" if c.get("stage_blocks", 1) != 1 else ""))


def run_row(folder: Path) -> dict:
    s = pd.read_csv(folder / "val_summary.csv")
    cfg = json.loads(next(folder.glob("*__s*.json")).read_text())
    c, first = cfg["config"], cfg
    t = mcc_table(s).set_index("band")
    j = lambda v: "-".join(map(str, v))
    # the SLKT model is registered as "transformer" (historical name); both front-ends feed the same transformer encoder
    local = any(w > 0 for w in c.get("wins", []))
    slkt = f"k{j(c['k'])} w{j(c['wins'])} o{j(c['overlap'])} de{c['de']}" \
        + (f" p{c['fine_dim']}" if c["model"] in ("nested", "phase") or (c["model"] == "mixed" and local) else "")
    region = local and c.get("mix_fusion") == "region"
    mixed_cnn = {**c, "cnn_width": c.get("cnn_width") or (c.get("fine_dim") if region else None)}
    row = {"run": folder.name,
           "front_end_type": {"transformer": "slkt", "nested": "slkt nested",
                              "mixed": "cnn + slkt nested" if local else "cnn + global",
                              "phase": "slkt nested + phase"}.get(c["model"], c["model"]),
           "front_end": (cnn_label(c) if c["model"] == "cnn"
                         else f"{slkt} + {cnn_label(mixed_cnn)}" + (f" {c['mix_fusion']} fusion" if local else "")
                         + (f" kmer-lr x{c['kmer_lr_mult']:g}" if c.get("kmer_lr_mult", 1) != 1 else "")
                         if c["model"] == "mixed"
                         else slkt + f" + phase {c['phase_patch']}bp d{c['phase_dim']} k{c['phase_keys']}" if c["model"] == "phase"
                         else slkt),
           "encoder": (f"L{c['layers']} H{c['heads']} ffn{c['ffn_mult']} {c['pe']}" if c["model"] in ("transformer", "cnn", "nested", "mixed", "phase")
                       else ""),
           "warmup_steps": c.get("warmup_steps", 0), "precision": first.get("precision", ""), "n_datasets": len(s), "complete": len(s) == N_DEV_DATASETS,
           "seeds": len([col for col in s.columns if re.fullmatch(r"MCC_s\d+", col)]),
           "MCC_all": t.loc["all", "MCC"], **{f"MCC {b}": t.loc[b, "MCC"] for b, _, _ in BANDS},
           "seed_std": t.loc["all", "seed_std"]}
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
