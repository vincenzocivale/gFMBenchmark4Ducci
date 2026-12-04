"""python -m shuffle_pretrain genome --fasta data/genome/hg38.fa.gz --out data/genome/hg38      FASTA → arrays (once)
   python -m shuffle_pretrain train --model cnn --k 3 --cell 64 --out results/discriminator/cnn_k3_c64
   python -m shuffle_pretrain table [results/discriminator]                                       one table over the runs
(annotation analysis: python -m shuffle_pretrain.annotate)"""
import argparse
import json
from pathlib import Path


def parser():
    p = argparse.ArgumentParser(prog="shuffle_pretrain")
    sub = p.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("genome", help="FASTA → one array per chromosome and the block counts of N and soft-masked bases")
    g.add_argument("--fasta", required=True)
    g.add_argument("--out", default="data/genome/hg38")
    t = sub.add_parser("train", help="train a discriminator (or the longer-words control) on shuffled cells")
    t.add_argument("--genome-dir", default="data/genome/hg38")
    t.add_argument("--out", required=True)
    t.add_argument("--model", default="cnn", choices=["cnn", "cnn-cell", "cnn-base", "joint-base", "kmer-linear", "kmer-bag", "mlm", "mlm-base"],
                   help="cnn: the network on the whole window; cnn-cell: the same network on each cell alone (no context); "
                        "cnn-base: the network with a U-shaped decoder, one logit per base; joint-base: cnn-base plus "
                        "mlm-base, the two losses summed; "
                        "kmer-linear: linear model on the counts of longer words inside the cell; kmer-bag: a learned vector per "
                        "longer word, summed over the cell, then an MLP (non-linear, no positions); mlm: the masked twin "
                        "(same network and windows, no shuffle, hidden tokens predicted); mlm-base: the usual masked objective, "
                        "single bases hidden and predicted through a U-shaped decoder")
    t.add_argument("--mask-rate", type=float, default=0.3,
                   help="mlm: fraction of the 8 bp tokens whose bases are hidden; mlm-base: fraction of the bases (use 0.15)")
    t.add_argument("--k", type=int, default=3, help="the shuffle keeps the k-mer counts of every cell")
    t.add_argument("--cell", type=int, default=64, help="cell width in bp (a multiple of 64)")
    t.add_argument("--segments", type=int, nargs=2, metavar=("LO", "HI"),
                   help="cnn-base only: no cells; real stretches and shuffled segments of LO to HI bp alternate, labels per base")
    t.add_argument("--length", type=int, default=1024, help="window length in bp (a multiple of the cell)")
    t.add_argument("--p-shuffle", type=float, default=0.5, help="probability that a cell is replaced by a shuffle")
    t.add_argument("--max-repeat", type=float, default=0.0,
                   help="largest fraction of soft-masked (repeat) bases allowed in a window; 0 = repeat-free windows, 1 = any window")
    t.add_argument("--jmax", type=int, default=8, help="kmer-linear and kmer-bag: the j-mers with j = k+1 .. jmax")
    t.add_argument("--de", type=int, default=128)
    t.add_argument("--layers", type=int, default=4)
    t.add_argument("--heads", type=int, default=4)
    t.add_argument("--ffn-mult", type=int, default=4)
    t.add_argument("--conv-kernel", type=int, default=15)
    t.add_argument("--pool-stages", type=int, default=3)
    t.add_argument("--steps", type=int, default=30000)
    t.add_argument("--bs", type=int, default=128)
    t.add_argument("--lr", type=float, default=5e-4)
    t.add_argument("--wd", type=float, default=0.01)
    t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--eval-every", type=int, default=1000)
    t.add_argument("--val-windows", type=int, default=4096)
    t.add_argument("--workers", type=int, default=6)
    t.add_argument("--seed", type=int, default=42)
    t.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    b = sub.add_parser("table", help="one row per finished or running run of a results folder")
    b.add_argument("root", nargs="?", default="results/discriminator")
    return p


def table(root):
    rows = []
    for f in sorted(Path(root).glob("*/metrics.json")):
        m = json.loads(f.read_text())
        c = m["config"]
        key = "score" if m["history"] and "score" in m["history"][0] else "val_auc"   # runs written before the mlm twin
        r = m.get("final") or (max(m["history"], key=lambda x: x[key]) if m["history"] else {})
        miss = float("nan")
        seg = c.get("segments")
        rows.append({"run": f.parent.name, "model": c["model"], "k": c["k"],
                     "cell": f"segments {seg[0]}-{seg[1]}" if seg else c["cell"], "max_repeat": c["max_repeat"],
                     "finished": "final" in m, "step": r.get("step"), "val_auc": r.get("val_auc", miss),
                     "val_auc_no_repeat": r.get("val_auc_no_repeat", miss), "val_auc_repeat": r.get("val_auc_repeat", miss),
                     "mlm_val_acc": r.get("val_acc", miss) if c["model"].startswith("mlm") else r.get("val_mlm_acc", miss), "n_params": m.get("n_params")})
    if not rows:
        print(f"no run in {root}")
        return
    cols = list(rows[0])
    cell = lambda v: ("NA" if v != v else f"{v:.4f}") if isinstance(v, float) else str(v)   # "nan" in a log reads as an error to watch
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)] + ["| " + " | ".join(cell(r[c]) for c in cols) + " |" for r in rows]
    Path(root, "table.md").write_text(
        "# Shuffle discrimination on hg38\n\nValidation AUROC (chr8) of shuffled vs real cells; `no_repeat`: cells without "
        "soft-masked bases; `repeat`: cells with more than half soft-masked. `kmer-linear` is the control on the counts of "
        "longer words inside the cell, `cnn-cell` the network on each cell alone; `mlm` rows are the masked twin (accuracy on "
        "hidden bases, no AUROC).\n\n" + "\n".join(lines) + "\n")
    print("\n".join(lines))


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == "genome":
        from .genome import prepare
        prepare(a.fasta, a.out)
    elif a.cmd == "train":
        from .train import run
        run(a)
    else:
        table(a.root)


if __name__ == "__main__":
    main()
