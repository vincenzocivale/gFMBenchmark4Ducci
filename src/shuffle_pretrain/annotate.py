"""Genome annotation per 64 bp block, and the validation scores split by annotation.

python -m shuffle_pretrain.annotate build   --annot-dir DIR [--out DIR/annot_blocks.npz]
python -m shuffle_pretrain.annotate analyse --scores val_scores.npz --annot annot_blocks.npz --out DIR

build: annot_blocks.npz, key <chrom>_<class> = uint8 (n_blocks,), bases (0..BLOCK) of each block covered by the class.
Classes overlap (a base can be in several). Input files (see SOURCES.md): GENCODE basic GTF (1-based inclusive),
cCRE BED and UCSC phastCons table (0-based half-open), hg38.chrom.sizes. All coordinates become 0-based half-open.
"""
import argparse
import gzip
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

from .genome import BLOCK, CHROMS

CLASSES = ["cds", "utr", "ncexon", "intron", "promoter", "ccre_pls", "ccre_els", "ccre_other", "conserved"]
PROMOTER = 500                                    # TSS +- 500 bp, i.e. [tss - 500, tss + 500)
ATTR = {k: rf'{k} "([^"]+)"' for k in ("gene_type", "transcript_type")}


def read_gtf(path) -> pd.DataFrame:
    """chrom, feature, start, end (0-based half-open), gene_type, transcript_type, strand, for gene/transcript/exon/CDS."""
    d = pd.read_csv(path, sep="\t", comment="#", header=None, usecols=[0, 2, 3, 4, 6, 8], dtype=str)
    d.columns = ["chrom", "feature", "start", "end", "strand", "attr"]
    d = d[d.feature.isin(["gene", "transcript", "exon", "CDS"])].copy()
    d["start"], d["end"] = d.start.astype(np.int64) - 1, d.end.astype(np.int64)
    for k, rx in ATTR.items():
        d[k] = d.attr.str.extract(rx, expand=False)
    return d.drop(columns="attr")


def read_bed(path, cols) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t", header=None, comment="#", usecols=list(cols), dtype=None)
    d.columns = ["chrom", "start", "end"] + (["name"] if len(cols) > 3 else [])
    return d


def mask(L, starts, ends) -> np.ndarray:
    m = np.zeros(L, bool)
    for s, e in zip(starts, ends):
        m[max(s, 0):e] = True
    return m


def blocks(m) -> np.ndarray:
    return m[:len(m) // BLOCK * BLOCK].reshape(-1, BLOCK).sum(1).astype(np.uint8)


def chrom_masks(L, g, cc, ph) -> dict:
    """g: GTF rows, cc: cCRE rows (name = class), ph: phastCons rows, all of one chromosome."""
    def iv(d, f=None):
        d = d if f is None else d[f]
        return mask(L, d.start.values, d.end.values)
    exon = g.feature == "exon"
    allexon = iv(g, exon)
    cds = iv(g, g.feature == "CDS")
    tr = g[g.feature == "transcript"]
    tss = np.where(tr.strand.values == "+", tr.start.values, tr.end.values - 1)
    return {
        "cds": cds,
        "utr": iv(g, exon & (g.transcript_type == "protein_coding")) & ~cds,
        "ncexon": iv(g, exon & (g.gene_type != "protein_coding")),
        "intron": iv(g, g.feature == "gene") & ~allexon,
        "promoter": mask(L, tss - PROMOTER, tss + PROMOTER),
        "ccre_pls": iv(cc, cc.name.str.startswith("PLS")),
        "ccre_els": iv(cc, cc.name.isin(["pELS", "dELS"])),
        "ccre_other": iv(cc, ~(cc.name.str.startswith("PLS") | cc.name.isin(["pELS", "dELS"]))),
        "conserved": iv(ph),
    }


def build(annot_dir, out=None, chroms=CHROMS) -> dict:
    a = Path(annot_dir)
    sizes = dict(l.split()[:2] for l in open(a / "hg38.chrom.sizes"))
    gtf = read_gtf(next(a.glob("gencode.*.gtf.gz")))
    ccre = read_bed(a / "GRCh38-cCREs.bed", (0, 1, 2, 5))
    phast = pd.read_csv(a / "phastConsElements100way.txt.gz", sep="\t", header=None, usecols=[1, 2, 3])
    phast.columns = ["chrom", "start", "end"]
    res, cov, total = {}, dict.fromkeys(CLASSES, 0), 0
    for c in chroms:
        L = int(sizes[c])
        for k, m in chrom_masks(L, gtf[gtf.chrom == c], ccre[ccre.chrom == c], phast[phast.chrom == c]).items():
            res[f"{c}_{k}"] = b = blocks(m)
            cov[k] += int(b.sum())
        total += len(b) * BLOCK
        print(f"{c} done", flush=True)
    print("fraction of the genome covered (blocks of 64 bp, chromosomes: %s):" % ",".join(chroms))
    for k in CLASSES:
        print(f"  {k:11s} {cov[k] / total:.4f}")
    np.savez(out or a / "annot_blocks.npz", **res)
    return res


def cell_class_bases(annot, k, chrom, start, cell, C):
    """(N, C) bases of class `k` in each cell; annot[chrom_k] is per block."""
    kb = cell // BLOCK
    idx = (start // BLOCK)[:, None, None] + np.arange(C)[None, :, None] * kb + np.arange(kb)[None, None, :]
    return annot[k][idx].sum(-1, dtype=np.int64)


def auroc(logit, label):
    n1 = int(label.sum()); n0 = len(label) - n1
    if n0 == 0 or n1 == 0:
        return float("nan")
    return (rankdata(logit)[label == 1].sum() - n1 * (n1 + 1) / 2) / (n0 * n1)


def analyse(scores, annot, out):
    s, an = np.load(scores), np.load(annot)
    logits, labels, repeat = s["logits"], s["labels"].astype(int), s["repeat"]
    cell, chroms = int(s["cell"]), [str(c) for c in s["chroms"]]
    N, C = logits.shape
    inclass = {k: np.zeros((N, C), bool) for k in CLASSES + ["none"]}
    for ci, c in enumerate(chroms):
        r = np.where(s["chrom"] == ci)[0]
        if not len(r):
            continue
        per = {k: cell_class_bases(an, f"{c}_{k}", None, s["start"][r], cell, C) for k in CLASSES}
        for k in CLASSES:
            inclass[k][r] = 2 * per[k] >= cell
        inclass["none"][r] = sum(per.values()) == 0
    rows = []
    for subset, keep in (("all", np.ones((N, C), bool)), ("repeat==0", repeat == 0)):
        for k, m in inclass.items():
            m = m & keep
            lg, lb = logits[m], labels[m]
            rows.append(dict(subset=subset, cls=k, n_cells=int(m.sum()), n_shuffled=int(lb.sum()), auroc=auroc(lg, lb),
                             mean_logit_real=lg[lb == 0].mean() if (lb == 0).any() else np.nan,
                             mean_logit_shuffled=lg[lb == 1].mean() if (lb == 1).any() else np.nan))
    df = pd.DataFrame(rows)
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "by_annotation.csv", index=False)
    md = []
    for subset, d in df.groupby("subset", sort=False):
        md += [f"### cells: {subset} (cell = {cell} bp)", "", "| class | cells | shuffled | AUROC | mean logit real | mean logit shuffled |",
               "|---|---|---|---|---|---|"]
        md += [f"| {r.cls} | {r.n_cells} | {r.n_shuffled} | {r.auroc:.3f} | {r.mean_logit_real:.3f} | {r.mean_logit_shuffled:.3f} |"
               for r in d.itertuples()] + [""]
    (out / "by_annotation.md").write_text("\n".join(md))
    print("\n".join(md))
    return df


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = p.add_subparsers(dest="cmd", required=True)
    b = sp.add_parser("build"); b.add_argument("--annot-dir", required=True); b.add_argument("--out")
    a = sp.add_parser("analyse")
    for n in ("scores", "annot", "out"):
        a.add_argument("--" + n, required=True)
    x = p.parse_args()
    build(x.annot_dir, x.out) if x.cmd == "build" else analyse(x.scores, x.annot, x.out)


if __name__ == "__main__":
    main()
