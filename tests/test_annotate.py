import gzip

import numpy as np

from shuffle_pretrain import annotate as A

L = 4096  # 64 blocks


def gtf_line(feat, s, e, strand, gt):
    return f'chr1\tHAVANA\t{feat}\t{s}\t{e}\t.\t{strand}\t.\tgene_id "G"; gene_type "{gt}"; transcript_type "{gt}";\n'


def toy(tmp_path):
    pc, nc = "protein_coding", "lncRNA"
    lines = [("gene", 65, 640, "+", pc), ("transcript", 65, 640, "+", pc),
             ("exon", 65, 192, "+", pc),    # 0-based [64,192): blocks 1,2
             ("CDS", 129, 192, "+", pc),    # [128,192): exactly block 2
             ("exon", 577, 640, "+", pc),   # [576,640): exactly block 9
             ("gene", 800, 900, "-", nc), ("transcript", 800, 900, "-", nc),
             ("exon", 801, 900, "-", nc)]   # gene [799,900), exon [800,900)
    with gzip.open(tmp_path / "gencode.toy.gtf.gz", "wt") as f:
        f.write("#header\n" + "".join(gtf_line(*x) for x in lines))
    (tmp_path / "GRCh38-cCREs.bed").write_text("chr1\t0\t64\tD\tE\tPLS\nchr1\t64\t100\tD\tE\tdELS\nchr1\t100\t101\tD\tE\tCA-CTCF\n")
    with gzip.open(tmp_path / "phastConsElements100way.txt.gz", "wt") as f:
        f.write("585\tchr1\t960\t1024\tlod=1\t300\n")
    (tmp_path / "hg38.chrom.sizes").write_text(f"chr1\t{L}\n")
    return A.build(tmp_path, tmp_path / "out.npz", chroms=["chr1"])


def test_build_conventions(tmp_path):
    r = toy(tmp_path)

    def v(k, **d):
        x = np.zeros(64, int)
        for i, n in d.items():
            x[int(i[1:])] = n
        assert r["chr1_" + k].tolist() == x.tolist(), k
    v("cds", b2=64)
    v("utr", b1=64, b9=64)
    v("ncexon", b12=32, b13=64, b14=4)
    v("intron", b3=64, b4=64, b5=64, b6=64, b7=64, b8=64, b12=1)  # b12: the single base 799 of the lncRNA gene
    v("ccre_pls", b0=64)
    v("ccre_els", b1=36)
    v("ccre_other", b1=1)
    v("conserved", b15=64)
    # promoter: TSS 64 (+) -> [-436, 564); TSS 899 (-) -> [399, 1399); union [0, 1399)
    p = r["chr1_promoter"]
    assert p.sum() == 1399 and p[20] == 64 and p[21] == 55 and p[22] == 0


def test_auroc():
    assert A.auroc(np.array([.1, .2, .8, .9]), np.array([0, 0, 1, 1])) == 1
    assert A.auroc(np.array([.9, .1, .5, .5]), np.array([0, 1, 0, 1])) == 0.125  # one tie counts half
    assert np.isnan(A.auroc(np.array([1., 2.]), np.array([0, 0])))


def test_analyse(tmp_path):
    toy(tmp_path)
    logits, labels = np.zeros((1, 16), np.float32), np.zeros((1, 16), int)
    logits[0, 3:9] = [.9, .1, .5, .6, .8, .2]   # intron cells: blocks 3..8
    labels[0, 3:9] = [1, 0, 1, 0, 1, 0]
    np.savez(tmp_path / "s.npz", logits=logits, labels=labels, repeat=np.zeros((1, 16)), chrom=np.array([0]),
             chroms=np.array(["chr1"]), start=np.array([0]), cell=64, length=1024)
    d = A.analyse(tmp_path / "s.npz", tmp_path / "out.npz", tmp_path / "res")
    d = d[d.subset == "all"].set_index("cls")
    assert d.loc["intron", "n_cells"] == 6 and d.loc["intron", "n_shuffled"] == 3
    assert abs(d.loc["intron", "auroc"] - 8 / 9) < 1e-9
    assert abs(d.loc["intron", "mean_logit_shuffled"] - (.9 + .5 + .8) / 3) < 1e-6
    assert d.loc["cds", "n_cells"] == 1 and np.isnan(d.loc["cds", "auroc"])
    assert d.loc["none", "n_cells"] == 0           # promoters cover [0, 1399): every cell of the window is annotated
    assert (tmp_path / "res" / "by_annotation.md").exists()
