"""A genome FASTA as arrays.

prepare(fasta, out): one uint8 array per chromosome, out/<chrom>.npy: 0..3 = A C G T, 4 = N or anything else; +8 when
the base is lowercase in the FASTA (UCSC soft-masking = RepeatMasker and Tandem Repeats Finder). Also out/blocks.npz:
per chromosome and per block of BLOCK bp, the number of N (<chrom>_n) and of soft-masked bases (<chrom>_low).
window_starts(blocks, chrom, length, max_repeat): starts (multiples of BLOCK) of the windows of `length` bp with no N and
at most max_repeat (a fraction) soft-masked bases.
"""
import gzip
from pathlib import Path

import numpy as np

BLOCK = 64
CHROMS = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
VAL_CHROMS, TEST_CHROMS = ["chr8"], ["chr9"]                    # test: never read during development
TRAIN_CHROMS = [c for c in CHROMS if c not in VAL_CHROMS + TEST_CHROMS]
LETTERS = np.frombuffer(b"ACGT", dtype=np.uint8)

_table = bytearray([4] * 256)
for _i, (_u, _l) in enumerate(zip(b"ACGT", b"acgt")):
    _table[_u], _table[_l] = _i, _i + 8
_table[ord("n")] = 12
TABLE = bytes(_table)


def encode(text: bytes) -> np.ndarray:
    return np.frombuffer(text.translate(TABLE, b"\n\r"), dtype=np.uint8)


def prepare(fasta, out, chroms=CHROMS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    blocks, name, parts = {}, None, []

    def flush():
        if name in chroms:
            x = encode(b"".join(parts))
            np.save(out / f"{name}.npy", x)
            b = x[:len(x) // BLOCK * BLOCK].reshape(-1, BLOCK)
            blocks[f"{name}_n"] = ((b & 7) == 4).sum(1).astype(np.uint8)
            blocks[f"{name}_low"] = (b >= 8).sum(1).astype(np.uint8)
            print(f"{name}: {len(x)} bp, {(x >= 8).mean():.3f} soft-masked, {((x & 7) == 4).mean():.3f} N", flush=True)

    with (gzip.open if str(fasta).endswith(".gz") else open)(fasta, "rb") as f:
        for line in f:
            if line[:1] == b">":
                flush()
                name, parts = line[1:].split()[0].decode(), []
            elif name in chroms:
                parts.append(line)
    flush()
    np.savez(out / "blocks.npz", **blocks)
    missing = [c for c in chroms if f"{c}_n" not in blocks]
    if missing:
        raise SystemExit(f"chromosomes not found in {fasta}: {missing}")


def window_starts(blocks, chrom, length, max_repeat=0.0) -> np.ndarray:
    assert length % BLOCK == 0, f"length must be a multiple of {BLOCK}"
    nb = length // BLOCK
    cn = np.concatenate([[0], np.cumsum(blocks[f"{chrom}_n"], dtype=np.int64)])
    cl = np.concatenate([[0], np.cumsum(blocks[f"{chrom}_low"], dtype=np.int64)])
    ok = ((cn[nb:] - cn[:-nb]) == 0) & ((cl[nb:] - cl[:-nb]) <= max_repeat * length)
    return np.flatnonzero(ok).astype(np.int64) * BLOCK
