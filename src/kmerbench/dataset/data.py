"""Data access for the 57 classification datasets of the DNA foundation-model benchmark (Feng et al. 2025, official splits)
and the frozen train/validation split.

Only train.csv is read: the test split is never loaded here. Sequences are uppercased and labels integer-encoded in sorted
order, as genome-cgr-embedding's loader does (checked identical on the 57 datasets: no test label is missing from train).

Split (docs/param_optim_protocol.md): 10% of train held out for validation, stratified by label, seed 42 (the split the
earlier runs used for early stopping). Validation indices live in val_idx.npz next to this file (one array per dataset), their
SHA-256 and the SHA-256 of every train.csv in splits.json; load_split refuses data or indices that do not match.
"""
import hashlib
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

DATA_ROOT = "data/dna_foundation_benchmark"
HERE = Path(__file__).resolve().parent
SPLIT_NPZ = HERE / "val_idx.npz"
MANIFEST = HERE / "splits.json"
SPLIT_SEED, VAL_FRAC = 42, 0.1


def list_datasets(data_root=DATA_ROOT) -> list[str]:
    # "<category>/<task>" for every folder holding a train.csv
    root = Path(data_root)
    return sorted(str(p.parent.relative_to(root)) for p in root.glob("*/*/train.csv"))


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_idx(idx: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(idx, dtype="<i8").tobytes()).hexdigest()


def load_train(name, data_root=DATA_ROOT):
    # → sequences (uppercase), integer labels, n_classes
    df = pd.read_csv(Path(data_root) / name / "train.csv", header=0)
    y = LabelEncoder().fit_transform(df.iloc[:, 1].values)
    return df.iloc[:, 0].str.upper().values, y, int(y.max() + 1)


def make_splits(data_root=DATA_ROOT, npz=SPLIT_NPZ, manifest=MANIFEST, overwrite=False):
    # writes the validation indices of every dataset and the manifest with hashes
    if not overwrite and (Path(npz).exists() or Path(manifest).exists()):
        raise FileExistsError(f"{npz} or {manifest} exists: the split is frozen (overwrite=True to rebuild it)")
    names = list_datasets(data_root)
    arrays, entries = {}, {}
    for name in names:
        _, y, n_classes = load_train(name, data_root)
        _, val = train_test_split(np.arange(len(y)), test_size=VAL_FRAC, stratify=y, random_state=SPLIT_SEED)
        val = np.sort(val).astype(np.int64)
        arrays[name] = val
        entries[name] = {"n_train": len(y), "n_fit": len(y) - len(val), "n_val": len(val), "n_classes": n_classes,
                         "train_csv_sha256": sha256_file(Path(data_root) / name / "train.csv"),
                         "val_idx_sha256": sha256_idx(val)}
        print(f"{name}: {len(y) - len(val)} fit / {len(val)} val, {n_classes} classes", flush=True)
    Path(npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **arrays)
    Path(manifest).write_text(json.dumps({
        "description": "Frozen train/validation split of the official train set (test never used). "
                       f"Validation row indices (0-based rows of train.csv, header excluded) in {Path(npz).name}, next to this manifest.",
        "created": date.today().isoformat(), "method": "sklearn train_test_split, stratified by label",
        "val_fraction": VAL_FRAC, "seed": SPLIT_SEED, "npz": Path(npz).name, "npz_sha256": sha256_file(npz),
        "n_datasets": len(names), "datasets": entries}, indent=1) + "\n")
    return names


def load_split(name, data_root=DATA_ROOT, npz=SPLIT_NPZ, manifest=MANIFEST):
    # → seqs, y, n_classes, fit_idx, val_idx of the frozen split, after checking the data and the indices against the manifest
    m = json.loads(Path(manifest).read_text())["datasets"][name]
    if sha256_file(Path(data_root) / name / "train.csv") != m["train_csv_sha256"]:
        raise ValueError(f"{name}: train.csv differs from the one the split was made on")
    seqs, y, n_classes = load_train(name, data_root)
    with np.load(npz) as z:
        val = z[name]
    if sha256_idx(val) != m["val_idx_sha256"]:
        raise ValueError(f"{name}: validation indices differ from the manifest")
    fit = np.setdiff1d(np.arange(len(y)), val)
    return seqs, y, n_classes, fit, val
