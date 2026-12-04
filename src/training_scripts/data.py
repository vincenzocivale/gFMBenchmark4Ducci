"""Data access for the development set and the frozen train/validation split.

Development set (58 datasets):
- the 57 classification datasets of the DNA foundation-model benchmark (Feng et al. 2025), in DATA_ROOT/<category>/<task>/;
- one long-sequence task from GUE+ (DNABERT-2), registered in EXTRA: GUE_plus/virus_species_40 (5,000 bp, 25 classes).

The test split is never loaded here. Sequences are uppercased and labels integer-encoded in sorted order of the training
labels, as genome-cgr-embedding's loader does (checked identical on the 57 datasets: no test label is missing from train).

Split (docs/param_optim_protocol.md):
- the 57: 10% of train.csv held out for validation, stratified by label, seed 42 (the split the earlier runs used for early
  stopping);
- EXTRA tasks: the official dev.csv is the validation set and the whole train.csv is used for training; rows are train.csv
  followed by dev.csv, so the validation indices are the dev rows.
Validation indices live in data/splits/val_idx.npz (one array per dataset), their SHA-256 and the SHA-256 of every
source CSV in splits.json; load_split refuses data or indices that do not match. make_splits only adds datasets that are
missing from the manifest: frozen entries are never rewritten (except with overwrite=True).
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
SPLIT_DIR = Path(__file__).resolve().parents[2] / "data/splits"                 # repo root, whatever the cwd
SPLIT_NPZ = SPLIT_DIR / "val_idx.npz"
MANIFEST = SPLIT_DIR / "splits.json"
SPLIT_SEED, VAL_FRAC = 42, 0.1

# extra development tasks with an official validation file: name → folder holding train.csv and dev.csv (test.csv unused)
EXTRA = {"GUE_plus/virus_species_40": "data/gue_plus/virus_species_40"}
N_DEV_DATASETS = 57 + len(EXTRA)


def list_datasets(data_root=DATA_ROOT, extra=EXTRA) -> list[str]:
    # "<category>/<task>" for every folder of data_root holding a train.csv, then the EXTRA tasks
    root = Path(data_root)
    return sorted(str(p.parent.relative_to(root)) for p in root.glob("*/*/train.csv")) + list(extra)


def source_files(name, data_root=DATA_ROOT, extra=EXTRA) -> dict:
    # CSVs a dataset is read from, in row order: {"train": path} or {"train": path, "dev": path}
    if name in extra:
        d = Path(extra[name])
        files = {"train": d / "train.csv", "dev": d / "dev.csv"}
    else:
        files = {"train": Path(data_root) / name / "train.csv"}
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{name}: missing {missing} (see README, Data)")
    return files


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_idx(idx: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(idx, dtype="<i8").tobytes()).hexdigest()


def load_train(name, data_root=DATA_ROOT, extra=EXTRA):
    # → sequences (uppercase), integer labels, n_classes, rows per source file. Labels are encoded on train.csv only.
    dfs = {k: pd.read_csv(p, header=0) for k, p in source_files(name, data_root, extra).items()}
    enc = LabelEncoder().fit(dfs["train"].iloc[:, 1].values)
    seqs = np.concatenate([df.iloc[:, 0].str.upper().values for df in dfs.values()])
    y = np.concatenate([enc.transform(df.iloc[:, 1].values) for df in dfs.values()])   # raises on a label unseen in train
    return seqs, y, len(enc.classes_), {k: len(df) for k, df in dfs.items()}


def _new_entry(name, data_root, extra):
    files = source_files(name, data_root, extra)
    _, y, n_classes, rows = load_train(name, data_root, extra)
    if name in extra:                                   # official dev rows, after the train rows
        val = np.arange(rows["train"], rows["train"] + rows["dev"], dtype=np.int64)
        method = "official dev.csv"
    else:
        _, val = train_test_split(np.arange(len(y)), test_size=VAL_FRAC, stratify=y, random_state=SPLIT_SEED)
        val = np.sort(val).astype(np.int64)
        method = f"stratified {VAL_FRAC:.0%} of train.csv, seed {SPLIT_SEED}"
    entry = {"n_train": len(y), "n_fit": len(y) - len(val), "n_val": len(val), "n_classes": n_classes,
             **{f"{k}_csv_sha256": sha256_file(p) for k, p in files.items()}, "val_idx_sha256": sha256_idx(val)}
    if name in extra:
        entry["validation"] = method
    print(f"{name}: {len(y) - len(val)} fit / {len(val)} val, {n_classes} classes ({method})", flush=True)
    return val, entry


def make_splits(data_root=DATA_ROOT, npz=SPLIT_NPZ, manifest=MANIFEST, overwrite=False, extra=EXTRA):
    # adds the datasets missing from the manifest (all of them with overwrite=True); existing entries are kept untouched
    names = list_datasets(data_root, extra)
    arrays, m = {}, None
    if Path(manifest).exists() and not overwrite:
        m = json.loads(Path(manifest).read_text())
        with np.load(npz) as z:
            arrays = {k: z[k] for k in z.files}
        for k, e in m["datasets"].items():                                         # frozen entries must still match
            if sha256_idx(arrays[k]) != e["val_idx_sha256"]:
                raise ValueError(f"{k}: stored indices differ from the manifest")
    entries = dict(m["datasets"]) if m else {}
    new = [n for n in names if n not in entries]
    if m and not new:
        print("split up to date: nothing to add")
        return []
    for name in new:
        arrays[name], entries[name] = _new_entry(name, data_root, extra)
    Path(npz).parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(npz, **arrays)
    Path(manifest).write_text(json.dumps({
        "description": "Frozen train/validation split (test never used). Validation row indices (0-based rows of the "
                       f"concatenated source CSVs, headers excluded) in {Path(npz).name}, next to this manifest. "
                       "Benchmark datasets: stratified 10% of train.csv. Tasks with an official dev.csv: rows are "
                       "train.csv then dev.csv, validation = the dev rows (field 'validation').",
        "created": m["created"] if m else date.today().isoformat(),
        **({"updated": date.today().isoformat()} if m else {}),
        "method": "sklearn train_test_split, stratified by label (benchmark datasets); official dev.csv (EXTRA tasks)",
        "val_fraction": VAL_FRAC, "seed": SPLIT_SEED, "npz": Path(npz).name, "npz_sha256": sha256_file(npz),
        "n_datasets": len(entries), "datasets": entries}, indent=1) + "\n")
    return new


def load_split(name, data_root=DATA_ROOT, npz=SPLIT_NPZ, manifest=MANIFEST, extra=EXTRA):
    # → seqs, y, n_classes, fit_idx, val_idx of the frozen split, after checking the data and the indices against the manifest
    m = json.loads(Path(manifest).read_text())["datasets"][name]
    for k, p in source_files(name, data_root, extra).items():
        if sha256_file(p) != m[f"{k}_csv_sha256"]:
            raise ValueError(f"{name}: {p.name} differs from the one the split was made on")
    seqs, y, n_classes, _ = load_train(name, data_root, extra)
    with np.load(npz) as z:
        val = z[name]
    if sha256_idx(val) != m["val_idx_sha256"]:
        raise ValueError(f"{name}: validation indices differ from the manifest")
    fit = np.setdiff1d(np.arange(len(y)), val)
    return seqs, y, n_classes, fit, val


def subsample_fit(fit_idx, y, n, seed, name):
    # few-label regime: at most n of the fit rows, drawn once, stratified by label (largest-remainder quotas, at least one
    # row per class). The RNG depends only on (seed, dataset name), so every model and run sees the same rows. n = 0 or
    # n >= len(fit_idx): all rows. -> sorted row indices
    if n <= 0 or n >= len(fit_idx):
        return fit_idx
    classes, counts = np.unique(y[fit_idx], return_counts=True)
    assert n >= len(classes), f"{name}: --fit-rows {n} is below the {len(classes)} classes"
    ideal = n * counts / counts.sum()
    quota = np.maximum(1, np.floor(ideal)).astype(int)
    while quota.sum() > n:                                         # only the min-1 rule can overshoot
        c = np.argmax(np.where(quota > 1, quota - ideal, -np.inf)); quota[c] -= 1
    while quota.sum() < n:
        c = np.argmax(np.where(quota < counts, ideal - quota, -np.inf)); quota[c] += 1
    rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{name}".encode()).hexdigest()[:16], 16))
    pick = [rng.choice(fit_idx[y[fit_idx] == c], q, replace=False) for c, q in zip(classes, quota)]
    return np.sort(np.concatenate(pick))
