"""Data access: the 57 datasets of the k-mer DNA paper via genome-cgr-embedding (same rows and labels as the paper),
the 90/10 stratified split of train for early stopping, and the paper's baseline MCCs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

CGR_ROOT = "/data2/home/vcivale/genome-cgr-embedding"
DATA_ROOT = CGR_ROOT + "/data/dna_foundation_benchmark"

RF_NAMES = {"NTv3 (650M)": "NTv3", "Evo2 (1B)": "Evo2"}
MLP_NAMES = {"InstaDeepAI/NTv3_650M_pre": "NTv3", "LongSafari/hyenadna-medium-160k-seqlen-hf": "HyenaDNA",
             "evo2_1b_base": "Evo2", "kuleshov-group/caduceus-ph_seqlen-131k_d_model-256_n_layer-16": "Caduceus",
             "zhihan1996/DNABERT-2-117M": "DNABERT-2"}


def load_baselines(cgr_root):
    # paper results from camera_ready/ of genome-cgr-embedding → (dataset × "<probe> <representation>") MCC
    cr = Path(cgr_root) / "camera_ready"
    rf = pd.read_csv(cr / "results_k6.csv").pivot(index="dataset", columns="metodo", values="MCC")
    rf = rf.rename(columns=lambda m: "RF " + RF_NAMES.get(m, m))
    mlp = pd.read_csv(cr / "probe_standard_mlp_dataset.csv")
    fm = mlp.pivot(index="dataset", columns="model", values="fm_embedding").rename(columns=lambda m: "MLP " + MLP_NAMES[m])
    kmer = mlp.groupby("dataset").kmer.first().rename("MLP 6-mer")    # same 6-mer run repeated for every model
    return pd.concat([rf, kmer, fm], axis=1)


def load_split(name, a):
    # → train seqs, train labels, test seqs, test labels, n_classes, fit_idx, val_idx (90/10 stratified, seed a.seed)
    sys.path.insert(0, a.cgr_root)
    from src.data.loader import load_dataset
    root = Path(a.data_root) / name
    trs, ytr, tes, yte = load_dataset(str(root / "train.csv"), str(root / "test.csv"))
    n_classes = int(max(ytr.max(), yte.max()) + 1)
    fit_idx, val_idx = train_test_split(np.arange(len(ytr)), test_size=0.1, stratify=ytr, random_state=a.seed)
    return trs, ytr, tes, yte, n_classes, fit_idx, val_idx
