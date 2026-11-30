"""python -m kmerbench splits [--overwrite]                       freeze the train/validation split (once)
   python -m kmerbench val --config configs/slkt_flat.yaml [--datasets A B] [--seeds 42 43 44] [--out DIR] [--dry-run]
   python -m kmerbench pes                                          list the registered positional encodings
Precedence: argparse defaults < --config YAML (keys = option names with _ for -) < command line."""
import argparse
import sys
from pathlib import Path

import yaml

from ..dataset.data import DATA_ROOT


def build_parser():
    p = argparse.ArgumentParser(prog="kmerbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pes", help="list the registered positional encodings")
    s = sub.add_parser("splits", help="write dataset/val_idx.npz and dataset/splits.json (inside the package)")
    s.add_argument("--data-root", default=DATA_ROOT)
    s.add_argument("--overwrite", action="store_true", help="rebuild an existing split (it is meant to stay frozen)")
    r = sub.add_parser("val", help="train on the fit rows, report validation metrics (test never used)")
    r.add_argument("--config", help="YAML file with option values")
    r.add_argument("--model", default="flat", help="see kmerbench.models.registry")
    r.add_argument("--dry-run", action="store_true", help="print the resolved config, datasets and output folder; no training")
    r.add_argument("--data-root", default=DATA_ROOT)
    r.add_argument("--out", help="default: results/val_<model>_k<k>_w<wins>_o<overlap>_de<de>")
    r.add_argument("--datasets", nargs="*", help="default: all 57")
    r.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    g = r.add_argument_group("SLKT front-end")
    g.add_argument("--k", type=int, nargs="+", default=[4, 3], help="one value for all channels, or one per window")
    g.add_argument("--wins", type=int, nargs="+", default=[256, 16])
    g.add_argument("--overlap", type=float, nargs="+", default=[0.3, 0.5], help="one value for all channels, or one per window")
    g.add_argument("--de", type=int, default=128, help="token dimension")
    g = r.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--patience", type=int, default=10)
    g.add_argument("--bs", type=int, default=256)
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--wd", type=float, default=0.01)
    g.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True,
                   help="bf16 mixed precision on CUDA (default); --no-bf16 for fp32 (output folder gets _fp32)")
    return p, r


def parse(argv):
    p, r = build_parser()
    known, _ = p.parse_known_args(argv)
    if known.cmd == "val" and known.config:
        cfg = yaml.safe_load(Path(known.config).read_text()) or {}
        bad = set(cfg) - {a.dest for a in r._actions}
        if bad:
            p.error(f"{known.config}: unknown keys {sorted(bad)}")
        r.set_defaults(**cfg)
    return p.parse_args(argv)


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    cmd = a.cmd
    delattr(a, "cmd")
    if cmd == "pes":
        from ..models.pe import REGISTRY
        for name, cls in REGISTRY.items():
            print(f"{name:12s} {(cls.__doc__ or '').strip().splitlines()[0]}")
    elif cmd == "splits":
        from ..dataset.data import make_splits
        make_splits(a.data_root, overwrite=a.overwrite)
    else:
        from .train import run_val
        run_val(a)
