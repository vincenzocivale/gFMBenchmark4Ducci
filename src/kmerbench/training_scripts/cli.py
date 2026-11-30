"""python -m kmerbench val --config configs/slkt_transformer.yaml [--k ..] [--wins ..] [--overlap ..] [--datasets A B]
                          [--seeds 42 43 44] [--out DIR] [--dry-run]    benchmark one front-end on the development set
   python -m kmerbench aggregate [--results results]                    one table over all runs in results/
   python -m kmerbench splits [--overwrite]                             add missing datasets to the frozen split
   python -m kmerbench pes                                              list the registered positional encodings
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
    s = sub.add_parser("splits", help="add missing datasets to dataset/val_idx.npz and dataset/splits.json")
    s.add_argument("--data-root", default=DATA_ROOT)
    s.add_argument("--overwrite", action="store_true", help="rebuild the whole split (default: only add missing datasets)")
    g = sub.add_parser("aggregate", help="read every run folder in results/ and write results/aggregate.{csv,md}")
    g.add_argument("--results", default="results")
    r = sub.add_parser("val", help="benchmark a front-end on the development set (validation only, test never used)")
    r.add_argument("--config", help="YAML file with option values")
    r.add_argument("--model", default="transformer", help="downstream model, see kmerbench.models.registry")
    r.add_argument("--dry-run", action="store_true", help="print the resolved config, datasets and output folder; no training")
    r.add_argument("--data-root", default=DATA_ROOT)
    r.add_argument("--out", help="default: results/val_<model>_k<k>_w<wins>_o<overlap>_de<de><model options>")
    r.add_argument("--datasets", nargs="*", help="default: the whole development set (57 benchmark datasets + GUE+ virus 5 kb)")
    r.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    g = r.add_argument_group("SLKT front-end")
    g.add_argument("--k", type=int, nargs="+", default=[4, 3], help="one value for all channels, or one per window")
    g.add_argument("--wins", type=int, nargs="+", default=[256, 16])
    g.add_argument("--overlap", type=float, nargs="+", default=[0.3, 0.5], help="one value for all channels, or one per window")
    g.add_argument("--de", type=int, default=128, help="token dimension")
    g = r.add_argument_group("transformer (downstream encoder)")
    g.add_argument("--layers", type=int, default=2)
    g.add_argument("--heads", type=int, default=4)
    g.add_argument("--ffn-mult", type=int, default=4, help="feed-forward hidden size = ffn_mult * de")
    g.add_argument("--pe", default="rope", help="positional encoding on window centres in bp, see `python -m kmerbench pes`")
    g.add_argument("--pe-arg", action="append", default=[], metavar="KEY=VALUE", help="PE constructor argument")
    g = r.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--patience", type=int, default=10)
    g.add_argument("--bs", type=int, default=256, help="rows per optimizer step (effective batch)")
    g.add_argument("--micro-bs", type=int, help="rows per forward pass, gradients accumulated up to --bs (default: --bs); memory only, same training")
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
        bad = set(cfg) - {a.dest for a in r._actions} - {"pe_args"}
        if bad:
            p.error(f"{known.config}: unknown keys {sorted(bad)}")
        r.set_defaults(**cfg)
    a = p.parse_args(argv)
    if a.cmd == "val":
        pe_args = dict(getattr(a, "pe_args", None) or {})
        pe_args.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.pe_arg})
        a.pe_args = pe_args
        del a.pe_arg
    return a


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
    elif cmd == "aggregate":
        from .aggregate import aggregate
        aggregate(a.results)
    else:
        from .train import run_val
        run_val(a)
