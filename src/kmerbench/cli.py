"""python -m kmerbench run --config configs/reference.yaml [--pe alibi] [--datasets A B] [--dry-run]
   python -m kmerbench pes
Precedence: argparse defaults < --config YAML (keys = option names with _ for -) < command line."""
import argparse
import sys
from pathlib import Path

import yaml

from .data import CGR_ROOT, DATA_ROOT


def build_parser():
    p = argparse.ArgumentParser(prog="kmerbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pes", help="list the registered positional encodings")
    r = sub.add_parser("run", help="run a model on the 57 datasets (or --datasets)")
    r.add_argument("--config", help="YAML file with option values")
    r.add_argument("--model", choices=["kmer", "cnn", "lora"], default="kmer")
    r.add_argument("--dry-run", action="store_true", help="print the resolved config, datasets and output folder; no training")
    r.add_argument("--cgr-root", default=CGR_ROOT)
    r.add_argument("--data-root", default=DATA_ROOT)
    r.add_argument("--out", help="default: results/supervised_k<k>_w<wins>_o<overlap>[_cls][_<pe>[-<arg>-<value>]][_bp][_<transform>][_embmlp][_ffn<m>][_noN][_concat][_flat]")
    r.add_argument("--datasets", nargs="*", help="default: the 57 datasets of camera_ready/results_k6.csv")
    r.add_argument("--de", type=int, default=128)
    r.add_argument("--epochs", type=int, default=100)
    r.add_argument("--patience", type=int, default=10)
    r.add_argument("--bs", type=int, default=256)
    r.add_argument("--lr", type=float, default=1e-3)
    r.add_argument("--seed", type=int, default=42)
    g = r.add_argument_group("kmer")
    g.add_argument("--encoder", choices=["attention", "flat"], default="attention",
                   help="flat: no attention, per-channel window embedding, windows flattened + Linear (ignores --pooling; needs --pe none)")
    g.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    g.add_argument("--pe", default="none", help="positional encoding, see `python -m kmerbench pes`")
    g.add_argument("--pe-arg", action="append", default=[], metavar="KEY=VALUE", help="PE constructor argument, e.g. slope=0.1")
    g.add_argument("--pos-unit", choices=["index", "bp"], default="index",
                   help="position given to the PE: window index (CLS = 0) or window centre in bp (CLS = 0)")
    g.add_argument("--freq-transform", choices=["none", "clr", "scale", "standard"], default="none",
                   help="clr: centered log-ratio per window; scale: frequencies × number of k-mers; "
                        "standard: per-k-mer StandardScaler fitted on the training windows")
    g.add_argument("--no-n", action="store_true", help="drop N bases: k-mers over A, C, G, T only (4^k)")
    g.add_argument("--embed-mlp", action="store_true", help="Linear-LayerNorm-GELU-Linear k-mer embedding")
    g.add_argument("--ffn-mult", type=int, default=0, help="> 0: feed-forward block after the attention, hidden ffn_mult*de")
    g.add_argument("--k", type=int, nargs="+", default=[4], help="one value for all channels, or one per window")
    g.add_argument("--wins", type=int, nargs="+", default=[64, 256])
    g.add_argument("--overlap", type=float, nargs="+", default=[0.3], help="one value for all channels, or one per window")
    g.add_argument("--fusion", choices=["mean", "concat"], default="mean", help="combine channels by mean or concatenation")
    g.add_argument("--dk", type=int, default=64)
    g = r.add_argument_group("cnn")
    g.add_argument("--kmeratt", help="k-mer attention summary.csv added to the baselines; skipped if missing")
    g = r.add_argument_group("lora")
    g.add_argument("--rank", type=int, default=8)
    g.add_argument("--alpha", type=float, default=16)
    g.add_argument("--target-steps", type=int, default=1500, help="epochs = max(--epochs, ceil(target_steps / steps_per_epoch))")
    g.add_argument("--min-steps", type=int, default=300, help="early stopping cannot trigger before this many optimizer steps")
    g.add_argument("--lr-head", type=float, default=1e-3)
    return p, r


def parse(argv):
    p, r = build_parser()
    known, _ = p.parse_known_args(argv)
    if known.cmd == "run" and known.config:
        cfg = yaml.safe_load(Path(known.config).read_text()) or {}
        bad = set(cfg) - {a.dest for a in r._actions} - {"pe_args"}
        if bad:
            p.error(f"{known.config}: unknown keys {sorted(bad)}")
        r.set_defaults(**cfg)
    a = p.parse_args(argv)
    if a.cmd == "run":
        pe_args = dict(getattr(a, "pe_args", None) or {})
        pe_args.update({kv.split("=", 1)[0]: yaml.safe_load(kv.split("=", 1)[1]) for kv in a.pe_arg})
        a.pe_args = pe_args
        del a.pe_arg
    return a


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.cmd == "pes":
        from .pe import REGISTRY
        for name, cls in REGISTRY.items():
            print(f"{name:12s} {(cls.__doc__ or '').strip().splitlines()[0]}")
        return
    from .train import run
    delattr(a, "cmd")
    run(a)
