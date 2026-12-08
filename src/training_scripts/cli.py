"""python -m training_scripts val --config configs/slkt_transformer.yaml [--k ..] [--wins ..] [--overlap ..] [--datasets A B]
                          [--seeds 42 43 44] [--out DIR] [--dry-run]    benchmark one front-end on the development set
   python -m training_scripts queue configs/window_search/*.yaml [-- val options]  several runs in a row, then aggregate
   python -m training_scripts aggregate [--results results]                    one table over all runs in results/
   python -m training_scripts splits [--overwrite]                             add missing datasets to the frozen split
   python -m training_scripts pes                                              list the registered positional encodings
Precedence: argparse defaults < --config YAML (keys = option names with _ for -) < command line."""
import argparse
import sys
from pathlib import Path

import yaml

from .data import DATA_ROOT


def build_parser():
    p = argparse.ArgumentParser(prog="kmerbench")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("pes", help="list the registered positional encodings")
    s = sub.add_parser("splits", help="add missing datasets to data/splits/val_idx.npz and splits.json")
    s.add_argument("--data-root", default=DATA_ROOT)
    s.add_argument("--overwrite", action="store_true", help="rebuild the whole split (default: only add missing datasets)")
    q = sub.add_parser("queue", help="run several configs one after the other (a failure is logged and skipped), then aggregate")
    q.add_argument("configs", nargs="+", help="YAML files, run in this order")
    q.add_argument("--results", default="results")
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
    g.add_argument("--wins", type=int, nargs="+", default=[256, 16], help="window sizes in bp; 0 = one window over the whole sequence")
    g.add_argument("--overlap", type=float, nargs="+", default=[0.3, 0.5], help="one value for all channels, or one per window")
    g.add_argument("--de", type=int, default=128, help="token dimension")
    g.add_argument("--fine-dim", type=int, default=32,
                   help="models nested, mixed: token width p of the fine channel before the region aggregator")
    g.add_argument("--phase-patch", type=int, default=8,
                   help="model phase: bp per one-hot patch (query) of each coarse region")
    g.add_argument("--phase-dim", type=int, default=32, help="model phase: width of the patch queries / keys / values")
    g.add_argument("--phase-keys", type=int, default=8,
                   help="model phase: keys / values per region, projected from the region's SLKT token")
    g = r.add_argument_group("transformer (downstream encoder)")
    g.add_argument("--layers", type=int, default=2)
    g.add_argument("--heads", type=int, default=4)
    g.add_argument("--ffn-mult", type=int, default=4, help="feed-forward hidden size = ffn_mult * de")
    g.add_argument("--pe", default="rope", help="positional encoding on window centres in bp, see `python -m training_scripts pes`")
    g.add_argument("--pe-arg", action="append", default=[], metavar="KEY=VALUE", help="PE constructor argument")
    g = r.add_argument_group("cnn (convolutional stem on one-hot, models cnn, mixed)")
    g.add_argument("--conv-kernel", type=int, default=15, help="width of the first convolution")
    g.add_argument("--pool-stages", type=int, default=3, help="conv + pool x2 stages: tokens every 2^stages bp")
    g.add_argument("--cnn-block", default="simple", choices=["simple", "ntv3"],
                   help="simple: conv-LN-GELU + maxpool, constant width; ntv3: NTv3 ConvTowerBlock (pre-LN conv + "
                        "residual pointwise conv, avgpool, channels growing from width/4 to width)")
    g.add_argument("--cnn-width", type=int, help="stem channels (ntv3: last stage); default de, projected to de otherwise. "
                        "Model mixed with window channels: default --fine-dim, tokens projected to --fine-dim per bin")
    g.add_argument("--mix-fusion", default="seq", choices=["seq", "region"],
                   help="model mixed with window channels: seq = CNN tokens and SLKT region tokens in one sequence; "
                        "region = CNN tokens of each region fused into its token by an MLP")
    g.add_argument("--stage-blocks", type=int, default=1, help="conv blocks per stage, before each pooling")
    g = r.add_argument_group("training")
    g.add_argument("--epochs", type=int, default=100)
    g.add_argument("--patience", type=int, default=10)
    g.add_argument("--min-epochs", type=int, default=30, help="no early stopping before this many epochs (initial plateaus)")
    g.add_argument("--min-steps", type=int, default=3000,
                   help="no early stopping before this many optimizer steps either (small datasets: few steps per epoch); "
                        "--epochs is raised to min + patience if needed")
    g.add_argument("--bs", type=int, default=256, help="rows per optimizer step (effective batch)")
    g.add_argument("--micro-bs", type=int, help="rows per forward pass, gradients accumulated up to --bs (default: --bs); memory only, same training")
    g.add_argument("--lr", type=float, default=1e-3)
    g.add_argument("--warmup-steps", type=int, default=0,
                   help="linear learning-rate warmup over this many optimizer steps, then constant lr (0 = none)")
    g.add_argument("--kmer-lr-mult", type=float, default=1.0,
                   help="model mixed: learning rate of the k-mer branch = lr * this (against greedy learning: the "
                        "k-mer branch fits fast and starves the CNN); 1 = same lr for all")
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


def run_queue(configs, results, extra=()):
    import time
    import traceback
    from .aggregate import aggregate
    from .train import run_val
    done = []
    for i, cfg in enumerate(configs, 1):
        t0 = time.time()
        print(f"\n===== [{i}/{len(configs)}] {cfg} =====", flush=True)
        try:
            a = parse(["val", "--config", cfg, *extra])
            delattr(a, "cmd")
            run_val(a)
            done.append((cfg, "ok", time.time() - t0))
        except Exception:
            traceback.print_exc()
            done.append((cfg, "FAILED", time.time() - t0))
    print("\n===== queue summary =====")
    for cfg, status, sec in done:
        print(f"{status:6s} {sec / 3600:5.2f} h  {cfg}")
    aggregate(results)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []          # queue: options passed on to every val run
    argv = argv[:argv.index("--")] if "--" in argv else argv
    a = parse(argv)
    cmd = a.cmd
    delattr(a, "cmd")
    if cmd == "pes":
        from kmerbench.models.pe import REGISTRY
        for name, cls in REGISTRY.items():
            print(f"{name:12s} {(cls.__doc__ or '').strip().splitlines()[0]}")
    elif cmd == "splits":
        from .data import make_splits
        make_splits(a.data_root, overwrite=a.overwrite)
    elif cmd == "queue":
        run_queue(a.configs, a.results, extra)
    elif cmd == "aggregate":
        from .aggregate import aggregate
        aggregate(a.results)
    else:
        from .train import run_val
        run_val(a)
