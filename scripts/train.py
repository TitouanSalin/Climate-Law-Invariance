#!/usr/bin/env python
"""Train one model (one seed).  Resumes automatically; a completed run is never retrained.

    python scripts/train.py --config configs/cesm2w/swdn.yaml --seed 0
    python scripts/train.py --config configs/l96/sindy.yaml --seed 1 --override train.max_epochs=20

The run directory is  $CLIMLAW_ROOT/runs/<experiment>/<name>/seed<k>/.
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.config import load_config
from climlaw.training import train_run
from climlaw.utils import get_device


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None, help="auto | cuda | cpu (default: train.device)")
    ap.add_argument("--run-dir", default=None, help="override the run directory")
    ap.add_argument("--override", nargs="*", action="extend", default=[])
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    device = get_device(args.device) if args.device else None
    summary = train_run(cfg, args.seed, args.run_dir, device)
    print(summary)


if __name__ == "__main__":
    main()
