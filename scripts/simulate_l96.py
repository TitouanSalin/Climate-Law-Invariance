#!/usr/bin/env python
"""Simulate the two-scale Lorenz-96 runs (one band store per forcing / seed).

    python scripts/simulate_l96.py --config configs/data/l96.yaml

Existing runs are skipped (never overwritten).
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.config import load_config
from climlaw.data.l96 import run_from_config
from climlaw.utils import get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--override", nargs="*", action="extend", default=[])
    args = ap.parse_args()
    run_from_config(load_config(args.config, args.override), get_logger("climlaw.l96"))


if __name__ == "__main__":
    main()
