#!/usr/bin/env python
"""Extract the CESM2 band stores from the public Pangeo cloud archive (resumable).

    python scripts/extract_cesm2.py --config configs/data/cesm2_cloud.yaml --dry-run
    python scripts/extract_cesm2.py --config configs/data/cesm2_cloud.yaml                 # all stores
    python scripts/extract_cesm2.py --config configs/data/cesm2_cloud.yaml --stores historical

``--dry-run`` only reads catalog/metadata, checks coverage and prints the on-disk size.
Re-running continues an interrupted extraction; nothing is ever deleted.
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.config import load_config
from climlaw.data.extract import run_from_config
from climlaw.utils import get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--stores", nargs="*", default=None, help="subset of store names")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--override", nargs="*", action="extend", default=[], help="key.sub=value overrides")
    args = ap.parse_args()
    cfg = load_config(args.config, args.override)
    run_from_config(cfg, args.stores, args.dry_run, args.workers, get_logger("climlaw.extract"))


if __name__ == "__main__":
    main()
