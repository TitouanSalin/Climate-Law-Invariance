#!/usr/bin/env python
"""Recompute D3 from the stored statistics of an existing result tag (no D2, nothing overwritten).

    python scripts/recompute_d3.py --config configs/diagnostics/cesm2_v2b.yaml --tag v2b
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from climlaw.analysis.diagnostics import recompute_d3
from climlaw.config import load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out-name", default="d3_corrected.csv")
    ap.add_argument("--override", nargs="*", action="extend", default=[])
    args = ap.parse_args()
    dcfg = load_config(args.config, args.override)
    recompute_d3(dcfg, Path(dcfg["paths"]["results"]) / dcfg["experiment"] / args.tag, args.out_name)


if __name__ == "__main__":
    main()
