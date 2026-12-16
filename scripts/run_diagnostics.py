#!/usr/bin/env python
"""Compute D1 / D2 / D3 for every extracted run and baseline, then draw the figures.

    python scripts/run_diagnostics.py --config configs/diagnostics/cesm2w.yaml --tag v1

Results go to $CLIMLAW_ROOT/results/<experiment>/<tag>/ ; an existing tag is never replaced
unless --overwrite is given.
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.analysis.diagnostics import make_figures, run_all
from climlaw.config import load_config
from climlaw.utils import get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--override", nargs="*", action="extend", default=[])
    args = ap.parse_args()
    dcfg = load_config(args.config, args.override)
    logger = get_logger("climlaw.diagnostics")
    out = run_all(dcfg, args.tag, args.overwrite, logger)
    if not args.no_figures:
        make_figures(out, dcfg.get("figures_ood", "late"), logger)


if __name__ == "__main__":
    main()
