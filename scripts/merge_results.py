#!/usr/bin/env python
"""Merge the result tags of a sweep, apply the label-free selection rule and draw the sweep figures.

    python scripts/merge_results.py --experiment l96 \
        --tags v1 sweep_marginal sweep_swd sweep_swdn sweep_sindy sweep_sindy_per_climate --out sweep

Writes into $CLIMLAW_ROOT/results/<experiment>/<out>/: merged d1/d2/d3 tables, summary_by_config.csv,
selection.csv and figures/ (refuses to replace an existing merge without --overwrite).
"""

import argparse
import os
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from climlaw.analysis import figures
from climlaw.analysis.sweep import merge_tags, select_configs, summarize
from climlaw.utils import get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--experiment", default="l96")
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--results-root", default=None, help="default: $CLIMLAW_ROOT/results")
    ap.add_argument("--tol", type=float, default=0.01, help="hist-test R2 tolerance of the selection rule")
    ap.add_argument("--exclude", nargs="*", default=[], help="run names to drop (superseded runs)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    log = get_logger("climlaw.merge")
    root = Path(args.results_root or Path(os.environ["CLIMLAW_ROOT"]) / "results") / args.experiment
    out = merge_tags(root, args.tags, args.out, args.overwrite, args.exclude)
    d1 = pd.read_csv(out / "d1.csv")
    d2s = pd.read_csv(out / "d2_summary.csv")
    d2p = pd.read_csv(out / "d2_patches.csv")
    d3 = pd.read_csv(out / "d3.csv")
    summary = summarize(d1, d2s, d3)
    summary.to_csv(out / "summary_by_config.csv", index=False)
    selection = select_configs(summary, tol=args.tol)
    selection.to_csv(out / "selection.csv", index=False)
    log.info("Selection (label-free rule, tol=%.3f):\n%s", args.tol, selection.to_string(index=False))

    fig_dir = out / "figures"
    figures.fig_sweep_alignment(summary, fig_dir)
    for base in ("sindy", "sindy_per_climate"):
        figures.fig_sweep_sindy(summary, fig_dir, base)
    figures.fig_h1_alignment_vs_signal(d1, d3, fig_dir)
    figures.fig_h2_distribution_vs_law(d1, d2s, fig_dir)
    keep = set(selection["selected"]) | {"noalign", "random_encoder", "raw", "physics", "climax"}
    figures.fig_d2_boxes(d2p[d2p["name"].isin(keep)], fig_dir)
    figures.fig_d3_quantiles(d3[d3["name"].isin(keep)], fig_dir)
    log.info("Merged results and figures in %s", out)


if __name__ == "__main__":
    main()
