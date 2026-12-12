#!/usr/bin/env python
"""Seed-level statistics (summary, planned contrasts, run-level correlations) of a diagnostics tag.

    python scripts/seed_stats.py --results $CLIMLAW_ROOT/results/cesm2w/v3b
    python scripts/seed_stats.py --results $CLIMLAW_ROOT/results/cesm2w/v3 --exclude swd:2 --out .../v3/stats_no_swd2

Outputs ``seed_runs.csv``, ``seed_summary.csv``, ``seed_contrasts.csv``, ``seed_correlations.csv`` in
``<results>/stats`` (or ``--out``); existing files are kept unless ``--overwrite``.
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.analysis.seed_stats import run_seed_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="diagnostics results directory (d1.csv, d2_summary.csv, d3.csv)")
    ap.add_argument("--out", default=None)
    ap.add_argument("--d3-file", default="d3.csv")
    ap.add_argument("--exclude", nargs="*", default=[], help="runs to leave out, as name:seed")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    exclude = [(s.split(":")[0], int(s.split(":")[1])) for s in args.exclude]
    out = run_seed_stats(args.results, args.out, args.d3_file, exclude, overwrite=args.overwrite)
    print(f"Seed statistics written to {out}")


if __name__ == "__main__":
    main()
