#!/usr/bin/env python
"""Apparent vs climate-change temperature scaling of precipitation extremes (no training; see
``climlaw.analysis.apparent_scaling``).  Uses the common sample of the latent-physics extraction.

    python scripts/apparent_scaling.py \
        --samples $CLIMLAW_ROOT/results/cesm2w/latent_physics/samples.npz \
        --out $CLIMLAW_ROOT/results/cesm2w/apparent_scaling/v1

Writes summary.csv (scaling in %/K with 95 % bootstrap intervals), bins.csv (binned quantiles, the
table behind the figure) and figures/apparent_scaling.{pdf,png}; refuses to overwrite without --overwrite.
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.analysis.apparent_scaling import figure, run
from climlaw.utils import check_new_file, ensure_dir, get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", required=True, help="samples.npz of the latent-physics extraction")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-bins", type=int, default=8)
    ap.add_argument("--n-boot", type=int, default=200)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    log = get_logger("climlaw.apparent")
    out = ensure_dir(args.out)
    paths = [check_new_file(out / n, args.overwrite) for n in ("summary.csv", "bins.csv")]
    summary, bins = run(args.samples, n_bins=args.n_bins, n_boot=args.n_boot)
    summary.to_csv(paths[0], index=False)
    bins.to_csv(paths[1], index=False)
    figure(summary, bins, out / "figures")
    log.info("Scaling of precipitation extremes (%%/K):\n%s", summary.round(2).to_string(index=False))
    log.info("Binned quantiles:\n%s", bins.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
