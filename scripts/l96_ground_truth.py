#!/usr/bin/env python
"""Validate the SINDy machinery on single-scale Lorenz-96 with known coefficients.

    python scripts/l96_ground_truth.py --out $CLIMLAW_ROOT/results/l96/ground_truth

Writes l96_ground_truth.csv, l96_ground_truth.json and figures/ (refuses to overwrite).
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from climlaw.analysis.figures import fig_l96_truth
from climlaw.analysis.l96_truth import KEY_TERMS, ground_truth_check
from climlaw.utils import check_new_file, ensure_dir, save_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--forcings", nargs="*", type=float, default=[8.0, 10.0, 12.0, 16.0])
    ap.add_argument("--n-samples", type=int, default=3000)
    ap.add_argument("--threshold", type=float, default=0.05)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    out = ensure_dir(args.out)
    csv = check_new_file(Path(out) / "l96_ground_truth.csv", args.overwrite)
    df, summary = ground_truth_check(tuple(args.forcings), n_samples=args.n_samples, threshold=args.threshold)
    df.to_csv(csv, index=False)
    save_json(summary, Path(out) / "l96_ground_truth.json", overwrite=args.overwrite)
    fig_l96_truth(df[df["term"].isin(KEY_TERMS)], Path(out) / "figures")
    print(summary)


if __name__ == "__main__":
    main()
