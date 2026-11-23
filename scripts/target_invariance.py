#!/usr/bin/env python
"""Step 2 of the L96 plan: is a normalised target more climate-invariant than U?  (no training)

    python scripts/target_invariance.py --out $CLIMLAW_ROOT/results/l96/target_invariance

Writes shifts.csv, closure_signal.csv and figures/ (refuses to overwrite without --overwrite).
"""

import argparse
import os
from pathlib import Path

import _bootstrap  # noqa: F401

from climlaw.analysis.target_invariance import figure, run
from climlaw.utils import check_new_file, ensure_dir, get_logger

PERIODS = {"hist": ("hist", 10.0), "twin": ("twin", 10.0), "early": ("early", 12.0), "late14": ("late14", 14.0),
           "late": ("late", 16.0), "late18": ("late18", 18.0)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store-dir", default=None, help="default: $CLIMLAW_ROOT/data/l96")
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=8, help="window width of the local-rms scale")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    log = get_logger("climlaw.target")
    store_dir = Path(args.store_dir or Path(os.environ["CLIMLAW_ROOT"]) / "data" / "l96")
    out = ensure_dir(args.out)
    shifts_path = check_new_file(out / "shifts.csv", args.overwrite)
    signal_path = check_new_file(out / "closure_signal.csv", args.overwrite)
    shifts, signal = run(store_dir, PERIODS, width=args.width)
    shifts.to_csv(shifts_path, index=False)
    signal.to_csv(signal_path, index=False)
    figure(shifts, out / "figures")
    cols = ["period", "F", "candidate", "w1_over_sd", "q1_shift_over_sd", "q99_shift_over_sd", "sd_ratio"]
    log.info("Distribution shifts vs hist:\n%s", shifts[cols].round(3).to_string(index=False))
    log.info("Closure signal:\n%s", signal.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
