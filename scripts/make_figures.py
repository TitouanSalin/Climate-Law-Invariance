#!/usr/bin/env python
"""(Re)draw the overview figures of a diagnostics tag (for the figures of the report, see report_figures.py).

    python scripts/make_figures.py --results $CLIMLAW_ROOT/results/cesm2w/v1
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.analysis.diagnostics import make_figures


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True)
    ap.add_argument("--ood", default="late", help="OOD period shown in the scatter/box figures")
    args = ap.parse_args()
    for path in make_figures(args.results, args.ood):
        print(path)


if __name__ == "__main__":
    main()
