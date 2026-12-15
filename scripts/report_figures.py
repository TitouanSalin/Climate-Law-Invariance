#!/usr/bin/env python
"""Build every figure and table of the final report from the result files (no training).

    python scripts/report_figures.py --l96-results $L96_ROOT/results --cesm2-results $CESM2_ROOT/results \
        --out report/latex

Writes ``<out>/figures/fig{1..5}_*.pdf`` and ``<out>/tables/tab{1,2}_*.tex``.  Inputs:
* Lorenz-96: ``l96/sweep`` and ``l96/sweep2`` (alignment and CERA-SINDy sweeps), ``l96_two/v1``;
* CESM2: ``cesm2w/v3b/stats``, ``cesm2w/latent_physics/analysis_v1``, ``cesm2w/sweep_v1``,
  ``cesm2w/latent_physics_sweep/analysis_v1``, ``cesm2w/apparent_scaling/v1``.
Both roots default to ``$CLIMLAW_ROOT/results``.
"""

import argparse
import os
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from climlaw.analysis import apparent_scaling, report_figures, sweep_tradeoff
from climlaw.utils import get_logger

CESM2_SWEEP = ["noalign", "marginal_la1e-4", "marginal_la1e-3", "marginal_la1e-2", "marginal_la1e-1", "marginal"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    default = str(Path(os.environ.get("CLIMLAW_ROOT", ".")) / "results")
    ap.add_argument("--l96-results", default=default)
    ap.add_argument("--cesm2-results", default=default)
    ap.add_argument("--cesm2-runs", default=None, help="runs root of the CESM2 sweep (default: sibling of results)")
    ap.add_argument("--out", default="report/latex")
    ap.add_argument("--sindy-config", default="sindy_ld0.3_t0.05_d12", help="selected CERA-SINDy of the L96 sweep")
    args = ap.parse_args()
    log = get_logger("climlaw.report")
    l96, ces = Path(args.l96_results), Path(args.cesm2_results) / "cesm2w"
    runs = Path(args.cesm2_runs) if args.cesm2_runs else Path(args.cesm2_results).parent / "runs"
    figs, tabs = Path(args.out) / "figures", Path(args.out) / "tables"

    report_figures.fig_overview(figs)
    report_figures.fig_l96_sweep(l96 / "l96" / "sweep" / "summary_by_config.csv",
                                 l96 / "l96" / "sweep2" / "summary_by_config.csv", args.sindy_config, figs)
    lat = ces / "latent_physics" / "analysis_v1"
    report_figures.fig_latent(lat / "a1_probes.csv", lat / "a3_probes.csv", figs)
    df = sweep_tradeoff.load_points(ces / "sweep_v1", ces / "latent_physics_sweep" / "analysis_v1" / "a1_probes.csv",
                                    runs, "cesm2w", CESM2_SWEEP)
    sweep_tradeoff.figure(df, figs, name="fig4_tradeoff", height=2.01, latex=True)
    app = ces / "apparent_scaling" / "v1"
    apparent_scaling.figure_column(pd.read_csv(app / "summary.csv"), pd.read_csv(app / "bins.csv"), figs,
                                   name="fig5_scaling")
    report_figures.table_l96(l96 / "l96_two" / "v1", tabs / "tab1_l96.tex")
    report_figures.table_cesm2(ces / "v3b" / "stats" / "seed_summary.csv", tabs / "tab2_cesm2.tex")
    log.info("Report figures in %s, tables in %s", figs, tabs)


if __name__ == "__main__":
    main()
