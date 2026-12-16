#!/usr/bin/env python
"""Build every figure and table of the final report from the result files (no training).

    python scripts/report_figures.py                                    # from the result files of this repository
    python scripts/report_figures.py --results $CLIMLAW_ROOT/results    # from your own runs

Writes ``<out>/figures/fig{1..5}_*.{pdf,png}``, ``<out>/tables/tab{1,2}_*.tex`` and
``<out>/tables/sweep_trends.csv`` (significance of the trends of Fig. 4).  Inputs, relative to --results:
* Lorenz-96: ``l96/sweep`` and ``l96/sweep2`` (alignment and CERA-SINDy sweeps), ``l96_two/v1``;
* CESM2: ``cesm2w/v1/stats``, ``cesm2w/latent_physics/analysis_v1``, ``cesm2w/sweep_v1``,
  ``cesm2w/latent_physics_sweep/analysis_v1``, ``cesm2w/apparent_scaling/v1``.
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from climlaw.analysis import apparent_scaling, report_figures, sweep_tradeoff
from climlaw.utils import ensure_dir, get_logger

REPO = Path(__file__).resolve().parents[1]

CESM2_SWEEP = ["noalign", "marginal_la1e-4", "marginal_la1e-3", "marginal_la1e-2", "marginal_la1e-1", "marginal"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default=str(REPO / "results"))
    ap.add_argument("--out", default="reproduced")
    ap.add_argument("--sindy-config", default="sindy_ld0.3_t0.05_d12", help="selected CERA-SINDy of the L96 sweep")
    args = ap.parse_args()
    log = get_logger("climlaw.report")
    root, ces = Path(args.results), Path(args.results) / "cesm2w"
    figs, tabs = ensure_dir(Path(args.out) / "figures"), ensure_dir(Path(args.out) / "tables")

    report_figures.fig_overview(figs)
    report_figures.fig_l96_sweep(root / "l96" / "sweep" / "summary_by_config.csv",
                                 root / "l96" / "sweep2" / "summary_by_config.csv", args.sindy_config, figs)
    lat = ces / "latent_physics" / "analysis_v1"
    report_figures.fig_latent(lat / "a1_probes.csv", lat / "a3_probes.csv", figs)
    df = sweep_tradeoff.load_points(ces / "sweep_v1", ces / "latent_physics_sweep" / "analysis_v1" / "a1_probes.csv",
                                    REPO / "configs" / "cesm2w", CESM2_SWEEP)
    sweep_tradeoff.figure(df, figs, name="fig4_tradeoff", height=2.01, latex=True)
    trends = sweep_tradeoff.trends(df)
    trends.to_csv(tabs / "sweep_trends.csv", index=False)
    log.info("Trends against the alignment weight:\n%s", trends.round(3).to_string(index=False))
    app = ces / "apparent_scaling" / "v1"
    apparent_scaling.figure_column(pd.read_csv(app / "summary.csv"), pd.read_csv(app / "bins.csv"), figs,
                                   name="fig5_scaling")
    report_figures.table_l96(root / "l96_two" / "v1", tabs / "tab1_l96.tex")
    report_figures.table_cesm2(ces / "v1" / "stats" / "seed_summary.csv", tabs / "tab2_cesm2.tex")
    log.info("Report figures in %s, tables in %s", figs, tabs)


if __name__ == "__main__":
    main()
