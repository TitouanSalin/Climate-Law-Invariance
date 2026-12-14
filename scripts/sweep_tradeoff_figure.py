#!/usr/bin/env python
"""Trade-off figure of an alignment-weight sweep (OOD R2 vs extreme-precipitation signal, and where the
warming goes in the latent); see ``climlaw.analysis.sweep_tradeoff``.

    python scripts/sweep_tradeoff_figure.py --config configs/diagnostics/cesm2w_sweep.yaml --tag sweep_v1

Reads ``<results>/<experiment>/<tag>/d3.csv`` and, if present, the latent-physics probes of the sweep
(``<results>/<experiment>/<latent_physics.dir>/analysis_<probe-tag>/a1_probes.csv``); writes
``<results>/<experiment>/<tag>/figures/fig_sweep_tradeoff.{pdf,png}`` and the per-run table
``sweep_tradeoff.csv`` next to d3.csv.
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from climlaw.analysis.sweep_tradeoff import figure, load_points
from climlaw.config import load_config
from climlaw.utils import get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="diagnostics config of the sweep")
    ap.add_argument("--tag", required=True, help="diagnostics tag (results sub-directory)")
    ap.add_argument("--probe-tag", default="v1", help="tag of the latent-physics analyses")
    ap.add_argument("--signal", default="signal_ratio_q99p9", help="D3 column used as the signal axis")
    args = ap.parse_args()
    log = get_logger("climlaw.sweep_tradeoff")
    dcfg = load_config(args.config)
    root = Path(dcfg["paths"]["results"]) / dcfg["experiment"]
    probes = root / dcfg.get("latent_physics", {}).get("dir", "latent_physics") / f"analysis_{args.probe_tag}" / "a1_probes.csv"
    df = load_points(root / args.tag, probes, dcfg["paths"]["runs"], dcfg["experiment"], dcfg["models"], args.signal)
    df.to_csv(root / args.tag / "sweep_tradeoff.csv", index=False)
    qlabel = args.signal.replace("signal_ratio_", "").replace("p", ".")
    paths = figure(df, root / args.tag / "figures", quantile_label=qlabel)
    log.info("Per-weight means:\n%s", df.groupby("lambda_align").mean(numeric_only=True).round(3).to_string())
    log.info("Figure: %s", [str(p) for p in paths])


if __name__ == "__main__":
    main()
