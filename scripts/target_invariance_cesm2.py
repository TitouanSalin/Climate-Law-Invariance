#!/usr/bin/env python
"""CESM2: is pr / q_sat(T) more climate-invariant than pr?  (no training; see
``climlaw.analysis.target_invariance_cesm2``)

    python scripts/target_invariance_cesm2.py --config configs/cesm2w/noalign.yaml \
        --out $CLIMLAW_ROOT/results/cesm2w/target_normalization/v1

Writes domain_quantiles.csv, tile_quantiles.csv and summary.json (refuses to overwrite without --overwrite).
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.analysis.target_invariance_cesm2 import run
from climlaw.config import load_config
from climlaw.utils import check_new_file, ensure_dir, get_logger, save_json


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="training config whose dataset defines stores, periods and tiles")
    ap.add_argument("--out", required=True)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    log = get_logger("climlaw.target")
    ds_cfg = load_config(args.config)["dataset"]
    out = ensure_dir(args.out)
    paths = [check_new_file(out / n, args.overwrite) for n in ("domain_quantiles.csv", "tile_quantiles.csv")]
    domain, tiles, info = run(ds_cfg, logger=log)
    domain.to_csv(paths[0], index=False)
    tiles.to_csv(paths[1], index=False)
    save_json(info, out / "summary.json", overwrite=args.overwrite)
    cols = ["candidate", "period", "quantile", "change_pct", "pct_per_K", "twin_change_pct", "noise30_pct", "informative"]
    log.info("Domain quantile changes vs hist:\n%s", domain[cols].round(2).to_string(index=False))
    log.info("Per-tile changes:\n%s", tiles.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
