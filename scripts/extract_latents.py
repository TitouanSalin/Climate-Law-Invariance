#!/usr/bin/env python
"""Extract latents / prediction statistics needed by D1-D3 for trained runs and baselines.

    python scripts/extract_latents.py --config configs/diagnostics/cesm2w.yaml
    python scripts/extract_latents.py --config configs/diagnostics/cesm2w.yaml --models swdn sindy --seeds 0

Runs without ``completed.json`` are skipped with a warning.  Existing analysis files are kept
unless ``--overwrite`` is given.
"""

import argparse
from pathlib import Path

import _bootstrap  # noqa: F401

from climlaw.analysis.diagnostics import list_entries
from climlaw.analysis.extraction import extract_baseline, extract_run
from climlaw.config import load_config
from climlaw.utils import get_device, get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True, help="diagnostics config")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--seeds", nargs="*", type=int, default=None)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--override", nargs="*", action="extend", default=[])
    args = ap.parse_args()
    logger = get_logger("climlaw.extract")
    dcfg = load_config(args.config, args.override)
    if args.models is not None:
        dcfg["models"] = args.models
    if args.seeds is not None:
        dcfg["seeds"] = args.seeds
    if args.no_baselines:
        dcfg["baselines"] = []
    ds_cfg = load_config(Path(dcfg["_config_path"]).parent / dcfg["dataset_config"])["dataset"]
    device = get_device(args.device)
    for entry in list_entries(dcfg):
        if entry["kind"] == "run":
            if not (Path(entry["dir"]) / "completed.json").exists():
                logger.warning("Skipping %s seed %d: not trained yet", entry["name"], entry["seed"])
                continue
            extract_run(entry["dir"], dcfg, device, logger, args.overwrite)
        else:
            extract_baseline(entry["name"], ds_cfg, dcfg, entry["dir"], logger, args.overwrite)


if __name__ == "__main__":
    main()
