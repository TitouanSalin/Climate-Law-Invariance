#!/usr/bin/env python
"""Physical content of the latents (A1 where is the climate signal, A2 latent nearest neighbours,
A3 invariance of the encoding) — see ``climlaw.analysis.latent_physics``.

    python scripts/latent_physics.py extract --config configs/diagnostics/cesm2w.yaml          # GPU
    python scripts/latent_physics.py analyse --config configs/diagnostics/cesm2w.yaml --tag v1  # CPU

Outputs in ``<results>/<experiment>/latent_physics/`` (``samples.npz``, ``reps/``, ``analysis_<tag>/``);
existing files are kept unless ``--overwrite``.
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.analysis.latent_physics import analyse_latent_physics, extract_latent_physics
from climlaw.config import load_config
from climlaw.utils import get_device, get_logger


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["extract", "analyse"])
    ap.add_argument("--config", required=True, help="diagnostics config (needs a latent_physics section)")
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--only", nargs="*", default=None, help="analyse only these model names")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--override", nargs="*", action="extend", default=[])
    args = ap.parse_args()
    logger = get_logger("climlaw.latent_physics")
    dcfg = load_config(args.config, args.override)
    if args.step == "extract":
        extract_latent_physics(dcfg, get_device(args.device), logger, args.overwrite)
    else:
        analyse_latent_physics(dcfg, args.tag, logger, args.overwrite, args.only)


if __name__ == "__main__":
    main()
