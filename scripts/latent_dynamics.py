#!/usr/bin/env python
"""Linear predictability of the latent increments and number of active terms of the latent laws
(see ``climlaw.analysis.latent_dynamics``).  Uses the latents written by extract_latents.py.

    python scripts/latent_dynamics.py --runs $CLIMLAW_ROOT/runs/cesm2w --out $CLIMLAW_ROOT/results/cesm2w/latent_dynamics/v1

Writes linear_predictability.csv and law_terms.csv (refuses to overwrite without --overwrite).
"""

import argparse

import _bootstrap  # noqa: F401

from climlaw.analysis.latent_dynamics import run
from climlaw.utils import check_new_file, ensure_dir, get_logger

MODELS = ["noalign", "marginal", "swd", "swdn", "sindy", "sindy_per_climate", "sindy_param", "mlp", "climax"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", required=True, help="directory holding <model>/seed<k>/ of one experiment")
    ap.add_argument("--out", required=True)
    ap.add_argument("--models", nargs="*", default=MODELS)
    ap.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    log = get_logger("climlaw.latent_dynamics")
    out = ensure_dir(args.out)
    paths = [check_new_file(out / n, args.overwrite) for n in ("linear_predictability.csv", "law_terms.csv")]
    skill, terms = run(args.runs, args.models, args.seeds, logger=log)
    skill.to_csv(paths[0], index=False)
    terms.to_csv(paths[1], index=False)
    log.info("Linear skill of the one-step increments:\n%s",
             skill.groupby("name", sort=False)["linear_skill"].agg(["mean", "min", "max"]).round(3).to_string())
    if len(terms):
        log.info("Active terms of the latent laws:\n%s", terms.to_string(index=False))


if __name__ == "__main__":
    main()
