"""Two checks on the latent dynamics of trained models (see ``scripts/latent_dynamics.py``).

* ``linear_predictability``: share of the variance of the one-step latent increments explained by a
  linear model of the current state (and the controls).  The model is fitted by least squares on the
  first 80 % of the historical series of the analysed tiles and scored on the last 20 %.
* ``active_terms``: number of coefficients of the latent law that survive the thresholding, per
  coefficient set (parametric law: Xi0 and Xi1; per-climate law: one set per training climate).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


def linear_predictability(Z: np.ndarray, U: np.ndarray | None = None, fit_frac: float = 0.8) -> float:
    """``Z``: (time, series, dims), ``U``: (time, controls).  Skill = 1 - error / increment variance."""
    Z = np.asarray(Z, dtype=float)
    T, P, d = Z.shape
    flat = Z.reshape(-1, d)
    sd = flat.std(axis=0)
    keep = sd > 1e-8  # dims switched off by the encoder carry no dynamics
    Z, d = (Z[..., keep] - flat.mean(axis=0)[keep]) / sd[keep], int(keep.sum())
    cols = [Z[:-1].reshape(-1, d), np.ones(((T - 1) * P, 1))]
    if U is not None and np.size(U):
        cols.append(np.repeat(np.asarray(U, dtype=float).reshape(T, -1)[:-1], P, axis=0))
    X, dZ = np.concatenate(cols, axis=1), (Z[1:] - Z[:-1]).reshape(-1, d)
    n_fit = int(fit_frac * (T - 1)) * P
    coef, *_ = np.linalg.lstsq(X[:n_fit], dZ[:n_fit], rcond=None)
    err = dZ[n_fit:] - X[n_fit:] @ coef
    return float(1.0 - (err ** 2).sum() / (dZ[n_fit:] ** 2).sum())


def active_terms(info: dict) -> list[dict]:
    """Non-zero coefficients of the latent law per coefficient set, and how many are constant terms."""
    table = pd.DataFrame(info.get("dynamics_table") or [], columns=["set", "term", "target", "coef", "mode"])
    if table.empty:
        return []
    mode = str(table["mode"].iloc[0])
    sets = [0] if mode == "shared" else [0, 1]
    active = table[table["coef"] != 0]
    return [{"mode": mode, "set": f"Xi{k}" if mode == "parametric" else str(k),
             "n_active": int((active["set"] == k).sum()),
             "n_constant": int(((active["set"] == k) & (active["term"] == "1")).sum())} for k in sets]


def run(runs_dir: str | Path, models: list[str], seeds: list[int], period: str = "hist",
        logger=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both checks for every run found in ``<runs_dir>/<model>/seed<k>/analysis``."""
    skill, terms = [], []
    for name in models:
        for seed in seeds:
            folder = Path(runs_dir) / name / f"seed{seed}" / "analysis"
            if not (folder / "latents_sindy.npz").exists():
                if logger:
                    logger.warning("Missing latents: %s", folder)
                continue
            with np.load(folder / "latents_sindy.npz") as z:
                U = z[f"{period}_u"] if f"{period}_u" in z.files else None
                value = linear_predictability(z[period], U)
            skill.append({"name": name, "seed": seed, "linear_skill": value})
            info = json.loads((folder / "info.json").read_text())
            terms += [{"name": name, "seed": seed, **row} for row in active_terms(info)]
            if logger:
                logger.info("%s seed %d: linear skill of the increments %.3f", name, seed, value)
    return pd.DataFrame(skill), pd.DataFrame(terms)
