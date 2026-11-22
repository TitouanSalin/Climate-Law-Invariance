"""Ground-truth validation of the SINDy machinery on single-scale Lorenz-96.

    dX_k/dt = X_{k-1} X_{k+1} - X_{k-2} X_{k-1} - X_k + F

With a translation-invariant local library (constant, neighbours k-2..k+2 and their pairwise
products) STLSQ should recover the same coefficients for every forcing F, except the constant
term, which equals F.  This is the sanity check that a "law invariance" metric detects exactly
the parameter that changes between climates and nothing else.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..data.l96 import simulate_ensemble
from .sindy import stlsq

TRUE_TERMS = {"x[+0]": -1.0, "x[-1]*x[+1]": 1.0, "x[-2]*x[-1]": -1.0}
KEY_TERMS = ["1", "x[+0]", "x[-1]*x[+1]", "x[-2]*x[-1]", "x[-1]", "x[+1]", "x[+0]*x[+0]", "x[-1]*x[-1]"]


def local_library(X: np.ndarray, offsets=(-2, -1, 0, 1, 2)) -> tuple[np.ndarray, list[str]]:
    """Library evaluated at every site, stacked as samples: X (N, K) -> Theta (N*K, M)."""
    nb = {o: np.roll(X, -o, axis=1) for o in offsets}  # nb[o][:, k] = X[:, k + o]
    cols, names = [np.ones_like(X)], ["1"]
    for o in offsets:
        cols.append(nb[o])
        names.append(f"x[{o:+d}]")
    for i, oi in enumerate(offsets):
        for oj in offsets[i:]:
            cols.append(nb[oi] * nb[oj])
            names.append(f"x[{oi:+d}]*x[{oj:+d}]")
    return np.stack(cols, axis=-1).reshape(-1, len(cols)), names


def ground_truth_check(F_list=(8.0, 10.0, 12.0, 16.0), K: int = 36, dt: float = 0.005, sample_every: int = 2,
                       n_samples: int = 3000, spinup_steps: int = 4000, seed: int = 0,
                       threshold: float = 0.05) -> tuple[pd.DataFrame, dict]:
    X, _ = simulate_ensemble(F_list, [seed + i for i in range(len(F_list))], K=K, J=0, dt=dt,
                             n_samples=n_samples, sample_every=sample_every, spinup_steps=spinup_steps)
    step = dt * sample_every
    rows, xis = [], {}
    for e, F in enumerate(F_list):
        Xe = X[:, e].astype(np.float64)
        dXdt = (Xe[2:] - Xe[:-2]) / (2.0 * step)
        Theta, names = local_library(Xe[1:-1])
        xi = stlsq(Theta, dXdt.reshape(-1, 1), threshold)[:, 0]
        xis[float(F)] = xi
        for name, est in zip(names, xi):
            true = float(F) if name == "1" else TRUE_TERMS.get(name, 0.0)
            rows.append({"F": float(F), "term": name, "estimate": float(est), "true": true})
    df = pd.DataFrame(rows)
    nonconst = df[df["term"] != "1"]
    summary = {
        "max_abs_error_nonconstant": float((nonconst["estimate"] - nonconst["true"]).abs().max()),
        "max_abs_error_constant": float((df.loc[df["term"] == "1", "estimate"] - df.loc[df["term"] == "1", "true"]).abs().max()),
        "n_active_per_F": {float(F): int((xi != 0).sum()) for F, xi in xis.items()},
    }
    ref = xis[float(F_list[0])]
    summary["coef_dist_excl_constant"] = {
        float(F): float(np.linalg.norm(xi[1:] - ref[1:]) / np.linalg.norm(ref[1:])) for F, xi in xis.items()}
    return df, summary
