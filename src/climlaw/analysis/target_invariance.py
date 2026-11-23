"""Is a normalised target more climate-invariant than the raw target?  (no training involved)

Motivation (pushforward ceiling): a predictor that only reads an aligned latent outputs the same
distribution in every climate.  Following Beucler et al. (2024), the target can be rewritten as
``y = g(x) + y*`` (additive closure) or ``y = s(x) * y*`` (multiplicative scale), where ``g`` / ``s``
depend on the inputs only, so that the remaining part ``y*`` is (hopefully) climate-invariant and the
climate-change signal is carried by ``g(x)`` / ``s(x)`` outside the aligned latent.

Lorenz-96 candidates (target U_k, sub-grid coupling term; inputs X):
* ``raw``              U itself;
* ``resid_linear``     U - (a + b X_k), closure fitted on the historical training period;
* ``resid_cubic``      U - poly3(X_k)  (Wilks-2005-style polynomial parameterisation);
* ``scaled_rms``       U / rms(X window of width w around k).

For every candidate and every climate we report the distribution shift with respect to the
historical climate (W1 and quantile shifts in units of the historical standard deviation) and, for the
closures, which fraction of the true change of the U quantiles the closure alone reproduces.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

from ..data.store import BandStore

QUANTILES = (0.01, 0.1, 0.5, 0.9, 0.99)


def _load(store_dir: Path, name: str) -> tuple[np.ndarray, np.ndarray]:
    store = BandStore(store_dir / name)
    return store.read("X")[:, 0, :].astype(np.float64), store.read("U")[:, 0, :].astype(np.float64)


def local_rms(X: np.ndarray, width: int = 8) -> np.ndarray:
    offsets = np.arange(width) - width // 2 + 1  # same window convention as the patches (k-3 .. k+4 for 8)
    return np.sqrt(np.mean([np.roll(X, -o, axis=1) ** 2 for o in offsets], axis=0))


def fit_closures(X: np.ndarray, U: np.ndarray) -> dict[str, np.ndarray]:
    x, u = X.ravel(), U.ravel()
    return {"linear": np.polyfit(x, u, 1), "cubic": np.polyfit(x, u, 3)}


def candidates(X: np.ndarray, U: np.ndarray, closures: dict, width: int) -> dict[str, np.ndarray]:
    g_lin = np.polyval(closures["linear"], X)
    g_cub = np.polyval(closures["cubic"], X)
    return {"raw": U, "resid_linear": U - g_lin, "resid_cubic": U - g_cub, "scaled_rms": U / local_rms(X, width),
            "_closure_linear": g_lin, "_closure_cubic": g_cub}


def shift_metrics(ref: np.ndarray, other: np.ndarray, max_points: int = 400_000, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    a, b = ref.ravel(), other.ravel()
    a = a if len(a) <= max_points else rng.choice(a, max_points, replace=False)
    b = b if len(b) <= max_points else rng.choice(b, max_points, replace=False)
    sd = a.std()
    qa, qb = np.quantile(a, QUANTILES), np.quantile(b, QUANTILES)
    out = {"w1_over_sd": wasserstein_distance(a, b) / sd, "mean_shift_over_sd": (b.mean() - a.mean()) / sd,
           "sd_ratio": b.std() / sd}
    for q, va, vb in zip(QUANTILES, qa, qb):
        out[f"q{q * 100:g}_shift_over_sd"] = (vb - va) / sd
    return out


def run(store_dir: str | Path, periods: dict[str, tuple[str, float]], ref: str = "hist",
        fit_frac: float = 0.7, width: int = 8) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``periods`` maps a period name to (store name, F).  Returns (shift table, closure-signal table)."""
    store_dir = Path(store_dir)
    data = {name: _load(store_dir, store) for name, (store, _) in periods.items()}
    Xh, Uh = data[ref]
    n_fit = int(fit_frac * len(Xh))
    closures = fit_closures(Xh[:n_fit], Uh[:n_fit])  # historical training part only (labels available)
    cands = {name: candidates(X, U, closures, width) for name, (X, U) in data.items()}
    rows, sig = [], []
    for name, (_, F) in periods.items():
        for cand in ("raw", "resid_linear", "resid_cubic", "scaled_rms"):
            rows.append({"period": name, "F": F, "candidate": cand,
                         **shift_metrics(cands[ref][cand][n_fit:] if name == ref else cands[ref][cand],
                                         cands[name][cand])})
        if name != ref:
            true_q = np.quantile(cands[name]["raw"], QUANTILES) - np.quantile(cands[ref]["raw"], QUANTILES)
            for kind in ("linear", "cubic"):
                g = cands[name][f"_closure_{kind}"]
                g_ref = cands[ref][f"_closure_{kind}"]
                gq = np.quantile(g, QUANTILES) - np.quantile(g_ref, QUANTILES)
                resid = cands[ref]["raw"] - g_ref
                sig.append({"period": name, "F": F, "closure": kind,
                            "closure_r2_ref": 1 - resid.var() / cands[ref]["raw"].var(),
                            "closure_r2_period": 1 - (cands[name]["raw"] - g).var() / cands[name]["raw"].var(),
                            **{f"closure_signal_q{q * 100:g}": (gq_i / tq_i if abs(tq_i) > 1e-6 else np.nan)
                               for q, gq_i, tq_i in zip(QUANTILES, gq, true_q)}})
    return pd.DataFrame(rows), pd.DataFrame(sig)


def figure(shifts: pd.DataFrame, out_dir: Path) -> list[Path]:
    """W1 shift (in historical sd) against F, one line per candidate (<= 4 series, validated palette)."""
    import matplotlib.pyplot as plt

    from .figures import FULL_W, INK2, MUTED, _save, apply_style

    apply_style()
    colors = {"raw": "#2a78d6", "resid_linear": "#eb6834", "resid_cubic": "#1baf7a", "scaled_rms": "#eda100"}
    labels = {"raw": "U (raw)", "resid_linear": "U − linear closure", "resid_cubic": "U − cubic closure",
              "scaled_rms": "U / local rms(X)"}
    metrics = [("w1_over_sd", "W1 shift / hist sd"), ("q99_shift_over_sd", "q99 shift / hist sd"),
               ("q1_shift_over_sd", "q1 shift / hist sd")]
    fig, axes = plt.subplots(1, len(metrics), figsize=(FULL_W, 2.3), layout="constrained")
    for ax, (col, title) in zip(axes, metrics):
        for cand, grp in shifts.groupby("candidate"):
            g = grp.sort_values("F")
            ax.plot(g["F"], g[col], color=colors[cand], marker="o", markersize=3.5, linewidth=1.3,
                    label=labels[cand])
        ax.axhline(0.0, color=MUTED, linewidth=0.8, zorder=0)
        ax.set_title(title, loc="left", color=INK2)
        ax.set_xlabel("forcing F (10 = historical)")
    handles, lab = axes[0].get_legend_handles_labels()
    fig.legend(handles, lab, loc="outside lower center", ncols=4)
    fig.suptitle("Lorenz-96: how much does each target candidate shift with the climate?", x=0.01, ha="left",
                 fontsize=8.5)
    return _save(fig, out_dir, "fig_target_invariance")
