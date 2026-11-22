"""Two-scale Lorenz-96 testbed (Lorenz 1996; Wilks 2005).

    dX_k/dt   = -X_{k-1}(X_{k-2} - X_{k+1}) - X_k + F + U_k,      U_k = -(h c / b) sum_j Y_{j,k}
    dY_{j,k}/dt = -c b Y_{j+1,k}(Y_{j+2,k} - Y_{j-1,k}) - c Y_{j,k} + (h c / b) X_k

The forcing ``F`` plays the role of the climate: historical (labelled) = F_hist, alignment
climate (unlabelled) = F_early, out-of-distribution = F_late.  The prediction target is the
sub-grid coupling term ``U`` (analogue of a convective parameterisation, as in the original
CERA setting), predicted from windows of the resolved variables ``X``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from ..utils import ensure_dir, get_logger, save_json


def tendencies(X: np.ndarray, Y: np.ndarray | None, F: np.ndarray, h: float, b: float, c: float):
    """Return (dX/dt, dY/dt, U) for an ensemble: X (E, K), Y (E, K, J) or None, F (E,)."""
    adv = (np.roll(X, -1, axis=-1) - np.roll(X, 2, axis=-1)) * np.roll(X, 1, axis=-1)
    dX = adv - X + F[:, None]
    if Y is None:
        return dX, None, np.zeros_like(X)
    E, K, J = Y.shape
    U = -(h * c / b) * Y.sum(axis=-1)
    dX = dX + U
    Yf = Y.reshape(E, K * J)
    adv_y = -c * b * np.roll(Yf, -1, axis=-1) * (np.roll(Yf, -2, axis=-1) - np.roll(Yf, 1, axis=-1))
    dY = adv_y - c * Yf + (h * c / b) * np.repeat(X, J, axis=-1)
    return dX, dY.reshape(E, K, J), U


def rk4_step(X, Y, F, dt, h, b, c):
    k1x, k1y, _ = tendencies(X, Y, F, h, b, c)
    if Y is None:
        k2x, _, _ = tendencies(X + 0.5 * dt * k1x, None, F, h, b, c)
        k3x, _, _ = tendencies(X + 0.5 * dt * k2x, None, F, h, b, c)
        k4x, _, _ = tendencies(X + dt * k3x, None, F, h, b, c)
        return X + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x), None
    k2x, k2y, _ = tendencies(X + 0.5 * dt * k1x, Y + 0.5 * dt * k1y, F, h, b, c)
    k3x, k3y, _ = tendencies(X + 0.5 * dt * k2x, Y + 0.5 * dt * k2y, F, h, b, c)
    k4x, k4y, _ = tendencies(X + dt * k3x, Y + dt * k3y, F, h, b, c)
    Xn = X + dt / 6.0 * (k1x + 2 * k2x + 2 * k3x + k4x)
    Yn = Y + dt / 6.0 * (k1y + 2 * k2y + 2 * k3y + k4y)
    return Xn, Yn


def simulate_ensemble(F_list, seeds, K: int = 36, J: int = 10, h: float = 1.0, b: float = 10.0,
                      c: float = 10.0, dt: float = 0.001, n_samples: int = 1000, sample_every: int = 50,
                      spinup_steps: int = 10000, logger=None) -> tuple[np.ndarray, np.ndarray]:
    """Integrate independent members (one per (F, seed)) together.  Returns X, U of shape (N, E, K).

    ``J = 0`` gives the single-scale model (U = 0).
    """
    F = np.asarray(F_list, dtype=np.float64)
    E = len(F)
    X = np.empty((E, K))
    Y = np.empty((E, K, J)) if J > 0 else None
    for e, seed in enumerate(seeds):
        rng = np.random.default_rng(int(seed))
        X[e] = F[e] * (1.0 + 0.01 * rng.standard_normal(K))
        if Y is not None:
            Y[e] = 0.01 * rng.standard_normal((K, J))
    for _ in range(int(spinup_steps)):
        X, Y = rk4_step(X, Y, F, dt, h, b, c)
    out_x = np.empty((n_samples, E, K), dtype=np.float32)
    out_u = np.empty((n_samples, E, K), dtype=np.float32)
    report = max(1, n_samples // 10)
    for i in range(n_samples):
        for _ in range(int(sample_every)):
            X, Y = rk4_step(X, Y, F, dt, h, b, c)
        out_x[i] = X
        out_u[i] = (-(h * c / b) * Y.sum(axis=-1)) if Y is not None else 0.0
        if logger is not None and (i + 1) % report == 0:
            logger.info("L96: %d/%d samples", i + 1, n_samples)
    if not np.all(np.isfinite(out_x)):
        raise FloatingPointError("Lorenz-96 integration diverged; reduce dt")
    return out_x, out_u


def write_store(out_dir: str | Path, X: np.ndarray, U: np.ndarray, meta: dict) -> Path:
    """Write one member as a band store with H = 1 and W = K (never overwrites)."""
    out_dir = Path(out_dir)
    if (out_dir / "meta.json").exists():
        raise FileExistsError(f"{out_dir} already exists; not overwriting")
    ensure_dir(out_dir)
    n, K = X.shape
    np.save(out_dir / "X.npy", X.reshape(n, 1, K).astype(np.float32))
    np.save(out_dir / "U.npy", U.reshape(n, 1, K).astype(np.float32))
    dt_sample = float(meta["dt"]) * int(meta["sample_every"])
    np.savez(out_dir / "coords.npz", time=dt_sample * np.arange(1, n + 1))
    save_json(meta | {"kind": "l96_store", "shape": [n, 1, K], "complete": True,
                      "dt_sample": dt_sample}, out_dir / "meta.json")
    return out_dir


def run_from_config(cfg: dict, logger=None) -> list[Path]:
    """Simulate every configured run that does not exist yet (entry point of simulate_l96.py)."""
    logger = logger or get_logger()
    lc = cfg["l96"]
    out_root = ensure_dir(lc["out_dir"])
    todo = {name: r for name, r in lc["runs"].items() if not (out_root / name / "meta.json").exists()}
    for name in set(lc["runs"]) - set(todo):
        logger.info("L96 run %s already exists, skipping", name)
    if not todo:
        return [out_root / n for n in lc["runs"]]
    names = list(todo)
    params = {k: lc[k] for k in ("K", "J", "h", "b", "c", "dt")}
    X, U = simulate_ensemble([float(todo[n]["F"]) for n in names], [int(todo[n]["seed"]) for n in names],
                             K=int(lc["K"]), J=int(lc["J"]), h=float(lc["h"]), b=float(lc["b"]),
                             c=float(lc["c"]), dt=float(lc["dt"]), n_samples=int(lc["n_samples"]),
                             sample_every=int(lc["sample_every"]),
                             spinup_steps=int(round(float(lc["spinup_mtu"]) / float(lc["dt"]))), logger=logger)
    paths = []
    for e, name in enumerate(names):
        meta = {**params, "F": float(todo[name]["F"]), "seed": int(todo[name]["seed"]),
                "sample_every": int(lc["sample_every"]), "run": name}
        paths.append(write_store(out_root / name, X[:, e], U[:, e], meta))
        logger.info("L96 run %s (F=%.1f) written to %s", name, meta["F"], out_root / name)
    return paths
