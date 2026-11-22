"""Numpy SINDy toolkit for the post-hoc law analysis (D2).

Discrete-time SINDy with control (SINDYc):   y_{t+1} - y_t = Theta(y_t, u_t) Xi
fitted with sequentially thresholded least squares (STLSQ, Brunton et al. 2016) on column-
normalised libraries, a moving-block bootstrap for inclusion probabilities (E-SINDy, Fasel et al.
2022, adapted to autocorrelated series), and Jacobian spectra of the identified map.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations_with_replacement

import numpy as np


def polynomial_features(Y: np.ndarray, U: np.ndarray | None = None, degree: int = 2,
                        include_bias: bool = True) -> tuple[np.ndarray, list[str]]:
    Y = np.asarray(Y, dtype=np.float64)
    N, n = Y.shape
    cols, names = [], []
    if include_bias:
        cols.append(np.ones(N))
        names.append("1")
    for deg in range(1, degree + 1):
        for mono in combinations_with_replacement(range(n), deg):
            cols.append(np.prod(Y[:, list(mono)], axis=1))
            names.append("*".join(f"y{i}" for i in mono))
    if U is not None and U.shape[1] > 0:
        for j in range(U.shape[1]):
            cols.append(np.asarray(U[:, j], dtype=np.float64))
            names.append(f"u{j}")
    return np.column_stack(cols), names


def _ridge(A: np.ndarray, b: np.ndarray, alpha: float) -> np.ndarray:
    G = A.T @ A + alpha * len(A) * np.eye(A.shape[1])
    return np.linalg.solve(G, A.T @ b)


def stlsq(Theta: np.ndarray, dY: np.ndarray, threshold: float, alpha: float = 1e-6, max_iter: int = 20) -> np.ndarray:
    """STLSQ on the column-normalised library; returns Xi in the original (un-normalised) scale.

    The threshold therefore acts on the typical contribution |xi_j| * rms(theta_j) of each term,
    in units of the (standardised) state.
    """
    Theta = np.asarray(Theta, dtype=np.float64)
    dY = np.asarray(dY, dtype=np.float64)
    if dY.ndim == 1:
        dY = dY[:, None]
    scale = np.sqrt((Theta ** 2).mean(axis=0))
    scale[scale == 0] = 1.0
    A = Theta / scale
    Xi = _ridge(A, dY, alpha)
    prev = None
    for _ in range(max_iter):
        small = np.abs(Xi) < threshold
        if prev is not None and np.array_equal(small, prev):
            break
        prev = small
        Xi[small] = 0.0
        for j in range(dY.shape[1]):
            big = ~small[:, j]
            if big.any():
                Xi[big, j] = _ridge(A[:, big], dY[:, j], alpha)
    return Xi / scale[:, None]


def r2_score_multi(true: np.ndarray, pred: np.ndarray) -> float:
    """Variance-weighted R^2 over all output dimensions."""
    true, pred = np.asarray(true, dtype=np.float64), np.asarray(pred, dtype=np.float64)
    sse = float(((true - pred) ** 2).sum())
    sst = float(((true - true.mean(axis=0)) ** 2).sum())
    return 1.0 - sse / sst if sst > 0 else float("nan")


@dataclass
class SINDyFit:
    xi: np.ndarray          # (n_terms, n_state)
    names: list[str]
    degree: int
    n_state: int
    n_control: int
    threshold: float

    def theta(self, Y: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
        return polynomial_features(Y, U if self.n_control else None, self.degree)[0]

    def predict(self, Y: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
        return self.theta(Y, U) @ self.xi

    def step(self, Y: np.ndarray, U: np.ndarray | None = None) -> np.ndarray:
        return Y + self.predict(Y, U)

    def support(self) -> np.ndarray:
        return self.xi != 0

    def n_active(self) -> int:
        return int(self.support().sum())


def increments(Y: np.ndarray, U: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None, np.ndarray]:
    """(y_t, u_t, y_{t+1} - y_t) for a contiguous series."""
    Y = np.asarray(Y, dtype=np.float64)
    Ut = None if U is None or U.shape[1] == 0 else np.asarray(U[:-1], dtype=np.float64)
    return Y[:-1], Ut, Y[1:] - Y[:-1]


def fit_sindy(Y: np.ndarray, U: np.ndarray | None, threshold: float, degree: int = 2, alpha: float = 1e-6) -> SINDyFit:
    Yt, Ut, dY = increments(Y, U)
    Theta, names = polynomial_features(Yt, Ut, degree)
    xi = stlsq(Theta, dY, threshold, alpha)
    return SINDyFit(xi, names, degree, Y.shape[1], 0 if Ut is None else Ut.shape[1], threshold)


def evaluate_r2(fit: SINDyFit, Y: np.ndarray, U: np.ndarray | None) -> float:
    Yt, Ut, dY = increments(Y, U)
    return r2_score_multi(dY, fit.predict(Yt, Ut))


def select_threshold(Y_fit, U_fit, Y_val, U_val, thresholds, degree: int = 2, tol: float = 0.005,
                     alpha: float = 1e-6) -> tuple[float, list[dict]]:
    """Sparsest threshold whose validation R^2 is within ``tol`` of the best one."""
    curve = []
    for thr in sorted(float(t) for t in thresholds):
        fit = fit_sindy(Y_fit, U_fit, thr, degree, alpha)
        curve.append({"threshold": thr, "n_active": fit.n_active(), "r2_val": evaluate_r2(fit, Y_val, U_val)})
    best = max(c["r2_val"] for c in curve if np.isfinite(c["r2_val"]))
    ok = [c for c in curve if np.isfinite(c["r2_val"]) and c["r2_val"] >= best - tol]
    return max(c["threshold"] for c in ok), curve


def bootstrap_inclusion(Y: np.ndarray, U: np.ndarray | None, threshold: float, degree: int = 2,
                        n_boot: int = 30, block: int = 30, seed: int = 0, alpha: float = 1e-6
                        ) -> tuple[np.ndarray, np.ndarray]:
    """Moving-block bootstrap: inclusion probability and median of every coefficient."""
    Yt, Ut, dY = increments(Y, U)
    Theta, _ = polynomial_features(Yt, Ut, degree)
    N = len(Theta)
    block = max(1, min(block, N))
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(N / block))
    samples = []
    for _ in range(n_boot):
        starts = rng.integers(0, N - block + 1, size=n_blocks)
        idx = (starts[:, None] + np.arange(block)[None, :]).ravel()[:N]
        samples.append(stlsq(Theta[idx], dY[idx], threshold, alpha))
    samples = np.stack(samples)
    return (samples != 0).mean(axis=0), np.median(samples, axis=0)


def jacobian(fit: SINDyFit, y0: np.ndarray, u0: np.ndarray | None = None, h: float = 1e-4) -> np.ndarray:
    """Jacobian of the discrete map F(y) = y + Theta(y, u) Xi at y0 (central differences)."""
    y0 = np.asarray(y0, dtype=np.float64)
    n = len(y0)
    U = None if fit.n_control == 0 else np.repeat(np.atleast_2d(np.zeros(fit.n_control) if u0 is None else u0), 2, 0)
    J = np.empty((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = h
        Ypm = np.stack([y0 + e, y0 - e])
        F = fit.step(Ypm, U)
        J[:, i] = (F[0] - F[1]) / (2 * h)
    return J


def efolding_times(J: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """e-folding times (descending) of the linearised discrete map; inf for neutral/unstable modes."""
    lam = np.abs(np.linalg.eigvals(J))
    with np.errstate(divide="ignore"):
        tau = np.where(lam < 1.0, -dt / np.log(np.clip(lam, 1e-300, None)), np.inf)
    return np.sort(tau)[::-1]


def spectrum_log_ratio(tau_a: np.ndarray, tau_b: np.ndarray) -> float:
    """Mean |log(tau_a / tau_b)| over modes that are finite in both (sorted, matched by rank)."""
    ok = np.isfinite(tau_a) & np.isfinite(tau_b) & (tau_a > 0) & (tau_b > 0)
    if not ok.any():
        return float("nan")
    return float(np.mean(np.abs(np.log(tau_a[ok] / tau_b[ok]))))


def jaccard(support_a: np.ndarray, support_b: np.ndarray) -> float:
    a, b = np.asarray(support_a, bool), np.asarray(support_b, bool)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else 1.0


def coefficient_distance(xi_a: np.ndarray, xi_b: np.ndarray) -> float:
    """||xi_a - xi_b||_F / ||xi_b||_F (xi_b = reference law)."""
    denom = np.linalg.norm(xi_b)
    return float(np.linalg.norm(xi_a - xi_b) / denom) if denom > 0 else float("nan")
