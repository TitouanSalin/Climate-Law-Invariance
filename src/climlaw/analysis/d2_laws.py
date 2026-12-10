"""D2 — law invariance of a representation across climates (post-hoc discrete-time SINDYc).

For one representation (latent series of the selected patches in every period):

1. coordinates: standardise every latent dimension with *historical* statistics, project on the
   leading ``r`` historical principal components (same basis for all climates, so coefficient
   matrices are directly comparable), rescale to unit historical variance;
2. per patch, fit ``y_{t+1} - y_t = Theta(y_t, u_t) Xi`` (polynomials of degree <= 2 + seasonal
   controls) on the first ``fit_frac`` of every period; the sparsity threshold is selected once on
   the historical held-out years and reused for every climate;
3. metrics per patch and climate c (late, early, extra OOD periods):
   * ``r2_id``           historical law on historical held-out years,
   * ``r2_transfer_c``   historical law on held-out years of climate c,
   * ``r2_own_c``        law fitted in climate c on the same held-out years,
   * ``transfer_ratio_c`` = r2_transfer / r2_own (1 = the historical law transfers perfectly),
   * ``coef_dist_c``     ||Xi_c - Xi_hist|| / ||Xi_hist||, and ``coef_dist_null`` for an
                         independent realisation of the historical climate (internal variability),
   * ``coef_dist_norm_c`` = coef_dist_c / coef_dist_null (1 = indistinguishable from noise),
   * ``jaccard_c``       Jaccard index of the bootstrap supports (inclusion probability >= 0.5),
   * ``spec_logratio_c`` mean |log(tau_c / tau_hist)| of e-folding times of both laws linearised at
                         the *same* state (mean state of climate c): law change at fixed state,
   * ``n_active_*``      number of active terms;
4. optional dense ablation: an MLP map fitted on hist, evaluated on climate c;
5. optional variants for large climate shifts (CESM2), where a polynomial law fitted on historical
   states extrapolates badly in the warm climate:
   (a) ``support``: transfer measured only on warm states inside the historical support
       (``transfer_ratio_supp_c``, ``support_frac_c``);
   (b) ``anomaly``: laws of the anomalies, every climate centred on its own mean
       (``anom_transfer_ratio_c``, ``anom_coef_dist_norm_c``);
   (c) ``jacobian_states``: Jacobians of both laws at the same states, relative to the twin
       (``jac_dist_norm_c``).
"""

from __future__ import annotations

import numpy as np

from . import sindy

NULL_PERIOD = "twin"  # independent realisation of the historical climate (CESM2 member r1 / new L96 seed)


def reduce_coordinates(Z_by_period: dict[str, np.ndarray], r: int = 6, ref: str = "hist",
                       max_rows: int = 200_000, seed: int = 0) -> tuple[dict[str, np.ndarray], dict]:
    """Standardise with ``ref`` statistics, project on ``r`` reference PCs, unit reference variance."""
    Zr = Z_by_period[ref].reshape(-1, Z_by_period[ref].shape[-1]).astype(np.float64)
    mean = Zr.mean(axis=0)
    std = Zr.std(axis=0)
    std[std < 1e-8] = 1.0
    rng = np.random.default_rng(seed)
    rows = Zr if len(Zr) <= max_rows else Zr[rng.choice(len(Zr), max_rows, replace=False)]
    S = (rows - mean) / std
    _, svals, Vt = np.linalg.svd(S - S.mean(axis=0), full_matrices=False)
    r = min(r, Vt.shape[0])
    V = Vt[:r].T
    proj_ref = ((Zr - mean) / std) @ V
    scale = proj_ref.std(axis=0)
    scale[scale < 1e-8] = 1.0
    out = {}
    for name, Z in Z_by_period.items():
        T, P, d = Z.shape
        Y = (((Z.reshape(-1, d).astype(np.float64) - mean) / std) @ V) / scale
        out[name] = Y.reshape(T, P, r)
    explained = (svals[:r] ** 2).sum() / (svals ** 2).sum()
    return out, {"mean": mean, "std": std, "components": V, "scale": scale, "explained_variance": float(explained)}


def _split(n: int, fit_frac: float) -> tuple[slice, slice]:
    k = int(round(fit_frac * n))
    return slice(0, k), slice(k, n)


def _dense_transfer(Yh, Uh, Yc, Uc, fit_frac: float, seed: int = 0) -> tuple[float, float]:
    from sklearn.neural_network import MLPRegressor

    def xy(Y, U):
        Yt, Ut, dY = sindy.increments(Y, U)
        X = Yt if Ut is None else np.hstack([Yt, Ut])
        return X, dY

    fh, _ = _split(len(Yh), fit_frac)
    fc, hc = _split(len(Yc), fit_frac)
    Xh, dh = xy(Yh[fh], None if Uh is None else Uh[fh])
    Xc_fit, dc_fit = xy(Yc[fc], None if Uc is None else Uc[fc])
    Xc, dc = xy(Yc[hc], None if Uc is None else Uc[hc])
    kw = dict(hidden_layer_sizes=(64, 64), max_iter=300, early_stopping=True, random_state=seed)
    mh = MLPRegressor(**kw).fit(Xh, dh)
    mc = MLPRegressor(**kw).fit(Xc_fit, dc_fit)
    return sindy.r2_score_multi(dc, mh.predict(Xc)), sindy.r2_score_multi(dc, mc.predict(Xc))


def _support_mask(ref_states: np.ndarray, ref_check: np.ndarray, states: np.ndarray, q: float):
    """States within the support of ``ref_states``: nearest-neighbour distance <= the q-quantile of the
    distances of held-out reference states ``ref_check`` to ``ref_states``."""
    from scipy.spatial import cKDTree

    tree = cKDTree(ref_states)
    thr = float(np.quantile(tree.query(ref_check)[0], q))
    return tree.query(states)[0] <= thr


def _law_jacobian(fit: sindy.SINDyFit, y: np.ndarray, u: np.ndarray | None) -> np.ndarray:
    """Jacobian of the law part f (J of y + f(y) minus the identity)."""
    return sindy.jacobian(fit, y, u) - np.eye(len(y))


def _core_transfer(Yd: dict[str, np.ndarray], U: dict, thresholds, degree: int, fit_frac: float, tol: float,
                   prefix: str) -> dict:
    """Threshold selection on hist, one law per period, transfer ratio and coefficient distance
    (normalised by the twin) — the light version used for the anomaly laws."""
    def parts(period):
        f, h = _split(len(Yd[period]), fit_frac)
        u = U.get(period)
        return Yd[period][f], (None if u is None else u[f]), Yd[period][h], (None if u is None else u[h])

    yf, uf, yh, uh = parts("hist")
    thr, _ = sindy.select_threshold(yf, uf, yh, uh, thresholds, degree, tol)
    fits = {p: sindy.fit_sindy(parts(p)[0], parts(p)[1], thr, degree) for p in Yd}
    hist = fits["hist"]
    row = {f"{prefix}r2_id": sindy.evaluate_r2(hist, yh, uh)}
    null = sindy.coefficient_distance(fits[NULL_PERIOD].xi, hist.xi) if NULL_PERIOD in fits else float("nan")
    for period in Yd:
        if period == "hist":
            continue
        _, _, y_h, u_h = parts(period)
        r2_t, r2_o = sindy.evaluate_r2(hist, y_h, u_h), sindy.evaluate_r2(fits[period], y_h, u_h)
        row[f"{prefix}r2_transfer_{period}"], row[f"{prefix}r2_own_{period}"] = r2_t, r2_o
        row[f"{prefix}transfer_ratio_{period}"] = r2_t / r2_o if r2_o > 0.02 else float("nan")
        if period != NULL_PERIOD:
            d = sindy.coefficient_distance(fits[period].xi, hist.xi)
            row[f"{prefix}coef_dist_norm_{period}"] = d / null if np.isfinite(null) and null > 0 else float("nan")
    return row


def patch_law_metrics(Y: dict[str, np.ndarray], U: dict[str, np.ndarray | None], cfg: dict,
                      seed: int = 0) -> tuple[dict, dict]:
    """Metrics for one patch. ``Y[period]`` is (T, r); ``U[period]`` is (T, n_u) or None."""
    degree = int(cfg.get("degree", 2))
    fit_frac = float(cfg.get("fit_frac", 0.8))
    thresholds = [float(t) for t in cfg.get("thresholds", np.geomspace(1e-3, 0.3, 12))]
    n_boot = int(cfg.get("n_boot", 30))
    block = int(cfg.get("block", 30))
    tol = float(cfg.get("tol", 0.005))
    dt = float(cfg.get("dt", 1.0))

    def parts(period):
        f, h = _split(len(Y[period]), fit_frac)
        u = U.get(period)
        return Y[period][f], (None if u is None else u[f]), Y[period][h], (None if u is None else u[h])

    Yh_f, Uh_f, Yh_h, Uh_h = parts("hist")
    thr, curve = sindy.select_threshold(Yh_f, Uh_f, Yh_h, Uh_h, thresholds, degree, tol)
    fits = {}
    for period in Y:
        y_f, u_f, _, _ = parts(period)
        fits[period] = sindy.fit_sindy(y_f, u_f, thr, degree)
    hist = fits["hist"]
    row = {"threshold": thr, "r2_id": sindy.evaluate_r2(hist, Yh_h, Uh_h), "n_active_hist": hist.n_active()}

    incl = {}
    for period in Y:
        y_f, u_f, _, _ = parts(period)
        incl[period], _ = sindy.bootstrap_inclusion(y_f, u_f, thr, degree, n_boot, block, seed)

    if NULL_PERIOD in fits:  # independent twin of the historical climate = internal-variability null
        _, _, y_null_h, u_null_h = parts(NULL_PERIOD)
        row["coef_dist_null"] = sindy.coefficient_distance(fits[NULL_PERIOD].xi, hist.xi)
        row["jaccard_null"] = sindy.jaccard(incl[NULL_PERIOD] >= 0.5, incl["hist"] >= 0.5)
        row["r2_transfer_null"] = sindy.evaluate_r2(hist, y_null_h, u_null_h)
        ybar = Yh_f.mean(axis=0)
        row["spec_logratio_null"] = sindy.spectrum_log_ratio(
            sindy.efolding_times(sindy.jacobian(fits[NULL_PERIOD], ybar), dt),
            sindy.efolding_times(sindy.jacobian(hist, ybar), dt))

    for period in Y:
        if period in ("hist", NULL_PERIOD):
            continue
        y_f, _, y_h, u_h = parts(period)
        own = fits[period]
        r2_t = sindy.evaluate_r2(hist, y_h, u_h)
        r2_o = sindy.evaluate_r2(own, y_h, u_h)
        row[f"r2_transfer_{period}"] = r2_t
        row[f"r2_own_{period}"] = r2_o
        row[f"transfer_ratio_{period}"] = r2_t / r2_o if r2_o > 0.02 else float("nan")
        row[f"coef_dist_{period}"] = sindy.coefficient_distance(own.xi, hist.xi)
        null_dist = row.get("coef_dist_null", float("nan"))
        row[f"coef_dist_norm_{period}"] = (row[f"coef_dist_{period}"] / null_dist
                                           if np.isfinite(null_dist) and null_dist > 0 else float("nan"))
        row[f"jaccard_{period}"] = sindy.jaccard(incl[period] >= 0.5, incl["hist"] >= 0.5)
        ybar = y_f.mean(axis=0)
        tau_own = sindy.efolding_times(sindy.jacobian(own, ybar), dt)
        tau_hist = sindy.efolding_times(sindy.jacobian(hist, ybar), dt)
        row[f"spec_logratio_{period}"] = sindy.spectrum_log_ratio(tau_own, tau_hist)
        row[f"tau1_hist_at_{period}"] = float(tau_hist[0])
        row[f"tau1_own_{period}"] = float(tau_own[0])
        row[f"n_active_{period}"] = own.n_active()
        if cfg.get("dense_ablation", False) and period in cfg.get("dense_periods", [period]):
            d_t, d_o = _dense_transfer(Y["hist"], U.get("hist"), Y[period], U.get(period), fit_frac, seed)
            row[f"dense_r2_transfer_{period}"] = d_t
            row[f"dense_r2_own_{period}"] = d_o
            row[f"dense_transfer_ratio_{period}"] = d_t / d_o if d_o > 0.02 else float("nan")

    # (a) transfer restricted to the common support (separates a change of law from extrapolation)
    if cfg.get("support", False):
        q = float(cfg.get("support_quantile", 0.95))
        min_n = int(cfg.get("support_min", 50))
        ref_states, ref_check = sindy.increments(Yh_f)[0], sindy.increments(Yh_h)[0]
        for period in Y:
            if period == "hist":
                continue
            _, _, y_h, u_h = parts(period)
            Yt, Ut, dY = sindy.increments(y_h, u_h)
            m = _support_mask(ref_states, ref_check, Yt, q)
            row[f"support_frac_{period}"] = float(m.mean())
            if m.sum() >= min_n:
                Um = None if Ut is None else Ut[m]
                r2_t = sindy.r2_score_multi(dY[m], hist.predict(Yt[m], Um))
                r2_o = sindy.r2_score_multi(dY[m], fits[period].predict(Yt[m], Um))
                row[f"r2_transfer_supp_{period}"], row[f"r2_own_supp_{period}"] = r2_t, r2_o
                row[f"transfer_ratio_supp_{period}"] = r2_t / r2_o if r2_o > 0.02 else float("nan")

    # (b) laws of the anomalies: every climate centred on its own (fit-part) mean
    if cfg.get("anomaly", False):
        Ya = {}
        for period in Y:
            f, _ = _split(len(Y[period]), fit_frac)
            Ya[period] = Y[period] - Y[period][f].mean(axis=0)
        row |= _core_transfer(Ya, U, thresholds, degree, fit_frac, tol, prefix="anom_")

    # (c) Jacobians of both laws at the same states (hist held-out states inside the climate's support),
    # relative to the twin: 1 = law difference indistinguishable from internal variability
    n_jac = int(cfg.get("jacobian_states", 0))
    if n_jac > 0:
        rng = np.random.default_rng(seed)
        q = float(cfg.get("support_quantile", 0.95))
        hist_states, hist_u, _ = sindy.increments(Yh_h, Uh_h)
        jac_dist = {}
        for period in Y:
            if period == "hist":
                continue
            y_f, _, y_h, _ = parts(period)
            m = _support_mask(sindy.increments(y_f)[0], sindy.increments(y_h)[0], hist_states, q)
            idx = np.nonzero(m)[0]
            if len(idx) < 20:
                jac_dist[period] = float("nan")
                continue
            idx = rng.choice(idx, min(n_jac, len(idx)), replace=False)
            d = []
            for i in idx:
                u0 = None if hist_u is None else hist_u[i]
                Jh = _law_jacobian(hist, hist_states[i], u0)
                Jc = _law_jacobian(fits[period], hist_states[i], u0)
                nh = np.linalg.norm(Jh)
                if nh > 1e-9:
                    d.append(np.linalg.norm(Jc - Jh) / nh)
            jac_dist[period] = float(np.median(d)) if d else float("nan")
        null = jac_dist.get(NULL_PERIOD, float("nan"))
        for period, v in jac_dist.items():
            row[f"jac_dist_{period}"] = v
            if period != NULL_PERIOD:
                row[f"jac_dist_norm_{period}"] = v / null if np.isfinite(null) and null > 0 else float("nan")

    coefs = {f"xi_{p}": f.xi for p, f in fits.items()} | {f"incl_{p}": v for p, v in incl.items()}
    coefs["names"] = np.array(hist.names)
    coefs["pareto"] = np.array([[c["threshold"], c["n_active"], c["r2_val"]] for c in curve])
    return row, coefs


def run_d2(Z_by_period: dict[str, np.ndarray], U_by_period: dict[str, np.ndarray | None],
           patch_ids: np.ndarray, cfg: dict, seed: int = 0, max_dense_patches: int | None = None
           ) -> tuple[list[dict], dict, dict]:
    """Run the law-invariance analysis on all selected patches of one representation."""
    Y, info = reduce_coordinates(Z_by_period, r=int(cfg.get("r", 6)), seed=seed)
    rows, coefs = [], {}
    dense_budget = max_dense_patches if max_dense_patches is not None else int(cfg.get("dense_max_patches", 10))
    for j, pid in enumerate(patch_ids):
        local_cfg = dict(cfg)
        local_cfg["dense_ablation"] = bool(cfg.get("dense_ablation", False)) and j < dense_budget
        Yp = {k: v[:, j] for k, v in Y.items()}
        row, c = patch_law_metrics(Yp, U_by_period, local_cfg, seed)
        row["patch_id"] = int(pid)
        rows.append(row)
        coefs[int(pid)] = c
    return rows, coefs, info
