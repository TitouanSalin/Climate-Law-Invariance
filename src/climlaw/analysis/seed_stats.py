"""Seed-level statistics of the diagnostics (a few seeds per model).

With 3 seeds per model, per-model confidence intervals are wide and a two-sample test between two
single models cannot go below p = 0.10 (two-sided exact permutation, 3 vs 3).  The report therefore
relies on three complementary tables, all computed from the per-run rows of ``d1.csv``,
``d2_summary.csv`` and ``d3.csv``:

* ``seed_summary.csv``  — mean, sd, min, max and 95 % t-interval of every metric per model;
* ``seed_contrasts.csv`` — planned contrasts between models or groups of models (e.g. NoAlign vs the
  three aligned models pooled = 3 vs 9 runs), exact two-sided permutation p-value of the difference of
  means (all relabelings when there are at most ``max_exact`` of them, Monte Carlo otherwise),
  Holm correction over the contrasts of each metric, and the standardised difference;
* ``seed_correlations.csv`` — Spearman correlation between two metrics across runs (e.g. how
  separable the climates are in the latent vs how much extreme-precipitation signal is kept),
  with a permutation p-value, both across all runs and *within models* (each metric centred on its
  model mean, permutations within models), the latter being immune to between-model confounding.
"""

from __future__ import annotations

import itertools
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

D1_METRICS = ["clf_acc_hist_late", "swd_hist_late", "centroid_hist_late", "law_skill_late"]
D2_METRICS = ["anom_transfer_ratio_late", "jac_dist_norm_late", "transfer_ratio_supp_late", "support_frac_late",
              "transfer_ratio_late", "coef_dist_norm_late"]
D3_METRICS = ["r2_ref", "r2_ood", "signal_ratio_q95", "signal_ratio_q99", "signal_ratio_q99p5", "signal_ratio_q99p9",
              "abs_err_change_q99", "abs_err_change_q99p9", "scaling_ratio"]
DEFAULT_METRICS = D1_METRICS + D2_METRICS + D3_METRICS

DEFAULT_GROUPS = {"aligned": ["marginal", "swd", "swdn"],
                  "sindy_family": ["sindy", "sindy_per_climate", "sindy_param"]}
DEFAULT_CONTRASTS = [("noalign", "aligned"), ("noalign", "marginal"), ("noalign", "swd"), ("noalign", "swdn"),
                     ("noalign", "sindy_family"), ("aligned", "sindy_family"), ("sindy", "sindy_per_climate"),
                     ("sindy", "sindy_param"), ("noalign", "mlp"), ("noalign", "climax")]
DEFAULT_CORRELATIONS = [  # (x, y): H1 = alignment vs signal, H2 = alignment vs law invariance, D2 vs D3
    ("clf_acc_hist_late", "signal_ratio_q99p9"), ("clf_acc_hist_late", "signal_ratio_q99"),
    ("swd_hist_late", "signal_ratio_q99p9"), ("clf_acc_hist_late", "r2_ood"),
    ("clf_acc_hist_late", "anom_transfer_ratio_late"), ("clf_acc_hist_late", "jac_dist_norm_late"),
    ("swd_hist_late", "anom_transfer_ratio_late"), ("anom_transfer_ratio_late", "signal_ratio_q99p9"),
    ("jac_dist_norm_late", "r2_ood"), ("r2_ref", "r2_ood")]
MODEL_SETS = {"cera": ["noalign", "marginal", "swd", "swdn", "sindy", "sindy_per_climate", "sindy_param"],
              "trained": ["noalign", "marginal", "swd", "swdn", "sindy", "sindy_per_climate", "sindy_param",
                          "mlp", "climax"]}


def load_run_table(results_dir: str | Path, d3_file: str = "d3.csv",
                   exclude: list[tuple[str, int]] | None = None) -> pd.DataFrame:
    """One row per (name, seed): D1, D2 (median over patches) and D3 metrics merged."""
    results_dir = Path(results_dir)
    df = pd.read_csv(results_dir / "d1.csv")
    for name in ("d2_summary.csv", d3_file):
        path = results_dir / name
        if path.exists():
            other = pd.read_csv(path)
            other = other[[c for c in other.columns if c in ("name", "seed") or c not in df.columns]]
            df = df.merge(other, on=["name", "seed"], how="left")
    for name, seed in exclude or []:
        df = df[~((df["name"] == name) & (df["seed"] == int(seed)))]
    return df.reset_index(drop=True)


def _members(df: pd.DataFrame, label: str, groups: dict) -> np.ndarray:
    names = groups.get(label, [label])
    return df["name"].isin(names).to_numpy()


def seed_summary(df: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []
    for name, g in df.groupby("name", sort=False):
        for m in metrics:
            if m not in g:
                continue
            v = g[m].dropna().to_numpy(dtype=float)
            if len(v) == 0:
                continue
            sd = float(v.std(ddof=1)) if len(v) > 1 else np.nan
            half = float(stats.t.ppf(0.975, len(v) - 1) * sd / np.sqrt(len(v))) if len(v) > 1 else np.nan
            rows.append({"name": name, "metric": m, "n": len(v), "mean": float(v.mean()), "sd": sd,
                         "min": float(v.min()), "max": float(v.max()),
                         "ci95_low": float(v.mean()) - half, "ci95_high": float(v.mean()) + half})
    return pd.DataFrame(rows)


def permutation_test(a: np.ndarray, b: np.ndarray, max_exact: int = 200_000, n_mc: int = 100_000,
                     seed: int = 0) -> tuple[float, float]:
    """Two-sided permutation p-value of mean(a) - mean(b) (exact when feasible).  Returns (diff, p)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pooled = np.concatenate([a, b])
    n, na = len(pooled), len(a)
    obs = a.mean() - b.mean()
    total = pooled.sum()
    tol = 1e-12 * max(1.0, abs(obs))
    if comb(n, na) <= max_exact:
        sums = np.array([pooled[list(idx)].sum() for idx in itertools.combinations(range(n), na)])
    else:
        rng = np.random.default_rng(seed)
        sums = np.array([pooled[rng.permutation(n)[:na]].sum() for _ in range(n_mc)])
    diffs = sums / na - (total - sums) / (n - na)
    p = float(np.mean(np.abs(diffs) >= abs(obs) - tol))
    return float(obs), p


def holm(pvalues: list[float]) -> list[float]:
    p = np.asarray(pvalues, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = running
    return adj.tolist()


def seed_contrasts(df: pd.DataFrame, metrics: list[str], contrasts=DEFAULT_CONTRASTS,
                   groups: dict | None = None) -> pd.DataFrame:
    groups = DEFAULT_GROUPS if groups is None else groups
    rows = []
    for m in metrics:
        if m not in df:
            continue
        block = []
        for left, right in contrasts:
            a = df.loc[_members(df, left, groups), m].dropna().to_numpy(float)
            b = df.loc[_members(df, right, groups), m].dropna().to_numpy(float)
            if len(a) < 2 or len(b) < 2:
                continue
            diff, p = permutation_test(a, b)
            sd = np.sqrt(((len(a) - 1) * a.var(ddof=1) + (len(b) - 1) * b.var(ddof=1)) / (len(a) + len(b) - 2))
            block.append({"metric": m, "left": left, "right": right, "n_left": len(a), "n_right": len(b),
                          "mean_left": float(a.mean()), "mean_right": float(b.mean()), "diff": diff,
                          "std_diff": float(diff / sd) if sd > 0 else np.nan, "p_perm": p,
                          # smallest p any data could give (2x this when the groups have equal sizes)
                          "p_floor": 1.0 / comb(len(a) + len(b), len(a))})
        for row, p_adj in zip(block, holm([r["p_perm"] for r in block])):
            row["p_holm"] = p_adj
        rows.extend(block)
    return pd.DataFrame(rows)


def _spearman_perm(x: np.ndarray, y: np.ndarray, groups: np.ndarray | None, n_perm: int, seed: int) -> tuple[float, float]:
    rho = stats.spearmanr(x, y).statistic
    rng = np.random.default_rng(seed)
    count = 0
    for _ in range(n_perm):
        if groups is None:
            yp = rng.permutation(y)
        else:  # permute within models only
            yp = y.copy()
            for g in np.unique(groups):
                idx = np.nonzero(groups == g)[0]
                yp[idx] = y[rng.permutation(idx)]
        count += abs(stats.spearmanr(x, yp).statistic) >= abs(rho) - 1e-12
    return float(rho), float((count + 1) / (n_perm + 1))


def seed_correlations(df: pd.DataFrame, pairs=DEFAULT_CORRELATIONS, model_sets: dict | None = None,
                      n_perm: int = 5000, seed: int = 0) -> pd.DataFrame:
    model_sets = MODEL_SETS if model_sets is None else model_sets
    rows = []
    for set_name, names in model_sets.items():
        sub = df[df["name"].isin(names)]
        for x, y in pairs:
            if x not in sub or y not in sub:
                continue
            s = sub[["name", x, y]].dropna()
            if len(s) < 5 or s[x].nunique() < 2 or s[y].nunique() < 2:
                continue
            rho, p = _spearman_perm(s[x].to_numpy(float), s[y].to_numpy(float), None, n_perm, seed)
            cx = s[x] - s.groupby("name")[x].transform("mean")
            cy = s[y] - s.groupby("name")[y].transform("mean")
            rho_w, p_w = _spearman_perm(cx.to_numpy(float), cy.to_numpy(float), s["name"].to_numpy(), n_perm, seed)
            rows.append({"set": set_name, "x": x, "y": y, "n_runs": len(s), "n_models": s["name"].nunique(),
                         "spearman": rho, "p_perm": p, "spearman_within_model": rho_w, "p_perm_within": p_w})
    return pd.DataFrame(rows)


def run_seed_stats(results_dir: str | Path, out_dir: str | Path | None = None, d3_file: str = "d3.csv",
                   exclude: list[tuple[str, int]] | None = None, metrics: list[str] | None = None,
                   overwrite: bool = False) -> Path:
    results_dir = Path(results_dir)
    out = Path(out_dir) if out_dir else results_dir / "stats"
    names = ("seed_runs.csv", "seed_summary.csv", "seed_contrasts.csv", "seed_correlations.csv")
    if any((out / n).exists() for n in names) and not overwrite:
        raise FileExistsError(f"{out} already holds seed statistics (use --overwrite or another --out)")
    out.mkdir(parents=True, exist_ok=True)
    df = load_run_table(results_dir, d3_file, exclude)
    metrics = [m for m in (metrics or DEFAULT_METRICS) if m in df.columns]
    df.to_csv(out / "seed_runs.csv", index=False)
    seed_summary(df, metrics).to_csv(out / "seed_summary.csv", index=False)
    seed_contrasts(df, metrics).to_csv(out / "seed_contrasts.csv", index=False)
    seed_correlations(df).to_csv(out / "seed_correlations.csv", index=False)
    return out
