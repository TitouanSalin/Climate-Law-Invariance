"""Apparent vs climate-change temperature scaling of precipitation extremes (no training).

Can the response of precipitation extremes to warming be learned from present-day variability?
The sensitivity of extremes to temperature measured across days and places of one climate (the
*apparent* scaling) is compared with their actual change between climates (the *climate-change*
scaling); in observations and models the two generally differ (e.g. Bao et al. 2017, Nat. Clim.
Change 7, 128), because a hot day of the present climate is hot for reasons (clear sky, dry air mass,
season, region) that a warmer climate does not share.

Input: the common sample of the latent-physics extraction (``samples.npz``): window-centre surface
temperature ``tas_c`` (~ the target tile), surface relative humidity ``rh_sfc_c``, the true target
tile (mm/day), patch id and day of year of every sampled (day, patch) point.

* present climate = ``hist`` + ``twin`` points, future = ``late`` points;
* climate-change scaling: ``(Q_future / Q_present) ** (1 / dT) - 1`` with ``dT`` the difference of the
  mean tile temperature;
* apparent scaling ``across``: present points binned by tile temperature (tiles and seasons pooled);
* apparent scaling ``within``: binned by the temperature anomaly with respect to the mean of the same
  tile and 3-month season (removes geography and the seasonal cycle);
* per bin, the quantile of all pixel values of the bin's tiles; scaling = ``exp(b) - 1`` with ``b`` the
  least-squares slope of log(quantile) against the bin-mean temperature, in %/K;
* 95 % intervals from a bootstrap over sampled points (tiles kept whole).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

QUANTILES = (0.99, 0.999)


def within_anomaly(T: np.ndarray, patch: np.ndarray, doy: np.ndarray, n_seasons: int = 4) -> np.ndarray:
    """Temperature anomaly with respect to the mean of the same patch and season."""
    season = np.minimum((np.asarray(doy) - 1) * n_seasons // 365, n_seasons - 1)
    key = np.asarray(patch) * n_seasons + season
    _, inv = np.unique(key, return_inverse=True)
    mean = np.bincount(inv, weights=T) / np.bincount(inv)
    return T - mean[inv]


def bin_edges(x: np.ndarray, n_bins: int) -> np.ndarray:
    return np.quantile(x, np.linspace(0.0, 1.0, n_bins + 1))


def binned_quantiles(x: np.ndarray, Y: np.ndarray, edges: np.ndarray, qs=QUANTILES,
                     extra: dict[str, np.ndarray] | None = None) -> pd.DataFrame:
    """Per bin of ``x``: mean ``x``, number of points, quantiles of all pixel values, means of ``extra``."""
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, len(edges) - 2)
    rows = []
    for b in range(len(edges) - 1):
        m = idx == b
        row = {"bin": b, "x_mean": float(x[m].mean()), "n_points": int(m.sum())}
        vals = Y[m].ravel()
        for q, v in zip(qs, np.quantile(vals, qs)):
            row[f"q{q:g}"] = float(v)
        for name, arr in (extra or {}).items():
            row[f"{name}_mean"] = float(arr[m].mean())
        rows.append(row)
    return pd.DataFrame(rows)


def loglinear_scaling(x: np.ndarray, values: np.ndarray) -> float:
    """exp(slope of log(values) vs x) - 1, in % per unit of x."""
    slope = np.polyfit(np.asarray(x, float), np.log(np.asarray(values, float)), 1)[0]
    return float(100.0 * (np.exp(slope) - 1.0))


def climate_change_scaling(Y_present: np.ndarray, Y_future: np.ndarray, dT: float, qs=QUANTILES) -> dict:
    qp, qf = np.quantile(Y_present.ravel(), qs), np.quantile(Y_future.ravel(), qs)
    return {q: float(100.0 * ((f / p) ** (1.0 / dT) - 1.0)) for q, p, f in zip(qs, qp, qf)}


def load_sample(path: str | Path, periods) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as f:
        s = {k: f[k] for k in f.files}
    names = [str(n) for n in s["desc_names"]]
    out = {"T": [], "RH": [], "Y": [], "patch": [], "doy": []}
    for p in periods:
        desc = s[f"{p}_desc"]
        out["T"].append(desc[:, names.index("tas_c")])
        out["RH"].append(desc[:, names.index("rh_sfc_c")] if "rh_sfc_c" in names else np.full(len(desc), np.nan))
        out["Y"].append(s[f"{p}_y"])
        out["patch"].append(s[f"{p}_patch"])
        out["doy"].append(s[f"{p}_doy"])
    return {k: np.concatenate(v).astype(np.float64 if k in ("T", "RH", "Y") else np.int64) for k, v in out.items()}


def run(samples_path: str | Path, present=("hist", "twin"), future=("late",), qs=QUANTILES, n_bins: int = 8,
        n_boot: int = 200, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Returns (summary: one row per kind and quantile with the scaling and its 95 % interval,
    bins: the binned quantiles of the two apparent scalings)."""
    pres, fut = load_sample(samples_path, present), load_sample(samples_path, future)
    dT = float(fut["T"].mean() - pres["T"].mean())
    xs = {"across": pres["T"], "within": within_anomaly(pres["T"], pres["patch"], pres["doy"])}
    edges = {k: bin_edges(x, n_bins) for k, x in xs.items()}
    bins = pd.concat([binned_quantiles(x, pres["Y"], edges[k], qs, {"rh": pres["RH"]}).assign(kind=k)
                      for k, x in xs.items()], ignore_index=True)

    def estimate(ip: np.ndarray, iff: np.ndarray) -> dict:
        est = {("climate_change", q): v for q, v in
               climate_change_scaling(pres["Y"][ip], fut["Y"][iff], float(fut["T"][iff].mean() - pres["T"][ip].mean()),
                                      qs).items()}
        for k, x in xs.items():
            b = binned_quantiles(x[ip], pres["Y"][ip], edges[k], qs)
            for q in qs:
                est[(k, q)] = loglinear_scaling(b["x_mean"], b[f"q{q:g}"])
        return est

    point = estimate(np.arange(len(pres["T"])), np.arange(len(fut["T"])))
    rng = np.random.default_rng(seed)
    boot = [estimate(rng.integers(0, len(pres["T"]), len(pres["T"])), rng.integers(0, len(fut["T"]), len(fut["T"])))
            for _ in range(n_boot)]
    rows = []
    for (kind, q), v in point.items():
        dist = np.array([b[(kind, q)] for b in boot]) if boot else np.array([np.nan])
        rows.append({"kind": kind, "quantile": q, "pct_per_K": v, "ci_low": float(np.nanpercentile(dist, 2.5)),
                     "ci_high": float(np.nanpercentile(dist, 97.5)), "dT_climate": dT,
                     "n_present": len(pres["T"]), "n_future": len(fut["T"])})
    return pd.DataFrame(rows), bins


def figure(summary: pd.DataFrame, bins: pd.DataFrame, out_dir: str | Path, name: str = "apparent_scaling",
           height: float = 2.4) -> list[Path]:
    """Two panels (across tiles and seasons / within tile and season): binned quantiles of the present
    climate (solid, markers) and the climate-change scaling drawn through the middle bin (dashed)."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

    from .figures import FULL_W, INK2, MUTED, _save, apply_style

    apply_style()
    colors = {0.99: "#257de0", 0.999: "#f47230"}  # validated categorical pair (light mode), direct labels
    qs = sorted(summary["quantile"].unique())
    cc = summary[summary.kind == "climate_change"].set_index("quantile")["pct_per_K"]
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, height), sharey=True)
    titles = {"across": "(a) Across tiles and seasons", "within": "(b) Within tile and season"}
    xlabels = {"across": "Tile surface temperature (K)", "within": "Temperature anomaly (K)"}
    for ax, kind in zip(axes, ("across", "within")):
        b = bins[bins.kind == kind].sort_values("x_mean")
        app = summary[summary.kind == kind].set_index("quantile")["pct_per_K"]
        x = b["x_mean"].to_numpy()
        for q in qs:
            y = b[f"q{q:g}"].to_numpy()
            ax.plot(x, y, color=colors[q], marker="o", markersize=4, linewidth=1.5, zorder=3)
            mid = len(x) // 2
            ref = y[mid] * (1.0 + cc[q] / 100.0) ** (x - x[mid])
            ax.plot(x, ref, color=colors[q], linestyle=(0, (4, 3)), linewidth=1.2, zorder=2)
            ax.annotate(f"q{100 * q:g}: apparent {app[q]:+.1f} %/K\nclimate change {cc[q]:+.1f} %/K",
                        (x[-1], y[-1]), xytext=(4, 0), textcoords="offset points", fontsize=6.3, color=INK2,
                        va="center")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([10, 15, 20, 30, 40, 60, 80, 100, 150, 200]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_title(titles[kind], loc="left", color=INK2)
        ax.set_xlabel(xlabels[kind])
        ax.margins(x=0.05)
    axes[0].set_ylabel("Daily precipitation quantile (mm/day)")
    axes[1].plot([], [], color=MUTED, marker="o", markersize=4, label="present climate, binned")
    axes[1].plot([], [], color=MUTED, linestyle=(0, (4, 3)), label="climate-change scaling")
    axes[1].legend(loc="lower left", fontsize=6.3)
    fig.subplots_adjust(wspace=0.75)
    paths = _save(fig, Path(out_dir), name)
    plt.close(fig)
    return paths


def figure_column(summary: pd.DataFrame, bins: pd.DataFrame, out_dir: str | Path, name: str = "apparent_scaling_column",
                  kind: str = "across", height: float = 2.15) -> list[Path]:
    """One-column version of ``figure`` with a single panel (``kind``), rendered with the paper fonts."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FormatStrFormatter, NullLocator

    from .figures import COLUMN_W, INK2, MUTED, _save, apply_style
    from .report_figures import _latex_rc

    apply_style()
    colors = {0.99: "#257de0", 0.999: "#f47230"}
    names = {0.99: "99th percentile", 0.999: "99.9th percentile"}
    # slopes written in the empty corners: upper left for q99.9, lower right for q99 (axes coordinates)
    corner = {0.999: (0.04, 0.93), 0.99: (0.56, 0.25)}
    dark = {0.99: "#1a5fb4", 0.999: "#c2500f"}  # darker steps of the same hues, for small text
    xlabel = {"across": "Tile surface temperature (K)", "within": "Temperature anomaly (K)"}[kind]
    cc = summary[summary.kind == "climate_change"].set_index("quantile")["pct_per_K"]
    app = summary[summary.kind == kind].set_index("quantile")["pct_per_K"]
    b = bins[bins.kind == kind].sort_values("x_mean")
    x = b["x_mean"].to_numpy()
    with plt.rc_context(_latex_rc()):
        pct = "\\%" if plt.rcParams["text.usetex"] else "%"
        fig, ax = plt.subplots(figsize=(COLUMN_W, height))
        for q in sorted(app.index):
            y = b[f"q{q:g}"].to_numpy()
            ax.plot(x, y, color=colors[q], marker="o", markersize=3.6, linewidth=1.4, zorder=3)
            mid = len(x) // 2
            ax.plot(x, y[mid] * (1.0 + cc[q] / 100.0) ** (x - x[mid]), color=colors[q], linestyle=(0, (4, 3)),
                    linewidth=1.2, zorder=2)
            cx, cy = corner[q]
            for i, line in enumerate((names[q], f"present: $+{app[q]:.1f}$ {pct}/K",
                                      f"climate change: $+{cc[q]:.1f}$ {pct}/K")):
                ax.text(cx, cy - 0.085 * i, line, transform=ax.transAxes, fontsize=7.2, color=dark[q] if i == 0 else INK2,
                        va="center", ha="left")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([20, 30, 40, 60, 80, 100]))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%g"))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.tick_params(labelsize=7.5)
        ax.set_xlabel(xlabel, fontsize=8)
        ax.set_ylabel("Precipitation quantile (mm/day)", fontsize=8)
        ax.margins(x=0.04, y=0.08)
        handles = [ax.plot([], [], color=MUTED, marker="o", markersize=3.6, linewidth=1.4)[0],
                   ax.plot([], [], color=MUTED, linestyle=(0, (4, 3)), linewidth=1.2)[0]]
        ax.legend(handles, ["present climate", "climate-change response"], loc="lower center",
                  bbox_to_anchor=(0.46, 1.0), ncol=2, fontsize=7.4, handlelength=2.2, columnspacing=1.4)
        paths = _save(fig, Path(out_dir), name)
        plt.close(fig)
    return paths
