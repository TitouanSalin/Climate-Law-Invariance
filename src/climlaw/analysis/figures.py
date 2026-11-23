"""Report figures (matplotlib, static PDF + PNG, sized for the CVPR two-column template).

Encoding (validated palette, light mode; first three categorical slots pass all-pairs CVD checks):
colour = model *family* (no alignment / distribution alignment / law alignment), marker shape =
member of the family, baselines in muted grey with hollow markers, and direct labels on model
means — so identity is never carried by colour alone.  One y-axis per panel, solid hairline grids.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, SURFACE = "#e1e0d9", "#c3c2b7", "#ffffff"
FAMILY_COLORS = {"none": "#1baf7a", "distribution": "#2a78d6", "law": "#eb6834", "baseline": MUTED}
FAMILY_LABELS = {"none": "No alignment", "distribution": "Distribution alignment", "law": "Law alignment",
                 "baseline": "Baselines"}
ORDINAL_BLUE = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

MODEL_STYLE = {  # name -> (family, marker, label)
    "noalign": ("none", "o", "NoAlign"),
    "climax": ("none", "s", "ClimaX"),
    "marginal": ("distribution", "o", "CERA-marginal"),
    "swd": ("distribution", "s", "CERA-SWD"),
    "swdn": ("distribution", "^", "CERA-SWDN"),
    "sindy": ("law", "o", "CERA-SINDy"),
    "sindy_per_climate": ("law", "s", "SINDy per climate"),
    "sindy_swdn": ("law", "^", "SINDy + SWDN"),
    "random_encoder": ("baseline", "X", "Random encoder"),
    "raw": ("baseline", "D", "Raw inputs"),
    "physics": ("baseline", "P", "Physics features"),
}
COLUMN_W, FULL_W = 3.25, 6.875


def base_name(name: str) -> str:
    """Sweep runs (e.g. ``swd_la0.25``) share the style of their method."""
    from .sweep import parse_name

    return parse_name(name)["base"] if name not in MODEL_STYLE else name


def style(name: str) -> tuple[str, str, str, bool]:
    family, marker, label = MODEL_STYLE.get(base_name(name), ("baseline", "o", name))
    return FAMILY_COLORS[family], marker, label, family == "baseline"


def display_label(name: str) -> str:
    """Method label plus swept values, e.g. 'CERA-SWD (λa=0.25)'."""
    from .sweep import parse_name

    label = style(name)[2]
    prm = parse_name(name)
    extras = [f"{k}={prm[f]:g}" for k, f in (("λa", "lambda_align"), ("λd", "lambda_dyn"), ("τ", "tau"))
              if prm[f] == prm[f]]
    return f"{label} ({', '.join(extras)})" if extras and name not in MODEL_STYLE else label


def model_order(names) -> list[str]:
    keys = list(MODEL_STYLE)
    return sorted(set(names), key=lambda n: (keys.index(base_name(n)) if base_name(n) in keys else len(keys), n))


def apply_style() -> None:
    import matplotlib as mpl

    mpl.rcParams.update({
        "font.family": "sans-serif", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
        "grid.linestyle": "-", "grid.linewidth": 0.4, "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.5, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def _save(fig, out_dir: Path, name: str) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for ext in ("pdf", "png"):
        path = out_dir / f"{name}.{ext}"
        fig.savefig(path, dpi=300, bbox_inches="tight")
        paths.append(path)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return paths


def _legend_handles(names):
    from matplotlib.lines import Line2D

    handles, seen = [], set()
    for name in names:
        color, marker, label, hollow = style(name)
        if label in seen:  # one entry per method, whatever the swept value
            continue
        seen.add(label)
        handles.append(Line2D([], [], linestyle="none", marker=marker, markersize=5,
                              markerfacecolor="none" if hollow else color, markeredgecolor=color,
                              markeredgewidth=1.0, label=label))
    return handles


def _figure_legend(fig, names) -> None:
    """One legend below the panels (identity = colour family + marker shape + name)."""
    handles = _legend_handles(names)
    fig.legend(handles=handles, loc="outside lower center", ncols=min(len(handles), 5),
               handletextpad=0.3, columnspacing=1.2)


def scatter_by_model(ax, df: pd.DataFrame, x: str, y: str, label_points: bool = False) -> list[str]:
    """Seeds as small marks, model means as larger marks (optional direct label for <= 4 models)."""
    names = []
    for name, grp in df.groupby("name", sort=False):
        grp = grp[[x, y]].dropna()
        if grp.empty:
            continue
        names.append(name)
        color, marker, label, hollow = style(name)
        face = "none" if hollow else color
        ax.scatter(grp[x], grp[y], s=10, marker=marker, facecolors=face, edgecolors=color, linewidths=0.6,
                   alpha=0.55, zorder=2)
        mx, my = grp[x].mean(), grp[y].mean()
        ax.scatter([mx], [my], s=34, marker=marker, facecolors=face, edgecolors=SURFACE if not hollow else color,
                   linewidths=1.2 if not hollow else 1.0, zorder=3)
        if label_points:
            ax.annotate(label, (mx, my), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK2)
    return names


def _two_panel_scatter(df: pd.DataFrame, xcol: str, panels, xlabel: str, title: str, fname: str,
                       out_dir: Path, zero_line: bool) -> list[Path]:
    import matplotlib.pyplot as plt

    apply_style()
    fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.7), layout="constrained")
    names: list[str] = []
    for ax, (ycol, ylabel, subtitle) in zip(axes, panels):
        if ycol not in df or xcol not in df:
            ax.set_visible(False)
            continue
        names = scatter_by_model(ax, df, xcol, ycol)
        ax.axhline(1.0, color=MUTED, linewidth=0.8, zorder=1)
        if zero_line:
            ax.axhline(0.0, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_ylabel(ylabel)
        ax.set_xlabel(xlabel)
        ax.set_title(subtitle, loc="left", color=INK2)
    if names:
        _figure_legend(fig, names)
    fig.suptitle(title, x=0.01, ha="left", fontsize=8.5)
    return _save(fig, out_dir, fname)


def fig_h1_alignment_vs_signal(d1: pd.DataFrame, d3: pd.DataFrame, out_dir: Path, ood: str = "late") -> list[Path]:
    df = d1.merge(d3, on=["name", "seed"], how="inner")
    panels = [("signal_ratio_q99", "Signal ratio (q99)", "(a) change of the 99th percentile, pred / true"),
              ("w1_ratio", "W1 ratio", "(b) shift of the whole distribution, pred / true")]
    return _two_panel_scatter(df, f"swd_hist_{ood}", panels,
                              "Normalised SWD hist → OOD (lower = more aligned)",
                              "H1 — stronger alignment, less climate-change signal?  (1 = preserved, 0 = erased)",
                              "fig_h1_alignment_vs_signal", out_dir, zero_line=True)


def fig_h2_distribution_vs_law(d1: pd.DataFrame, d2s: pd.DataFrame, out_dir: Path, ood: str = "late") -> list[Path]:
    df = d1.merge(d2s, on=["name", "seed"], how="inner")
    panels = [(f"coef_dist_norm_{ood}", "Law change / null", "(a) coefficient change vs internal variability"),
              (f"transfer_ratio_{ood}", "Transfer ratio", "(b) historical law applied out of distribution")]
    return _two_panel_scatter(df, f"swd_hist_{ood}", panels,
                              "Normalised SWD hist → OOD (lower = more aligned)",
                              "H2 — distribution invariance vs law invariance  (1 = as invariant as noise allows)",
                              "fig_h2_distribution_vs_law", out_dir, zero_line=False)


def fig_d2_boxes(d2p: pd.DataFrame, out_dir: Path, ood: str = "late") -> list[Path]:
    import matplotlib.pyplot as plt

    apply_style()
    metrics = [(f"transfer_ratio_{ood}", "Transfer ratio", 1.0), (f"coef_dist_norm_{ood}", "Law change / null", 1.0),
               (f"jaccard_{ood}", "Support Jaccard", 1.0), (f"spec_logratio_{ood}", "|log τ ratio|", 0.0)]
    metrics = [m for m in metrics if m[0] in d2p]
    order = model_order(d2p["name"])
    fig, axes = plt.subplots(1, len(metrics), figsize=(FULL_W, 0.28 * len(order) + 0.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (col, title, ref) in zip(axes, metrics):
        data = [d2p.loc[d2p["name"] == n, col].dropna().values for n in order]
        kw = dict(widths=0.55, patch_artist=True, showfliers=False, medianprops={"color": INK, "linewidth": 1.0},
                  whiskerprops={"color": MUTED, "linewidth": 0.8}, capprops={"color": MUTED, "linewidth": 0.8})
        try:  # matplotlib >= 3.10
            bp = ax.boxplot(data, orientation="horizontal", **kw)
        except TypeError:  # older matplotlib
            bp = ax.boxplot(data, vert=False, **kw)
        for patch, name in zip(bp["boxes"], order):
            color, _, _, hollow = style(name)
            patch.set_facecolor("none" if hollow else color)
            patch.set_alpha(1.0 if hollow else 0.35)
            patch.set_edgecolor(color)
            patch.set_linewidth(0.9)
        ax.axvline(ref, color=MUTED, linewidth=0.8, zorder=0)
        ax.set_title(title, loc="left")
    axes[0].set_yticks(range(1, len(order) + 1), [display_label(n) for n in order])
    axes[0].invert_yaxis()
    fig.suptitle(f"D2 — law invariance per patch (hist → {ood}), all seeds", x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out_dir, "fig_d2_law_invariance")


def informative_quantiles(d3: pd.DataFrame, min_rel_change: float = 0.02) -> tuple[list[str], list[str]]:
    """Main-OOD signal-ratio columns whose *true* change is large enough for a ratio to be meaningful.

    A quantile is kept when the median |true change| exceeds ``min_rel_change`` times the range of the
    reference quantiles (e.g. the median of the Lorenz-96 sub-grid term barely moves, so its ratio is
    pure noise).  Returns (kept, dropped) column names.
    """
    cols = [c for c in d3.columns if c.startswith("signal_ratio_q") and "__" not in c]
    tags = [c.replace("signal_ratio_", "") for c in cols]
    ref = [f"{t}_true_ref" for t in tags if f"{t}_true_ref" in d3]
    spread = (d3[ref].max(axis=1) - d3[ref].min(axis=1)).median() if ref else np.nan
    kept, dropped = [], []
    for col, tag in zip(cols, tags):
        delta = d3.get(f"delta_{tag}_true")
        ok = delta is None or not np.isfinite(spread) or spread <= 0 or \
            float(delta.abs().median()) >= min_rel_change * spread
        (kept if ok else dropped).append(col)
    return kept, dropped


def fig_d3_quantiles(d3: pd.DataFrame, out_dir: Path) -> list[Path]:
    import matplotlib.pyplot as plt

    apply_style()
    cols, dropped = informative_quantiles(d3)
    order = model_order(d3["name"])
    fig, axes = plt.subplots(1, len(cols), figsize=(FULL_W, 0.28 * len(order) + 0.9), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        for i, name in enumerate(order):
            vals = d3.loc[d3["name"] == name, col].dropna().values
            color, marker, _, hollow = style(name)
            ax.scatter(vals, np.full(len(vals), i), s=10, marker=marker, facecolors="none" if hollow else color,
                       edgecolors=color, linewidths=0.6, alpha=0.6, zorder=2)
            if len(vals):
                ax.scatter([vals.mean()], [i], s=34, marker=marker, facecolors="none" if hollow else color,
                           edgecolors=SURFACE if not hollow else color, linewidths=1.2, zorder=3)
        ax.axvline(1.0, color=MUTED, linewidth=0.8, zorder=1)
        ax.axvline(0.0, color=AXIS, linewidth=0.8, zorder=1)
        ax.set_title(col.replace("signal_ratio_", "").replace("p", "."), loc="left")
    axes[0].set_yticks(range(len(order)), [display_label(n) for n in order])
    axes[0].invert_yaxis()
    fig.supxlabel("Predicted / true change of the quantile (1 = preserved, 0 = erased)", fontsize=7.5, color=INK2)
    title = "D3 — climate-change signal preservation"
    if dropped:
        names = ", ".join(c.replace("signal_ratio_", "").replace("p", ".") for c in dropped)
        title += f"  (omitted: {names}, true change < 2% of the range)"
    fig.suptitle(title, x=0.01, ha="left", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, out_dir, "fig_d3_signal_preservation")


def fig_pareto(curves: dict[str, np.ndarray], out_dir: Path) -> list[Path]:
    """``curves[name]`` = array (n_patches, n_thresholds, 3) of (threshold, n_active, r2).

    Small multiples, one panel per model family (<= 3 curves each, direct labels).
    """
    import matplotlib.pyplot as plt

    apply_style()
    families = [f for f in ("none", "distribution", "law", "baseline")
                if any(MODEL_STYLE.get(n, ("baseline",))[0] == f for n in curves)]
    fig, axes = plt.subplots(1, len(families), figsize=(FULL_W, 2.2), sharex=True, sharey=True,
                             layout="constrained")
    axes = np.atleast_1d(axes)
    for ax, fam in zip(axes, families):
        for name, arr in curves.items():
            if MODEL_STYLE.get(name, ("baseline",))[0] != fam:
                continue
            color, marker, label, hollow = style(name)
            n_active = np.nanmedian(arr[:, :, 1], axis=0)
            r2 = np.nanmedian(arr[:, :, 2], axis=0)
            order = np.argsort(n_active)
            ax.plot(n_active[order], r2[order], color=color, marker=marker, markersize=3.5,
                    markerfacecolor="none" if hollow else color, linewidth=1.2, label=label)
        ax.legend(loc="best", fontsize=6, handlelength=1.6, borderaxespad=0.2, labelspacing=0.25)
        ax.set_title(FAMILY_LABELS[fam], loc="left", color=INK2)
        ax.set_xlabel("Active terms")
    axes[0].set_ylabel("Held-out R² of increments (hist)")
    fig.suptitle("Sparsity–accuracy Pareto fronts (median over patches)", x=0.01, ha="left", fontsize=8.5)
    return _save(fig, out_dir, "fig_pareto")


def fig_l96_truth(truth: pd.DataFrame, out_dir: Path) -> list[Path]:
    """``truth`` rows: F, term, estimate, true."""
    import matplotlib.pyplot as plt

    apply_style()
    terms = list(dict.fromkeys(truth["term"]))
    Fs = sorted(truth["F"].unique())
    if len(Fs) > len(ORDINAL_BLUE):
        raise ValueError(f"At most {len(ORDINAL_BLUE)} forcing values can be shown (ordinal ramp)")
    fig, ax = plt.subplots(figsize=(FULL_W, 2.2))
    width = 0.8 / max(len(Fs), 1)
    for k, F in enumerate(Fs):
        sub = truth[truth["F"] == F].set_index("term").reindex(terms)
        xs = np.arange(len(terms)) - 0.4 + width * (k + 0.5)
        ax.scatter(xs, sub["true"], s=40, marker="_", color=INK, linewidths=1.0, zorder=4,
                   label="true value" if k == 0 else None)
        ax.scatter(xs, sub["estimate"], s=16, color=ORDINAL_BLUE[k], zorder=3, label=f"F = {F:g}")
    ax.set_xticks(range(len(terms)), terms, rotation=45, ha="right")
    ax.set_ylabel("Coefficient")
    ax.set_title("Lorenz-96: SINDy recovers the same law for every forcing (only the constant = F changes)",
                 loc="left")
    ax.legend(ncols=len(Fs) + 1, loc="upper right")
    fig.tight_layout()
    return _save(fig, out_dir, "fig_l96_ground_truth")


def _metric_panels(ax, x, y, color, marker, label, hollow=False):
    order = np.argsort(x)
    ax.plot(np.asarray(x)[order], np.asarray(y)[order], color=color, marker=marker, markersize=4,
            markerfacecolor="none" if hollow else color, linewidth=1.2, label=label)


SWEEP_METRICS = [("swd_hist_late", "Latent distance (D1)", None), ("signal_ratio_q99", "Signal ratio q99 (D3)", 1.0),
                 ("r2_ood", "R² out of distribution", None), ("transfer_ratio_late", "Law transfer ratio (D2)", 1.0)]


def fig_sweep_alignment(summary: pd.DataFrame, out_dir: Path) -> list[Path]:
    """Metrics against lambda_align for the distribution-alignment methods (NoAlign drawn at 0)."""
    import matplotlib.pyplot as plt

    apply_style()
    metrics = [m for m in SWEEP_METRICS if m[0] in summary]
    fig, axes = plt.subplots(1, len(metrics), figsize=(FULL_W, 2.3), layout="constrained")
    axes = np.atleast_1d(axes)
    ref = summary[summary["name"] == "noalign"]
    names = []
    for base in ("marginal", "swd", "swdn"):
        grp = summary[(summary["base"] == base) & summary["lambda_align"].notna()]
        if grp.empty:
            continue
        names.append(base)
        color, marker, label, hollow = style(base)
        for ax, (col, title, _) in zip(axes, metrics):
            x, y = grp["lambda_align"].values, grp[col].values
            if not ref.empty:
                x, y = np.append(x, 0.0), np.append(y, ref[col].values[0])
            _metric_panels(ax, x, y, color, marker, label, hollow)
    for ax, (col, title, hline) in zip(axes, metrics):
        if hline is not None:
            ax.axhline(hline, color=MUTED, linewidth=0.8, zorder=0)
        ax.set_title(title, loc="left", color=INK2)
        ax.set_xlabel("λ_align (0 = NoAlign)")
    if names:
        _figure_legend(fig, names)
    fig.suptitle("Distribution alignment strength sweep (mean over seeds)", x=0.01, ha="left", fontsize=8.5)
    return _save(fig, out_dir, "fig_sweep_alignment")


def fig_sweep_sindy(summary: pd.DataFrame, out_dir: Path, base: str = "sindy") -> list[Path]:
    """CERA-SINDy grid for one variant (shared law or one law per climate): metrics against tau,
    one line per lambda_dyn, one row per number of latent dims under the law (if swept)."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    apply_style()
    sub = summary[(summary["base"] == base) & summary["tau"].notna()]
    if sub.empty:
        return []
    first = ("n_active_train", "Active terms, learned law", None) if "n_active_train" in sub and \
        sub["n_active_train"].notna().any() else ("n_active_hist", "Active terms in D2 law", None)
    metrics = [m for m in [first] + SWEEP_METRICS[1:] if m[0] in sub]
    dims = sorted(sub["dims"].dropna().unique()) if "dims" in sub and sub["dims"].notna().any() else [None]
    fig, axes = plt.subplots(len(dims), len(metrics), figsize=(FULL_W, 1.7 * len(dims) + 0.6),
                             layout="constrained", squeeze=False, sharex=True)
    lds = sorted(sub["lambda_dyn"].dropna().unique())
    colors = ORDINAL_BLUE[-len(lds):] if len(lds) <= len(ORDINAL_BLUE) else [None] * len(lds)
    ref = summary[summary["name"] == "noalign"]
    for r, d in enumerate(dims):
        rows = sub if d is None else sub[sub["dims"] == d]
        for c, (col, title, hline) in enumerate(metrics):
            ax = axes[r, c]
            for k, ld in enumerate(lds):
                grp = rows[rows["lambda_dyn"] == ld]
                _metric_panels(ax, grp["tau"].values, grp[col].values, colors[k], "o", f"λ_dyn = {ld:g}")
            if not ref.empty and col in ref and not col.startswith("n_active"):
                ax.axhline(ref[col].values[0], color=FAMILY_COLORS["none"], linewidth=0.9, zorder=0)
            if hline is not None:
                ax.axhline(hline, color=MUTED, linewidth=0.8, zorder=0)
            ax.set_xscale("log")
            if r == 0:
                ax.set_title(title, loc="left", color=INK2)
            if r == len(dims) - 1:
                ax.set_xlabel("threshold τ")
        if d is not None:
            axes[r, 0].set_ylabel(f"{int(d)} dims under the law")
    handles = [Line2D([], [], color=colors[k], marker="o", markersize=4, label=f"λ_dyn = {ld:g}")
               for k, ld in enumerate(lds)]
    handles.append(Line2D([], [], color=FAMILY_COLORS["none"], linewidth=0.9, label="NoAlign"))
    fig.legend(handles=handles, loc="outside lower center", ncols=len(handles))
    fig.suptitle(f"{style(base)[2]} sweep (mean over seeds)", x=0.01, ha="left", fontsize=8.5)
    return _save(fig, out_dir, f"fig_sweep_{base}")
