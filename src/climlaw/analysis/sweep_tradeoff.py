"""Trade-off figure of an alignment-weight sweep: out-of-distribution R2 vs extreme-precipitation signal.

(a) every alignment weight is one point: mean over seeds of the R2 in the OOD climate against the
    signal ratio of a tail quantile (D3; 1 = true change), bars = +-1 standard error of the mean over
    seeds, small dots = individual seeds (their spread), joined in order of increasing weight;
(b) the mechanism: share of the warming (mean change of a physical descriptor between hist and the OOD
    climate) that a linear probe reads in the latent dims used by the predictor and in the free dims
    (latent-physics analysis A1), against the alignment weight.

The alignment weight of every model is read from its training config (``model.loss.lambda_align``).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..config import load_config


def load_points(results_dir: str | Path, probes_csv: str | Path | None, configs_dir: str | Path, models: list[str],
                signal_col: str = "signal_ratio_q99p9", probe_target: str = "tas_c") -> pd.DataFrame:
    """One row per run: name, seed, lambda_align, r2_ood, signal, and (if available) the probe shift capture
    in the read and free dims."""
    d3 = pd.read_csv(Path(results_dir) / "d3.csv")
    df = d3[d3["name"].isin(models)][["name", "seed", "r2_ood", signal_col]].rename(columns={signal_col: "signal"})
    lam = {}
    for name in models:
        loss = load_config(Path(configs_dir) / f"{name}.yaml", expand=False)["model"].get("loss", {}) or {}
        lam[name] = float(loss.get("lambda_align", 0.0) or 0.0)
    df["lambda_align"] = df["name"].map(lam)
    if probes_csv is not None and Path(probes_csv).exists():
        p = pd.read_csv(probes_csv)
        p = p[(p["target"] == probe_target) & p["space"].isin(["read", "free"])]
        wide = p.pivot_table(index=["name", "seed"], columns="space", values="shift_capture").reset_index()
        wide = wide.rename(columns={"read": "shift_read", "free": "shift_free"})
        df = df.merge(wide, on=["name", "seed"], how="left")
    return df.sort_values(["lambda_align", "seed"]).reset_index(drop=True)


def trends(df: pd.DataFrame) -> pd.DataFrame:
    """Spearman correlation across runs between the alignment weight and the OOD R2 / the preserved signal."""
    from scipy.stats import spearmanr

    rows = []
    for col in ("r2_ood", "signal"):
        res = spearmanr(df["lambda_align"], df[col])
        rows.append({"metric": col, "n_runs": len(df), "spearman": float(res.statistic), "p_value": float(res.pvalue)})
    return pd.DataFrame(rows)


def _lambda_label(lam: float) -> str:
    if lam == 0:
        return "0"
    exp = np.log10(lam)
    if abs(exp - round(exp)) < 1e-9:
        sup = str(int(round(exp))).replace("-", "⁻")
        sup = sup.translate(str.maketrans("0123456789", "⁰¹²³⁴⁵⁶⁷⁸⁹"))
        return f"10{sup}"
    return f"{lam:g}"


def _lambda_math(lam: float) -> str:
    """Math-mode version of ``_lambda_label`` (without the dollar signs)."""
    if lam > 0 and abs(np.log10(lam) - round(np.log10(lam))) < 1e-9:
        return f"10^{{{int(round(np.log10(lam)))}}}"
    return f"{lam:g}"


def figure(df: pd.DataFrame, out_dir: str | Path, name: str = "fig_sweep_tradeoff", quantile_label: str = "q99.9",
           height: float = 2.5, ood_label: str = "2071\u20132100", latex: bool = False) -> list[Path]:
    """``latex=True`` renders the text with the Times fonts of the paper (needs a LaTeX installation)."""
    import matplotlib.pyplot as plt

    from .figures import apply_style

    apply_style()
    if not latex:
        return _draw(df, out_dir, name, quantile_label, height, ood_label)
    from .report_figures import _dash, _latex_rc

    with plt.rc_context(_latex_rc()):
        return _draw(df, out_dir, name, quantile_label.replace("q99.9", "$q_{99.9}$"), height,
                     _dash(ood_label.replace("\u2013", "--")))


def _draw(df: pd.DataFrame, out_dir: str | Path, name: str, quantile_label: str, height: float,
          ood_label: str) -> list[Path]:
    import matplotlib.pyplot as plt

    from .figures import FAMILY_COLORS, FULL_W, INK2, MUTED, SURFACE, _save

    g = df.groupby("lambda_align")
    stats = g.agg(r2=("r2_ood", "mean"), sig=("signal", "mean")).reset_index()
    n = g.size().to_numpy()
    stats["r2_se"] = g["r2_ood"].std().to_numpy() / np.sqrt(n)  # standard error of the mean over seeds
    stats["sig_se"] = g["signal"].std().to_numpy() / np.sqrt(n)
    has_probe = "shift_read" in df and df["shift_read"].notna().any()
    fig, axes = plt.subplots(1, 2 if has_probe else 1, figsize=(FULL_W if has_probe else FULL_W / 2, height),
                             gridspec_kw={"width_ratios": [1.35, 1]} if has_probe else None, squeeze=False)
    ax = axes[0, 0]
    color = lambda lam: FAMILY_COLORS["none"] if lam == 0 else FAMILY_COLORS["distribution"]  # noqa: E731
    ax.plot(stats["sig"], stats["r2"], color=MUTED, linewidth=0.8, zorder=1)
    for _, row in df.iterrows():
        ax.scatter(row["signal"], row["r2_ood"], s=7, color=color(row["lambda_align"]), alpha=0.35, linewidths=0, zorder=2)
    for i, row in stats.iterrows():
        c = color(row["lambda_align"])
        ax.errorbar(row["sig"], row["r2"], xerr=row["sig_se"], yerr=row["r2_se"], fmt="none", ecolor=c,
                    elinewidth=0.7, alpha=0.7, zorder=3)
        ax.scatter(row["sig"], row["r2"], s=34, color=c, edgecolors=SURFACE, linewidths=1.0, zorder=4)
        label = "$\\lambda = 0$ (NoAlign)" if row["lambda_align"] == 0 else f"$\\lambda = {_lambda_math(row['lambda_align'])}$"
        # alternate label sides along the path so that neighbouring points do not collide
        dx, ha = (6, "left") if i % 2 == 0 else (-6, "right")
        ax.annotate(label, (row["sig"], row["r2"]), xytext=(dx, 5 if i % 2 == 0 else -9), textcoords="offset points",
                    fontsize=7.4, color=INK2, ha=ha)
    ax.set_xlabel(f"Signal kept ({quantile_label} ratio, 1 = true change)", fontsize=8)
    ax.set_ylabel(f"$R^2$ {ood_label}", fontsize=8)
    ax.tick_params(labelsize=7.5)
    ax.set_title("(a) What $R^2$ rewards vs what it hides", loc="left", color=INK2, fontsize=8.5)
    ax.margins(x=0.12, y=0.18)
    if has_probe:
        ax2 = axes[0, 1]
        lams = sorted(df["lambda_align"].unique())
        pos = {lam: k for k, lam in enumerate(lams)}
        x = df["lambda_align"].map(pos)
        top = 1.0
        for col, c, ls in (("shift_read", FAMILY_COLORS["distribution"], "-"), ("shift_free", MUTED, (0, (4, 3)))):
            if col not in df or df[col].isna().all():
                continue
            ax2.scatter(x, df[col], s=7, color=c, alpha=0.35, linewidths=0, zorder=2)
            mean = df.groupby("lambda_align")[col].mean()
            ax2.plot([pos[lam] for lam in mean.index], mean.values, color=c, linestyle=ls, marker="o",
                     markersize=4, linewidth=1.5, zorder=3)
            top = max(top, float(np.nanmax(df[col])))
        # direct labels in empty regions: above the free-dims curve, and between the read curve and zero
        xr = len(lams) - 1
        ax2.text(xr, top + 0.12, "free dims (decoder only)", fontsize=7.4, color=INK2, ha="right", va="bottom")
        for y, line in ((0.265, "dims read by"), (0.13, "the predictor")):  # usetex ignores linespacing
            ax2.text(xr, y, line, fontsize=7.4, color=INK2, ha="right", va="bottom")
        ax2.set_ylim(-0.08, top + 0.32)
        ax2.set_xticks(range(len(lams)), [f"${_lambda_math(lam)}$" for lam in lams])
        ax2.tick_params(labelsize=7.5)
        ax2.set_xlabel("Alignment weight $\\lambda$", fontsize=8)
        ax2.set_ylabel("Share of the warming recovered", fontsize=8)
        ax2.axhline(1.0, color=MUTED, linewidth=0.6, zorder=1)
        ax2.axhline(0.0, color=MUTED, linewidth=0.6, zorder=1)
        ax2.set_title("(b) Where the warming goes", loc="left", color=INK2, fontsize=8.5)
        fig.subplots_adjust(wspace=0.32)
    paths = _save(fig, Path(out_dir), name)
    plt.close(fig)
    return paths
