"""Figures and tables of the final report (see ``scripts/report_figures.py``).

* ``fig_overview``        method sketch: one model family whose only difference is the invariance term on
                          the predictive latent, and the pushforward argument (illustration, not data);
* ``fig_l96_sweep``       Lorenz-96 alignment-strength sweep (signal, OOD R2, law transfer);
* ``fig_latent``          where the warming is stored in the latent of each CESM2 model (linear probes);
* ``table_l96`` / ``table_cesm2``  LaTeX tables written from the result CSVs.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .figures import AXIS, FAMILY_COLORS, FULL_W, GRID, INK, INK2, MUTED, SURFACE, _save, apply_style

BLUE, ORANGE, GREEN = FAMILY_COLORS["distribution"], FAMILY_COLORS["law"], FAMILY_COLORS["none"]

REPORT_NAMES = {  # result name -> (label in the report, family colour)
    "noalign": ("NoAlign", GREEN), "marginal": ("CERA-Marginal", BLUE), "swd": ("CERA-SWD", BLUE),
    "swdn": ("CERA-SWDN", BLUE), "sindy": ("CERA-SINDy", ORANGE), "sindy_per_climate": ("SINDy per-climate", ORANGE),
    "sindy_param": ("SINDy parametric", ORANGE), "mlp": ("MLP", GREEN), "climax": ("ClimaX", GREEN),
    "raw": ("Raw inputs", MUTED), "physics": ("Physical features", MUTED), "random_encoder": ("Random encoder", MUTED),
}


# ------------------------------------------------------------------------------------------- overview
def _pendulum_orbit(E: float, rng, n: int = 700, noise: float = 0.03) -> np.ndarray:
    """States of a pendulum orbit of energy E (same law, two 'climates' = two energy levels)."""
    def f(y):
        return np.array([y[1], -np.sin(y[0])])
    y, dt, pts = np.array([np.arccos(1.0 - E) * 0.999, 0.0]), 0.01, []
    for _ in range(9000):
        k1 = f(y); k2 = f(y + 0.5 * dt * k1); k3 = f(y + 0.5 * dt * k2); k4 = f(y + dt * k3)
        y = y + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        pts.append(y.copy())
    pts = np.array(pts)[rng.choice(9000, n, replace=False)]
    return pts + noise * rng.standard_normal(pts.shape)


def _box(ax, xy, w, h, text, face, edge, color=INK, size=7.3, weight="normal"):
    from matplotlib.patches import FancyBboxPatch

    # clip_on=False: the rounded padding may extend slightly beyond the axes without being cut
    ax.add_patch(FancyBboxPatch(xy, w, h, boxstyle="round,pad=0.008,rounding_size=0.018", facecolor=face,
                                edgecolor=edge, linewidth=0.8, clip_on=False))
    # lines are placed one by one: with text.usetex, matplotlib ignores ``linespacing`` for multi-line text
    lines = text.split("\n")
    height_pt = ax.get_position().height * ax.figure.get_figheight() * 72.0
    step = 1.45 * size / height_pt  # baseline-to-baseline distance in axes units
    for i, line in enumerate(lines):
        y = xy[1] + h / 2 + ((len(lines) - 1) / 2 - i) * step
        ax.text(xy[0] + w / 2, y, line, ha="center", va="center", fontsize=size, color=color, weight=weight,
                clip_on=False)


def _arrow(ax, a, b, color=INK2):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, linewidth=0.8,
                                                     shrinkA=0, shrinkB=0, mutation_scale=7), annotation_clip=False)


def _latex_rc() -> dict:
    """Times text and math through LaTeX (same fonts as the paper); falls back to STIX if LaTeX, dvipng or
    the newtx fonts are missing."""
    import shutil
    import subprocess

    def has_newtx() -> bool:
        found = subprocess.run(["kpsewhich", "newtxtext.sty", "newtxmath.sty"], capture_output=True, text=True)
        return len(found.stdout.split()) == 2

    if all(shutil.which(tool) for tool in ("latex", "dvipng", "kpsewhich")) and has_newtx():
        return {"text.usetex": True, "font.family": "serif",
                "text.latex.preamble": r"\usepackage{newtxtext}\usepackage{newtxmath}"}
    return {"font.family": "STIXGeneral", "mathtext.fontset": "stix"}


def _dash(text: str) -> str:
    """LaTeX en dash ``--``, written as the unicode character when the text is not rendered by LaTeX."""
    import matplotlib.pyplot as plt

    return text if plt.rcParams["text.usetex"] else text.replace("--", "\u2013")


def fig_overview(out_dir: str | Path, name: str = "fig1_overview") -> list[Path]:
    import matplotlib.pyplot as plt

    apply_style()
    with plt.rc_context(_latex_rc()):
        fig = plt.figure(figsize=(FULL_W, 2.0))
        # (a) architecture: z_r on top (decoder only), z_a at the bottom (predictor + invariance term)
        ax = fig.add_axes([0.012, 0.03, 0.475, 0.94])
        ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis("off")
        ax.text(0.0, 1.0, "(a) One model family", fontsize=8.5, color=INK2, va="top")
        _box(ax, (0.0, 0.60), 0.25, 0.17, "Historical climate\ninputs $x$, labels $y$", "#e6f0fb", BLUE)
        _box(ax, (0.0, 0.35), 0.25, 0.17, "Warm climate\ninputs $x$ only", "#fdece4", ORANGE)
        _box(ax, (0.295, 0.39), 0.13, 0.34, "Encoder\n$E$", INK, INK, color=SURFACE, size=7.8)
        _box(ax, (0.47, 0.58), 0.07, 0.18, "$z_r$", "#f1f1ee", MUTED, size=8.5)
        _box(ax, (0.47, 0.36), 0.07, 0.20, "$z_a$", "#e3f5ee", GREEN, size=8.5)
        _box(ax, (0.60, 0.60), 0.395, 0.16, "Decoder $D \\rightarrow \\hat x$\n(both climates)", SURFACE, AXIS)
        _box(ax, (0.60, 0.36), 0.395, 0.16, "Predictor $g \\rightarrow \\hat y$\n(historical labels only)", SURFACE,
             AXIS)
        _arrow(ax, (0.25, 0.685), (0.295, 0.63)); _arrow(ax, (0.25, 0.435), (0.295, 0.49))
        _arrow(ax, (0.425, 0.56), (0.47, 0.56))
        _arrow(ax, (0.54, 0.67), (0.60, 0.68)); _arrow(ax, (0.54, 0.50), (0.60, 0.635))
        _arrow(ax, (0.54, 0.44), (0.60, 0.44))
        _arrow(ax, (0.505, 0.36), (0.505, 0.265), color=GREEN)
        _box(ax, (0.0, 0.0), 0.995, 0.255,
             "Invariance term on $z_a$, the only difference between the variants\n"
             "distribution alignment: $p_h(z_a) \\approx p_w(z_a)$ (marginal, SWD, SWDN)\n"
             "law alignment (ours): $\\Delta z_a \\approx \\Theta(z_a)\\,\\Xi$, with one $\\Xi$ for both climates",
             "#e3f5ee", GREEN, size=7.0)
        # (b) pushforward illustration
        rng = np.random.default_rng(3)
        hist, warm = _pendulum_orbit(0.32, rng), _pendulum_orbit(1.25, rng)
        warm_aligned = _pendulum_orbit(0.32, rng)
        titles = ["Two climates", "Align distributions", "Align laws"]
        x0, w, gap = 0.52, 0.150, 0.012
        for k, title in enumerate(titles):
            axp = fig.add_axes([x0 + k * (w + gap), 0.33, w, 0.48])
            axp.set_xlim(-2.3, 2.3); axp.set_ylim(-1.9, 1.9); axp.set_xticks([]); axp.set_yticks([])
            for s in axp.spines.values():
                s.set_visible(False)
            if k == 2:
                q, p = np.meshgrid(np.linspace(-2.3, 2.3, 40), np.linspace(-1.9, 1.9, 40))
                axp.streamplot(q, p, p, -np.sin(q), color="#c9d3dc", linewidth=0.5, density=0.8, arrowsize=0.5)
            other = warm_aligned if k == 1 else warm
            axp.scatter(other[:, 0], other[:, 1], s=0.6, color=ORANGE, alpha=0.6, linewidths=0, rasterized=True)
            axp.scatter(hist[:, 0], hist[:, 1], s=0.6, color=BLUE, alpha=0.6, linewidths=0, rasterized=True)
            axp.set_title(title, fontsize=8, color=GREEN if k == 2 else INK2, pad=2)
            axd = fig.add_axes([x0 + k * (w + gap), 0.13, w, 0.16])
            xs = np.linspace(-0.2, 2.0, 300)
            gb = np.exp(-0.5 * ((xs - 0.5) / 0.16) ** 2)
            go = np.exp(-0.5 * ((xs - (0.5 if k == 1 else 1.3)) / 0.16) ** 2)
            axd.fill_between(xs, gb, color=BLUE, alpha=0.25, linewidth=0)
            axd.plot(xs, gb, color=BLUE, linewidth=1.0)
            axd.plot(xs, go, color=ORANGE, linewidth=1.0, linestyle=(0, (3, 2)) if k == 1 else "-")
            if k != 1:
                axd.fill_between(xs, go, color=ORANGE, alpha=0.25, linewidth=0)
            axd.axhline(0, color=GRID, linewidth=0.8)
            axd.set_xlim(-0.2, 2.0); axd.set_ylim(0, 1.15); axd.set_xticks([]); axd.set_yticks([])
            for s in axd.spines.values():
                s.set_visible(False)
            axd.text(0.5, -0.30, ["$\\hat y$ differs", "same $\\hat y$: $\\Delta\\hat y = 0$", "$\\hat y$ differs"][k],
                     transform=axd.transAxes, ha="center", va="top", fontsize=7.3, color=INK2)
        fig.text(0.52, 0.985, "(b) What the predictor can see", fontsize=8.5, color=INK2, va="top")
        fig.text(0.915, 0.985, "historical", fontsize=7.3, color=BLUE, va="top", ha="right")
        fig.text(0.99, 0.985, "warm", fontsize=7.3, color=ORANGE, va="top", ha="right")
        paths = _save(fig, Path(out_dir), name)
        plt.close(fig)
    return paths


# ------------------------------------------------------------------------------------------- L96 sweep
def fig_l96_sweep(sweep_csv: str | Path, sindy_csv: str | Path, sindy_name: str, out_dir: str | Path,
                  name: str = "fig2_l96_sweep") -> list[Path]:
    """Signal, OOD R2 and law transfer against lambda_align for the three alignment losses (trained
    at F = 10 and 12, tested at F = 16); NoAlign is the lambda = 0 point and the selected CERA-SINDy is a dashed reference."""
    import matplotlib.pyplot as plt

    from .sweep import parse_name

    apply_style()
    s = pd.read_csv(sweep_csv)
    sindy = pd.read_csv(sindy_csv).set_index("name").loc[sindy_name]
    lam_law = parse_name(sindy_name)["lambda_dyn"]
    ref = s.set_index("name").loc["noalign"]
    panels = [("signal_ratio_q99", "Signal kept ($q_{99}$ ratio)"), ("r2_ood", "$R^2$ at $F = 16$"),
              ("transfer_ratio_late", "Law transfer ratio (D2)")]
    # one colour per alignment loss (validated set: normal-vision separation >= 15 with the SINDy orange)
    variants = {"marginal": ("#257de0", "CERA-Marginal"), "swd": ("#d6458a", "CERA-SWD"),
                "swdn": ("#00b894", "CERA-SWDN")}
    with plt.rc_context(_latex_rc()):
        fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 1.65))
        for ax, (col, title) in zip(axes, panels):
            for base, (color, label) in variants.items():
                sub = s[(s["base"] == base) & s["lambda_align"].notna()].sort_values("lambda_align")
                x = np.r_[0.0, sub["lambda_align"].to_numpy()]
                y = np.r_[ref[col], sub[col].to_numpy()]
                ax.plot(x, y, color=color, marker="o", markersize=3.4, linewidth=1.3, label=label, zorder=3)
            ax.scatter([0], [ref[col]], s=26, color=INK, edgecolors=SURFACE, linewidths=0.8, zorder=4,
                       label="NoAlign ($\\lambda_a = 0$)")
            ax.axhline(sindy[col], color=ORANGE, linestyle=(0, (4, 3)), linewidth=1.3,
                       label=f"CERA-SINDy ($\\lambda_{{\\mathrm{{law}}}} = {lam_law:g}$)", zorder=2)
            ax.set_title(title, loc="left", color=INK2, fontsize=8.5)
            ax.set_xlabel("alignment weight $\\lambda_a$", fontsize=8)
            ax.tick_params(labelsize=7.5)
        axes[0].set_ylim(0.2, 1.05)
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=5, bbox_to_anchor=(0.5, -0.11), fontsize=7.8,
                   handlelength=2.2, columnspacing=1.6)
        fig.subplots_adjust(wspace=0.3, bottom=0.28)
        paths = _save(fig, Path(out_dir), name)
        plt.close(fig)
    return paths


# ------------------------------------------------------------------------------------------- latent
def fig_latent(a1_csv: str | Path, a3_csv: str | Path, out_dir: str | Path, target: str = "tas_c",
               name: str = "fig3_latent") -> list[Path]:
    """(a) share of the warming of a physical variable recovered by a linear probe in the dims read by
    the predictor and in the free dims; (b) a probe fitted on the historical period applied to the
    2071-2100 latents: R2 of the absolute values and of the anomalies (period means removed)."""
    import matplotlib.pyplot as plt

    apply_style()
    a1, a3 = pd.read_csv(a1_csv), pd.read_csv(a3_csv)
    a1, a3 = a1[a1["target"] == target], a3[(a3["target"] == target) & (a3["space"] == "read")]
    models = [m for m in ["noalign", "marginal", "swd", "swdn", "sindy", "sindy_per_climate", "sindy_param",
                          "mlp", "climax", "raw"] if m in set(a1["name"])]
    with plt.rc_context(_latex_rc()):  # same Times fonts as the paper and Figs. 1-2
        ypos = np.arange(len(models))[::-1]
        fig, axes = plt.subplots(1, 2, figsize=(FULL_W, 2.02), sharey=True)
        bh = 0.36
        for k, m in enumerate(models):
            label, color = REPORT_NAMES[m]
            y = ypos[k]
            read = a1[(a1["name"] == m) & (a1["space"] == "read")]["shift_capture"]
            free = a1[(a1["name"] == m) & (a1["space"] == "free")]["shift_capture"]
            axes[0].barh(y + bh / 2, read.mean(), height=bh, color=color, zorder=2)
            axes[0].scatter(read, np.full(len(read), y + bh / 2), s=4, color=INK, zorder=3, linewidths=0)
            if len(free):
                axes[0].barh(y - bh / 2, free.mean(), height=bh, color=color, alpha=0.35, zorder=2)
                axes[0].scatter(free, np.full(len(free), y - bh / 2), s=4, color=INK, zorder=3, linewidths=0)
            g = a3[a3["name"] == m]
            axes[1].barh(y + bh / 2, g["r2_transfer_late"].mean(), height=bh, color=color, zorder=2)
            axes[1].barh(y - bh / 2, g["r2_anom_transfer_late"].mean(), height=bh, color=color, alpha=0.35, zorder=2)
            axes[1].scatter(g["r2_transfer_late"], np.full(len(g), y + bh / 2), s=4, color=INK, zorder=3, linewidths=0)
            axes[1].scatter(g["r2_anom_transfer_late"], np.full(len(g), y - bh / 2), s=4, color=INK, zorder=3,
                            linewidths=0)
        axes[0].set_yticks(ypos, [REPORT_NAMES[m][0] for m in models], fontsize=7.8)
        for ax in axes:
            ax.tick_params(axis="x", labelsize=7.5)
        axes[0].axvline(1.0, color=MUTED, linewidth=0.7, zorder=1)
        axes[0].axvline(0.0, color=AXIS, linewidth=0.7, zorder=1)
        axes[1].axvline(0.0, color=AXIS, linewidth=0.7, zorder=1)
        axes[0].set_xlabel("share of the warming recovered by a linear probe", fontsize=8)
        axes[1].set_xlabel(_dash("$R^2$ in 2071--2100 of a probe fitted on 2010--2014"), fontsize=8)
        axes[0].set_title("(a) Where the warming is stored", loc="left", color=INK2, fontsize=8.5)
        axes[1].set_title("(b) Absolute values vs. anomalies", loc="left", color=INK2, fontsize=8.5)
        from matplotlib.patches import Patch
        axes[0].legend(handles=[Patch(color=MUTED), Patch(color=MUTED, alpha=0.35)],
                       labels=["dims read by the predictor", "free dims"], loc="upper center",
                       bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=7.6)
        axes[1].legend(handles=[Patch(color=MUTED), Patch(color=MUTED, alpha=0.35)],
                       labels=["absolute values", "anomalies"], loc="upper center",
                       bbox_to_anchor=(0.5, -0.27), ncol=2, fontsize=7.6)
        axes[0].set_xlim(-0.05, 1.35)
        lo = float(np.floor(min(a3["r2_transfer_late"].min(), 0) * 10) / 10)
        axes[1].set_xlim(lo - 0.05, 1.0)
        axes[0].grid(axis="y", visible=False); axes[1].grid(axis="y", visible=False)
        fig.subplots_adjust(wspace=0.12, left=0.14, bottom=0.30)
        paths = _save(fig, Path(out_dir), name)
        plt.close(fig)
    return paths


# ------------------------------------------------------------------------------------------- tables
def _fmt(v: float, nd: int = 2) -> str:
    return "--" if v is None or not np.isfinite(v) else f"{v:.{nd}f}".replace("-", "$-$")


def table_l96(results_dir: str | Path, out_path: str | Path) -> Path:
    """Lorenz-96, two training climates (F = 10 labelled, F = 16 unlabelled), extrapolation to F = 18."""
    r = Path(results_dir)
    d1, d2, d3 = (pd.read_csv(r / f) for f in ("d1.csv", "d2_summary.csv", "d3.csv"))
    m = (d1.groupby("name")["swd_hist_late"].mean().to_frame()
         .join(d2.groupby("name")["transfer_ratio_late"].mean())
         .join(d3.groupby("name")[["signal_ratio_q99", "r2_ref", "r2_ood"]].mean()))
    rows = ["noalign", "marginal", "swd", "swdn", "sindy", "sindy_per_climate", "sindy_param", "raw", "random_encoder"]
    lines = [r"\begin{tabular}{@{}lccccc@{}}", r"\toprule",
             r"Model & D1\,$\downarrow$ & D2\,$\uparrow$ & D3 $\rho_{99}$ & $R^2$ hist & $R^2$ $F{=}18$ \\",
             r"\midrule"]
    for k, n in enumerate(rows):
        if n not in m.index:
            continue
        v = m.loc[n]
        if n == "raw":
            lines.append(r"\midrule")
        lines.append(f"{REPORT_NAMES[n][0]} & {_fmt(v['swd_hist_late'])} & {_fmt(v['transfer_ratio_late'])} & "
                     f"{_fmt(v['signal_ratio_q99'])} & {_fmt(v['r2_ref'], 3)} & {_fmt(v['r2_ood'], 3)} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n")
    return Path(out_path)


def table_cesm2(seed_summary_csv: str | Path, out_path: str | Path) -> Path:
    """CESM2, OOD = 2071-2100: skill, signal (mean +- sd over seeds), D1 and D2."""
    s = pd.read_csv(seed_summary_csv)
    piv_m = s.pivot_table(index="name", columns="metric", values="mean")
    piv_s = s.pivot_table(index="name", columns="metric", values="sd")

    def pm(n, c, nd=2):
        mu = piv_m.loc[n, c] if c in piv_m and n in piv_m.index else np.nan
        sd = piv_s.loc[n, c] if c in piv_s and n in piv_s.index else np.nan
        if not np.isfinite(mu):
            return "--"
        return _fmt(mu, nd) + (r"{\scriptsize\,$\pm$" + f"{sd:.2f}" + "}" if np.isfinite(sd) else "")

    def mean(n, c, nd=2):
        return _fmt(piv_m.loc[n, c] if (c in piv_m and n in piv_m.index) else np.nan, nd)

    rows = ["noalign", "marginal", "swd", "swdn", "sindy", "sindy_per_climate", "sindy_param", "mlp", "climax",
            "raw", "physics", "random_encoder"]
    lines = [r"\begin{tabular}{@{}lccccccc@{}}", r"\toprule",
             r" & \multicolumn{2}{c}{Skill} & \multicolumn{2}{c}{Signal (D3)} & D1 & \multicolumn{2}{c}{Law invariance (D2)} \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-6}\cmidrule(l){7-8}",
             r"Model & $R^2$ hist & $R^2$ 2071--2100 & $\rho_{99}$ & $\rho_{99.9}$ & classifier acc.\,$\downarrow$ & "
             r"anomaly transfer ratio\,$\uparrow$ & Jacobian dist.\,$\downarrow$ \\", r"\midrule"]
    for n in rows:
        if n not in piv_m.index:
            continue
        if n in ("mlp", "raw"):
            lines.append(r"\midrule")
        lines.append(f"{REPORT_NAMES[n][0]} & {mean(n, 'r2_ref')} & {pm(n, 'r2_ood')} & {pm(n, 'signal_ratio_q99')} & "
                     f"{pm(n, 'signal_ratio_q99p9')} & {mean(n, 'clf_acc_hist_late')} & "
                     f"{mean(n, 'anom_transfer_ratio_late')} & {mean(n, 'jac_dist_norm_late')} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n")
    return Path(out_path)
