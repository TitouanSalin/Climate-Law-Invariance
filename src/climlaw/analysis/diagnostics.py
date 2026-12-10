"""Orchestration of D1 / D2 / D3 over all runs (models x seeds) and baselines.

Outputs in ``<results>/<experiment>/<tag>/`` (refuses to replace existing files unless overwrite):
``d1.csv``, ``d2_patches.csv``, ``d2_summary.csv``, ``d3.csv``, ``summary.json``,
``coefficients/<name>_seed<k>.npz`` (SINDy coefficients, inclusion probabilities, Pareto curves)
and ``figures/``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import ensure_dir, get_logger, load_json, save_json
from .d1_distribution import run_d1
from .d2_laws import run_d2
from .d3_signal import SignalAccumulator, d3_metrics
from .extraction import analysis_complete


def _load(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def list_entries(dcfg: dict) -> list[dict]:
    runs_root = Path(dcfg["paths"]["runs"]) / dcfg["experiment"]
    entries = []
    for name in dcfg.get("models", []):
        for seed in dcfg.get("seeds", [0]):
            entries.append({"name": name, "seed": int(seed), "kind": "run",
                            "dir": runs_root / name / f"seed{seed}", "analysis": runs_root / name / f"seed{seed}" / "analysis"})
    base_root = Path(dcfg["paths"]["results"]) / dcfg["experiment"] / "baselines"
    for kind in dcfg.get("baselines", []):
        entries.append({"name": kind, "seed": 0, "kind": "baseline", "dir": base_root / kind,
                        "analysis": base_root / kind})
    return entries


def diagnose(entry: dict, dcfg: dict, logger, noise: dict | None = None) -> tuple[dict | None, list[dict], dict | None, dict]:
    adir = Path(entry["analysis"])
    sindy = _load(adir / "latents_sindy.npz")
    periods = [p for p in dcfg["periods"] if p in sindy]
    tag = {"name": entry["name"], "seed": entry["seed"]}

    d1_lat = _load(adir / "latents_d1.npz")
    d1_row = {**tag, **run_d1({k: d1_lat[k] for k in d1_lat}, ref="hist", seed=int(dcfg.get("seed", 0)),
                              n_projections=int(dcfg.get("d1", {}).get("n_projections", 200)))}
    if (adir / "info.json").exists():  # size of the law learned during training (CERA-SINDy only)
        table = load_json(adir / "info.json").get("dynamics_table")
        if table is not None:
            d1_row["n_active_train"] = len(table)
        d1_row.update(load_json(adir / "info.json").get("law_skill") or {})

    Z = {p: sindy[p] for p in periods}
    U = {p: sindy.get(f"{p}_u") for p in periods}
    rows, coefs, info = run_d2(Z, U, sindy["patch_ids"], dcfg.get("d2", {}), seed=int(dcfg.get("seed", 0)))
    d2_rows = [{**tag, **r} for r in rows]

    d3_row = None
    if (adir / "d3_stats.npz").exists():
        d3 = _load(adir / "d3_stats.npz")
        d3cfg = dcfg.get("d3", {})
        ref_p = d3cfg.get("ref_period", "hist")
        ref = SignalAccumulator.from_dict(d3, ref_p)
        d3_row = dict(tag)
        for ood in d3cfg.get("ood_periods", ["late"]):
            if f"{ood}_edges" not in d3:
                continue
            acc = SignalAccumulator.from_dict(d3, ood)
            dT = None
            if f"scaling_{ood}" in d3 and f"scaling_{ref_p}" in d3:
                dT = d3[f"scaling_{ood}"] - d3[f"scaling_{ref_p}"]
            metrics = d3_metrics(ref, acc, tuple(float(q) for q in d3cfg.get("quantiles", (0.5, 0.9, 0.99, 0.999))), dT,
                                 float(d3cfg.get("patch_quantile", 0.99)), d3cfg.get("min_wet"),
                                 noise, float(d3cfg.get("noise_factor", 2.0)))
            suffix = "" if ood == d3cfg.get("ood_periods", ["late"])[0] else f"__{ood}"
            d3_row.update({f"{k}{suffix}": v for k, v in metrics.items()})
    pareto = np.stack([c["pareto"] for c in coefs.values()])
    coef_arrays = {"pareto": pareto, "patch_ids": np.array(list(coefs.keys()))}
    for pid, c in coefs.items():
        for k, v in c.items():
            if k not in ("pareto", "names"):
                coef_arrays[f"p{pid}_{k}"] = v
    coef_arrays["names"] = next(iter(coefs.values()))["names"]
    coef_arrays["pca_explained_variance"] = np.array(info["explained_variance"])
    return d1_row, d2_rows, d3_row, coef_arrays


def run_all(dcfg: dict, tag: str, overwrite: bool = False, logger=None) -> Path:
    logger = logger or get_logger("climlaw.diagnostics")
    out = Path(dcfg["paths"]["results"]) / dcfg["experiment"] / tag
    if (out / "summary.json").exists() and not overwrite:
        raise FileExistsError(f"{out} already holds results; use another --tag or --overwrite")
    ensure_dir(out / "coefficients")
    d1_rows, d2_rows, d3_rows, missing = [], [], [], []
    noise = None
    d3cfg = dcfg.get("d3", {})
    if d3cfg.get("twin_noise"):  # internal-variability scale of the true quantile changes (from the data)
        from ..config import load_config
        from .d3_signal import twin_quantile_noise

        ds_cfg = load_config(Path(dcfg["_config_path"]).parent / dcfg["dataset_config"])["dataset"]
        qs = [float(q) for q in d3cfg.get("quantiles", (0.5, 0.9, 0.99, 0.999))]
        noise = twin_quantile_noise(ds_cfg, qs, int(d3cfg["twin_noise"].get("block_years", 5)))
        logger.info("Twin noise of the true quantiles: %s", {k: round(v, 3) for k, v in noise.items()})
        save_json({"twin_noise": {str(k): v for k, v in noise.items()}}, out / "twin_noise.json", overwrite=True)
    for entry in list_entries(dcfg):
        if not analysis_complete(entry["analysis"]):
            missing.append(f"{entry['name']}/seed{entry['seed']}")
            logger.warning("No analysis files for %s seed %d (run extract_latents first) — skipped",
                           entry["name"], entry["seed"])
            continue
        logger.info("Diagnosing %s seed %d", entry["name"], entry["seed"])
        d1_row, rows, d3_row, coefs = diagnose(entry, dcfg, logger, noise)
        d1_rows.append(d1_row)
        d2_rows.extend(rows)
        if d3_row is not None:
            d3_rows.append(d3_row)
        np.savez(out / "coefficients" / f"{entry['name']}_seed{entry['seed']}.npz", **coefs)
    d1 = pd.DataFrame(d1_rows)
    d2 = pd.DataFrame(d2_rows)
    d3 = pd.DataFrame(d3_rows)
    d1.to_csv(out / "d1.csv", index=False)
    d2.to_csv(out / "d2_patches.csv", index=False)
    if not d2.empty:
        num = d2.drop(columns=["patch_id"]).groupby(["name", "seed"]).median(numeric_only=True).reset_index()
        num.to_csv(out / "d2_summary.csv", index=False)
    d3.to_csv(out / "d3.csv", index=False)
    save_json({"tag": tag, "experiment": dcfg["experiment"], "n_entries": len(d1_rows), "missing": missing,
               "config": dcfg.get("_config_path")}, out / "summary.json", overwrite=True)
    logger.info("Results written to %s", out)
    return out


def make_figures(results_dir: str | Path, ood: str = "late", logger=None) -> list[Path]:
    from . import figures

    logger = logger or get_logger("climlaw.figures")
    results_dir = Path(results_dir)
    fig_dir = ensure_dir(results_dir / "figures")
    paths = []
    d1 = pd.read_csv(results_dir / "d1.csv") if (results_dir / "d1.csv").exists() else pd.DataFrame()
    d2p = pd.read_csv(results_dir / "d2_patches.csv") if (results_dir / "d2_patches.csv").exists() else pd.DataFrame()
    d2s = pd.read_csv(results_dir / "d2_summary.csv") if (results_dir / "d2_summary.csv").exists() else pd.DataFrame()
    d3 = pd.read_csv(results_dir / "d3.csv") if (results_dir / "d3.csv").exists() and \
        (results_dir / "d3.csv").stat().st_size > 1 else pd.DataFrame()
    if not d1.empty and not d3.empty:
        paths += figures.fig_h1_alignment_vs_signal(d1, d3, fig_dir, ood)
    if not d1.empty and not d2s.empty:
        paths += figures.fig_h2_distribution_vs_law(d1, d2s, fig_dir, ood)
    if not d2p.empty:
        paths += figures.fig_d2_boxes(d2p, fig_dir, ood)
    if not d3.empty:
        paths += figures.fig_d3_quantiles(d3, fig_dir)
    curves = {}
    for f in sorted((results_dir / "coefficients").glob("*_seed*.npz")):
        name = f.stem.rsplit("_seed", 1)[0]
        with np.load(f) as z:
            curves.setdefault(name, []).append(z["pareto"])
    if curves:
        paths += figures.fig_pareto({k: np.concatenate(v, axis=0) for k, v in curves.items()}, fig_dir)
    truth = results_dir / "l96_ground_truth.csv"
    if truth.exists():
        df = pd.read_csv(truth)
        from .l96_truth import KEY_TERMS

        paths += figures.fig_l96_truth(df[df["term"].isin(KEY_TERMS)], fig_dir)
    logger.info("%d figure files written to %s", len(paths), fig_dir)
    return paths


def recompute_d3(dcfg: dict, results_dir: str | Path, out_name: str = "d3_corrected.csv", logger=None) -> Path:
    """Recompute D3 for every entry from the stored ``d3_stats.npz`` (no D2, no latents) and write
    ``out_name`` in ``results_dir``; refuses to replace an existing file."""
    from ..config import load_config
    from .d3_signal import twin_quantile_noise

    logger = logger or get_logger("climlaw.diagnostics")
    results_dir = Path(results_dir)
    out_path = results_dir / out_name
    if out_path.exists():
        raise FileExistsError(f"{out_path} exists")
    d3cfg = dcfg.get("d3", {})
    noise = None
    if d3cfg.get("twin_noise"):
        ds_cfg = load_config(Path(dcfg["_config_path"]).parent / dcfg["dataset_config"])["dataset"]
        qs = [float(q) for q in d3cfg.get("quantiles", (0.5, 0.9, 0.99, 0.999))]
        noise = twin_quantile_noise(ds_cfg, qs, int(d3cfg["twin_noise"].get("block_years", 5)))
        save_json({"twin_noise_block_sd": {str(k): v for k, v in noise.items()}},
                  results_dir / out_name.replace(".csv", "_noise.json"))
        logger.info("Twin block noise of the true quantiles: %s", {k: round(v, 3) for k, v in noise.items()})
    rows = []
    for entry in list_entries(dcfg):
        stats = Path(entry["analysis"]) / "d3_stats.npz"
        if not stats.exists():
            continue
        d3 = _load(stats)
        ref_p = d3cfg.get("ref_period", "hist")
        ref = SignalAccumulator.from_dict(d3, ref_p)
        row = {"name": entry["name"], "seed": entry["seed"]}
        for ood in d3cfg.get("ood_periods", ["late"]):
            if f"{ood}_edges" not in d3:
                continue
            dT = d3[f"scaling_{ood}"] - d3[f"scaling_{ref_p}"] if f"scaling_{ood}" in d3 else None
            m = d3_metrics(ref, SignalAccumulator.from_dict(d3, ood),
                           tuple(float(q) for q in d3cfg.get("quantiles", (0.5, 0.9, 0.99, 0.999))), dT,
                           float(d3cfg.get("patch_quantile", 0.99)), d3cfg.get("min_wet"),
                           noise, float(d3cfg.get("noise_factor", 2.0)))
            suffix = "" if ood == d3cfg.get("ood_periods", ["late"])[0] else f"__{ood}"
            row.update({f"{k}{suffix}": v for k, v in m.items()})
        rows.append(row)
    pd.DataFrame(rows).to_csv(out_path, index=False)
    logger.info("D3 recomputed for %d entries -> %s", len(rows), out_path)
    return out_path
