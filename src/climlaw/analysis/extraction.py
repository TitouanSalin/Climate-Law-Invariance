"""Extraction of everything the diagnostics need, for one trained run or one baseline.

Written to ``<run_dir>/analysis/`` (or ``<results>/baselines/<kind>/``):

* ``latents_sindy.npz`` — full daily latent series of the selected patches for every period
  (``<period>``: (T, P_s, d)), controls ``<period>_u`` and ``patch_ids`` (D2);
* ``latents_d1.npz``    — random (day, patch) latent samples per period (D1);
* ``d3_stats.npz``      — streaming histograms of true/predicted target and skill sums for the
  reference and OOD periods, plus patch-mean scaling variable (D3; models with a predictor only);
* ``info.json``.

Existing files are never replaced unless ``overwrite=True``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from ..config import load_config
from ..data.dataset import PatchDataset
from ..data.normalization import Normalizer
from ..models import build_model
from ..utils import ensure_dir, get_device, get_logger, load_json, save_json
from .d3_signal import SignalAccumulator, default_edges
from .representations import BaselineRepresenter, ModelRepresenter

OUTPUT_FILES = ("latents_sindy.npz", "latents_d1.npz", "info.json")


def series_latents(data: PatchDataset, period: str, patch_ids: np.ndarray, rep, batch_size: int = 8192) -> np.ndarray:
    positions = data.positions(period)
    out = None
    for tc, batch in data.iterate(period, positions, patch_ids, batch_size):
        z = rep(batch).reshape(len(tc), len(patch_ids), -1)
        if out is None:
            out = np.empty((len(positions), len(patch_ids), z.shape[-1]), dtype=np.float32)
        out[np.searchsorted(positions, tc)] = z
    return out


def sample_latents(data: PatchDataset, period: str, positions: np.ndarray, n: int, seed: int, rep,
                   batch_size: int = 8192) -> np.ndarray:
    rng = np.random.default_rng(seed)
    total = len(positions) * data.n_patches
    idx = rng.choice(total, size=n, replace=n > total)  # unique (day, patch) pairs when possible
    t, p = np.asarray(positions)[idx // data.n_patches], idx % data.n_patches
    chunks = [rep(data.make_batch(period, t[s:s + batch_size], p[s:s + batch_size]))
              for s in range(0, n, batch_size)]
    return np.concatenate(chunks, axis=0)


def accumulate_d3(data: PatchDataset, period: str, positions: np.ndarray, rep, acc: SignalAccumulator,
                  batch_size: int = 8192) -> SignalAccumulator:
    for _, batch in data.iterate(period, positions, None, batch_size):
        y_true = data.physical_target(batch["y"])
        y_pred = data.physical_target(rep.predict(batch))
        acc.update(y_true, y_pred, batch["p"])
    return acc


def _d3_positions(data: PatchDataset, period: str, split: str | None) -> np.ndarray:
    return data.positions(period, split) if split else data.positions(period)


def extract_representation(data: PatchDataset, rep, dcfg: dict, logger, with_d3: bool) -> dict:
    periods = [p for p in dcfg["periods"] if p in data.periods]
    patch_ids = data.select_patches(dcfg.get("sindy_patches"))
    batch_size = int(dcfg.get("batch_size", 8192))
    d1cfg, d3cfg = dcfg.get("d1", {}), dcfg.get("d3", {})
    d1_splits = d1cfg.get("splits", {})
    sindy, d1, d3 = {"patch_ids": patch_ids}, {}, {}
    ref_period, ref_split = d3cfg.get("ref_period", "hist"), d3cfg.get("ref_split", "test")
    ood_periods = [p for p in d3cfg.get("ood_periods", ["late"]) if p in data.periods]
    transform = d3cfg.get("transform", "log1p")
    stats = data.normalizer.stats.get(data.target)
    edges = default_edges(transform, None if transform == "log1p" else stats, int(d3cfg.get("n_bins", 4000)),
                          float(d3cfg.get("max_value", 2000.0)))
    scaling_var = d3cfg.get("scaling_variable")
    for period in periods:
        data.load(period)
        logger.info("[%s] %s: latent series for %d patches", rep.name, period, len(patch_ids))
        sindy[period] = series_latents(data, period, patch_ids, rep, batch_size)
        sindy[f"{period}_u"] = data.controls(period, data.positions(period))
        if period in d1_splits:
            split = d1_splits[period]
            pos = _d3_positions(data, period, None if split == "all" else split)
            d1[period] = sample_latents(data, period, pos, int(d1cfg.get("n_per_period", 20000)),
                                        int(dcfg.get("seed", 0)), rep, batch_size)
        if with_d3 and (period == ref_period or period in ood_periods):
            split = ref_split if period == ref_period else None
            pos = _d3_positions(data, period, split)
            acc = SignalAccumulator(edges, data.n_patches, transform, d3cfg.get("extreme_threshold"))
            logger.info("[%s] %s: D3 statistics over %d days x %d patches", rep.name, period, len(pos), data.n_patches)
            d3.update(accumulate_d3(data, period, pos, rep, acc, batch_size).to_dict(period))
            if scaling_var:
                series = data.patch_mean_series(period, scaling_var)
                d3[f"scaling_{period}"] = series[pos].mean(axis=0)
        data.unload(period)
    return {"sindy": sindy, "d1": d1, "d3": d3}


@torch.no_grad()
def trained_law_skill(dyn, sindy: dict, periods: list[str], dims: int, mu: dict[str, float],
                      ref: str = "hist") -> dict[str, float]:
    """One-step skill of the law learned *during training* (CERA-SINDy family) in every climate.

    The law is evaluated in the historical frame used by the dynamics loss (hist mean / sd of the
    first ``dims`` aligned dims) and at the climate parameter ``mu[period]``
    (``SparseDynamics.coefficients_at``).  Skill = 1 - |dz - f(z)|^2 / |dz|^2 (0 = persistence).
    Keys: ``law_skill_<period>`` at the period's own mu, ``law_skill_hist_law_<period>`` with the
    historical law (mu = 0), to see what the climate dependence of the law buys.
    Controls (e.g. the seasonal cycle on CESM2) are taken from ``sindy["<period>_u"]`` when the law
    has control inputs.  Sums are accumulated over chunks of time steps to bound memory.
    """
    n_control = int(getattr(dyn.library, "n_control", 0))
    z_ref = sindy[ref][..., :dims].reshape(-1, dims).astype(np.float64)
    mean, sd = z_ref.mean(axis=0), z_ref.std(axis=0) + 1e-6
    out = {}
    for period in periods:
        if period not in mu:
            continue
        y = (sindy[period][..., :dims].astype(np.float64) - mean) / sd  # (T, P, d)
        u_all = sindy.get(f"{period}_u") if n_control else None
        if n_control and (u_all is None or u_all.shape[-1] != n_control):
            continue  # controls not stored: the law cannot be evaluated
        laws = {f"law_skill_{period}": dyn.coefficients_at(mu[period]).cpu(),
                f"law_skill_hist_law_{period}": dyn.coefficients_at(0.0).cpu()}
        sse = dict.fromkeys(laws, 0.0)
        energy = 0.0
        n_t, n_p = y.shape[0] - 1, y.shape[1]
        step = max(1, 200_000 // max(n_p, 1))
        for s in range(0, n_t, step):
            e = min(n_t, s + step)
            y_t = torch.from_numpy(y[s:e].reshape(-1, dims)).float()
            incr = torch.from_numpy((y[s + 1:e + 1] - y[s:e]).reshape(-1, dims)).float()
            u = None
            if n_control:  # same control for every patch at a given time
                u = torch.from_numpy(np.repeat(u_all[s:e], n_p, axis=0).astype(np.float32))
            theta = dyn.library(y_t, u)
            energy += float(incr.pow(2).sum())
            for key, coef in laws.items():
                sse[key] += float((incr - theta @ coef).pow(2).sum())
        for key in laws:
            out[key] = 1.0 - sse[key] / energy
    return out


def climate_parameters(ds_cfg: dict, periods: list[str], param_values: list[float]) -> dict[str, float]:
    """mu = (F - F0) / (F1 - F0) for every period whose dataset entry gives its forcing ``F``."""
    f0, f1 = (float(v) for v in param_values)
    out = {}
    for period in periods:
        F = ds_cfg["periods"].get(period, {}).get("F")
        if F is not None and f1 != f0:
            out[period] = (float(F) - f0) / (f1 - f0)
    return out


def _save_outputs(out_dir: Path, result: dict, info: dict, overwrite: bool) -> None:
    targets = {"latents_sindy.npz": result["sindy"], "latents_d1.npz": result["d1"]}
    if result["d3"]:
        targets["d3_stats.npz"] = result["d3"]
    for name in list(targets) + ["info.json"]:
        if (out_dir / name).exists() and not overwrite:
            raise FileExistsError(f"{out_dir / name} exists (use --overwrite to replace)")
    for name, arrays in targets.items():
        np.savez(out_dir / name, **arrays)
    save_json(info, out_dir / "info.json")


def analysis_complete(out_dir: Path) -> bool:
    return all((Path(out_dir) / f).exists() for f in OUTPUT_FILES)


def extract_run(run_dir: str | Path, dcfg: dict, device=None, logger=None, overwrite: bool = False) -> Path:
    run_dir = Path(run_dir)
    logger = logger or get_logger("climlaw.extract")
    out_dir = ensure_dir(run_dir / "analysis")
    if analysis_complete(out_dir) and not overwrite:
        logger.info("Analysis files already present in %s — skipping", out_dir)
        return out_dir
    if not (run_dir / "completed.json").exists():
        raise FileNotFoundError(f"{run_dir} has no completed.json — train the model first")
    cfg = load_config(run_dir / "config.yaml", expand=False)
    if cfg["model"].get("kind") == "climax":  # transformer activations: smaller batches than the CNNs
        dcfg = dict(dcfg, batch_size=min(int(dcfg.get("batch_size", 8192)), int(dcfg.get("climax_batch_size", 1024))))
    summary = load_json(run_dir / "completed.json")
    normalizer = Normalizer.load(run_dir / "normalizer.json")
    periods = [p for p in dcfg["periods"] if p in cfg["dataset"]["periods"]]
    data = PatchDataset(cfg["dataset"], normalizer=normalizer, logger=logger, periods=periods)
    device = device or get_device("auto")
    model = build_model(cfg, data)
    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model.load_checkpoint_state(ck["model"])
    model.to(device).eval()
    has_pred = not summary.get("untrained", False)
    rep = ModelRepresenter(model, device, name=cfg.get("name", "model"), has_predictor=has_pred)
    result = extract_representation(data, rep, dcfg, logger, with_d3=has_pred)
    dyn = getattr(model, "dynamics", None)
    info = {"run_dir": str(run_dir), "name": cfg.get("name"), "seed": cfg.get("seed"), "periods": periods,
            "has_predictor": has_pred, "best_epoch": ck.get("epoch"),
            "latent_dim": int(next(v for k, v in result["sindy"].items() if k in periods).shape[-1]),
            "dynamics_table": dyn.table() if dyn is not None else None}
    if dyn is not None:
        dyn = dyn.cpu()
        mu = climate_parameters(cfg["dataset"], periods, getattr(model, "dyn_param_values", [0.0, 1.0]))
        info["dynamics_mode"] = dyn.mode
        info["climate_mu"] = mu
        info["law_skill"] = trained_law_skill(dyn, result["sindy"], periods, model.dyn_dims, mu)
        logger.info("Trained-law one-step skill: %s", {k: round(v, 3) for k, v in info["law_skill"].items()})
    _save_outputs(out_dir, result, info, overwrite)
    logger.info("Saved analysis files to %s", out_dir)
    return out_dir


def extract_baseline(kind: str, ds_cfg: dict, dcfg: dict, out_dir: str | Path, logger=None,
                     overwrite: bool = False) -> Path:
    logger = logger or get_logger("climlaw.extract")
    out_dir = ensure_dir(out_dir)
    if analysis_complete(out_dir) and not overwrite:
        logger.info("Baseline %s already extracted in %s — skipping", kind, out_dir)
        return out_dir
    periods = [p for p in dcfg["periods"] if p in ds_cfg["periods"]]
    data = PatchDataset(ds_cfg, logger=logger, periods=periods)
    rep = BaselineRepresenter(kind, data, dcfg.get("baseline_pca"))
    info = {"baseline": kind, "periods": periods, "has_predictor": False}
    if rep.pca_dim:
        pca = rep.fit_pca(int(dcfg.get("baseline_pca_samples", 20000)), int(dcfg.get("seed", 0)))
        info["pca"] = {"dim": rep.pca_dim, "input_dim": pca["input_dim"], "explained_variance": pca["explained_variance"]}
        logger.info("[%s] PCA %d -> %d components, explained variance %.3f", kind, pca["input_dim"], rep.pca_dim,
                    pca["explained_variance"])
    result = extract_representation(data, rep, dcfg, logger, with_d3=False)
    _save_outputs(out_dir, result, info, overwrite)
    return out_dir
