"""Synthetic band stores and configs for the test-suite (no network, a few seconds)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from climlaw.utils import save_json

INPUTS = ["tas", "huss", "hus850", "hus500", "ua850", "va850", "ua500", "va500", "zg500", "psl", "rsds",
          "sfcWind", "tlayer850_500"]


def _ar1(rng, shape, phi):
    out = np.empty(shape, dtype=np.float64)
    noise = rng.standard_normal(shape)
    out[0] = noise[0]
    s = np.sqrt(1 - phi ** 2)
    for t in range(1, shape[0]):
        out[t] = phi * out[t - 1] + s * noise[t]
    return out


def write_synthetic_cesm2_store(path: Path, years: tuple[int, int], warming: float = 0.0, seed: int = 0,
                                n_lat: int = 20, n_lon: int = 21, lat: np.ndarray | None = None,
                                lon: np.ndarray | None = None) -> Path:
    path.mkdir(parents=True, exist_ok=False)
    n_years = years[1] - years[0] + 1
    n_days = 365 * n_years
    rng = np.random.default_rng(seed)
    doy = np.tile(np.arange(1, 366), n_years).astype(np.int16)
    year = np.repeat(np.arange(years[0], years[1] + 1), 365).astype(np.int32)
    month = np.minimum((doy - 1) // 31 + 1, 12).astype(np.int16)
    day = ((doy - 1) % 31 + 1).astype(np.int16)
    lat = np.linspace(-29.7, 29.7, n_lat) if lat is None else np.asarray(lat, dtype=np.float64)
    lon = np.arange(n_lon) * 1.25 if lon is None else np.asarray(lon, dtype=np.float64)
    n_lat, n_lon = len(lat), len(lon)
    season = np.sin(2 * np.pi * (doy - 1) / 365.0)[:, None, None]
    f = [_ar1(rng, (n_days, n_lat, n_lon), phi) for phi in (0.9, 0.8, 0.7, 0.6, 0.5, 0.8)]
    tas = 299.0 + warming + 1.5 * season + 0.8 * f[0]
    huss = 15.0 * np.exp(0.07 * (tas - 299.0)) * (1 + 0.05 * f[1])
    ua850, va850 = 5.0 * f[2], 3.0 * f[3]
    ua500, va500 = ua850 + 2.0 * f[4], va850 + 1.0 * f[5]
    zg850 = 1500.0 + 10.0 * f[1]
    zg500 = zg850 + 4350.0 * (tas / 299.0)
    fields = {
        "tas": tas, "huss": huss, "hus850": 0.7 * huss, "hus500": 0.15 * huss,
        "ua850": ua850, "va850": va850, "ua500": ua500, "va500": va500, "zg850": zg850, "zg500": zg500,
        "psl": 1010.0 + 2.0 * f[5], "rsds": 250.0 + 50.0 * season + 20.0 * f[4],
        "sfcWind": 2.0 + 0.5 * np.abs(ua850),
        "pr": np.expm1(np.maximum(0.0, 1.0 + 0.3 * (0.7 * huss - 10.0) + 0.5 * f[2])),
    }
    for name, arr in fields.items():
        np.save(path / f"{name}.npy", arr.astype(np.float32))
    np.savez(path / "coords.npz", lat=lat, lon=lon, year=year, month=month, day=day, doy=doy)
    save_json({"kind": "cesm2_band_store", "shape": [n_days, n_lat, n_lon], "complete": True,
               "variables": {k: {"store_offset": 0.0} for k in fields}}, path / "meta.json")
    return path


def build_synthetic_cesm2(root: Path) -> Path:
    store_dir = root / "data" / "cesm2"
    write_synthetic_cesm2_store(store_dir / "historical", (2000, 2003), 0.0, seed=1)
    write_synthetic_cesm2_store(store_dir / "ssp585_early", (2015, 2016), 1.0, seed=2)
    write_synthetic_cesm2_store(store_dir / "ssp585_late", (2071, 2072), 4.0, seed=3)
    write_synthetic_cesm2_store(store_dir / "historical_r1", (2000, 2003), 0.0, seed=4)
    return store_dir


def build_synthetic_cesm2_window(root: Path) -> tuple[Path, Path]:
    """Native-grid target stores plus input stores on a coarser regular +-44 deg grid (window protocol)."""
    store_dir = build_synthetic_cesm2(root)
    in_dir = root / "data" / "cesm2_inputs"
    lat, lon = np.linspace(-44.0, 44.0, 23), np.arange(0.0, 360.0, 5.0)
    for i, (name, years, warm) in enumerate([("historical", (2000, 2003), 0.0), ("ssp585_early", (2015, 2016), 1.0),
                                             ("ssp585_late", (2071, 2072), 4.0), ("historical_r1", (2000, 2003), 0.0)]):
        write_synthetic_cesm2_store(in_dir / name, years, warm, seed=10 + i, lat=lat, lon=lon)
    return store_dir, in_dir


def cesm2_window_dataset_cfg(store_dir: Path, in_dir: Path, window: int = 6) -> dict:
    cfg = cesm2_dataset_cfg(store_dir)
    cfg.update({"kind": "cesm2_window", "input_store_dir": str(in_dir), "target_cap": 50.0})
    cfg["patch"] = {"kind": "tile", "p_lat": 10, "p_lon": 7, "window": window}
    return cfg


def cesm2_dataset_cfg(store_dir: Path) -> dict:
    return {
        "kind": "cesm2", "store_dir": str(store_dir), "inputs": list(INPUTS), "target": "pr", "log1p": ["pr"],
        "controls": "seasonal", "patch": {"kind": "tile", "p_lat": 10, "p_lon": 7},
        "periods": {"hist": {"store": "historical", "years": [2000, 2003]},
                    "early": {"store": "ssp585_early", "years": [2015, 2016]},
                    "late": {"store": "ssp585_late", "years": [2071, 2072]},
                    "twin": {"store": "historical_r1", "years": [2000, 2003]}},
        "splits": {"hist": {"train": [2000, 2001], "val": [2002, 2002], "test": [2003, 2003]},
                   "early": {"train": [2015, 2015], "val": [2016, 2016]}},
    }


def l96_dataset_cfg(store_dir: Path, width: int = 4) -> dict:
    return {
        "kind": "l96", "store_dir": str(store_dir), "inputs": ["X"], "target": "U", "log1p": [],
        "controls": "none", "patch": {"kind": "window", "width": width},
        "periods": {"hist": {"store": "hist"}, "early": {"store": "early"}, "late": {"store": "late"},
                    "twin": {"store": "twin"}},
        "splits": {"hist": {"train": {"frac": [0.0, 0.7]}, "val": {"frac": [0.7, 0.8]}, "test": {"frac": [0.8, 1.0]}},
                   "early": {"train": {"frac": [0.0, 0.8]}, "val": {"frac": [0.8, 1.0]}}},
    }


def model_cfg(encoder: str = "cnn2d", latent: int = 16, align: int = 12, method: str = "none",
              lam_align: float = 0.0, dynamics: bool = False, shared: bool = True, dyn_dims: int = 4) -> dict:
    cfg = {"kind": "cera", "encoder": encoder, "latent_dim": latent, "align_dims": align,
           "analysis_latent": "aligned", "predictor": {"hidden_dim": 32, "n_hidden": 2},
           "alignment": {"method": method, "n_projections": 16},
           "dynamics": {"enabled": dynamics, "dims": dyn_dims, "degree": 2, "shared": shared, "controls": True},
           "loss": {"lambda_pred": 0.1, "lambda_align": lam_align, "lambda_dyn": 0.3 if dynamics else 0.0,
                    "lambda_l1": 0.001 if dynamics else 0.0}}
    if encoder == "mlp":
        cfg["ae_hidden"] = [32, 32]
    return cfg


def train_cfg(**kw) -> dict:
    base = {"device": "cpu", "batch_size": 32, "steps_per_epoch": 3, "max_epochs": 2, "patience": 5,
            "lr": 0.001, "weight_decay": 0.0, "val_batches": 2, "grad_clip": 5.0, "num_threads": 2,
            "threshold": {"start": 1, "every": 1, "tau": 0.0001}}
    base.update(kw)
    return base


def diag_cfg(root: Path, experiment: str, models: list[str], periods: list[str], baselines: list[str],
             transform: str, scaling: str | None, controls: bool) -> dict:
    return {
        "paths": {"runs": str(root / "runs"), "results": str(root / "results")},
        "experiment": experiment, "models": models, "seeds": [0], "baselines": baselines, "periods": periods,
        "sindy_patches": {"strategy": "every", "step": 2}, "batch_size": 512, "seed": 0,
        "d1": {"n_per_period": 300, "n_projections": 20, "splits": {"hist": "test", "early": "all", "late": "all"}},
        "d2": {"r": 3, "degree": 2, "fit_frac": 0.8, "thresholds": [0.001, 0.01, 0.1], "tol": 0.01, "n_boot": 3,
               "block": 20, "dt": 1.0, "dense_ablation": True, "dense_max_patches": 1},
        "d3": {"ref_period": "hist", "ref_split": "test", "ood_periods": ["late", "early"], "transform": transform,
               "n_bins": 400, "max_value": 2000.0, "extreme_threshold": 10.0 if transform == "log1p" else None,
               "quantiles": [0.5, 0.9, 0.99], "patch_quantile": 0.99, "min_wet": 0.1, "scaling_variable": scaling},
    }
