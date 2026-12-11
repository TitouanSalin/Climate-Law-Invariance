"""In-memory patch datasets shared by the CESM2 and Lorenz-96 experiments.

Periods (fixed names used across the code base):

* ``hist``  — labelled reference climate (CESM2 historical / L96 F_hist), split train/val/test
* ``early`` — unlabelled climate used for alignment / law sharing (ssp585 2015-2044 / F_early)
* ``late``  — out-of-distribution evaluation (ssp585 2071-2100 / F_late)
* ``twin``  — same climate as ``hist``, independent realisation (CESM2 member r1 / new L96 seed),
              used as the internal-variability null of the law-invariance metrics
* any extra period (e.g. ``late14``) is treated as an additional evaluation climate.

Arrays are kept normalised in RAM as float16 ``(T, C, H, W)``; batches are gathered with numpy
fancy indexing and returned as float32 numpy arrays (conversion to torch is done by callers).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..utils import format_bytes, get_logger
from .normalization import Normalizer
from .patches import (PatchGrid, gather_inputs, gather_target, select_patches, tile_patches, window_grid,
                      window_patches)
from .store import BandStore


@dataclass
class Period:
    name: str
    store: BandStore
    t_store: np.ndarray  # indices into the store time axis (sorted, contiguous days)
    in_store: BandStore | None = None  # store of the inputs when they live on another grid (window protocol)

    @property
    def inputs_store(self) -> BandStore:
        return self.in_store if self.in_store is not None else self.store


class PatchDataset:
    def __init__(self, cfg: dict, normalizer: Normalizer | None = None, logger=None,
                 periods: list[str] | None = None) -> None:
        self.cfg = cfg
        self.logger = logger or get_logger()
        self.kind = cfg.get("kind", "cesm2")
        self.inputs = list(cfg["inputs"])
        self.target = cfg["target"]
        self.log1p = list(cfg.get("log1p", []))
        root = Path(cfg["store_dir"])
        in_root = Path(cfg["input_store_dir"]) if cfg.get("input_store_dir") else None
        wanted = periods or list(cfg["periods"].keys())
        if "hist" not in wanted:
            wanted = ["hist"] + list(wanted)
        self.periods: dict[str, Period] = {}
        for name in wanted:
            pc = cfg["periods"][name]
            store = BandStore(root / pc["store"])
            if not store.is_complete():
                self.logger.warning("Store %s is marked incomplete (extraction not finished?)", store.path)
            if pc.get("years") and store.year is not None:
                t = store.years_index(int(pc["years"][0]), int(pc["years"][1]))
                if len(t) == 0:
                    raise ValueError(f"Period {name}: no days for years {pc['years']} in {store.path}")
            else:
                t = np.arange(store.n_days)
            in_store = None
            if in_root is not None:
                in_store = BandStore(in_root / pc["store"])
                if in_store.n_days != store.n_days or not np.array_equal(in_store.year, store.year) \
                        or not np.array_equal(in_store.doy, store.doy):
                    raise ValueError(f"Period {name}: input store {in_store.path} and target store {store.path} "
                                     "do not share the same days")
            self.periods[name] = Period(name, store, t, in_store)

        ref = self.periods["hist"].store
        _, H, W = ref.shape
        pcfg = cfg["patch"]
        if pcfg.get("kind", "tile") == "tile":
            self.grid: PatchGrid = tile_patches(H, W, int(pcfg["p_lat"]), int(pcfg["p_lon"]), ref.lat, ref.lon)
        elif pcfg["kind"] == "window":
            self.grid = window_patches(W, int(pcfg["width"]))
        else:
            raise ValueError(f"Unknown patch kind {pcfg['kind']!r}")
        # inputs: the same tiles, or a square window of the input grid centred on every target tile
        if pcfg.get("window"):
            in_ref = self.periods["hist"].inputs_store
            self.input_grid: PatchGrid = window_grid(self.grid, in_ref.lat, in_ref.lon, int(pcfg["window"]))
        else:
            self.input_grid = self.grid
        self.target_cap = float(cfg["target_cap"]) if cfg.get("target_cap") else None
        self.controls_kind = cfg.get("controls", "none")
        self.n_control = 2 if self.controls_kind == "seasonal" else 0
        self.normalizer = normalizer if normalizer is not None else self.fit_normalizer()
        self.storage_device = None  # torch device holding the loaded arrays (training speed-up), None = numpy
        self._X: dict[str, np.ndarray] = {}
        self._Y: dict[str, np.ndarray] = {}
        self._valid: dict[tuple, np.ndarray] = {}
        self.missing_fraction: dict[str, dict[str, float]] = {}

    # ------------------------------------------------------------------ properties
    @property
    def in_channels(self) -> int:
        return len(self.inputs)

    @property
    def spatial_shape(self) -> tuple[int, int]:
        return self.input_grid.shape

    def target_bounds(self) -> tuple[float, float] | None:
        """Physical bounds of the target in normalised units: 0 and ``target_cap`` (e.g. 2x the
        historical maximum of daily precipitation).  Predictions are clipped to them."""
        if self.target_cap is None:
            return None
        lo, hi = self.normalizer.transform(self.target, np.array([0.0, self.target_cap]))
        return float(lo), float(hi)

    @property
    def n_out(self) -> int:
        ph, pw = self.grid.shape
        return ph * pw

    @property
    def n_patches(self) -> int:
        return self.grid.n_patches

    def period_names(self) -> list[str]:
        return list(self.periods)

    def select_patches(self, spec) -> np.ndarray:
        return select_patches(self.grid, spec)

    # ------------------------------------------------------------------ splits
    def positions(self, period: str, split: str = "all") -> np.ndarray:
        """Positions (indices into the period arrays) of a split."""
        P = self.periods[period]
        n = len(P.t_store)
        if split == "all":
            return np.arange(n)
        spec = self.cfg.get("splits", {}).get(period, {}).get(split)
        if spec is None:
            raise KeyError(f"No split {split!r} defined for period {period!r}")
        if isinstance(spec, dict) and "frac" in spec:
            a, b = (float(v) for v in spec["frac"])
            return np.arange(int(round(a * n)), int(round(b * n)))
        years = P.store.year[P.t_store]
        y0, y1 = int(spec[0]), int(spec[1])
        return np.nonzero((years >= y0) & (years <= y1))[0]

    def valid_positions(self, period: str, split: str, pairs: bool = False) -> np.ndarray:
        key = (period, split, pairs)
        if key not in self._valid:
            pos = self.positions(period, split)
            if pairs:
                pos = pos[np.isin(pos + 1, pos)]
            if len(pos) == 0:
                raise ValueError(f"Empty split {split!r} for period {period!r}")
            self._valid[key] = pos
        return self._valid[key]

    def fit_normalizer(self) -> Normalizer:
        P = self.periods["hist"]
        pos = self.positions("hist", "train")
        self.logger.info("Fitting normalisation on hist/train (%d days)", len(pos))
        if P.in_store is None:
            return Normalizer.fit_from_store(P.store, self.inputs + [self.target], P.t_store[pos], self.log1p)
        n_in = Normalizer.fit_from_store(P.in_store, self.inputs, P.t_store[pos], self.log1p)
        n_out = Normalizer.fit_from_store(P.store, [self.target], P.t_store[pos], self.log1p)
        return Normalizer({**n_in.stats, **n_out.stats}, self.log1p)

    # ------------------------------------------------------------------ loading
    def load(self, period: str, dtype=np.float16, chunk: int = 512) -> None:
        if period in self._X:
            return
        P = self.periods[period]
        T = len(P.t_store)
        _, H, W = P.store.shape
        _, Hi, Wi = P.inputs_store.shape
        X = np.empty((T, len(self.inputs), Hi, Wi), dtype=dtype)
        Y = np.empty((T, H, W), dtype=dtype)
        n_missing = np.zeros(len(self.inputs) + 1, dtype=np.int64)
        for s in range(0, T, chunk):
            sel = P.t_store[s:s + chunk]
            for c, name in enumerate(self.inputs):
                block = self.normalizer.transform(name, P.inputs_store.read(name, sel))
                n_missing[c] += int(np.count_nonzero(~np.isfinite(block)))
                X[s:s + len(sel), c] = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0).astype(dtype)
            block = self.normalizer.transform(self.target, P.store.read(self.target, sel))
            n_missing[-1] += int(np.count_nonzero(~np.isfinite(block)))
            Y[s:s + len(sel)] = np.nan_to_num(block, nan=0.0, posinf=0.0, neginf=0.0).astype(dtype)
        # Missing values (e.g. 850 hPa fields below the surface over high terrain) are imputed with the
        # historical-training mean, i.e. 0 in normalised units (Columbia used the patch mean).
        sizes = [T * Hi * Wi] * len(self.inputs) + [T * H * W]
        self.missing_fraction[period] = {name: float(n) / size
                                         for name, n, size in zip(self.inputs + [self.target], n_missing, sizes) if n}
        if self.missing_fraction[period]:
            self.logger.info("Period %s: imputed missing values %s", period,
                             {k: f"{v:.2%}" for k, v in self.missing_fraction[period].items()})
        if self.storage_device is not None:  # move the period to the device once; batches are gathered there
            import torch

            X = torch.from_numpy(X).to(self.storage_device)
            Y = torch.from_numpy(Y).to(self.storage_device)
        self._X[period], self._Y[period] = X, Y
        self.logger.info("Loaded period %s: %d steps, %s", period, T, format_bytes(X.nbytes + Y.nbytes))

    def unload(self, period: str) -> None:
        """Free RAM (does not touch any file)."""
        self._X.pop(period, None)
        self._Y.pop(period, None)

    def is_loaded(self, period: str) -> bool:
        return period in self._X

    # ------------------------------------------------------------------ batches
    def controls(self, period: str, pos: np.ndarray) -> np.ndarray:
        pos = np.asarray(pos)
        if self.n_control == 0:
            return np.zeros((len(pos), 0), dtype=np.float32)
        P = self.periods[period]
        doy = P.store.doy[P.t_store[pos]].astype(np.float64)
        angle = 2.0 * np.pi * (doy - 1.0) / 365.0
        return np.stack([np.sin(angle), np.cos(angle)], axis=1).astype(np.float32)

    def set_storage_device(self, device) -> None:
        """Keep loaded periods as torch tensors on ``device`` and gather batches there (no host gather and
        copy per step).  Batches then hold torch tensors for x / y; must be called before loading."""
        if self._X:
            raise RuntimeError("set_storage_device must be called before any period is loaded")
        self.storage_device = device

    def _make_batch_torch(self, period, t_pos, p_idx, with_next):
        import torch

        X, Y, dev = self._X[period], self._Y[period], self.storage_device
        if not hasattr(self, "_grid_t"):
            self._grid_t = {k: torch.as_tensor(v, device=dev) for k, v in
                            (("in_rows", self.input_grid.rows), ("in_cols", self.input_grid.cols),
                             ("rows", self.grid.rows), ("cols", self.grid.cols))}
        g = self._grid_t
        p = torch.as_tensor(p_idx, device=dev)
        c = torch.arange(X.shape[1], device=dev)

        def gx(t):
            r, q = g["in_rows"][p], g["in_cols"][p]
            return X[t[:, None, None, None], c[None, :, None, None], r[:, None, :, None], q[:, None, None, :]].float()

        def gy(t):
            r, q = g["rows"][p], g["cols"][p]
            return Y[t[:, None, None], r[:, :, None], q[:, None, :]].reshape(len(t), -1).float()

        t = torch.as_tensor(t_pos, device=dev)
        out = {"x": gx(t), "y": gy(t), "u": self.controls(period, t_pos), "t": t_pos, "p": p_idx}
        if with_next:
            out["x_next"], out["y_next"] = gx(t + 1), gy(t + 1)
            out["u_next"] = self.controls(period, t_pos + 1)
        return out

    def make_batch(self, period: str, t_pos: np.ndarray, p_idx: np.ndarray, with_next: bool = False) -> dict:
        if period not in self._X:
            self.load(period)
        t_pos, p_idx = np.asarray(t_pos), np.asarray(p_idx)
        if self.storage_device is not None:
            return self._make_batch_torch(period, t_pos, p_idx, with_next)
        X, Y = self._X[period], self._Y[period]
        out = {
            "x": gather_inputs(X, t_pos, p_idx, self.input_grid).astype(np.float32),
            "y": gather_target(Y, t_pos, p_idx, self.grid).astype(np.float32),
            "u": self.controls(period, t_pos),
            "t": t_pos,
            "p": p_idx,
        }
        if with_next:
            out["x_next"] = gather_inputs(X, t_pos + 1, p_idx, self.input_grid).astype(np.float32)
            out["y_next"] = gather_target(Y, t_pos + 1, p_idx, self.grid).astype(np.float32)
            out["u_next"] = self.controls(period, t_pos + 1)
        return out

    def sample(self, period: str, split: str, n: int, rng: np.random.Generator, pairs: bool = False) -> dict:
        pos = self.valid_positions(period, split, pairs)
        t = rng.choice(pos, size=n, replace=True)
        p = rng.integers(0, self.grid.n_patches, size=n)
        return self.make_batch(period, t, p, with_next=pairs)

    def iterate(self, period: str, positions: np.ndarray | None = None, patch_ids: np.ndarray | None = None,
                batch_size: int = 8192):
        """Yield ``(time_positions, batch)`` covering every (time, patch) pair, time-major."""
        positions = self.positions(period) if positions is None else np.asarray(positions)
        patch_ids = np.arange(self.grid.n_patches) if patch_ids is None else np.asarray(patch_ids)
        n_t = max(1, batch_size // len(patch_ids))
        for s in range(0, len(positions), n_t):
            tc = positions[s:s + n_t]
            t = np.repeat(tc, len(patch_ids))
            p = np.tile(patch_ids, len(tc))
            yield tc, self.make_batch(period, t, p)

    # ------------------------------------------------------------------ physical units
    def physical_inputs(self, x: np.ndarray) -> np.ndarray:
        out = np.empty_like(x, dtype=np.float32)
        for c, name in enumerate(self.inputs):
            out[:, c] = self.normalizer.inverse(name, x[:, c])
        return out

    def physical_target(self, y: np.ndarray) -> np.ndarray:
        return self.normalizer.inverse(self.target, y)

    def patch_mean_series(self, period: str, name: str, patch_ids: np.ndarray | None = None,
                          chunk: int = 512) -> np.ndarray:
        """(T, P) patch-mean values of a store variable in physical units (e.g. tas for %/K scaling)."""
        P = self.periods[period]
        patch_ids = np.arange(self.grid.n_patches) if patch_ids is None else np.asarray(patch_ids)
        out = np.empty((len(P.t_store), len(patch_ids)), dtype=np.float32)
        for s in range(0, len(P.t_store), chunk):
            field = P.store.read(name, P.t_store[s:s + chunk])
            t = np.arange(field.shape[0])
            for j, pid in enumerate(patch_ids):
                rows, cols = self.grid.rows[pid], self.grid.cols[pid]
                out[s:s + len(t), j] = np.nanmean(field[:, rows][:, :, cols].reshape(len(t), -1), axis=1)
        return out
