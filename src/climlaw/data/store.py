"""Read access to local *band stores* (CESM2 extractions or Lorenz-96 simulations).

A band store is a directory containing ``<var>.npy`` arrays of shape ``(T, H, W)`` (memory-mapped
on read), ``coords.npz`` and ``meta.json``.  Derived physical variables (layer temperature from
the hypsometric equation, relative humidity, wind shear, ...) are computed on the fly.
"""

from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np

from ..utils import load_json

G = 9.80665          # m s-2
RD = 287.04          # J kg-1 K-1
CP = 1004.64         # J kg-1 K-1
LV = 2.501e6         # J kg-1


def layer_temperature(zg850: np.ndarray, zg500: np.ndarray) -> np.ndarray:
    """Layer-mean (virtual) temperature between 850 and 500 hPa from the hypsometric equation [K].

    Replaces ``ta850``/``ta500``, which are not available in the cloud archive for ssp585.
    """
    return G * (zg500 - zg850) / (RD * np.log(85000.0 / 50000.0))


def relative_humidity(huss_gkg: np.ndarray, tas: np.ndarray, psl_hpa: np.ndarray) -> np.ndarray:
    """Near-surface relative humidity (fraction), same formula as the Columbia analysis code."""
    q = huss_gkg / 1000.0
    p = psl_hpa * 100.0
    e = q * p / (0.622 + 0.378 * q)
    es = 611.2 * np.exp(17.67 * (tas - 273.15) / (tas - 29.65))
    return e / es


DERIVED: dict[str, tuple[tuple[str, ...], Callable[..., np.ndarray], str]] = {
    "tlayer850_500": (("zg850", "zg500"), layer_temperature, "K"),
    "rh_sfc": (("huss", "tas", "psl"), relative_humidity, "1"),
    "wind850": (("ua850", "va850"), lambda u, v: np.hypot(u, v), "m s-1"),
    "wind500": (("ua500", "va500"), lambda u, v: np.hypot(u, v), "m s-1"),
    "shear_u": (("ua850", "ua500"), lambda lo, hi: hi - lo, "m s-1"),
    "shear_v": (("va850", "va500"), lambda lo, hi: hi - lo, "m s-1"),
    "shear_mag": (("ua850", "va850", "ua500", "va500"),
                  lambda u8, v8, u5, v5: np.hypot(u5 - u8, v5 - v8), "m s-1"),
    "mse_sfc": (("tas", "huss"), lambda t, q: (CP * t + LV * q / 1000.0) / 1000.0, "kJ kg-1"),
    "stab_sfc_layer": (("tas", "tlayer850_500"), lambda t, tl: t - tl, "K"),
}


class BandStore:
    """Lazy reader for one band store directory."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not (self.path / "meta.json").exists():
            raise FileNotFoundError(f"{self.path} is not a band store (meta.json missing). "
                                    "Run the extraction / simulation step first.")
        self.meta = load_json(self.path / "meta.json")
        coords = np.load(self.path / "coords.npz")
        self.lat = coords["lat"] if "lat" in coords else None
        self.lon = coords["lon"] if "lon" in coords else None
        self.year = coords["year"] if "year" in coords else None
        self.month = coords["month"] if "month" in coords else None
        self.day = coords["day"] if "day" in coords else None
        self.doy = coords["doy"] if "doy" in coords else None
        self.time = coords["time"] if "time" in coords else None
        self._shape = tuple(int(s) for s in self.meta["shape"])

    @property
    def shape(self) -> tuple[int, int, int]:
        return self._shape  # (T, H, W)

    @property
    def n_days(self) -> int:
        return self._shape[0]

    def base_variables(self) -> list[str]:
        return sorted(p.stem for p in self.path.glob("*.npy"))

    def has(self, name: str) -> bool:
        if (self.path / f"{name}.npy").exists():
            return True
        if name in DERIVED:
            return all(self.has(dep) for dep in DERIVED[name][0])
        return False

    def is_complete(self) -> bool:
        return bool(self.meta.get("complete", True))

    def years_index(self, y0: int, y1: int) -> np.ndarray:
        if self.year is None:
            raise ValueError(f"{self.path} has no calendar years (Lorenz-96 store?)")
        return np.nonzero((self.year >= y0) & (self.year <= y1))[0]

    def raw(self, name: str) -> np.ndarray:
        return np.load(self.path / f"{name}.npy", mmap_mode="r")

    def read(self, name: str, t_idx: np.ndarray | slice | None = None, dtype=np.float32,
             chunk: int = 1024) -> np.ndarray:
        """Return ``(len(t_idx), H, W)`` values of a base or derived variable in physical units."""
        if t_idx is None:
            t_idx = slice(0, self.n_days)
        positions = np.arange(self.n_days)[t_idx] if isinstance(t_idx, slice) else np.asarray(t_idx)
        if (self.path / f"{name}.npy").exists():
            arr = self.raw(name)
            offset = float(self.meta.get("variables", {}).get(name, {}).get("store_offset", 0.0))
            out = np.empty((len(positions),) + arr.shape[1:], dtype=dtype)
            for s in range(0, len(positions), chunk):
                sel = positions[s:s + chunk]
                if len(sel) and np.all(np.diff(sel) == 1):
                    block = np.asarray(arr[sel[0]:sel[-1] + 1], dtype=np.float64)
                else:
                    block = np.asarray(arr[sel], dtype=np.float64)
                out[s:s + len(sel)] = block + offset if offset else block
            return out
        if name in DERIVED:
            deps, func, _ = DERIVED[name]
            out = None
            for s in range(0, len(positions), chunk):
                sel = positions[s:s + chunk]
                args = [self.read(dep, sel, dtype=np.float64, chunk=chunk) for dep in deps]
                block = func(*args).astype(dtype)
                if out is None:
                    out = np.empty((len(positions),) + block.shape[1:], dtype=dtype)
                out[s:s + len(sel)] = block
            if out is None:
                out = np.empty((0,) + self._shape[1:], dtype=dtype)
            return out
        raise KeyError(f"Variable {name!r} not in store {self.path} (available: {self.base_variables()})")
