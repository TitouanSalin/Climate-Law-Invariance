"""Chunk-wise, resumable extraction of CESM2 daily fields from the Pangeo cloud archive.

Only the tropical band (|lat| <= ``lat_band``) and the requested pressure levels are kept; the
global source chunks are streamed through memory and never written to disk.  The output is a
*band store*: one directory per period with one ``.npy`` file (memory-mappable) per variable,
shape ``(n_days, n_lat_band, n_lon)``, plus ``coords.npz`` and ``meta.json``.

Resumability: completed (variable, time-block) pairs are recorded in ``progress.json``.  Re-running
the same command continues where it stopped.  Existing files are never removed or truncated.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from ..utils import ensure_dir, format_bytes, get_logger, load_json, save_json
from .catalog import find_zstore, load_catalog, open_zstore

NOLEAP_DAYS = 365


@dataclass
class VarSpec:
    """One requested CMIP variable (possibly several pressure levels).

    ``value_in_units = source_value * scale``; the file stores ``value_in_units - store_offset``
    (per output level, e.g. 273.15 K for tas, 1000 hPa for psl, ~1500/5800 m for zg850/zg500) so
    that float16 keeps ~0.01 precision; :class:`BandStore` adds the offset back when reading.
    """

    name: str
    source: str
    table: str = "day"
    levels_pa: list[float] | None = None
    scale: float = 1.0
    store_offset: list[float] | float = 0.0
    dtype: str = "float16"
    units: str = ""

    @classmethod
    def from_dict(cls, d: dict) -> "VarSpec":
        off = d.get("store_offset", 0.0)
        return cls(
            name=d["name"],
            source=d.get("source", d["name"]),
            table=d.get("table", "day"),
            levels_pa=[float(v) for v in d["levels_pa"]] if d.get("levels_pa") else None,
            scale=float(d.get("scale", 1.0)),
            store_offset=[float(v) for v in off] if isinstance(off, (list, tuple)) else float(off),
            dtype=str(d.get("dtype", "float16")),
            units=str(d.get("units", "")),
        )

    def output_names(self) -> list[str]:
        if not self.levels_pa:
            return [self.name]
        return [f"{self.name}{int(round(level / 100.0))}" for level in self.levels_pa]

    def offsets(self) -> list[float]:
        n = len(self.output_names())
        if isinstance(self.store_offset, list):
            if len(self.store_offset) != n:
                raise ValueError(f"{self.name}: store_offset needs {n} values")
            return list(self.store_offset)
        return [float(self.store_offset)] * n


@dataclass
class StoreSpec:
    """One output band store = one contiguous period of one simulation."""

    name: str
    experiment_id: str
    member_id: str
    years: tuple[int, int]
    variables: list[str] | None = None  # subset of VarSpec names (None = all)

    @classmethod
    def from_dict(cls, d: dict) -> "StoreSpec":
        return cls(
            name=d["name"],
            experiment_id=d["experiment_id"],
            member_id=d["member_id"],
            years=(int(d["years"][0]), int(d["years"][1])),
            variables=list(d["variables"]) if d.get("variables") else None,
        )


@dataclass
class ExtractionPlan:
    store: StoreSpec
    variables: list[VarSpec]
    zstores: dict[str, str]
    n_days: int
    lat: np.ndarray
    lon: np.ndarray
    estimated_bytes: int
    notes: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------------------------
# Time handling (CESM2 uses the 365-day "noleap" calendar)
# --------------------------------------------------------------------------------------------
def decode_dates(time_values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (year, month, day, day-of-year) integer arrays for cftime or datetime64 values."""
    if len(time_values) and hasattr(time_values[0], "dayofyr"):
        year = np.fromiter((t.year for t in time_values), dtype=np.int32, count=len(time_values))
        month = np.fromiter((t.month for t in time_values), dtype=np.int16, count=len(time_values))
        day = np.fromiter((t.day for t in time_values), dtype=np.int16, count=len(time_values))
        doy = np.fromiter((t.dayofyr for t in time_values), dtype=np.int16, count=len(time_values))
        return year, month, day, doy
    import pandas as pd

    idx = pd.DatetimeIndex(time_values)
    return (idx.year.values.astype(np.int32), idx.month.values.astype(np.int16),
            idx.day.values.astype(np.int16), idx.dayofyear.values.astype(np.int16))


def select_days(time_values: np.ndarray, years: tuple[int, int], calendar: str | None = None
                ) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Positions (into the source time axis) of the unique days of ``years`` in date order.

    Duplicated time steps (they occur in some CMIP6 stores) keep their first occurrence.
    Raises if the result does not contain exactly 365 days per year (noleap calendar).
    """
    if calendar is not None and str(calendar).lower() not in ("noleap", "365_day"):
        raise NotImplementedError(f"Only the 365-day/noleap calendar is supported, got {calendar!r}")
    year, month, day, doy = decode_dates(np.asarray(time_values))
    keep = np.nonzero((year >= years[0]) & (year <= years[1]))[0]
    keys = year[keep].astype(np.int64) * 10000 + month[keep].astype(np.int64) * 100 + day[keep]
    _, first = np.unique(keys, return_index=True)  # sorted by date key, first occurrence
    pos = keep[first]
    expected = (years[1] - years[0] + 1) * NOLEAP_DAYS
    if len(pos) != expected:
        raise ValueError(
            f"Found {len(pos)} unique days for years {years}, expected {expected} (noleap). "
            "The source store does not cover the requested period completely."
        )
    coords = {"year": year[pos], "month": month[pos], "day": day[pos], "doy": doy[pos]}
    return pos, coords


def match_days(time_values: np.ndarray, ref: dict[str, np.ndarray]) -> np.ndarray:
    """Positions in another variable's time axis matching the reference dates exactly."""
    year, month, day, _ = decode_dates(np.asarray(time_values))
    keys = year.astype(np.int64) * 10000 + month.astype(np.int64) * 100 + day
    first: dict[int, int] = {}
    for i, k in enumerate(keys.tolist()):
        first.setdefault(k, i)
    ref_keys = (ref["year"].astype(np.int64) * 10000 + ref["month"].astype(np.int64) * 100 + ref["day"]).tolist()
    missing = [k for k in ref_keys if k not in first]
    if missing:
        raise ValueError(f"{len(missing)} reference days missing in a source variable (first: {missing[0]})")
    return np.asarray([first[k] for k in ref_keys], dtype=np.int64)


def band_slice(lat: np.ndarray, lat_band: float) -> slice:
    idx = np.nonzero(np.abs(np.asarray(lat, dtype=float)) <= lat_band + 1e-6)[0]
    if len(idx) == 0 or not np.all(np.diff(idx) == 1):
        raise ValueError("Latitude band is empty or not contiguous")
    return slice(int(idx[0]), int(idx[-1]) + 1)


def linear_weights(src: np.ndarray, dst: np.ndarray, period: float | None = None) -> np.ndarray:
    """Dense (len(dst), len(src)) linear-interpolation matrix on a 1-D grid (optionally periodic).

    ``src`` must be sorted ascending.  Non-periodic targets outside ``src`` raise.
    """
    src, dst = np.asarray(src, dtype=np.float64), np.asarray(dst, dtype=np.float64)
    W = np.zeros((len(dst), len(src)))
    if period is not None:
        ext = np.concatenate([src, [src[0] + period]])
        for i, x in enumerate(np.mod(dst - src[0], period) + src[0]):
            j = min(int(np.searchsorted(ext, x, side="right")) - 1, len(src) - 1)
            t = (x - ext[j]) / (ext[j + 1] - ext[j])
            W[i, j] += 1.0 - t
            W[i, (j + 1) % len(src)] += t
        return W
    if dst.min() < src[0] - 1e-9 or dst.max() > src[-1] + 1e-9:
        raise ValueError("Target grid extends beyond the source grid; widen the source band")
    for i, x in enumerate(dst):
        j = min(max(int(np.searchsorted(src, x, side="right")) - 1, 0), len(src) - 2)
        t = (x - src[j]) / (src[j + 1] - src[j])
        W[i, j], W[i, j + 1] = 1.0 - t, t
    return W


def regrid_bilinear(values: np.ndarray, w_lat: np.ndarray, w_lon: np.ndarray, min_weight: float = 0.25) -> np.ndarray:
    """Separable bilinear regridding of (T, H, W) fields; missing values are skipped (weights renormalised)."""
    valid = np.isfinite(values)
    num = np.einsum("ah,thw,bw->tab", w_lat, np.where(valid, values, 0.0), w_lon, optimize=True)
    den = np.einsum("ah,thw,bw->tab", w_lat, valid.astype(np.float64), w_lon, optimize=True)
    out = np.full(num.shape, np.nan)
    ok = den >= min_weight
    out[ok] = num[ok] / den[ok]
    return out


def regular_grid(res: float, lat_band: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres of the global ``res``-degree grid (ClimaX / WeatherBench convention) within the band."""
    n_lat = int(round(180.0 / res))
    lat = -90.0 + res / 2.0 + res * np.arange(n_lat)
    lat = lat[np.abs(lat) <= lat_band + 1e-9]
    lon = res * np.arange(int(round(360.0 / res)))
    return lat, lon


def level_indices(plev: np.ndarray, levels_pa: list[float]) -> list[int]:
    plev = np.asarray(plev, dtype=float)
    factor = 100.0 if np.nanmax(plev) < 2000 else 1.0  # hPa coordinates -> Pa
    out = []
    for level in levels_pa:
        hits = np.nonzero(np.isclose(plev * factor, level))[0]
        if len(hits) == 0:
            raise ValueError(f"Pressure level {level} Pa not found in {plev.tolist()}")
        out.append(int(hits[0]))
    return out


def estimate_bytes(n_days: int, n_lat: int, n_lon: int, variables: list[VarSpec]) -> int:
    total = 0
    for spec in variables:
        itemsize = np.dtype(spec.dtype).itemsize
        total += n_days * n_lat * n_lon * itemsize * len(spec.output_names())
    return total


def _block_bounds(n_days: int, block_days: int) -> list[tuple[int, int]]:
    return [(s, min(s + block_days, n_days)) for s in range(0, n_days, block_days)]


def _as_index(pos: np.ndarray):
    if len(pos) and np.all(np.diff(pos) == 1):
        return slice(int(pos[0]), int(pos[-1]) + 1)
    return pos


# --------------------------------------------------------------------------------------------
# Extraction
# --------------------------------------------------------------------------------------------
class _Progress:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.lock = threading.Lock()
        self.data = load_json(path) if path.exists() else {"done": {}}

    def is_done(self, var: str, block: int) -> bool:
        return block in self.data["done"].get(var, [])

    def mark(self, var: str, block: int) -> None:
        with self.lock:
            blocks = self.data["done"].setdefault(var, [])
            if block not in blocks:
                blocks.append(block)
                blocks.sort()
            save_json(self.data, self.path)


def build_plan(store: StoreSpec, variables: list[VarSpec], catalog, lat_band: float,
               source_id: str = "CESM2", grid_label: str = "gn", protocol: str = "auto",
               opener: Callable = open_zstore) -> ExtractionPlan:
    """Resolve zstores, check coverage/levels of every variable (metadata only)."""
    wanted = [v for v in variables if store.variables is None or v.name in store.variables]
    zstores, notes = {}, []
    ref_coords, lat, lon, n_days = None, None, None, None
    for spec in wanted:
        zs = find_zstore(catalog, store.experiment_id, store.member_id, spec.table, spec.source, grid_label)
        zstores[spec.name] = zs
        ds = opener(zs, protocol)
        cal = ds["time"].attrs.get("calendar") or ds["time"].encoding.get("calendar")
        if ref_coords is None:
            _, ref_coords = select_days(ds["time"].values, store.years, cal)
            n_days = len(ref_coords["year"])
            sl = band_slice(ds["lat"].values, lat_band)
            lat, lon = np.asarray(ds["lat"].values[sl]), np.asarray(ds["lon"].values)
        else:
            match_days(ds["time"].values, ref_coords)
        if spec.levels_pa:
            level_indices(ds["plev"].values, spec.levels_pa)
    est = estimate_bytes(n_days, len(lat), len(lon), wanted)
    return ExtractionPlan(store, wanted, zstores, n_days, lat, lon, est, notes)


def extract_store(store: StoreSpec, variables: list[VarSpec], out_root: str | Path, catalog,
                  lat_band: float = 30.0, block_days: int = NOLEAP_DAYS, n_workers: int = 4,
                  grid_label: str = "gn", protocol: str = "auto", opener: Callable = open_zstore,
                  logger=None, regrid: dict | None = None) -> Path:
    """Extract one band store (resumable).  Returns the store directory.

    ``regrid = {"res": 1.40625}`` interpolates (bilinearly, skipping missing values) every field onto
    the cell centres of the global ``res``-degree grid within ``lat_band`` while streaming; only the
    regridded fields are written.
    """
    logger = logger or get_logger()
    out_dir = ensure_dir(Path(out_root) / store.name)
    wanted = [v for v in variables if store.variables is None or v.name in store.variables]
    if not wanted:
        raise ValueError(f"No variables selected for store {store.name}")

    zstores = {spec.name: find_zstore(catalog, store.experiment_id, store.member_id, spec.table,
                                      spec.source, grid_label) for spec in wanted}

    # Reference dates + grid from the first variable
    first = opener(zstores[wanted[0].name], protocol)
    calendar = first["time"].attrs.get("calendar") or first["time"].encoding.get("calendar")
    _, ref = select_days(first["time"].values, store.years, calendar)
    n_days = len(ref["year"])
    w_lat = w_lon = None
    if regrid:
        res = float(regrid["res"])
        lat_sl = band_slice(first["lat"].values, lat_band + 2.0 * res)  # source margin for the interpolation
        src_lat = np.asarray(first["lat"].values[lat_sl], dtype=np.float64)
        src_lon = np.asarray(first["lon"].values, dtype=np.float64)
        lat, lon = regular_grid(res, lat_band)
        w_lat = linear_weights(src_lat, lat)
        w_lon = linear_weights(src_lon, lon, period=360.0)
    else:
        lat_sl = band_slice(first["lat"].values, lat_band)
        lat = np.asarray(first["lat"].values[lat_sl], dtype=np.float64)
        lon = np.asarray(first["lon"].values, dtype=np.float64)

    coords_path = out_dir / "coords.npz"
    if coords_path.exists():
        old = np.load(coords_path)
        if len(old["year"]) != n_days or not np.allclose(old["lat"], lat) or not np.allclose(old["lon"], lon):
            raise RuntimeError(f"{coords_path} exists but is inconsistent with the requested extraction")
    else:
        np.savez(coords_path, lat=lat, lon=lon, **ref)

    meta_path = out_dir / "meta.json"
    meta = load_json(meta_path) if meta_path.exists() else {}
    meta.update({
        "kind": "cesm2_band_store",
        "store": store.__dict__ | {"years": list(store.years)},
        "lat_band": lat_band,
        "regrid": dict(regrid) if regrid else None,
        "shape": [n_days, len(lat), len(lon)],
        "calendar": "noleap",
    })
    var_meta = meta.setdefault("variables", {})
    for spec in wanted:
        for out_name, off in zip(spec.output_names(), spec.offsets()):
            var_meta[out_name] = {"source": spec.source, "table": spec.table, "zstore": zstores[spec.name],
                                  "units": spec.units, "scale": spec.scale, "store_offset": off,
                                  "dtype": spec.dtype}
    save_json(meta, meta_path)

    # Pre-allocate (or reopen) one memory-mapped .npy per output variable
    arrays: dict[str, np.memmap] = {}
    for spec in wanted:
        for out_name in spec.output_names():
            path = out_dir / f"{out_name}.npy"
            shape = (n_days, len(lat), len(lon))
            if path.exists():
                arr = np.load(path, mmap_mode="r+")
                if arr.shape != shape or arr.dtype != np.dtype(spec.dtype):
                    raise RuntimeError(f"{path} exists with shape {arr.shape}/{arr.dtype}, expected {shape}/{spec.dtype}")
            else:
                arr = np.lib.format.open_memmap(path, mode="w+", dtype=np.dtype(spec.dtype), shape=shape)
            arrays[out_name] = arr

    progress = _Progress(out_dir / "progress.json")
    blocks = _block_bounds(n_days, block_days)
    tasks = [(spec, b) for spec in wanted for b in range(len(blocks)) if not progress.is_done(spec.name, b)]
    logger.info("[%s] %d days, band %s lat x %d lon, %d variables, %d/%d blocks to do",
                store.name, n_days, len(lat), len(lon), len(wanted), len(tasks), len(wanted) * len(blocks))

    local = threading.local()

    def get_ds(name: str):
        cache = getattr(local, "cache", None)
        if cache is None:
            cache = local.cache = {}
        if name not in cache:
            cache[name] = opener(zstores[name], protocol)
        return cache[name]

    day_positions: dict[str, np.ndarray] = {}
    for spec in wanted:
        ds = first if spec.name == wanted[0].name else opener(zstores[spec.name], protocol)
        day_positions[spec.name] = match_days(ds["time"].values, ref)

    def run_task(spec: VarSpec, b: int) -> tuple[str, int, float]:
        t0 = time.time()
        b0, b1 = blocks[b]
        ds = get_ds(spec.name)
        da = ds[spec.source]
        pos = day_positions[spec.name][b0:b1]
        if spec.levels_pa:
            lev = level_indices(ds["plev"].values, spec.levels_pa)
            sub = da.isel(time=_as_index(pos), lat=lat_sl, plev=lev).transpose("time", "plev", "lat", "lon")
            values = np.asarray(sub.values, dtype=np.float64)
            stacks = [values[:, i] for i in range(values.shape[1])]
        else:
            sub = da.isel(time=_as_index(pos), lat=lat_sl).transpose("time", "lat", "lon")
            stacks = [np.asarray(sub.values, dtype=np.float64)]
        if w_lat is not None:
            stacks = [regrid_bilinear(v, w_lat, w_lon) for v in stacks]
        for out_name, off, vals in zip(spec.output_names(), spec.offsets(), stacks):
            vals = vals * spec.scale - off
            cast = vals.astype(np.dtype(spec.dtype))
            bad = np.isfinite(vals) & ~np.isfinite(cast)
            if bad.any():
                raise OverflowError(f"{out_name}: {int(bad.sum())} values overflow {spec.dtype}; check units/scale")
            arrays[out_name][b0:b1] = cast
            arrays[out_name].flush()
        progress.mark(spec.name, b)
        return spec.name, b, time.time() - t0

    done = 0
    with ThreadPoolExecutor(max_workers=max(1, n_workers)) as pool:
        futures = [pool.submit(run_task, spec, b) for spec, b in tasks]
        for fut in as_completed(futures):
            name, b, dt = fut.result()
            done += 1
            logger.info("[%s] %s block %d done in %.1fs (%d/%d)", store.name, name, b, dt, done, len(tasks))

    # Lightweight summary (every 30th day), in units (offset added back)
    summary = {}
    for out_name, arr in arrays.items():
        sample = np.asarray(arr[::30], dtype=np.float64) + float(var_meta[out_name]["store_offset"])
        finite = np.isfinite(sample)
        summary[out_name] = {
            "nan_fraction_sampled": float(1 - finite.mean()),
            "min": float(np.nanmin(sample)) if finite.any() else None,
            "max": float(np.nanmax(sample)) if finite.any() else None,
            "mean": float(np.nanmean(sample)) if finite.any() else None,
        }
    meta = load_json(meta_path)
    all_done = all(progress.is_done(spec.name, b) for spec in wanted for b in range(len(blocks)))
    meta["summary"] = summary
    meta["complete"] = bool(all_done)
    save_json(meta, meta_path)
    logger.info("[%s] finished (complete=%s). Size on disk: %s", store.name, all_done,
                format_bytes(sum(a.nbytes for a in arrays.values())))
    return out_dir


def specs_from_config(cfg: dict) -> tuple[list[VarSpec], list[StoreSpec]]:
    ex = cfg["extraction"]
    variables = [VarSpec.from_dict(v) for v in ex["variables"]]
    variables += [VarSpec.from_dict(v) for v in ex.get("optional_variables", []) if v.get("enabled", False)]
    stores = [StoreSpec.from_dict(s) for s in ex["stores"]]
    return variables, stores


def run_from_config(cfg: dict, store_names: list[str] | None = None, dry_run: bool = False,
                    n_workers: int | None = None, logger=None) -> list:
    """Entry point used by ``scripts/extract_cesm2.py``."""
    logger = logger or get_logger()
    ex = cfg["extraction"]
    variables, stores = specs_from_config(cfg)
    if store_names:
        unknown = set(store_names) - {s.name for s in stores}
        if unknown:
            raise ValueError(f"Unknown store(s) {sorted(unknown)}; available: {[s.name for s in stores]}")
        stores = [s for s in stores if s.name in store_names]
    cache = None if dry_run and not Path(ex["catalog_cache"]).exists() else ex["catalog_cache"]
    catalog = load_catalog(ex.get("source_id", "CESM2"), cache_path=cache)
    results = []
    total = 0
    for store in stores:
        if dry_run:
            plan = build_plan(store, variables, catalog, float(ex["lat_band"]), ex.get("source_id", "CESM2"),
                              ex.get("grid_label", "gn"), ex.get("protocol", "auto"))
            if ex.get("regrid"):  # size of the regridded output, not of the native band
                plan.lat, plan.lon = regular_grid(float(ex["regrid"]["res"]), float(ex["lat_band"]))
                plan.estimated_bytes = estimate_bytes(plan.n_days, len(plan.lat), len(plan.lon), plan.variables)
            total += plan.estimated_bytes
            logger.info("[dry-run] %-16s %s %s %s-%s: %d days, %d variables, ~%s on disk",
                        store.name, store.experiment_id, store.member_id, *store.years, plan.n_days,
                        len(plan.variables), format_bytes(plan.estimated_bytes))
            results.append(plan)
        else:
            results.append(extract_store(store, variables, ex["out_dir"], catalog, float(ex["lat_band"]),
                                         int(ex.get("block_days", NOLEAP_DAYS)),
                                         int(n_workers or ex.get("n_workers", 4)),
                                         ex.get("grid_label", "gn"), ex.get("protocol", "auto"), logger=logger,
                                         regrid=ex.get("regrid")))
    if dry_run:
        logger.info("[dry-run] total estimated size: %s (nothing was downloaded or written)", format_bytes(total))
    return results
