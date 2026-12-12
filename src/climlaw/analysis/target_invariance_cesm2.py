"""CESM2: is precipitation divided by the saturation specific humidity more climate-invariant than
precipitation itself?  (no training involved)

Beucler et al. (2024) make a target climate-invariant by dividing it by a physical scale computed
from the inputs.  For precipitation extremes the natural scale is the Clausius-Clapeyron one, the
saturation specific humidity ``q_sat(T)`` (~ +7 %/K).  If ``y* = pr / q_sat(T)`` keeps the same
distribution in every climate, a model can predict ``y*`` from an aligned (climate-invariant)
latent and multiply by ``q_sat(T)`` of the current climate: alignment no longer contradicts the
change of the precipitation distribution (pushforward ceiling).

Candidates, computed every day at every native grid cell of the target tiles:

* ``raw``        pr (mm/day);
* ``qsat_cell``  pr / q_sat(tas of the same cell and day)        (mm/day per g/kg);
* ``qsat_tile``  pr / q_sat(tile-mean tas of the same day)       (what a model reading the window knows).

``q_sat`` uses tas and a fixed 1013.25 hPa surface pressure (the native stores only keep pr and tas;
the pressure dependence is a few per cent and hardly changes with the climate).

Outputs:

* domain quantiles of every candidate and period, relative change vs hist (%), change per kelvin of
  domain-mean warming, the twin change (same climate, other member: a direct 30-year null) and the
  spread of 5-year-block quantiles over hist + twin rescaled to 30-year means (``noise30``);
* per-tile quantiles (q99, q99.9) and their relative change, summarised over tiles.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..data.patches import tile_patches
from ..data.store import BandStore

QUANTILES = (0.5, 0.9, 0.95, 0.99, 0.995, 0.999)
TILE_QUANTILES = (0.99, 0.999)
CANDIDATES = ("raw", "qsat_cell", "qsat_tile")


def qsat_gkg(T: np.ndarray, p_hpa: float = 1013.25) -> np.ndarray:
    """Saturation specific humidity (g/kg) over water, same Bolton formula as ``relative_humidity``."""
    es = 611.2 * np.exp(17.67 * (T - 273.15) / (T - 29.65))
    p = p_hpa * 100.0
    return 1000.0 * 0.622 * es / (p - 0.378 * es)


def domain_cells(store: BandStore, p_lat: int, p_lon: int) -> tuple[np.ndarray, np.ndarray, int]:
    """Flat indices of the tile cells, grouped tile by tile, and the tile of every cell."""
    _, H, W = store.shape
    grid = tile_patches(H, W, p_lat, p_lon, store.lat, store.lon)
    idx, tile = [], []
    for p in range(grid.n_patches):
        cells = (np.asarray(grid.rows[p])[:, None] * W + np.asarray(grid.cols[p])[None, :]).ravel()
        idx.append(cells)
        tile.append(np.full(len(cells), p))
    return np.concatenate(idx), np.concatenate(tile), grid.n_patches


def load_candidates(store: BandStore, years: tuple[int, int], cells: np.ndarray, tile: np.ndarray, n_tiles: int,
                    chunk: int = 365) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """(days, cells) arrays of every candidate, the year of every day and the tile-mean tas (days, tiles)."""
    t_all = store.years_index(*years)
    counts = np.bincount(tile, minlength=n_tiles)
    out = {c: np.empty((len(t_all), len(cells)), dtype=np.float32) for c in CANDIDATES}
    tile_T = np.empty((len(t_all), n_tiles), dtype=np.float32)
    for s in range(0, len(t_all), chunk):
        t = t_all[s:s + chunk]
        n = len(t)
        pr = store.read("pr", t).reshape(n, -1)[:, cells].astype(np.float64)
        tas = store.read("tas", t).reshape(n, -1)[:, cells].astype(np.float64)
        Tt = np.stack([np.bincount(tile, weights=row, minlength=n_tiles) for row in tas]) / counts
        tile_T[s:s + n] = Tt
        pr = np.clip(pr, 0.0, None)
        out["raw"][s:s + n] = pr
        out["qsat_cell"][s:s + n] = pr / qsat_gkg(tas)
        out["qsat_tile"][s:s + n] = pr / qsat_gkg(Tt[:, tile])
    return out, store.year[t_all], tile_T


def _q(x: np.ndarray, qs) -> np.ndarray:
    x = x.ravel()
    return np.quantile(x[np.isfinite(x)], qs)


def run(ds_cfg: dict, periods=("hist", "twin", "early", "late"), ref: str = "hist", block_years: int = 5,
        null_periods=("hist", "twin"), logger=None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    root = Path(ds_cfg["store_dir"])
    qs, tq = np.asarray(QUANTILES), np.asarray(TILE_QUANTILES)
    pc = ds_cfg["patch"]
    domain, tiles, blocks, warming = {}, {}, {c: [] for c in CANDIDATES}, {}
    cells = tile = n_tiles = None
    for period in periods:
        spec = ds_cfg["periods"][period]
        store = BandStore(root / spec["store"])
        if cells is None:
            cells, tile, n_tiles = domain_cells(store, int(pc["p_lat"]), int(pc["p_lon"]))
        years = (int(spec["years"][0]), int(spec["years"][1]))
        data, year, tile_T = load_candidates(store, years, cells, tile, n_tiles)
        warming[period] = float(tile_T.mean())
        for c, arr in data.items():
            domain[(period, c)] = _q(arr, qs)
            tiles[(period, c)] = np.stack([np.quantile(arr[:, tile == p], tq) for p in range(n_tiles)])
            if period in null_periods:
                for b0 in range(years[0], years[1] + 1, block_years):
                    sel = (year >= b0) & (year <= min(b0 + block_years - 1, years[1]))
                    blocks[c].append(_q(arr[sel], qs))
        if logger:
            logger.info("%s: %d days x %d cells, tile-mean tas %.2f K", period, len(year), len(cells), warming[period])
        del data
    n_blocks_per_period = max(1, len(blocks[CANDIDATES[0]]) // max(1, len(null_periods)))
    rows = []
    for c in CANDIDATES:
        Qref = domain[(ref, c)]
        sd_block = np.stack(blocks[c]).std(axis=0, ddof=1)
        noise30 = 100.0 * sd_block * np.sqrt(2.0 / n_blocks_per_period) / Qref  # sd of a 30-yr vs 30-yr difference (%)
        twin = 100.0 * (domain[("twin", c)] / Qref - 1.0) if "twin" in periods else np.full(len(qs), np.nan)
        for period in periods:
            if period == ref:
                continue
            change = 100.0 * (domain[(period, c)] / Qref - 1.0)
            dT = warming[period] - warming[ref]
            for i, q in enumerate(qs):
                rows.append({"candidate": c, "period": period, "quantile": q, "value_ref": Qref[i],
                             "value": domain[(period, c)][i], "change_pct": change[i],
                             "pct_per_K": change[i] / dT if abs(dT) > 0.1 else np.nan, "dT": dT,
                             "twin_change_pct": twin[i], "noise30_pct": noise30[i],
                             "informative": bool(abs(change[i]) > 2.0 * noise30[i])})
    tile_rows = []
    for c in CANDIDATES:
        for period in periods:
            if period == ref:
                continue
            ch = 100.0 * (tiles[(period, c)] / tiles[(ref, c)] - 1.0)
            for j, q in enumerate(tq):
                v = ch[:, j]
                tile_rows.append({"candidate": c, "period": period, "quantile": q, "median_change_pct": float(np.median(v)),
                                  "p25": float(np.percentile(v, 25)), "p75": float(np.percentile(v, 75)),
                                  "mean_abs_change_pct": float(np.mean(np.abs(v)))})
    return pd.DataFrame(rows), pd.DataFrame(tile_rows), {"warming_K": warming, "n_cells": int(len(cells)),
                                                          "n_tiles": int(n_tiles)}
