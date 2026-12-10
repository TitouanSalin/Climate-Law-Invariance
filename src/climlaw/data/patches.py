"""Patch definitions and vectorised gathering.

CESM2: non-overlapping ~1000 km x 1000 km tiles (10 x 7 grid points on the 0.94 x 1.25 degree
grid) over the |lat| <= 30 band, exactly as in the Columbia pipeline: 6 x 41 = 246 patches,
patch ids in row-major (latitude-major) order.  In the regional-window protocol the target stays on
these tiles and the inputs are a larger square window of another grid centred on each tile
(:func:`window_grid`).

Lorenz-96: periodic windows of ``width`` consecutive sites on a 1 x K "grid".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PatchGrid:
    rows: np.ndarray            # (P, ph) row indices into the band
    cols: np.ndarray            # (P, pw) column indices
    lat: np.ndarray | None = None  # (P, ph) latitudes of the rows (CESM2 only)
    lon: np.ndarray | None = None  # (P, pw) longitudes of the columns (CESM2 only)

    @property
    def n_patches(self) -> int:
        return int(self.rows.shape[0])

    @property
    def shape(self) -> tuple[int, int]:
        return int(self.rows.shape[1]), int(self.cols.shape[1])

    def catalog(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "patch_id": np.arange(self.n_patches),
            "row_start": self.rows[:, 0], "row_stop": self.rows[:, -1],
            "col_start": self.cols[:, 0], "col_stop": self.cols[:, -1],
        })
        if self.lat is not None:
            df["lat_center"] = self.lat.mean(axis=1)
            df["lon_center"] = self.lon.mean(axis=1)
        return df


def tile_patches(n_rows: int, n_cols: int, ph: int, pw: int, lat: np.ndarray | None = None,
                 lon: np.ndarray | None = None) -> PatchGrid:
    """Non-overlapping tiling, identical to ``make_patch_slices`` of the Columbia code."""
    row_starts = list(range(0, n_rows - ph + 1, ph))
    col_starts = list(range(0, n_cols - pw + 1, pw))
    rows = np.array([np.arange(r, r + ph) for r in row_starts for _ in col_starts], dtype=np.int64)
    cols = np.array([np.arange(c, c + pw) for _ in row_starts for c in col_starts], dtype=np.int64)
    plat = np.asarray(lat)[rows] if lat is not None else None
    plon = np.asarray(lon)[cols] if lon is not None else None
    return PatchGrid(rows, cols, plat, plon)


def window_grid(target: PatchGrid, lat: np.ndarray, lon: np.ndarray, size: int) -> PatchGrid:
    """Square input windows of ``size`` x ``size`` cells of another (regular) grid, centred on every
    target patch (regional-window protocol: same physical window for every model).  Longitudes wrap;
    the window must fit inside the latitude band of the input grid."""
    if target.lat is None or target.lon is None:
        raise ValueError("window_grid needs the latitudes/longitudes of the target patches")
    lat, lon = np.asarray(lat, dtype=np.float64), np.asarray(lon, dtype=np.float64)
    rows, cols = [], []
    for p in range(target.n_patches):
        clat = float(np.mean(target.lat[p]))
        ang = np.deg2rad(np.asarray(target.lon[p], dtype=np.float64))
        clon = float(np.rad2deg(np.arctan2(np.sin(ang).mean(), np.cos(ang).mean())) % 360.0)
        i0 = int(np.argmin(np.abs(lat - clat)))
        j0 = int(np.argmin(np.abs((lon - clon + 180.0) % 360.0 - 180.0)))
        r = i0 - size // 2 + np.arange(size)
        if r[0] < 0 or r[-1] >= len(lat):
            raise ValueError(f"Window of patch {p} (lat {clat:.1f}) leaves the input band; extract a wider band")
        rows.append(r)
        cols.append((j0 - size // 2 + np.arange(size)) % len(lon))
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    return PatchGrid(rows, cols, lat[rows], lon[cols])


def window_patches(n_sites: int, width: int) -> PatchGrid:
    """One periodic window of ``width`` sites starting at every site (Lorenz-96)."""
    starts = np.arange(n_sites)
    cols = (starts[:, None] + np.arange(width)[None, :]) % n_sites
    rows = np.zeros((n_sites, 1), dtype=np.int64)
    return PatchGrid(rows, cols.astype(np.int64))


def select_patches(grid: PatchGrid, spec: dict | list | None) -> np.ndarray:
    """Patch ids for the per-patch (SINDy) analyses.

    ``spec`` may be an explicit list, ``{"ids": [...]}``, or
    ``{"strategy": "stratified", "per_row": 5}`` (evenly spaced patches in every tile row) or
    ``{"strategy": "every", "step": k}``.  ``None`` means all patches.
    """
    if spec is None:
        return np.arange(grid.n_patches)
    if isinstance(spec, (list, tuple, np.ndarray)):
        return np.asarray(spec, dtype=np.int64)
    if "ids" in spec:
        return np.asarray(spec["ids"], dtype=np.int64)
    strategy = spec.get("strategy", "stratified")
    if strategy == "every":
        return np.arange(0, grid.n_patches, int(spec.get("step", 1)))
    if strategy == "stratified":
        starts = grid.rows[:, 0]
        ids = []
        for r in np.unique(starts):
            members = np.nonzero(starts == r)[0]
            k = min(int(spec.get("per_row", 5)), len(members))
            pick = np.round(np.linspace(0, len(members) - 1, k)).astype(int)
            ids.extend(members[pick].tolist())
        return np.asarray(sorted(set(ids)), dtype=np.int64)
    raise ValueError(f"Unknown patch selection strategy {strategy!r}")


def gather_inputs(arr, t_idx, p_idx, grid: PatchGrid):
    """``arr`` (T, C, H, W) -> (B, C, ph, pw) for pairs (t_idx[b], p_idx[b])."""
    rows = grid.rows[p_idx]  # (B, ph)
    cols = grid.cols[p_idx]  # (B, pw)
    c = np.arange(arr.shape[1])
    return arr[np.asarray(t_idx)[:, None, None, None], c[None, :, None, None],
               rows[:, None, :, None], cols[:, None, None, :]]


def gather_target(arr, t_idx, p_idx, grid: PatchGrid):
    """``arr`` (T, H, W) -> (B, ph * pw)."""
    rows = grid.rows[p_idx]
    cols = grid.cols[p_idx]
    out = arr[np.asarray(t_idx)[:, None, None], rows[:, :, None], cols[:, None, :]]
    return out.reshape(out.shape[0], -1)
