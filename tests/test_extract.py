"""Extraction logic on an in-memory fake cloud store (no network)."""

import cftime
import numpy as np
import pandas as pd
import xarray as xr

from climlaw.data.extract import StoreSpec, VarSpec, extract_store, select_days
from climlaw.data.store import BandStore


def fake_dataset(var: str, years=(2000, 2001), with_levels=False, duplicate=True):
    times = [cftime.DatetimeNoLeap(y, 1, 1, 12) + pd.Timedelta(days=d)
             for y in range(years[0], years[1] + 1) for d in range(365)]
    times = [cftime.DatetimeNoLeap(t.year, t.month, t.day, 12) for t in times]
    if duplicate:
        times = times[:10] + [times[9]] + times[10:]
    lat = np.linspace(-89.5, 89.5, 60)
    lon = np.arange(0, 360, 10.0)
    rng = np.random.default_rng(0)
    if with_levels:
        plev = np.array([100000, 85000, 70000, 50000], dtype=float)
        data = rng.standard_normal((len(times), len(plev), len(lat), len(lon))) + 1500
        da = xr.DataArray(data, dims=("time", "plev", "lat", "lon"),
                          coords={"time": times, "plev": plev, "lat": lat, "lon": lon})
    else:
        data = rng.standard_normal((len(times), len(lat), len(lon))) * 1e-5 + 3e-5
        da = xr.DataArray(data, dims=("time", "lat", "lon"), coords={"time": times, "lat": lat, "lon": lon})
    return xr.Dataset({var: da})


def test_select_days_drops_duplicates():
    ds = fake_dataset("pr")
    pos, coords = select_days(ds["time"].values, (2000, 2001), "noleap")
    assert len(pos) == 730 and coords["doy"][0] == 1 and coords["year"][-1] == 2001


def test_extract_store_scales_offsets_and_resumes(tmp_path):
    datasets = {"zs_pr": fake_dataset("pr"), "zs_zg": fake_dataset("zg", with_levels=True)}
    catalog = pd.DataFrame([
        {"experiment_id": "historical", "member_id": "r4i1p1f1", "table_id": "day", "variable_id": v,
         "grid_label": "gn", "zstore": f"zs_{v}", "version": 1} for v in ("pr", "zg")])
    opener = lambda zs, protocol="auto": datasets[zs]  # noqa: E731
    specs = [VarSpec.from_dict({"name": "pr", "source": "pr", "scale": 86400.0}),
             VarSpec.from_dict({"name": "zg", "source": "zg", "levels_pa": [85000, 50000],
                                "store_offset": [1500.0, 1500.0]})]
    store = StoreSpec("historical", "historical", "r4i1p1f1", (2000, 2001))
    out = extract_store(store, specs, tmp_path, catalog, lat_band=30.0, block_days=200, n_workers=2, opener=opener)
    bs = BandStore(out)
    assert bs.shape[0] == 730 and np.all(np.abs(bs.lat) <= 30)
    pr = bs.read("pr", np.arange(5))
    assert 0.5 < float(np.mean(pr)) < 5  # mm/day after scaling
    zg = bs.read("zg850", np.arange(5))
    assert abs(float(zg.mean()) - 1500) < 1.0  # offset added back
    assert bs.meta["complete"] is True
    before = (out / "pr.npy").stat().st_mtime_ns
    extract_store(store, specs, tmp_path, catalog, lat_band=30.0, block_days=200, n_workers=2, opener=opener)
    assert (out / "pr.npy").stat().st_mtime_ns == before  # nothing re-done, nothing rewritten
