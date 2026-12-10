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


def test_linear_weights_and_nan_aware_regrid():
    from climlaw.data.extract import linear_weights, regrid_bilinear, regular_grid

    lat, lon = regular_grid(1.40625, 45.0)
    assert len(lat) == 64 and len(lon) == 256 and np.isclose(lat[0], -44.296875) and np.isclose(lon[-1], 358.59375)
    src_lat, src_lon = np.linspace(-47.5, 47.5, 96), np.arange(0, 360, 1.25)
    w_lat, w_lon = linear_weights(src_lat, lat), linear_weights(src_lon, lon, period=360.0)
    assert np.allclose(w_lat.sum(1), 1) and np.allclose(w_lon.sum(1), 1)
    # a field linear in lat and periodic in lon is reproduced exactly
    f = (src_lat[:, None] * 2.0 + np.cos(np.deg2rad(src_lon))[None, :] * 0.0)[None]
    out = regrid_bilinear(f, w_lat, w_lon)
    assert np.allclose(out[0], lat[:, None] * 2.0)
    # wrap-around: lon 359.5 interpolates between 358.75 and 0
    w_wrap = linear_weights(src_lon, np.array([359.5]), period=360.0)
    assert np.isclose(w_wrap[0, -1], 0.4) and np.isclose(w_wrap[0, 0], 0.6)
    # missing values do not spread
    g = np.ones((1, 96, 288)); g[0, 40, 100] = np.nan
    out = regrid_bilinear(g, w_lat, w_lon)
    assert np.isfinite(out).all() and np.allclose(out, 1.0)
    try:
        linear_weights(np.linspace(-30, 30, 10), lat)
        raise AssertionError("expected an error for a too narrow source band")
    except ValueError:
        pass


def test_extract_store_regrids(tmp_path):
    datasets = {"zs_tas": fake_dataset("tas")}
    catalog = pd.DataFrame([{"experiment_id": "historical", "member_id": "r4i1p1f1", "table_id": "day",
                             "variable_id": "tas", "grid_label": "gn", "zstore": "zs_tas", "version": 1}])
    opener = lambda zs, protocol="auto": datasets[zs]  # noqa: E731
    specs = [VarSpec.from_dict({"name": "tas", "source": "tas", "scale": 1e5})]
    store = StoreSpec("historical", "historical", "r4i1p1f1", (2000, 2001))
    out = extract_store(store, specs, tmp_path, catalog, lat_band=20.0, block_days=400, n_workers=1, opener=opener,
                        regrid={"res": 5.0})
    bs = BandStore(out)
    assert bs.shape[1:] == (8, 72) and np.isclose(bs.lat[0], -17.5) and bs.meta["regrid"]["res"] == 5.0
    v = bs.read("tas", np.arange(3))
    assert np.isfinite(v).all() and 1.0 < float(v.mean()) < 5.0
