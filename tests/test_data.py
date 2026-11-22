import numpy as np
import pytest

from climlaw.data.dataset import PatchDataset
from climlaw.data.patches import gather_inputs, gather_target, select_patches, tile_patches, window_patches
from climlaw.data.store import BandStore, layer_temperature
from helpers import cesm2_dataset_cfg, l96_dataset_cfg


def test_tiling_matches_columbia_layout():
    grid = tile_patches(64, 288, 10, 7)
    assert grid.n_patches == 246 and grid.shape == (10, 7)
    assert grid.rows[0, 0] == 0 and grid.cols[1, 0] == 7 and grid.rows[41, 0] == 10


def test_gather_matches_naive():
    rng = np.random.default_rng(0)
    arr = rng.standard_normal((5, 3, 20, 21))
    grid = tile_patches(20, 21, 10, 7)
    t, p = np.array([0, 4, 2]), np.array([5, 0, 3])
    out = gather_inputs(arr, t, p, grid)
    for b in range(3):
        r, c = grid.rows[p[b]], grid.cols[p[b]]
        assert np.array_equal(out[b], arr[t[b]][:, r][:, :, c])
    y = gather_target(arr[:, 0], t, p, grid)
    assert y.shape == (3, 70)


def test_windows_are_periodic():
    grid = window_patches(6, 4)
    assert grid.cols[5].tolist() == [5, 0, 1, 2]
    assert select_patches(grid, {"strategy": "every", "step": 2}).tolist() == [0, 2, 4]


def test_store_offsets_and_derived(cesm2_root):
    store = BandStore(cesm2_root / "data" / "cesm2" / "historical")
    tl = store.read("tlayer850_500", np.arange(3))
    expected = layer_temperature(store.read("zg850", np.arange(3), np.float64), store.read("zg500", np.arange(3), np.float64))
    assert np.allclose(tl, expected, rtol=1e-5)
    assert store.has("rh_sfc") and not store.has("ta850")


def test_dataset_splits_and_batches(cesm2_root):
    data = PatchDataset(cesm2_dataset_cfg(cesm2_root / "data" / "cesm2"))
    assert data.n_patches == 6 and data.in_channels == 13 and data.n_out == 70
    tr, va, te = (data.positions("hist", s) for s in ("train", "val", "test"))
    assert len(tr) == 730 and len(va) == 365 and len(te) == 365 and tr.max() < va.min() < te.min()
    rng = np.random.default_rng(0)
    b = data.sample("hist", "train", 16, rng, pairs=True)
    assert b["x"].shape == (16, 13, 10, 7) and b["x_next"].shape == b["x"].shape and b["u"].shape == (16, 2)
    assert np.all(np.isin(b["t"] + 1, tr))
    hist_train_x = data.make_batch("hist", tr[:200], np.zeros(200, int))["x"]
    assert abs(float(hist_train_x.mean())) < 0.5  # normalised with hist/train statistics
    phys = data.physical_target(b["y"])
    assert np.all(phys >= -1e-3)


def test_l96_dataset(l96_root):
    data = PatchDataset(l96_dataset_cfg(l96_root / "data" / "l96"))
    assert data.n_patches == 12 and data.spatial_shape == (1, 4) and data.n_control == 0
    b = data.sample("early", "train", 8, np.random.default_rng(0), pairs=True)
    assert b["x"].shape == (8, 1, 1, 4) and b["u"].shape == (8, 0)


def test_missing_store_is_explicit(tmp_path):
    with pytest.raises(FileNotFoundError):
        BandStore(tmp_path / "nothing")


def test_missing_values_are_imputed(tmp_path):
    from helpers import write_synthetic_cesm2_store

    root = tmp_path / "data" / "cesm2"
    for name, years in (("historical", (2000, 2003)), ("ssp585_early", (2015, 2016)),
                        ("ssp585_late", (2071, 2072)), ("historical_r1", (2000, 2003))):
        write_synthetic_cesm2_store(root / name, years, seed=len(name))
    zg = np.load(root / "historical" / "zg850.npy")
    zg[:, 0:3, 0:4] = np.nan  # "below ground" points, as over high terrain at 850 hPa
    np.save(root / "historical" / "zg850.npy", zg)
    data = PatchDataset(cesm2_dataset_cfg(root))
    data.load("hist")
    assert data.missing_fraction["hist"]["tlayer850_500"] > 0
    b = data.sample("hist", "train", 64, np.random.default_rng(0))
    assert np.all(np.isfinite(b["x"]))
