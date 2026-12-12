"""Regional-window protocol on synthetic stores: window grid, two-grid dataset, latent normalisation,
output bounds, simple MLP baseline, PCA-compressed baselines and the new D2/D3 diagnostics."""

import json

import numpy as np
import pandas as pd
import torch

from climlaw.analysis.diagnostics import run_all
from climlaw.analysis.extraction import extract_baseline, extract_run
from climlaw.data.dataset import PatchDataset
from climlaw.data.patches import tile_patches, window_grid
from climlaw.models import build_model
from climlaw.models.common import HistFrameNorm
from climlaw.training import train_run
from climlaw.utils import get_device
from helpers import build_synthetic_cesm2_window, cesm2_window_dataset_cfg, diag_cfg, model_cfg, train_cfg


def test_window_grid_centred_and_wrapping():
    lat_t, lon_t = np.linspace(-29.7, 29.7, 20), np.arange(21) * 1.25
    target = tile_patches(20, 21, 10, 7, lat_t, lon_t)
    lat, lon = np.linspace(-44.0, 44.0, 23), np.arange(0.0, 360.0, 5.0)
    g = window_grid(target, lat, lon, 6)
    assert g.rows.shape == (target.n_patches, 6) and g.cols.shape == (target.n_patches, 6)
    for p in range(target.n_patches):  # the window is centred (to one input cell) on the target tile
        assert abs(g.lat[p].mean() - target.lat[p].mean()) <= 4.0
    assert (g.cols[0] == np.array([70, 71, 0, 1, 2, 3])).all()  # tile at lon ~3.75: wraps around 0
    try:
        window_grid(target, lat, lon, 30)
        raise AssertionError("expected an error: window larger than the input band")
    except ValueError:
        pass


def test_hist_frame_norm_standardises_hist_rows_only():
    torch.manual_seed(0)
    norm = HistFrameNorm(3).train()
    hist, warm = torch.randn(512, 3) * 50 + 10, torch.randn(512, 3) * 50 + 200
    out = norm(torch.cat([hist, warm]), n_ref=512)
    assert torch.allclose(out[:512].mean(0), torch.zeros(3), atol=1e-4)
    assert torch.allclose(out[:512].std(0, unbiased=False), torch.ones(3), atol=1e-3)
    assert out[512:].mean() > 2.0  # the warm climate keeps its shift
    norm.eval()
    assert torch.allclose(norm(hist[:4]), (hist[:4] - norm.running_mean) / norm._denominator(norm.running_var))
    # exact scale invariance in training mode, even for a nearly collapsed raw latent (no shrinkage shortcut)
    norm.train()
    z = torch.cat([hist, warm])
    assert torch.allclose(norm(z, n_ref=512), norm(z * 1e-6, n_ref=512), atol=1e-4)


def test_window_pipeline_end_to_end(tmp_path):
    store_dir, in_dir = build_synthetic_cesm2_window(tmp_path)
    ds = cesm2_window_dataset_cfg(store_dir, in_dir, window=6)
    data = PatchDataset(ds, periods=["hist"])
    assert data.spatial_shape == (6, 6) and data.n_out == 70 and data.n_patches == 6
    b = data.make_batch("hist", np.array([0, 1]), np.array([0, 5]), with_next=True)
    assert b["x"].shape == (2, 13, 6, 6) and b["y"].shape == (2, 70) and b["x_next"].shape == (2, 13, 6, 6)
    lo, hi = data.target_bounds()
    assert np.isclose(lo, data.normalizer.transform("pr", np.array([0.0]))[0]) and hi > lo

    root = tmp_path / "work"
    def cfg(name, mc, **train):
        return {"paths": {"runs": str(root / "runs"), "results": str(root / "results")}, "experiment": "cesm2w",
                "name": name, "dataset": ds, "model": mc, "train": train_cfg(**train)}
    norm = {"latent_norm": "hist", "cnn_downsample": 2}
    models = {
        "noalign": model_cfg("cnn2d") | norm,
        "swd": model_cfg("cnn2d", method="swd", lam_align=0.3) | norm,
        "sindy": model_cfg("cnn2d", dynamics=True, dyn_dims=3) | norm,
        "mlp": {"kind": "mlp_baseline", "predictor": {"hidden_dim": 16, "n_hidden": 2}},
    }
    device = get_device("cpu")
    for name, mc in models.items():
        assert train_run(cfg(name, mc), seed=0, device=device)["epochs_run"] >= 1
    rand = cfg("random_encoder", model_cfg("cnn2d") | norm, max_epochs=0)
    assert train_run(rand, seed=0, device=device)["untrained"] is True

    # predictions respect the physical bounds; the latent of a normalised model is ~standard on hist
    model = build_model(cfg("noalign", models["noalign"]), data)
    ck = torch.load(root / "runs" / "cesm2w" / "noalign" / "seed0" / "best.pt", weights_only=False)
    model.load_checkpoint_state(ck["model"])
    model.eval()
    x = torch.from_numpy(data.make_batch("hist", np.arange(64), np.zeros(64, int))["x"])
    with torch.no_grad():
        assert float(model.predict(x).max()) <= hi + 1e-5 and float(model.predict(x).min()) >= lo - 1e-5
        model.set_output_bounds(None, None)

    dcfg = diag_cfg(root, "cesm2w", list(models) + ["random_encoder"], ["hist", "early", "late", "twin"],
                    ["raw", "physics"], "log1p", "tas", controls=True)
    dcfg["baseline_pca"], dcfg["baseline_pca_samples"] = 8, 300
    dcfg["d2"] |= {"support": True, "anomaly": True, "jacobian_states": 20}
    dcfg["d3"] |= {"quantiles": [0.5, 0.9, 0.99]}
    for name in dcfg["models"]:
        extract_run(root / "runs" / "cesm2w" / name / "seed0", dcfg, device)
    for kind in ("raw", "physics"):
        out = extract_baseline(kind, ds, dcfg, root / "results" / "cesm2w" / "baselines" / kind)
        info = json.loads((out / "info.json").read_text())
        assert info["pca"]["dim"] == 8 and info["pca"]["input_dim"] > 8
        z = np.load(out / "latents_sindy.npz")
        assert z["hist"].shape[-1] == 8
    res = run_all(dcfg, "smoke")
    d2 = pd.read_csv(res / "d2_patches.csv")
    assert {"anom_transfer_ratio_late", "support_frac_late", "jac_dist_norm_late"} <= set(d2.columns)
    assert set(pd.read_csv(res / "d3.csv")["name"]) == {"noalign", "swd", "sindy", "mlp"}



def test_on_device_batches_match_numpy(tmp_path):
    store_dir, in_dir = build_synthetic_cesm2_window(tmp_path)
    ds = cesm2_window_dataset_cfg(store_dir, in_dir, window=6)
    a = PatchDataset(ds, periods=["hist"])
    b = PatchDataset(ds, normalizer=a.normalizer, periods=["hist"])
    b.set_storage_device(torch.device("cpu"))
    t, p = np.array([0, 5, 9]), np.array([0, 2, 5])
    ba, bb = a.make_batch("hist", t, p, with_next=True), b.make_batch("hist", t, p, with_next=True)
    for k in ("x", "y", "x_next", "y_next"):
        assert isinstance(bb[k], torch.Tensor)
        assert np.allclose(ba[k], bb[k].numpy())
