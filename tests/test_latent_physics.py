"""Latent-physics analyses (A1-A3) and seed statistics."""

import numpy as np
import pandas as pd
import pytest

from climlaw.analysis.latent_physics import (a1_where, a2_pairs, a3_invariance, analyse_latent_physics,
                                             extract_latent_physics, subspaces)
from climlaw.analysis.seed_stats import holm, permutation_test, seed_contrasts, seed_correlations
from climlaw.training.trainer import train_run
from climlaw.utils import get_device
from helpers import build_synthetic_cesm2_window, cesm2_window_dataset_cfg, diag_cfg, model_cfg, train_cfg


def _toy(n=4000, warming=3.0, seed=0):
    """Two climates; dim 0 encodes the anomaly of T (climate-relative), dim 1 its absolute value."""
    rng = np.random.default_rng(seed)
    samples, Z = {}, {}
    names = ["tas_c", "huss_c"]
    for period, shift in (("hist", 0.0), ("twin", 0.0), ("late", warming)):
        anom = rng.normal(size=n)
        T = 290.0 + shift + anom
        Z[period] = np.stack([anom, T - 290.0, rng.normal(size=n)], axis=1)
        samples[f"{period}_desc"] = np.stack([T, 0.5 * T + rng.normal(scale=0.1, size=n)], axis=1)
        samples[f"{period}_y"] = np.abs(rng.normal(size=(n, 4))) * np.exp(0.07 * (T[:, None] - 290.0))
        samples[f"{period}_fold"] = (np.arange(n) // 50 % 2).astype(np.int8)
        samples[f"{period}_patch"] = rng.integers(0, 5, n)
        samples[f"{period}_doy"] = rng.integers(1, 366, n)
        samples[f"{period}_lat"] = rng.normal(size=n)
    return samples, Z, names


def test_a1_a3_separate_relative_and_absolute_encodings():
    samples, Z, names = _toy()
    targets = {"tas_c": {p: samples[f"{p}_desc"][:, 0] for p in Z}}
    spaces = {"read": slice(0, 1), "free": slice(1, 2), "full": slice(0, 3)}
    clf, probes = a1_where(Z, samples, targets, spaces)
    clf, probes = pd.DataFrame(clf).set_index("space"), pd.DataFrame(probes).set_index("space")
    # the anomaly dim cannot tell the climates apart nor express the warming; the absolute dim can
    assert clf.loc["read", "clf_bacc_hist_late"] < 0.6 and clf.loc["free", "clf_bacc_hist_late"] > 0.9
    assert abs(probes.loc["read", "shift_capture"]) < 0.1 and probes.loc["free", "shift_capture"] > 0.9
    assert clf.loc["full", "clf_bacc_hist_twin"] < 0.6
    assert "free" not in {r["space"] for r in a3_invariance(Z, samples, targets, spaces, others=("late",))}
    # (anomaly and absolute dims are collinear in hist: a hist-only probe would split its weight between
    # them, so A3 is checked on separate spaces)
    spaces = {"read": slice(0, 1), "full": slice(1, 3)}
    a3 = pd.DataFrame(a3_invariance(Z, samples, targets, spaces, others=("late", "twin"))).set_index("space")
    assert a3.loc["read", "r2_transfer_late"] < 0  # hist probe of an anomaly-only latent misses the warming
    assert a3.loc["read", "r2_anom_transfer_late"] > 0.9  # ... but reads the anomalies correctly
    assert a3.loc["full", "shift_capture_late"] > 0.9


def test_a2_kept_fraction_and_matching():
    samples, Z, names = _toy()
    pred = {p: samples[f"{p}_y"] for p in Z}
    _, rel = a2_pairs(Z, pred, samples, names, ["tas_c"], slice(0, 1), anchors_from=("hist", "late"), n_anchors=1000)
    match, absl = a2_pairs(Z, pred, samples, names, ["tas_c"], slice(1, 2), anchors_from=("hist", "late"),
                           n_anchors=1000)
    rel = pd.DataFrame(rel).set_index(["anchors", "var"])
    absl = pd.DataFrame(absl).set_index(["anchors", "var"])
    # relative latent: neighbours are as cold as the historical pool -> the warming is invisible
    assert rel.loc[("late", "tas_c"), "kept_frac"] > 0.9
    # absolute latent: neighbours have the anchors' temperature
    assert abs(absl.loc[("late", "tas_c"), "kept_frac"]) < 0.1
    assert rel.loc[("late", "pr_true_mean"), "pair_shift"] > 0
    m = pd.DataFrame(match).set_index("anchors")
    assert m.loc["hist", "dist_ratio_to_ref"] == pytest.approx(1.0)
    assert subspaces(48, 64).keys() == {"read", "free", "full"} and subspaces(64, 64).keys() == {"read"}


def test_permutation_and_holm():
    diff, p = permutation_test(np.array([5.0, 6.0, 7.0]), np.arange(9, dtype=float) / 10)
    assert diff > 0 and p == pytest.approx(1 / 220)
    _, p_same = permutation_test(np.array([1.0, 2.0, 3.0]), np.array([1.5, 2.5, 3.5]))
    assert p_same > 0.5
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    df = pd.DataFrame({"name": ["noalign"] * 3 + ["marginal"] * 3 + ["swd"] * 3 + ["swdn"] * 3,
                       "seed": list(range(3)) * 4, "m": [1.0, 1.1, 0.9] + [0.1, 0.2, 0.0] * 3,
                       "x": np.arange(12.0), "y": 2.0 * np.arange(12.0) + 1.0})
    c = seed_contrasts(df, ["m"], [("noalign", "aligned")])
    assert c.loc[0, "p_perm"] == pytest.approx(1 / 220)
    r = seed_correlations(df, [("x", "y")], {"all": ["noalign", "marginal", "swd", "swdn"]}, n_perm=200)
    assert r.loc[0, "spearman"] == pytest.approx(1.0) and r.loc[0, "spearman_within_model"] == pytest.approx(1.0)


def test_latent_physics_end_to_end(tmp_path):
    store_dir, in_dir = build_synthetic_cesm2_window(tmp_path)
    ds = cesm2_window_dataset_cfg(store_dir, in_dir, window=6)
    root = tmp_path / "work"
    device = get_device("cpu")
    norm = {"latent_norm": "hist", "cnn_downsample": 2}
    models = {"noalign": (model_cfg("cnn2d") | norm, {}),
              "mlp": ({"kind": "mlp_baseline", "predictor": {"hidden_dim": 16, "n_hidden": 2}}, {}),
              "random_encoder": (model_cfg("cnn2d") | norm, {"max_epochs": 0})}
    for name, (mc, tr) in models.items():
        train_run({"paths": {"runs": str(root / "runs"), "results": str(root / "results")}, "experiment": "cesm2w",
                   "name": name, "dataset": ds, "model": mc, "train": train_cfg(**tr)}, seed=0, device=device)
    dcfg = diag_cfg(root, "cesm2w", list(models) + ["not_trained"], ["hist", "early", "late", "twin"], ["raw"],
                    "log1p", "tas", controls=True)
    dcfg["baseline_pca"], dcfg["baseline_pca_samples"] = 8, 300
    dcfg["latent_physics"] = {"periods": {"hist": "test", "early": "all", "late": "all", "twin": "all"},
                              "n_per_period": 600, "center": 2, "fold_days": 20, "n_anchors": 100}
    out = extract_latent_physics(dcfg, device, ds_cfg=ds)
    s = np.load(out / "samples.npz")
    assert s["hist_desc"].shape == (600, len(s["desc_names"])) and s["late_y"].shape == (600, 70)
    assert set(np.unique(s["hist_year"])) == {2003}  # test years only
    rep = np.load(out / "reps" / "noalign_seed0.npz")
    assert int(rep["read_dims"]) == 12 and rep["late_z"].shape == (600, 16) and rep["late_pred"].shape == (600, 70)
    assert "late_pred" not in np.load(out / "reps" / "random_encoder_seed0.npz")
    assert int(np.load(out / "reps" / "raw_seed0.npz")["read_dims"]) == 8
    with pytest.raises(FileExistsError):
        extract_latent_physics(dcfg, device, ds_cfg=ds)
    res = analyse_latent_physics(dcfg, "smoke")
    clf = pd.read_csv(res / "a1_classifier.csv")
    assert set(clf.loc[clf["name"] == "noalign", "space"]) == {"read", "free", "full"}
    assert set(clf.loc[clf["name"] == "mlp", "space"]) == {"read"}
    pairs = pd.read_csv(res / "a2_pairs.csv")
    assert {"pr_true_q99", "pr_pred_q99", "tas_c"} <= set(pairs["var"])
    assert {"r2_transfer_late", "shift_capture_late"} <= set(pd.read_csv(res / "a3_probes.csv").columns)
