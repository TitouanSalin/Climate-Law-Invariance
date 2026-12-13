"""Apparent vs climate-change scaling on synthetic samples with a known temperature dependence."""

import numpy as np
import pytest

from climlaw.analysis.apparent_scaling import loglinear_scaling, run, within_anomaly


def _write(path, rate=0.07, n=6000, warming=4.0, seed=0):
    """Pixel precipitation = exp(rate * (T - 295)) x noise in every climate (one invariant law)."""
    rng = np.random.default_rng(seed)
    arrays = {}
    for period, shift in (("hist", 0.0), ("twin", 0.0), ("late", warming)):
        patch = rng.integers(0, 20, n)
        doy = rng.integers(1, 366, n)
        T = 295.0 + shift + 0.3 * patch + 2.0 * np.sin(2 * np.pi * doy / 365) + rng.normal(size=n)
        Y = np.exp(rate * (T - 295.0))[:, None] * rng.exponential(5.0, size=(n, 10))
        arrays.update({f"{period}_desc": np.stack([T, np.full(n, 0.8)], 1), f"{period}_y": Y,
                       f"{period}_patch": patch, f"{period}_doy": doy})
    np.savez(path, desc_names=np.array(["tas_c", "rh_sfc_c"]), **arrays)


def test_helpers():
    x = np.array([0.0, 1.0, 2.0])
    assert loglinear_scaling(x, np.exp(0.07 * x)) == pytest.approx(100 * (np.exp(0.07) - 1))
    T = np.array([1.0, 3.0, 10.0, 14.0])
    assert within_anomaly(T, np.array([0, 0, 1, 1]), np.array([10, 20, 10, 20])) == pytest.approx([-1, 1, -2, 2])


def test_invariant_law_gives_equal_scalings(tmp_path):
    _write(tmp_path / "samples.npz")
    summary, bins = run(tmp_path / "samples.npz", n_bins=6, n_boot=20)
    s = summary.set_index(["kind", "quantile"])["pct_per_K"]
    expected = 100 * (np.exp(0.07) - 1)  # ~7.25 %/K
    for kind in ("climate_change", "across", "within"):
        assert s[(kind, 0.99)] == pytest.approx(expected, abs=1.5)
    assert set(bins["kind"]) == {"across", "within"} and {"q0.99", "q0.999", "rh_mean"} <= set(bins.columns)
    assert (summary["ci_low"] <= summary["pct_per_K"]).all() and (summary["pct_per_K"] <= summary["ci_high"]).all()
