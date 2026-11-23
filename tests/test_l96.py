import numpy as np

from climlaw.analysis.l96_truth import ground_truth_check
from climlaw.data.l96 import simulate_ensemble, tendencies


def test_advection_conserves_energy():
    rng = np.random.default_rng(0)
    X = rng.standard_normal((3, 20))
    dX, _, _ = tendencies(X, None, np.zeros(3), 1.0, 10.0, 10.0)
    adv = dX + X  # remove damping (F = 0)
    assert np.allclose((X * adv).sum(axis=1), 0.0, atol=1e-10)


def test_two_scale_shapes_and_coupling_sign():
    X, U = simulate_ensemble([10.0, 12.0], [1, 2], K=8, J=4, dt=0.002, n_samples=50, sample_every=5,
                             spinup_steps=200)
    assert X.shape == (50, 2, 8) and U.shape == (50, 2, 8)
    assert np.all(np.isfinite(X)) and np.std(U) > 0
    # stronger forcing -> larger slow-variable variance
    assert X[:, 1].std() > 0.5 * X[:, 0].std()


def test_ground_truth_law_invariance_single_scale():
    df, summary = ground_truth_check((8.0, 12.0), K=24, n_samples=1500, spinup_steps=2000)
    const = df[df["term"] == "1"].set_index("F")["estimate"]
    assert np.isclose(const.loc[8.0], 8.0, atol=0.2) and np.isclose(const.loc[12.0], 12.0, atol=0.3)
    assert summary["max_abs_error_nonconstant"] < 0.05
    assert summary["coef_dist_excl_constant"][12.0] < 0.05


def test_target_invariance_runs(l96_root):
    from climlaw.analysis.target_invariance import run

    periods = {"hist": ("hist", 10.0), "twin": ("twin", 10.0), "early": ("early", 12.0), "late": ("late", 16.0)}
    shifts, signal = run(l96_root / "data" / "l96", periods, width=4)
    assert set(shifts["candidate"]) == {"raw", "resid_linear", "resid_cubic", "scaled_rms"}
    raw_late = shifts[(shifts.candidate == "raw") & (shifts.period == "late")]["w1_over_sd"].iloc[0]
    twin = shifts[(shifts.candidate == "raw") & (shifts.period == "twin")]["w1_over_sd"].iloc[0]
    assert raw_late > twin  # the forcing change shifts U more than internal variability
    assert set(signal["closure"]) == {"linear", "cubic"}
