import numpy as np

from climlaw.analysis import sindy


def lorenz63(X, s=10.0, r=28.0, b=8.0 / 3.0):
    x, y, z = X.T
    return np.stack([s * (y - x), x * (r - z) - y, x * y - b * z], axis=1)


def test_stlsq_recovers_lorenz63_continuous():
    rng = np.random.default_rng(0)
    X = rng.uniform(-20, 20, size=(4000, 3)) + np.array([0, 0, 25])
    Theta, names = sindy.polynomial_features(X, degree=2)
    xi = sindy.stlsq(Theta, lorenz63(X), threshold=0.05)
    idx = {n: i for i, n in enumerate(names)}
    assert np.isclose(xi[idx["y0"], 0], -10, atol=1e-6) and np.isclose(xi[idx["y1"], 0], 10, atol=1e-6)
    assert np.isclose(xi[idx["y0*y2"], 1], -1, atol=1e-6) and np.isclose(xi[idx["y0*y1"], 2], 1, atol=1e-6)
    assert (xi != 0).sum() == 7


def test_discrete_linear_map_and_spectrum():
    rng = np.random.default_rng(1)
    A = np.array([[0.9, 0.05], [0.0, 0.7]])
    Y = np.zeros((3000, 2))
    for t in range(1, len(Y)):
        Y[t] = A @ Y[t - 1] + 0.1 * rng.standard_normal(2)
    fit = sindy.fit_sindy(Y, None, threshold=0.01, degree=2)
    J = sindy.jacobian(fit, Y.mean(axis=0))
    assert np.allclose(J, A, atol=0.05)
    tau = sindy.efolding_times(J, dt=1.0)
    assert np.isclose(tau[0], -1 / np.log(0.9), rtol=0.3)
    assert sindy.evaluate_r2(fit, Y, None) > 0.05  # theoretical R2 of AR(1) increments here ~0.1


def test_threshold_selection_and_bootstrap():
    rng = np.random.default_rng(2)
    Y = np.zeros((2000, 2))
    for t in range(1, len(Y)):
        Y[t] = 0.8 * Y[t - 1] + 0.2 * rng.standard_normal(2)
    U = np.stack([np.sin(np.arange(len(Y)) / 10), np.cos(np.arange(len(Y)) / 10)], axis=1)
    thr, curve = sindy.select_threshold(Y[:1500], U[:1500], Y[1500:], U[1500:], [0.001, 0.01, 0.05, 0.2])
    assert thr in (0.001, 0.01, 0.05, 0.2) and len(curve) == 4
    incl, med = sindy.bootstrap_inclusion(Y, U, thr, n_boot=5, block=50, seed=0)
    assert incl.shape == med.shape and np.all((incl >= 0) & (incl <= 1))


def test_metrics_helpers():
    a = np.array([[1.0, 0.0], [0.0, 2.0]])
    assert sindy.coefficient_distance(a, a) == 0.0
    assert sindy.jaccard(a != 0, a != 0) == 1.0
    assert sindy.jaccard(np.array([1, 0], bool), np.array([0, 1], bool)) == 0.0
    tau = np.array([10.0, 2.0])
    assert sindy.spectrum_log_ratio(tau, tau) == 0.0
