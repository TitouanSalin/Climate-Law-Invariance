import numpy as np

from climlaw.analysis.d1_distribution import classifier_accuracy, normalized_swd, rms_dispersion
from climlaw.analysis.d3_signal import SignalAccumulator, d3_metrics, default_edges, quantiles_from_counts


def test_swd_and_classifier():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2000, 6)), rng.standard_normal((2000, 6))
    assert normalized_swd(a, b) < 0.05
    assert normalized_swd(a, b + 2.0) > 0.5
    acc_same, chance = classifier_accuracy({"h": a, "f": b}, seed=0)
    acc_diff, _ = classifier_accuracy({"h": a, "f": b + 3.0}, seed=0)
    assert chance == 0.5 and acc_same < 0.6 and acc_diff > 0.95
    assert np.isclose(rms_dispersion(a), np.sqrt(6), rtol=0.1)


def test_histogram_quantiles_close_to_numpy():
    rng = np.random.default_rng(1)
    y = rng.gamma(0.8, 5.0, size=(5000, 4))
    edges = default_edges("log1p", n_bins=4000)
    acc = SignalAccumulator(edges, 3, "log1p", 10.0)
    acc.update(y, y, rng.integers(0, 3, size=5000))
    q = acc.inverse(quantiles_from_counts(acc.count_true, edges, [0.5, 0.99]))
    assert np.allclose(q, np.quantile(y, [0.5, 0.99]), rtol=0.02)
    assert acc.skill()["rmse"] == 0.0


def test_signal_ratio_preserved_vs_erased():
    rng = np.random.default_rng(2)
    edges = default_edges("log1p", n_bins=2000)
    y_ref = rng.gamma(0.8, 5.0, size=(4000, 4))
    y_ood = 1.3 * rng.gamma(0.8, 5.0, size=(4000, 4))
    pids = rng.integers(0, 2, size=4000)
    perfect = [SignalAccumulator(edges, 2) for _ in range(2)]
    perfect[0].update(y_ref, y_ref, pids)
    perfect[1].update(y_ood, y_ood, pids)
    m = d3_metrics(perfect[0], perfect[1], (0.5, 0.99), dT_patch=np.array([4.0, 4.0]))
    assert np.isclose(m["signal_ratio_q99"], 1.0) and np.isclose(m["w1_ratio"], 1.0)
    assert m["scaling_pct_per_K_true"] > 0
    erased = [SignalAccumulator(edges, 2) for _ in range(2)]
    erased[0].update(y_ref, y_ref, pids)
    erased[1].update(y_ood, y_ref, pids)  # predictions keep the historical distribution
    m2 = d3_metrics(erased[0], erased[1], (0.5, 0.99))
    assert abs(m2["signal_ratio_q99"]) < 0.05 and m2["w1_ratio"] < 0.05
    roundtrip = SignalAccumulator.from_dict(erased[1].to_dict("late"), "late")
    assert np.array_equal(roundtrip.count_pred, erased[1].count_pred)
