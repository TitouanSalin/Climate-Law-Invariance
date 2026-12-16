"""Linear predictability of the latent increments and term counts of the latent laws."""

import json

import numpy as np

from climlaw.analysis.latent_dynamics import active_terms, linear_predictability, run


def _series(linear: bool, T=600, P=3, d=4, seed=0):
    rng = np.random.default_rng(seed)
    if not linear:
        return np.cumsum(rng.standard_normal((T, P, d)), axis=0)  # random walk: increments are pure noise
    a = 0.3
    rot = np.eye(d)
    rot[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    rot[2:, 2:] = [[np.cos(2 * a), -np.sin(2 * a)], [np.sin(2 * a), np.cos(2 * a)]]
    z = [rng.standard_normal((P, d))]
    for _ in range(T - 1):
        z.append(z[-1] @ rot)
    return np.array(z)


def test_linear_predictability():
    u = np.zeros((600, 2))
    assert linear_predictability(_series(True), u) > 0.99
    assert linear_predictability(_series(False)) < 0.1
    constant = np.concatenate([_series(True), np.ones((600, 3, 1))], axis=2)  # a dead dim is ignored
    assert linear_predictability(constant, u) > 0.99


def test_active_terms_and_run(tmp_path):
    table = [{"set": 0, "term": "y0", "target": "y0", "coef": -0.2, "mode": "parametric"},
             {"set": 0, "term": "1", "target": "y1", "coef": 0.1, "mode": "parametric"}]
    rows = active_terms({"dynamics_table": table})
    assert [(r["set"], r["n_active"], r["n_constant"]) for r in rows] == [("Xi0", 2, 1), ("Xi1", 0, 0)]
    assert active_terms({"dynamics_table": None}) == []
    folder = tmp_path / "sindy_param" / "seed0" / "analysis"
    folder.mkdir(parents=True)
    np.savez(folder / "latents_sindy.npz", hist=_series(True), hist_u=np.zeros((600, 2)))
    (folder / "info.json").write_text(json.dumps({"dynamics_table": table}))
    skill, terms = run(tmp_path, ["sindy_param", "noalign"], [0])
    assert len(skill) == 1 and len(terms) == 2
