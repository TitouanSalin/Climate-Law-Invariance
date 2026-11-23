import numpy as np
import pandas as pd

from climlaw.analysis.sweep import l96_grid, merge_tags, parse_name, select_configs, summarize, sweep_name


def test_names_roundtrip_and_grid():
    assert np.isnan(parse_name("sindy_ld0.3_t0.05")["lambda_align"])
    p = parse_name(sweep_name("sindy_per_climate", lambda_dyn=0.3, tau=0.05))
    assert p["base"] == "sindy_per_climate" and p["lambda_dyn"] == 0.3 and p["tau"] == 0.05
    assert parse_name("swd_la0.25")["lambda_align"] == 0.25 and parse_name("noalign")["base"] == "noalign"
    grid = l96_grid()
    assert len(grid) == 39 and len({g["name"] for g in grid}) == 39


def test_selection_rule_ignores_default_runs(tmp_path):
    rows = [("noalign", 0.87, 0.80), ("swd", 0.87, 0.64),  # un-suffixed v1 run must be ignored
            ("swd_la0.1", 0.869, 0.75), ("swd_la0.45", 0.866, 0.66), ("swd_la0.85", 0.84, 0.55)]
    d1 = pd.DataFrame([{"name": n, "seed": 0, "swd_hist_late": 0.1} for n, _, _ in rows])
    d2s = pd.DataFrame([{"name": n, "seed": 0, "r2_id": 0.5} for n, _, _ in rows])
    d3 = pd.DataFrame([{"name": n, "seed": 0, "r2_ref": a, "r2_ood": b} for n, a, b in rows])
    sel = select_configs(summarize(d1, d2s, d3), tol=0.01)
    row = sel.set_index("base").loc["swd"]
    assert row["selected"] == "swd_la0.45" and row["oracle"] == "swd_la0.1"
    for tag in ("a", "b"):
        (tmp_path / tag).mkdir()
        d1.to_csv(tmp_path / tag / "d1.csv", index=False)
    out = merge_tags(tmp_path, ["a", "b"], "merged")
    assert len(pd.read_csv(out / "d1.csv")) == len(d1)  # duplicates removed


def test_v2_grid_and_dims_in_names():
    from climlaw.analysis.sweep import GRIDS, l96_grid_sindy_v2

    p = parse_name(sweep_name("sindy_per_climate", lambda_dyn=0.6, tau=0.03, dims=12))
    assert p["base"] == "sindy_per_climate" and p["dims"] == 12 and p["tau"] == 0.03
    grid = l96_grid_sindy_v2()
    assert len(grid) == 36 and len({g["family"] for g in grid}) == 6
    assert any("model.dynamics.dims=12" in g["overrides"] for g in grid)
    assert set(GRIDS) == {"align_sindy_v1", "sindy_v2"}
