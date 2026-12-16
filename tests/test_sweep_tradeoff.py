"""Alignment-weight sweep trade-off figure and sweep-name parsing."""

import pandas as pd
import pytest
import yaml

from climlaw.analysis.sweep import parse_name
from climlaw.analysis.sweep_tradeoff import _lambda_label, figure, load_points, trends


def test_parse_name_scientific_notation():
    assert parse_name("marginal_la1e-4")["lambda_align"] == pytest.approx(1e-4)
    assert parse_name("marginal_la1e-4")["base"] == "marginal"
    assert parse_name("swd_la0.25")["lambda_align"] == pytest.approx(0.25)
    p = parse_name("sindy_per_climate_ld0.3_t0.05_d8")
    assert (p["base"], p["lambda_dyn"], p["tau"], p["dims"]) == ("sindy_per_climate", 0.3, 0.05, 8)
    assert _lambda_label(0) == "0" and _lambda_label(1e-3) == "10⁻³" and _lambda_label(0.45) == "0.45"


def test_load_points_and_figure(tmp_path):
    configs, res = tmp_path / "configs", tmp_path / "res"
    configs.mkdir()
    models = {"noalign": 0.0, "m_la1e-3": 1e-3, "m": 0.45}
    rows, probes = [], []
    for k, (name, lam) in enumerate(models.items()):
        (configs / f"{name}.yaml").write_text(yaml.safe_dump({"model": {"loss": {"lambda_align": lam}}}))
        for seed in range(2):
            rows.append({"name": name, "seed": seed, "r2_ood": 0.70 + 0.01 * k, "signal_ratio_q99p9": 0.5 - 0.15 * k})
            probes += [{"name": name, "seed": seed, "target": "tas_c", "space": "read", "shift_capture": 1 - 0.45 * k},
                       {"name": name, "seed": seed, "target": "tas_c", "space": "free", "shift_capture": 0.7 + 0.15 * k}]
    (res).mkdir()
    pd.DataFrame(rows).to_csv(res / "d3.csv", index=False)
    pd.DataFrame(probes).to_csv(tmp_path / "a1_probes.csv", index=False)
    df = load_points(res, tmp_path / "a1_probes.csv", configs, list(models))
    assert list(df.groupby("lambda_align").size().index) == [0.0, 1e-3, 0.45]
    assert {"r2_ood", "signal", "shift_read", "shift_free"} <= set(df.columns)
    t = trends(df).set_index("metric")["spearman"]
    assert t["r2_ood"] > 0.9 and t["signal"] < -0.9
    paths = figure(df, tmp_path / "fig")
    assert all(p.exists() for p in paths)
