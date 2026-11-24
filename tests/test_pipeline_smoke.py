"""End-to-end smoke test on tiny synthetic data: a few optimisation steps, extraction, D1-D3, figures.

This is a code test only (seconds on CPU) — not an experiment.
"""

import json

import pandas as pd
import pytest

from climlaw.analysis.diagnostics import make_figures, run_all
from climlaw.analysis.extraction import extract_baseline, extract_run
from climlaw.training import train_run
from climlaw.utils import get_device
from helpers import cesm2_dataset_cfg, diag_cfg, l96_dataset_cfg, model_cfg, train_cfg


def _cfg(root, experiment, name, dataset, model):
    return {"paths": {"runs": str(root / "runs"), "results": str(root / "results")}, "experiment": experiment,
            "name": name, "dataset": dataset, "model": model, "train": train_cfg()}


@pytest.mark.parametrize("experiment", ["cesm2", "l96"])
def test_end_to_end(experiment, cesm2_root, l96_root, tmp_path):
    if experiment == "cesm2":
        root, ds = cesm2_root, cesm2_dataset_cfg(cesm2_root / "data" / "cesm2")
        enc, periods, base, transform, scaling = "cnn2d", ["hist", "early", "late", "twin"], ["raw", "physics"], "log1p", "tas"
    else:
        root, ds = l96_root, l96_dataset_cfg(l96_root / "data" / "l96")
        enc, periods, base, transform, scaling = "mlp", ["hist", "early", "late", "twin"], ["raw"], "none", None
        for period, F in {"hist": 10.0, "early": 12.0, "late": 16.0, "twin": 10.0}.items():
            ds["periods"][period]["F"] = F  # climate parameter of the parametric law
    root = tmp_path  # runs/results of this test go to a fresh directory
    models = {
        "noalign": model_cfg(enc),
        "swdn": model_cfg(enc, method="swdn", lam_align=0.3),
        "sindy": model_cfg(enc, dynamics=True, dyn_dims=3),
    }
    if experiment == "l96":
        models["sindy_param"] = model_cfg(enc, dynamics=True, dyn_dims=3)
        models["sindy_param"]["dynamics"].update({"mode": "parametric", "param_values": [10.0, 12.0]})
    device = get_device("cpu")
    for name, mc in models.items():
        cfg = _cfg(root, experiment, name, ds, mc)
        summary = train_run(cfg, seed=0, device=device)
        assert summary["epochs_run"] >= 1
        again = train_run(cfg, seed=0, device=device)  # completed -> no-op
        assert again == summary
    rand = _cfg(root, experiment, "random_encoder", ds, model_cfg(enc))
    rand["train"]["max_epochs"] = 0
    assert train_run(rand, seed=0, device=device)["untrained"] is True

    dcfg = diag_cfg(root, experiment, list(models) + ["random_encoder"], periods, base, transform, scaling,
                    controls=experiment == "cesm2")
    for name in dcfg["models"]:
        extract_run(root / "runs" / experiment / name / "seed0", dcfg, device)
    for kind in base:
        extract_baseline(kind, ds, dcfg, root / "results" / experiment / "baselines" / kind)
    out = run_all(dcfg, "smoke")
    d1, d2, d3 = (pd.read_csv(out / f) for f in ("d1.csv", "d2_patches.csv", "d3.csv"))
    assert set(d1["name"]) == set(dcfg["models"]) | set(base)
    assert {"transfer_ratio_late", "coef_dist_norm_late", "jaccard_late", "dense_r2_transfer_late"} <= set(d2.columns)
    assert set(d3["name"]) == set(models)  # random encoder and baselines have no predictor
    assert "signal_ratio_q99" in d3.columns and "w1_ratio" in d3.columns
    with pytest.raises(FileExistsError):
        run_all(dcfg, "smoke")  # never silently replaced
    figs = make_figures(out)
    assert any(p.name.startswith("fig_h1") for p in figs) and any(p.name.startswith("fig_d2") for p in figs)
    info = json.loads((root / "runs" / experiment / "sindy" / "seed0" / "analysis" / "info.json").read_text())
    assert info["dynamics_table"] is not None
    if experiment == "l96":
        pinfo = json.loads((root / "runs" / experiment / "sindy_param" / "seed0" / "analysis" / "info.json").read_text())
        assert pinfo["dynamics_mode"] == "parametric" and pinfo["climate_mu"]["late"] == pytest.approx(3.0)
        assert {"law_skill_late", "law_skill_hist_law_late"} <= set(pinfo["law_skill"])
        assert "law_skill_late" in d1.columns
