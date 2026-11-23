"""Model selection must only keep checkpoints with the final sparsity pattern."""

import pandas as pd
import torch

from climlaw.training import train_run
from climlaw.utils import get_device
from helpers import l96_dataset_cfg, model_cfg, train_cfg


def test_best_checkpoint_comes_after_last_thresholding(l96_root, tmp_path):
    cfg = {"paths": {"runs": str(tmp_path / "runs")}, "experiment": "l96", "name": "sindy_thr",
           "dataset": l96_dataset_cfg(l96_root / "data" / "l96"),
           "model": model_cfg("mlp", dynamics=True, dyn_dims=3),
           "train": train_cfg(max_epochs=7, steps_per_epoch=2, patience=10,
                              threshold={"start": 2, "every": 2, "stop": 4, "tau": 0.5})}
    summary = train_run(cfg, seed=0, device=get_device("cpu"))
    run = tmp_path / "runs" / "l96" / "sindy_thr" / "seed0"
    hist = pd.read_csv(run / "history.csv")
    assert hist.loc[hist["thresholded"], "epoch"].tolist() == [2, 4]
    assert summary["best_epoch"] >= 4
    best = torch.load(run / "best.pt", map_location="cpu", weights_only=False)
    assert int(best["model"]["dynamics.mask"].sum()) == summary["n_active_terms"]
