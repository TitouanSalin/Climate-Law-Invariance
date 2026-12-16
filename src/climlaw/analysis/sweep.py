"""Hyper-parameter sweeps: run naming, grid definition, result merging and label-free selection.

Run names encode the swept values, e.g. ``swd_la0.25`` (lambda_align = 0.25) or
``sindy_per_climate_ld0.3_t0.05_d8`` (lambda_dyn = 0.3, thresholding tau = 0.05, 8 latent dims under the law).

Selection rule (fixed before looking at OOD results, uses historical labels only): among the
configurations of a method whose mean historical-test R^2 is within ``tol`` of NoAlign, keep the most
strongly regularised one (largest lambda_align; for CERA-SINDy largest lambda_dyn, then tau, then dims).
The OOD-optimal ("oracle") configuration is reported separately as an upper bound.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from ..utils import ensure_dir, save_json

_NUM = r"[0-9.]+(?:e[-+]?[0-9]+)?"  # decimal or scientific notation (e.g. 0.25, 1e-4)
_NAME = re.compile(rf"^(?P<base>[a-z_]+?)(?:_la(?P<la>{_NUM}))?(?:_ld(?P<ld>{_NUM}))?(?:_t(?P<t>{_NUM}))?"
                   r"(?:_d(?P<d>[0-9]+))?$")

L96_ALIGN_LAMBDAS = (0.1, 0.25, 0.45, 0.65, 0.85)
L96_DYN_LAMBDAS = (0.1, 0.3, 0.6)
L96_TAUS = (0.02, 0.05, 0.1, 0.2)
# Second CERA-SINDy sweep, after fixing model selection with thresholding (see trainer.py)
L96_SINDY2 = {"lambda_dyn": (0.3, 0.6), "tau": (0.03, 0.05, 0.1), "dims": (4, 8, 12)}


def parse_name(name: str) -> dict:
    m = _NAME.match(name)
    if not m:
        return {"base": name, "lambda_align": np.nan, "lambda_dyn": np.nan, "tau": np.nan, "dims": np.nan}
    f = lambda k: float(m.group(k)) if m.group(k) else np.nan  # noqa: E731
    return {"base": m.group("base"), "lambda_align": f("la"), "lambda_dyn": f("ld"), "tau": f("t"), "dims": f("d")}


def sweep_name(base: str, lambda_align: float | None = None, lambda_dyn: float | None = None,
               tau: float | None = None, dims: int | None = None) -> str:
    name = base
    if lambda_align is not None:
        name += f"_la{lambda_align:g}"
    if lambda_dyn is not None:
        name += f"_ld{lambda_dyn:g}"
    if tau is not None:
        name += f"_t{tau:g}"
    if dims is not None:
        name += f"_d{int(dims)}"
    return name


def l96_grid() -> list[dict]:
    """Every sweep run: config file, run name, CLI overrides, family (one analysis job per family)."""
    runs = []
    for base in ("marginal", "swd", "swdn"):
        for la in L96_ALIGN_LAMBDAS:
            runs.append({"family": base, "config": f"configs/l96/{base}.yaml", "name": sweep_name(base, la),
                         "overrides": [f"model.loss.lambda_align={la}"]})
    for base in ("sindy", "sindy_per_climate"):
        for ld in L96_DYN_LAMBDAS:
            for tau in L96_TAUS:
                runs.append({"family": base, "config": f"configs/l96/{base}.yaml",
                             "name": sweep_name(base, lambda_dyn=ld, tau=tau),
                             "overrides": [f"model.loss.lambda_dyn={ld}", f"train.threshold.tau={tau}"]})
    return runs


def l96_grid_sindy_v2() -> list[dict]:
    """CERA-SINDy sweep behind Fig. 2: one analysis family per (law sharing, dims)."""
    runs = []
    for base in ("sindy", "sindy_per_climate"):
        for dims in L96_SINDY2["dims"]:
            for ld in L96_SINDY2["lambda_dyn"]:
                for tau in L96_SINDY2["tau"]:
                    runs.append({"family": f"{base}_d{dims}", "config": f"configs/l96/{base}.yaml",
                                 "name": sweep_name(base, lambda_dyn=ld, tau=tau, dims=dims),
                                 "overrides": [f"model.loss.lambda_dyn={ld}", f"train.threshold.tau={tau}",
                                               f"model.dynamics.dims={dims}"]})
    return runs


GRIDS = {
    # name: (run list, analysis-tag prefix, merge output tag, extra tags merged in, run names excluded from merge)
    "align_sindy_v1": (l96_grid, "sweep", "sweep", ["v1"], []),
    "sindy_v2": (l96_grid_sindy_v2, "sweep2", "sweep2", ["v1", "sweep_marginal", "sweep_swd", "sweep_swdn"],
                 ["sindy", "sindy_per_climate"]),
}


def add_params(df: pd.DataFrame) -> pd.DataFrame:
    params = pd.DataFrame([parse_name(n) for n in df["name"]], index=df.index)
    return pd.concat([df, params], axis=1)


def merge_tags(results_root: str | Path, tags: list[str], out_tag: str, overwrite: bool = False,
               exclude: list[str] | None = None) -> Path:
    """Concatenate the result tables (and copy coefficient files) of several tags into ``out_tag``.

    ``exclude``: run names dropped from the merge (e.g. superseded runs)."""
    exclude = set(exclude or [])
    root = Path(results_root)
    out = root / out_tag
    if (out / "d1.csv").exists() and not overwrite:
        raise FileExistsError(f"{out} already holds merged results; use another tag or --overwrite")
    ensure_dir(out / "coefficients")
    for table in ("d1.csv", "d2_patches.csv", "d2_summary.csv", "d3.csv"):
        frames = []
        for tag in tags:
            path = root / tag / table
            if path.exists() and path.stat().st_size > 2:
                try:
                    frames.append(pd.read_csv(path))
                except pd.errors.EmptyDataError:
                    pass
        if frames:
            merged = pd.concat(frames, ignore_index=True)
            merged = merged[~merged["name"].isin(exclude)]
            keys = [k for k in ("name", "seed", "patch_id") if k in merged]
            merged.drop_duplicates(subset=keys, keep="last").to_csv(out / table, index=False)
    for tag in tags:
        for f in (root / tag / "coefficients").glob("*.npz"):
            if f.stem.rsplit("_seed", 1)[0] in exclude:
                continue
            target = out / "coefficients" / f.name
            if not target.exists() or overwrite:
                shutil.copy2(f, target)
    save_json({"merged_from": tags, "tag": out_tag, "excluded": sorted(exclude)}, out / "summary.json",
              overwrite=True)
    return out


def summarize(d1: pd.DataFrame, d2s: pd.DataFrame, d3: pd.DataFrame, ood: str = "late") -> pd.DataFrame:
    """One row per configuration (mean over seeds) with the metrics used for selection and plots."""
    cols1 = [c for c in (f"swd_hist_{ood}", f"clf_acc_hist_{ood}", "n_active_train") if c in d1]
    cols2 = [c for c in ("r2_id", f"transfer_ratio_{ood}", f"coef_dist_norm_{ood}", f"jaccard_{ood}",
                         "n_active_hist") if c in d2s]
    cols3 = [c for c in ("r2_ref", "r2_ood", "signal_ratio_q99", "w1_ratio") if c in d3]
    parts = [d1.groupby("name")[cols1].mean(), d2s.groupby("name")[cols2].mean()]
    if not d3.empty:
        parts.append(d3.groupby("name")[cols3].mean())
    table = pd.concat(parts, axis=1).reset_index()
    return add_params(table)


def select_configs(summary: pd.DataFrame, reference: str = "noalign", tol: float = 0.01) -> pd.DataFrame:
    """Label-free selection (hist-test R^2 within ``tol`` of the reference) and OOD oracle, per method."""
    ref = summary.loc[summary["name"] == reference, "r2_ref"]
    if ref.empty or "r2_ref" not in summary:
        raise ValueError(f"Reference {reference!r} with r2_ref needed for the selection rule")
    floor = float(ref.iloc[0]) - tol
    rows = []
    for base, grp in summary.groupby("base"):
        if base == reference or grp["r2_ref"].isna().all():
            continue
        swept = grp[["lambda_align", "lambda_dyn", "tau", "dims"]].notna().any(axis=1)
        if swept.any():  # ignore un-suffixed default runs (e.g. from tag v1) when a sweep exists
            grp = grp[swept]
        ok = grp[grp["r2_ref"] >= floor]
        key = ["lambda_dyn", "tau", "dims"] if base.startswith("sindy") else ["lambda_align"]
        chosen = ok.sort_values(key).iloc[-1] if not ok.empty else grp.sort_values("r2_ref").iloc[-1]
        oracle = grp.sort_values("r2_ood").iloc[-1]
        rows.append({"base": base, "selected": chosen["name"], "oracle": oracle["name"],
                     "selected_r2_ref": chosen["r2_ref"], "selected_r2_ood": chosen["r2_ood"],
                     "oracle_r2_ood": oracle["r2_ood"], "rule_floor_r2_ref": floor,
                     "n_admissible": len(ok)})
    return pd.DataFrame(rows)
