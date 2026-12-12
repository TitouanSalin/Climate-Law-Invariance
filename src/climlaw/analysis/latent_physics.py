"""Physical content of the latents: three analyses on one common sample of (day, patch) points.

Extraction (``extract_latent_physics``, GPU, once for every run and baseline).  For every period a
fixed random sample of (day, patch) points (hist: test years, other periods: all days), identical for
all representations, written to ``<results>/<experiment>/<dir>/``:

* ``samples.npz`` — per period: physical descriptors of the input window (means over the centre of
  the window, i.e. roughly the target tile, and over the whole window; derived surface relative
  humidity and moist static energy), the true target tile (mm/day), day position, year, day of year,
  patch id, patch-centre latitude / longitude and the probe fold (alternating blocks of days);
* ``reps/<name>_seed<k>.npz`` — per period the *full* latent (all dims, not only the aligned ones) and,
  for models with a predictor, the predicted target tile (mm/day); ``read_dims`` = number of leading
  dims read by the predictor (``align_dims`` for the CERA family, all dims otherwise).

Analyses (``analyse_latent_physics``, CPU):

* **A1 — where is the climate signal?**  In the dims read by the predictor, in the free dims (CERA:
  the 16 non-aligned dims, used by the decoder only) and in the full latent: balanced accuracy of a
  hist-vs-late logistic classifier (hist-vs-twin as the null), and linear probes of physical
  descriptors fitted on hist + late pooled; ``shift_capture`` = predicted / true change of the
  descriptor mean between hist and late (0: the subspace cannot express the climate change of that
  variable, 1: it carries all of it).
* **A2 — what do latent neighbours have in common?**  Every late (twin, early, held-out hist) state is
  matched to its nearest historical state in the read latent.  ``kept_frac`` = (mean over anchors -
  mean over their matches) / (mean over anchors - mean over the historical pool): 0 when the matches
  reproduce the anchors' value (the latent encodes the absolute value), 1 when the matches are as far
  as a random historical state (the climate change of that variable is invisible to the latent).
  Also the true and predicted precipitation change inside the pairs, same-patch / same-season rates
  and the neighbour-distance ratio to held-out historical states.
* **A3 — is the encoding invariant?**  Probes fitted on hist only and applied to late / early / twin:
  transfer R2 vs a probe fitted on the period itself, share of the true change captured, and R2 of the
  anomalies (period means removed).

Probe folds alternate blocks of ``fold_days`` days, so fitted and evaluated points never share a day.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from ..config import load_config
from ..data.dataset import PatchDataset
from ..data.normalization import Normalizer
from ..data.store import CP, LV, relative_humidity
from ..models import build_model
from ..utils import ensure_dir, get_logger, load_json, save_json
from .diagnostics import list_entries
from .representations import BaselineRepresenter

PROBE_EXTRA = ("pr_mean", "pr_max")  # log1p of the tile-mean / tile-max true precipitation


# ---------------------------------------------------------------------------------------- extraction
def window_descriptors(data: PatchDataset, x_norm: np.ndarray, center: int) -> tuple[list[str], np.ndarray]:
    """Physical descriptors of a batch of input windows: every input averaged over the central
    ``center`` x ``center`` cells (``<var>_c``) plus surface relative humidity / moist static energy
    there, and window-wide means of tas / huss / hus850 (``<var>_w``)."""
    phys = data.physical_inputs(x_norm)
    H, W = phys.shape[-2:]
    r0, c0 = max(0, (H - center) // 2), max(0, (W - center) // 2)
    cen = phys[:, :, r0:r0 + center, c0:c0 + center]
    ch = {v: cen[:, i] for i, v in enumerate(data.inputs)}
    names, cols = [], []
    for v in data.inputs:
        names.append(f"{v}_c")
        cols.append(ch[v].mean(axis=(1, 2)))
    if {"huss", "tas", "psl"} <= set(ch):
        names += ["rh_sfc_c", "mse_sfc_c"]
        cols += [relative_humidity(ch["huss"], ch["tas"], ch["psl"]).mean(axis=(1, 2)),
                 ((CP * ch["tas"] + LV * ch["huss"] / 1000.0) / 1000.0).mean(axis=(1, 2))]
    for v in ("tas", "huss", "hus850"):
        if v in data.inputs:
            names.append(f"{v}_w")
            cols.append(phys[:, data.inputs.index(v)].mean(axis=(1, 2)))
    return names, np.stack(cols, axis=1).astype(np.float32)


def _sample_points(data: PatchDataset, period: str, split: str, n: int, rng: np.random.Generator):
    pos = data.positions(period) if split == "all" else data.positions(period, split)
    total = len(pos) * data.n_patches
    idx = np.sort(rng.choice(total, size=min(n, total), replace=False))
    return pos[idx // data.n_patches], idx % data.n_patches


def _patch_centres(data: PatchDataset) -> tuple[np.ndarray, np.ndarray]:
    store = data.periods["hist"].store
    lat = np.array([store.lat[r].mean() for r in data.grid.rows], dtype=np.float32)
    lon = np.array([store.lon[c].mean() for c in data.grid.cols], dtype=np.float32)
    return lat, lon


def _same_dataset(a: dict, b: dict) -> bool:
    keys = ("inputs", "target", "patch", "log1p")
    return all(a.get(k) == b.get(k) for k in keys)


def _load_models(entries, data, ds_cfg, device, ref_norm, logger) -> dict:
    models = {}
    for e in entries:
        run_dir = Path(e["dir"])
        cfg = load_config(run_dir / "config.yaml", expand=False)
        if not _same_dataset(cfg["dataset"], ds_cfg):
            raise ValueError(f"{run_dir}: dataset differs from the diagnostics dataset — not comparable")
        if load_json(run_dir / "normalizer.json") != ref_norm:
            raise ValueError(f"{run_dir}: normalisation differs from the reference run")
        summary = load_json(run_dir / "completed.json")
        model = build_model(cfg, data)
        ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_checkpoint_state(ck["model"])
        model.to(device).eval()
        is_climax = cfg["model"].get("kind") == "climax"
        models[f"{e['name']}_seed{e['seed']}"] = {
            "model": model, "name": e["name"], "seed": e["seed"], "has_pred": not summary.get("untrained", False),
            "read_dims": getattr(model, "align_dims", None), "batch": 1024 if is_climax else 8192}
        logger.info("Loaded %s seed %d (best epoch %s)", e["name"], e["seed"], ck.get("epoch"))
    return models


@torch.no_grad()
def _model_outputs(m: dict, x: np.ndarray, p: np.ndarray, u: np.ndarray, device) -> tuple[np.ndarray, np.ndarray | None]:
    zs, ys = [], []
    for s in range(0, len(x), m["batch"]):
        xt = torch.from_numpy(np.ascontiguousarray(x[s:s + m["batch"]])).to(device)
        pt = torch.from_numpy(np.ascontiguousarray(p[s:s + m["batch"]])).to(device)
        ut = torch.from_numpy(np.ascontiguousarray(u[s:s + m["batch"]])).to(device)
        zs.append(m["model"].encode(xt, pt, ut).float().cpu().numpy())
        if m["has_pred"]:
            ys.append(m["model"].predict(xt, pt, ut).float().cpu().numpy())
    return np.concatenate(zs), (np.concatenate(ys) if ys else None)


def extract_latent_physics(dcfg: dict, device, logger=None, overwrite: bool = False,
                           ds_cfg: dict | None = None) -> Path:
    logger = logger or get_logger("climlaw.latent_physics")
    lcfg = dcfg.get("latent_physics", {})
    out = Path(dcfg["paths"]["results"]) / dcfg["experiment"] / lcfg.get("dir", "latent_physics")
    if (out / "samples.npz").exists() and not overwrite:
        raise FileExistsError(f"{out}/samples.npz exists (use --overwrite)")
    ensure_dir(out / "reps")
    if ds_cfg is None:
        ds_cfg = load_config(Path(dcfg["_config_path"]).parent / dcfg["dataset_config"])["dataset"]
    periods: dict[str, str] = dict(lcfg.get("periods", {"hist": "test", "early": "all", "late": "all", "twin": "all"}))
    entries = list_entries(dcfg)
    runs = [e for e in entries if e["kind"] == "run" and (Path(e["dir"]) / "completed.json").exists()]
    skipped = [f"{e['name']}/seed{e['seed']}" for e in entries
               if e["kind"] == "run" and not (Path(e["dir"]) / "completed.json").exists()]
    if skipped:
        logger.warning("Not trained, skipped: %s", skipped)
    if not runs:
        raise FileNotFoundError("no trained run to extract")
    ref_norm = load_json(Path(runs[0]["dir"]) / "normalizer.json")
    normalizer = Normalizer.load(Path(runs[0]["dir"]) / "normalizer.json")
    data = PatchDataset(ds_cfg, normalizer=normalizer, logger=logger, periods=list(periods))
    models = _load_models(runs, data, ds_cfg, device, ref_norm, logger)
    baselines = {}
    for kind in dcfg.get("baselines", []):
        rep = BaselineRepresenter(kind, data, dcfg.get("baseline_pca"))
        if rep.pca_dim:  # same samples and seed as the D1-D3 extraction -> same PCA
            rep.fit_pca(int(dcfg.get("baseline_pca_samples", 20000)), int(dcfg.get("seed", 0)))
        baselines[f"{kind}_seed0"] = rep
    n = int(lcfg.get("n_per_period", 20000))
    center, fold_days = int(lcfg.get("center", 6)), int(lcfg.get("fold_days", 30))
    rng = np.random.default_rng(int(lcfg.get("seed", 1)))
    lat_c, lon_c = _patch_centres(data)
    samples: dict[str, np.ndarray] = {}
    reps: dict[str, dict[str, np.ndarray]] = {k: {} for k in list(models) + list(baselines)}
    chunk = int(lcfg.get("chunk", 4096))
    names = None
    for period, split in periods.items():
        data.load(period)
        t, p = _sample_points(data, period, split, n, rng)
        P = data.periods[period]
        logger.info("%s (%s): %d points", period, split, len(t))
        desc, y_true = [], []
        z_out = {k: [] for k in reps}
        y_out = {k: [] for k in models if models[k]["has_pred"]}
        for s in range(0, len(t), chunk):
            batch = data.make_batch(period, t[s:s + chunk], p[s:s + chunk])
            names, d = window_descriptors(data, batch["x"], center)
            desc.append(d)
            y_true.append(data.physical_target(batch["y"]).astype(np.float32))
            for k, m in models.items():
                z, y = _model_outputs(m, batch["x"], batch["p"], batch["u"], device)
                z_out[k].append(z.astype(np.float32))
                if y is not None:
                    y_out[k].append(data.physical_target(y).astype(np.float32))
            for k, rep in baselines.items():
                z_out[k].append(rep(batch).astype(np.float32))
        samples.update({f"{period}_desc": np.concatenate(desc), f"{period}_y": np.concatenate(y_true),
                        f"{period}_t": t, f"{period}_patch": p, f"{period}_year": P.store.year[P.t_store[t]],
                        f"{period}_doy": P.store.doy[P.t_store[t]], f"{period}_fold": ((t // fold_days) % 2).astype(np.int8),
                        f"{period}_lat": lat_c[p], f"{period}_lon": lon_c[p]})
        for k in reps:
            reps[k][f"{period}_z"] = np.concatenate(z_out[k])
            if k in y_out:
                reps[k][f"{period}_pred"] = np.concatenate(y_out[k])
        data.unload(period)
    samples["desc_names"] = np.array(names)
    samples["periods"] = np.array(list(periods))
    np.savez(out / "samples.npz", **samples)
    for k, arrays in reps.items():
        meta = models.get(k)
        read = meta["read_dims"] if meta else None
        dim = arrays[f"{next(iter(periods))}_z"].shape[1]
        np.savez(out / "reps" / f"{k}.npz", read_dims=np.array(read if read else dim),
                 has_pred=np.array(bool(meta and meta["has_pred"])), **arrays)
    save_json({"periods": periods, "n_per_period": n, "center": center, "fold_days": fold_days,
               "representations": list(reps), "skipped": skipped, "descriptors": list(names)},
              out / "info.json", overwrite=True)
    logger.info("Latent-physics extraction written to %s", out)
    return out


# ---------------------------------------------------------------------------------------- analyses
def _std(Z_fit: np.ndarray, *Zs: np.ndarray):
    mean, sd = Z_fit.mean(axis=0), Z_fit.std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    return [(Z - mean) / sd for Z in (Z_fit,) + Zs]


def _ridge(Z_fit: np.ndarray, y_fit: np.ndarray, *Zs: np.ndarray, alphas=np.logspace(-3, 3, 13)):
    from sklearn.linear_model import RidgeCV

    std = _std(Z_fit, *Zs)
    model = RidgeCV(alphas=alphas).fit(std[0], y_fit)
    return [model.predict(Z) for Z in std[1:]]


def _r2(y: np.ndarray, yhat: np.ndarray) -> float:
    ss = float(((y - y.mean()) ** 2).sum())
    return 1.0 - float(((y - yhat) ** 2).sum()) / ss if ss > 0 else np.nan


def _balanced_accuracy(Z0: np.ndarray, Z1: np.ndarray, f0: np.ndarray, f1: np.ndarray) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score

    Zf = np.concatenate([Z0[f0 == 0], Z1[f1 == 0]])
    yf = np.r_[np.zeros((f0 == 0).sum()), np.ones((f1 == 0).sum())]
    Zt = np.concatenate([Z0[f0 == 1], Z1[f1 == 1]])
    yt = np.r_[np.zeros((f0 == 1).sum()), np.ones((f1 == 1).sum())]
    Zf, Zt = _std(Zf, Zt)
    clf = LogisticRegression(max_iter=2000).fit(Zf, yf)
    return float(balanced_accuracy_score(yt, clf.predict(Zt)))


def probe_targets(samples: dict, period: str, names: list[str], targets: list[str]) -> dict[str, np.ndarray]:
    desc = samples[f"{period}_desc"]
    out = {t: desc[:, names.index(t)].astype(np.float64) for t in targets if t in names}
    y = samples[f"{period}_y"].astype(np.float64)
    if "pr_mean" in targets:
        out["pr_mean"] = np.log1p(np.clip(y.mean(axis=1), 0, None))
    if "pr_max" in targets:
        out["pr_max"] = np.log1p(np.clip(y.max(axis=1), 0, None))
    return out


def subspaces(read_dims: int, dim: int) -> dict[str, slice]:
    if read_dims >= dim:
        return {"read": slice(0, dim)}
    return {"read": slice(0, read_dims), "free": slice(read_dims, dim), "full": slice(0, dim)}


def a1_where(Z: dict, samples: dict, targets: dict, spaces: dict, ref: str = "hist", ood: str = "late",
             null: str = "twin") -> tuple[list[dict], list[dict]]:
    """Climate classifier and pooled probes per subspace (A1)."""
    clf_rows, probe_rows = [], []
    f = {p: samples[f"{p}_fold"] for p in (ref, ood, null) if f"{p}_fold" in samples}
    for space, sl in spaces.items():
        row = {"space": space, "dims": sl.stop - sl.start,
               f"clf_bacc_{ref}_{ood}": _balanced_accuracy(Z[ref][:, sl], Z[ood][:, sl], f[ref], f[ood])}
        if null in Z:
            row[f"clf_bacc_{ref}_{null}"] = _balanced_accuracy(Z[ref][:, sl], Z[null][:, sl], f[ref], f[null])
        clf_rows.append(row)
        for tname, y in targets.items():
            yr, yo = y[ref], y[ood]
            Zfit = np.concatenate([Z[ref][f[ref] == 0, sl], Z[ood][f[ood] == 0, sl]])
            yfit = np.r_[yr[f[ref] == 0], yo[f[ood] == 0]]
            pr, po = _ridge(Zfit, yfit, Z[ref][f[ref] == 1, sl], Z[ood][f[ood] == 1, sl])
            tr, to = yr[f[ref] == 1], yo[f[ood] == 1]
            d_true = to.mean() - tr.mean()
            probe_rows.append({"space": space, "target": tname, "r2_pooled": _r2(np.r_[tr, to], np.r_[pr, po]),
                               "r2_within_ref": _r2(tr, pr), "r2_within_ood": _r2(to, po),
                               "true_shift": float(d_true), "pred_shift": float(po.mean() - pr.mean()),
                               "shift_capture": float((po.mean() - pr.mean()) / d_true) if abs(d_true) > 0 else np.nan})
    return clf_rows, probe_rows


def a3_invariance(Z: dict, samples: dict, targets: dict, spaces: dict, ref: str = "hist",
                  others: tuple[str, ...] = ("late", "early", "twin")) -> list[dict]:
    """Probes fitted on the reference climate only, applied to the other climates (A3)."""
    rows = []
    f = {p: samples[f"{p}_fold"] for p in Z}
    for space, sl in spaces.items():
        if space == "free":
            continue
        for tname, y in targets.items():
            Zfit, yfit = Z[ref][f[ref] == 0, sl], y[ref][f[ref] == 0]
            preds = _ridge(Zfit, yfit, *[Z[p][f[p] == 1, sl] for p in [ref] + [o for o in others if o in Z]])
            pr, tr = preds[0], y[ref][f[ref] == 1]
            row = {"space": space, "target": tname, "r2_ref": _r2(tr, pr)}
            for o, po in zip([o for o in others if o in Z], preds[1:]):
                to = y[o][f[o] == 1]
                own = _ridge(Z[o][f[o] == 0, sl], y[o][f[o] == 0], Z[o][f[o] == 1, sl])[0]
                d_true = to.mean() - tr.mean()
                row.update({f"r2_transfer_{o}": _r2(to, po), f"r2_own_{o}": _r2(to, own),
                            f"r2_anom_transfer_{o}": _r2(to - to.mean(), po - po.mean()),
                            f"true_shift_{o}": float(d_true), f"pred_shift_{o}": float(po.mean() - pr.mean())})
                if o != "twin":
                    row[f"shift_capture_{o}"] = float((po.mean() - pr.mean()) / d_true) if abs(d_true) > 0 else np.nan
                own_r2 = row[f"r2_own_{o}"]
                row[f"transfer_ratio_{o}"] = row[f"r2_transfer_{o}"] / own_r2 if own_r2 and own_r2 > 0 else np.nan
            rows.append(row)
    return rows


def _nearest(anchors: np.ndarray, pool: np.ndarray, chunk: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    a = torch.from_numpy(np.ascontiguousarray(anchors, dtype=np.float32))
    b = torch.from_numpy(np.ascontiguousarray(pool, dtype=np.float32))
    idx, dist = [], []
    for s in range(0, len(a), chunk):
        d = torch.cdist(a[s:s + chunk], b)
        v, i = d.min(dim=1)
        idx.append(i.numpy())
        dist.append(v.numpy())
    return np.concatenate(idx), np.concatenate(dist)


def _tile_quantile(y: np.ndarray, q: float) -> float:
    return float(np.quantile(y.ravel(), q))


def a2_pairs(Z: dict, pred: dict | None, samples: dict, names: list[str], variables: list[str], space: slice,
             ref: str = "hist", anchors_from: tuple[str, ...] = ("hist", "twin", "early", "late"),
             n_anchors: int = 5000, seed: int = 0, season_days: int = 30,
             pr_quantile: float = 0.99) -> tuple[list[dict], list[dict]]:
    """Nearest historical neighbour of every anchor state in the given latent subspace (A2).

    Pool = reference points of fold 0; anchors = fold-1 points of every period (for ``ref`` itself
    these are held-out historical states: the reference for distances and the 0-shift null)."""
    rng = np.random.default_rng(seed)
    f = {p: samples[f"{p}_fold"] for p in Z}
    pool_idx = np.nonzero(f[ref] == 0)[0]
    pool, *_ = _std(Z[ref][pool_idx, space])
    mean, sd = Z[ref][pool_idx, space].mean(axis=0), Z[ref][pool_idx, space].std(axis=0)
    sd = np.where(sd > 1e-8, sd, 1.0)
    desc_ref = samples[f"{ref}_desc"][pool_idx]
    y_ref = samples[f"{ref}_y"][pool_idx]
    p_ref = pred[ref][pool_idx] if pred else None
    match_rows, var_rows = [], []
    base_dist = None
    for period in [a for a in anchors_from if a in Z]:
        cand = np.nonzero(f[period] == 1)[0]
        a_idx = np.sort(rng.choice(cand, size=min(n_anchors, len(cand)), replace=False))
        j, dist = _nearest((Z[period][a_idx, space] - mean) / sd, pool)
        if period == ref:
            base_dist = float(np.median(dist))
        doy_a, doy_m = samples[f"{period}_doy"][a_idx].astype(int), samples[f"{ref}_doy"][pool_idx][j].astype(int)
        ddoy = np.abs(doy_a - doy_m)
        ddoy = np.minimum(ddoy, 365 - ddoy)
        match_rows.append({"anchors": period, "n": len(a_idx), "nn_dist_median": float(np.median(dist)),
                           "same_patch": float(np.mean(samples[f"{period}_patch"][a_idx] == samples[f"{ref}_patch"][pool_idx][j])),
                           "same_season": float(np.mean(ddoy <= season_days)),
                           "abs_dlat_mean": float(np.mean(np.abs(samples[f"{period}_lat"][a_idx] - samples[f"{ref}_lat"][pool_idx][j])))})
        desc_a, desc_m = samples[f"{period}_desc"][a_idx], desc_ref[j]
        for v in variables:
            if v not in names:
                continue
            c = names.index(v)
            var_rows.append(_kept(period, v, desc_a[:, c], desc_m[:, c], desc_ref[:, c]))
        y_a, y_m = samples[f"{period}_y"][a_idx], y_ref[j]
        var_rows.append(_kept(period, "pr_true_mean", y_a.mean(axis=1), y_m.mean(axis=1), y_ref.mean(axis=1)))
        var_rows.append(_kept_q(period, "pr_true_q", y_a, y_m, y_ref, pr_quantile))
        if pred:
            q_a, q_m = pred[period][a_idx], p_ref[j]
            var_rows.append(_kept(period, "pr_pred_mean", q_a.mean(axis=1), q_m.mean(axis=1), p_ref.mean(axis=1)))
            var_rows.append(_kept_q(period, "pr_pred_q", q_a, q_m, p_ref, pr_quantile))
    for row in match_rows:
        row["dist_ratio_to_ref"] = row["nn_dist_median"] / base_dist if base_dist else np.nan
    return match_rows, var_rows


def _kept(period: str, var: str, a: np.ndarray, m: np.ndarray, pool: np.ndarray) -> dict:
    clim = float(a.mean() - pool.mean())
    pair = float(a.mean() - m.mean())
    r = float(np.corrcoef(a, m)[0, 1]) if a.std() > 0 and m.std() > 0 else np.nan
    return {"anchors": period, "var": var, "clim_shift": clim, "pair_shift": pair,
            "kept_frac": pair / clim if abs(clim) > 0 else np.nan, "pair_corr": r}


def _kept_q(period: str, var: str, a: np.ndarray, m: np.ndarray, pool: np.ndarray, q: float) -> dict:
    qa, qm, qp = _tile_quantile(a, q), _tile_quantile(m, q), _tile_quantile(pool, q)
    return {"anchors": period, "var": f"{var}{int(round(q * 1000)) / 10:g}", "clim_shift": qa - qp,
            "pair_shift": qa - qm, "kept_frac": (qa - qm) / (qa - qp) if abs(qa - qp) > 0 else np.nan,
            "pair_corr": np.nan}


def analyse_latent_physics(dcfg: dict, tag: str = "v1", logger=None, overwrite: bool = False,
                           only: list[str] | None = None) -> Path:
    logger = logger or get_logger("climlaw.latent_physics")
    lcfg = dcfg.get("latent_physics", {})
    root = Path(dcfg["paths"]["results"]) / dcfg["experiment"] / lcfg.get("dir", "latent_physics")
    out = root / f"analysis_{tag}"
    files = ("a1_classifier.csv", "a1_probes.csv", "a2_matching.csv", "a2_pairs.csv", "a3_probes.csv")
    if any((out / f).exists() for f in files) and not overwrite:
        raise FileExistsError(f"{out} already holds results (use another --tag or --overwrite)")
    ensure_dir(out)
    with np.load(root / "samples.npz", allow_pickle=False) as fh:
        samples = {k: fh[k] for k in fh.files}
    names = [str(s) for s in samples["desc_names"]]
    periods = [str(s) for s in samples["periods"]]
    probe_list = list(lcfg.get("probe_targets", ["tas_c", "huss_c", "hus850_c", "tlayer850_500_c", "rh_sfc_c",
                                                 "mse_sfc_c", "psl_c", "sfcWind_c", "pr_mean", "pr_max"]))
    pair_vars = list(lcfg.get("pair_variables", ["tas_c", "huss_c", "hus850_c", "tlayer850_500_c", "rh_sfc_c",
                                                 "mse_sfc_c", "tas_w", "huss_w"]))
    targets_by_period = {p: probe_targets(samples, p, names, probe_list) for p in periods}
    targets = {t: {p: targets_by_period[p][t] for p in periods} for t in targets_by_period[periods[0]]}
    rows = {f: [] for f in files}
    for path in sorted((root / "reps").glob("*.npz")):
        key = path.stem
        if only and not any(key.startswith(o + "_seed") for o in only):
            continue
        name, seed = key.rsplit("_seed", 1)
        with np.load(path, allow_pickle=False) as fh:
            rep = {k: fh[k] for k in fh.files}
        Z = {p: rep[f"{p}_z"].astype(np.float64) for p in periods if f"{p}_z" in rep}
        pred = {p: rep[f"{p}_pred"] for p in periods if f"{p}_pred" in rep} or None
        dim = next(iter(Z.values())).shape[1]
        spaces = subspaces(int(rep["read_dims"]), dim)
        tag_row = {"name": name, "seed": int(seed)}
        logger.info("%s seed %s: %d dims (read %d)", name, seed, dim, int(rep["read_dims"]))
        clf, probes = a1_where(Z, samples, targets, spaces)
        rows["a1_classifier.csv"] += [{**tag_row, **r} for r in clf]
        rows["a1_probes.csv"] += [{**tag_row, **r} for r in probes]
        rows["a3_probes.csv"] += [{**tag_row, **r} for r in a3_invariance(Z, samples, targets, spaces)]
        for space in [s for s in ("read", "full") if s in spaces]:
            match, var = a2_pairs(Z, pred, samples, names, pair_vars, spaces[space],
                                  n_anchors=int(lcfg.get("n_anchors", 5000)), seed=int(lcfg.get("seed", 1)))
            rows["a2_matching.csv"] += [{**tag_row, "space": space, **r} for r in match]
            rows["a2_pairs.csv"] += [{**tag_row, "space": space, **r} for r in var]
    for fname, r in rows.items():
        pd.DataFrame(r).to_csv(out / fname, index=False)
    logger.info("Latent-physics analyses written to %s", out)
    return out
