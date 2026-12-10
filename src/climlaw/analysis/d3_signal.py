"""D3 — does a model preserve the climate-change signal of its target?

Pushforward argument: the predictor reads only the aligned latent, so perfectly aligned latent
distributions force *identical predicted distributions* in both climates.  D3 measures how much of
the true change of the target distribution between the reference period (hist test years) and an
OOD period (ssp585 2071-2100) is reproduced by the predictions:

* quantile changes  Dq_true, Dq_pred and the signal ratio  rho_q = Dq_pred / Dq_true
  (1 = signal preserved, 0 = erased);
* W1 ratio  W1(pred_ref, pred_ood) / W1(true_ref, true_ood) on the (transformed) distributions;
* per-patch change of the 99th percentile (%) and its scaling with local warming (%/K, using the
  true patch-mean near-surface temperature), true vs predicted — cf. Clausius-Clapeyron ~7 %/K;
* standard skill: R^2, RMSE and RMSE on extremes (true >= 10 mm/day) per period.

Distributions are accumulated as fixed-bin histograms (memory-light, streaming).
"""

from __future__ import annotations

import numpy as np


class SignalAccumulator:
    def __init__(self, edges: np.ndarray, n_patches: int, transform: str = "log1p",
                 extreme_threshold: float | None = None) -> None:
        self.edges = np.asarray(edges, dtype=np.float64)
        self.n_bins = len(self.edges) - 1
        self.n_patches = int(n_patches)
        self.transform = transform
        self.extreme_threshold = extreme_threshold
        self.count_true = np.zeros(self.n_bins, np.int64)
        self.count_pred = np.zeros(self.n_bins, np.int64)
        self.patch_true = np.zeros((self.n_patches, self.n_bins), np.int64)
        self.patch_pred = np.zeros((self.n_patches, self.n_bins), np.int64)
        self.sums = np.zeros(6, np.float64)  # n, sum_t, sum_t2, sse, n_ext, sse_ext
        self.patch_mean_true = np.zeros(self.n_patches, np.float64)
        self.patch_mean_pred = np.zeros(self.n_patches, np.float64)
        self.patch_n = np.zeros(self.n_patches, np.int64)

    def _t(self, x: np.ndarray) -> np.ndarray:
        return np.log1p(np.maximum(x, 0.0)) if self.transform == "log1p" else x

    def _bins(self, x: np.ndarray) -> np.ndarray:
        v = np.clip(self._t(x), self.edges[0], np.nextafter(self.edges[-1], -np.inf))
        return np.clip(np.searchsorted(self.edges, v, side="right") - 1, 0, self.n_bins - 1)

    def update(self, y_true: np.ndarray, y_pred: np.ndarray, patch_ids: np.ndarray) -> None:
        """``y_true``/``y_pred`` (B, n_out) in physical units, ``patch_ids`` (B,)."""
        y_true = np.asarray(y_true, dtype=np.float64)
        y_pred = np.asarray(y_pred, dtype=np.float64)
        bt, bp = self._bins(y_true), self._bins(y_pred)
        self.count_true += np.bincount(bt.ravel(), minlength=self.n_bins)
        self.count_pred += np.bincount(bp.ravel(), minlength=self.n_bins)
        pid = np.repeat(np.asarray(patch_ids)[:, None], y_true.shape[1], axis=1)
        flat = self.n_patches * self.n_bins
        self.patch_true += np.bincount((pid * self.n_bins + bt).ravel(), minlength=flat).reshape(self.n_patches, -1)
        self.patch_pred += np.bincount((pid * self.n_bins + bp).ravel(), minlength=flat).reshape(self.n_patches, -1)
        err2 = (y_true - y_pred) ** 2
        self.sums[0] += y_true.size
        self.sums[1] += y_true.sum()
        self.sums[2] += (y_true ** 2).sum()
        self.sums[3] += err2.sum()
        if self.extreme_threshold is not None:
            ext = y_true >= self.extreme_threshold
            self.sums[4] += ext.sum()
            self.sums[5] += err2[ext].sum()
        np.add.at(self.patch_mean_true, patch_ids, y_true.mean(axis=1))
        np.add.at(self.patch_mean_pred, patch_ids, y_pred.mean(axis=1))
        np.add.at(self.patch_n, patch_ids, 1)

    def to_dict(self, prefix: str) -> dict:
        return {f"{prefix}_{k}": getattr(self, k) for k in
                ("edges", "count_true", "count_pred", "patch_true", "patch_pred", "sums",
                 "patch_mean_true", "patch_mean_pred", "patch_n")} | {
            f"{prefix}_meta": np.array([self.transform, str(self.extreme_threshold)])}

    @classmethod
    def from_dict(cls, d: dict, prefix: str) -> "SignalAccumulator":
        transform, ext = (str(v) for v in d[f"{prefix}_meta"])
        acc = cls(d[f"{prefix}_edges"], d[f"{prefix}_patch_true"].shape[0], transform,
                  None if ext == "None" else float(ext))
        for k in ("count_true", "count_pred", "patch_true", "patch_pred", "sums", "patch_mean_true",
                  "patch_mean_pred", "patch_n"):
            setattr(acc, k, np.array(d[f"{prefix}_{k}"]))
        return acc

    def inverse(self, v: np.ndarray) -> np.ndarray:
        return np.expm1(v) if self.transform == "log1p" else v

    def skill(self) -> dict:
        n, s1, s2, sse, n_ext, sse_ext = self.sums
        sst = s2 - s1 ** 2 / n if n else np.nan
        return {"r2": 1 - sse / sst if sst > 0 else np.nan, "rmse": float(np.sqrt(sse / n)) if n else np.nan,
                "rmse_extreme": float(np.sqrt(sse_ext / n_ext)) if n_ext else np.nan, "n_extreme": int(n_ext)}


def quantiles_from_counts(counts: np.ndarray, edges: np.ndarray, qs) -> np.ndarray:
    """Quantiles (in the binned/transformed space) by linear interpolation of the histogram CDF."""
    counts = np.asarray(counts, dtype=np.float64)
    total = counts.sum()
    if total == 0:
        return np.full(len(qs), np.nan)
    cdf = np.concatenate([[0.0], np.cumsum(counts) / total])
    return np.interp(np.asarray(qs, dtype=np.float64), cdf, edges)


def w1_from_counts(c1: np.ndarray, c2: np.ndarray, edges: np.ndarray) -> float:
    F1 = np.cumsum(c1) / max(c1.sum(), 1)
    F2 = np.cumsum(c2) / max(c2.sum(), 1)
    return float(np.sum(np.abs(F1 - F2) * np.diff(edges)))


def d3_metrics(ref: SignalAccumulator, ood: SignalAccumulator, qs=(0.5, 0.9, 0.99, 0.999),
               dT_patch: np.ndarray | None = None, patch_q: float = 0.99, min_wet: float | None = None,
               noise: dict | None = None, noise_factor: float = 2.0) -> dict:
    """``noise[q]``: internal-variability scale of the quantile change (|q_twin - q_hist| over the
    reference years); the signal ratio is flagged informative when |true change| > noise_factor * noise."""
    out = {}
    for name, acc in (("ref", ref), ("ood", ood)):
        for k, v in acc.skill().items():
            out[f"{k}_{name}"] = v
    q_t_ref = ref.inverse(quantiles_from_counts(ref.count_true, ref.edges, qs))
    q_t_ood = ood.inverse(quantiles_from_counts(ood.count_true, ood.edges, qs))
    q_p_ref = ref.inverse(quantiles_from_counts(ref.count_pred, ref.edges, qs))
    q_p_ood = ood.inverse(quantiles_from_counts(ood.count_pred, ood.edges, qs))
    for i, q in enumerate(qs):
        tag = f"q{q * 100:g}".replace(".", "p")
        d_true, d_pred = q_t_ood[i] - q_t_ref[i], q_p_ood[i] - q_p_ref[i]
        out[f"{tag}_true_ref"], out[f"{tag}_true_ood"] = q_t_ref[i], q_t_ood[i]
        out[f"{tag}_pred_ref"], out[f"{tag}_pred_ood"] = q_p_ref[i], q_p_ood[i]
        out[f"delta_{tag}_true"], out[f"delta_{tag}_pred"] = d_true, d_pred
        out[f"signal_ratio_{tag}"] = d_pred / d_true if abs(d_true) > 1e-9 else np.nan
        out[f"abs_err_change_{tag}"] = d_pred - d_true  # mm/day, defined even when the true change is ~0
        if noise is not None and q in noise:
            out[f"noise_{tag}"] = float(noise[q])
            out[f"informative_{tag}"] = bool(abs(d_true) > noise_factor * float(noise[q]))
    w_true = w1_from_counts(ref.count_true, ood.count_true, ref.edges)
    w_pred = w1_from_counts(ref.count_pred, ood.count_pred, ref.edges)
    out["w1_true"], out["w1_pred"] = w_true, w_pred
    out["w1_ratio"] = w_pred / w_true if w_true > 0 else np.nan

    # Per-patch extreme-quantile change and scaling with local warming
    pct_true, pct_pred = [], []
    for p in range(ref.n_patches):
        if ref.patch_true[p].sum() == 0 or ood.patch_true[p].sum() == 0:
            pct_true.append(np.nan)
            pct_pred.append(np.nan)
            continue
        qt0 = ref.inverse(quantiles_from_counts(ref.patch_true[p], ref.edges, [patch_q]))[0]
        qt1 = ood.inverse(quantiles_from_counts(ood.patch_true[p], ood.edges, [patch_q]))[0]
        qp0 = ref.inverse(quantiles_from_counts(ref.patch_pred[p], ref.edges, [patch_q]))[0]
        qp1 = ood.inverse(quantiles_from_counts(ood.patch_pred[p], ood.edges, [patch_q]))[0]
        ok_t = qt0 > (min_wet or 0) and qt0 > 0
        ok_p = qp0 > (min_wet or 0) and qp0 > 0
        pct_true.append(100 * (qt1 / qt0 - 1) if ok_t else np.nan)
        pct_pred.append(100 * (qp1 / qp0 - 1) if ok_p else np.nan)
    pct_true, pct_pred = np.array(pct_true), np.array(pct_pred)
    out["patch_q_change_pct_true_median"] = float(np.nanmedian(pct_true)) if np.isfinite(pct_true).any() else np.nan
    out["patch_q_change_pct_pred_median"] = float(np.nanmedian(pct_pred)) if np.isfinite(pct_pred).any() else np.nan
    if dT_patch is not None:
        dT = np.asarray(dT_patch, dtype=np.float64)
        ok = np.isfinite(pct_true) & np.isfinite(pct_pred) & (dT > 0.5)
        if ok.any():
            out["scaling_pct_per_K_true"] = float(np.median(pct_true[ok] / dT[ok]))
            out["scaling_pct_per_K_pred"] = float(np.median(pct_pred[ok] / dT[ok]))
            out["scaling_ratio"] = out["scaling_pct_per_K_pred"] / out["scaling_pct_per_K_true"] \
                if abs(out["scaling_pct_per_K_true"]) > 1e-9 else np.nan
        out["dT_patch_median"] = float(np.nanmedian(dT))
    return out


def default_edges(transform: str, stats: tuple[float, float] | None = None, n_bins: int = 4000,
                  max_value: float = 2000.0, n_sigma: float = 12.0) -> np.ndarray:
    if transform == "log1p":
        return np.linspace(0.0, np.log1p(max_value), n_bins + 1)
    mean, std = stats if stats is not None else (0.0, 1.0)
    return np.linspace(mean - n_sigma * std, mean + n_sigma * std, n_bins + 1)


def twin_quantile_noise(ds_cfg: dict, qs, block_years: int = 5, periods: tuple[str, ...] = ("hist", "twin")) -> dict:
    """Internal-variability scale of the true target quantiles: standard deviation, over all
    ``block_years``-long blocks of the historical run and of its twin (6 + 6 blocks for 1985-2014),
    of the quantiles computed block by block on the patch domain.  This is the sampling spread of a
    quantile estimated over ``block_years`` years, i.e. over a period as long as the D3 reference
    (2010-2014); a true change smaller than about twice this spread cannot be told from noise."""
    from pathlib import Path

    from ..data.patches import tile_patches
    from ..data.store import BandStore

    root = Path(ds_cfg["store_dir"])
    qs = np.asarray(qs, dtype=float)
    blocks, mask = [], None
    for period in periods:
        pc_period = ds_cfg["periods"][period]
        store = BandStore(root / pc_period["store"])
        if mask is None:
            pc = ds_cfg["patch"]
            _, H, W = store.shape
            grid = tile_patches(H, W, int(pc["p_lat"]), int(pc["p_lon"]), store.lat, store.lon)
            mask = np.zeros((H, W), bool)
            for p in range(grid.n_patches):
                mask[np.ix_(grid.rows[p], grid.cols[p])] = True
        y0, y1 = (int(v) for v in pc_period["years"])
        for b0 in range(y0, y1 + 1, block_years):
            b1 = min(b0 + block_years - 1, y1)
            x = store.read(ds_cfg["target"], store.years_index(b0, b1))[:, mask]
            blocks.append(np.quantile(x[np.isfinite(x)], qs))
    blocks = np.stack(blocks)
    return {float(q): float(sd) for q, sd in zip(qs, blocks.std(axis=0, ddof=1))}
