"""Variable-wise standardisation fitted on the historical training period only.

As in the Columbia pipeline: one mean/std per physical variable over all grid points, and
``log1p`` applied first to precipitation (stored in mm/day).
"""

from __future__ import annotations

from pathlib import Path
from typing import Iterable

import numpy as np

from ..utils import load_json, save_json


class Normalizer:
    def __init__(self, stats: dict[str, tuple[float, float]], log1p: Iterable[str] = ()) -> None:
        self.stats = {k: (float(m), float(s)) for k, (m, s) in stats.items()}
        self.log1p = set(log1p)

    # ------------------------------------------------------------------ fitting / io
    @classmethod
    def fit_from_store(cls, store, names: list[str], t_idx: np.ndarray, log1p: Iterable[str] = (),
                       chunk: int = 256) -> "Normalizer":
        log1p = set(log1p)
        stats = {}
        t_idx = np.asarray(t_idx)
        for name in names:
            total, total_sq, count = 0.0, 0.0, 0
            for s in range(0, len(t_idx), chunk):
                x = store.read(name, t_idx[s:s + chunk], dtype=np.float64)
                if name in log1p:
                    x = np.log1p(np.maximum(x, 0.0))
                finite = np.isfinite(x)
                total += float(x[finite].sum())
                total_sq += float((x[finite] ** 2).sum())
                count += int(finite.sum())
            if count == 0:
                raise ValueError(f"No finite values to fit normalisation of {name!r}")
            mean = total / count
            var = max(total_sq / count - mean ** 2, 0.0)
            std = float(np.sqrt(var)) if var > 0 else 1.0
            stats[name] = (mean, std)
        return cls(stats, log1p)

    def to_dict(self) -> dict:
        return {"stats": {k: list(v) for k, v in self.stats.items()}, "log1p": sorted(self.log1p)}

    @classmethod
    def from_dict(cls, d: dict) -> "Normalizer":
        return cls({k: tuple(v) for k, v in d["stats"].items()}, d.get("log1p", []))

    def save(self, path: str | Path) -> None:
        save_json(self.to_dict(), path)

    @classmethod
    def load(cls, path: str | Path) -> "Normalizer":
        return cls.from_dict(load_json(path))

    # ------------------------------------------------------------------ transforms
    def transform(self, name: str, x: np.ndarray) -> np.ndarray:
        mean, std = self.stats[name]
        x = np.asarray(x, dtype=np.float32)
        if name in self.log1p:
            x = np.log1p(np.maximum(x, 0.0))
        return ((x - mean) / std).astype(np.float32)

    def inverse(self, name: str, x: np.ndarray) -> np.ndarray:
        mean, std = self.stats[name]
        x = np.asarray(x, dtype=np.float32) * std + mean
        if name in self.log1p:
            x = np.expm1(x)
        return x.astype(np.float32)
