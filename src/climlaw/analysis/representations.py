"""Representations compared in D1/D2.

* trained models (NoAlign, CERA-marginal, CERA-SWD, CERA-SWDN, CERA-SINDy, ClimaX): their
  analysis latent (aligned dims for the CERA family, the 64-d head latent for ClimaX);
* untrained random encoder (architecture prior only) — handled as a run with max_epochs = 0;
* ``raw``: the normalised input patch itself (flattened);
* ``physics``: physically motivated per-grid-point features in the spirit of the Columbia
  "candidate invariants" (relative humidity, wind shear, wind speed, stability, layer temperature,
  moist static energy, specific humidity).
"""

from __future__ import annotations

import numpy as np
import torch

from ..data.store import CP, LV, relative_humidity

PHYSICS_FEATURES = ["rh_sfc", "shear_u", "shear_v", "shear_mag", "wind850", "wind500",
                    "stab_sfc_layer", "tlayer850_500", "mse_sfc", "hus850", "hus500"]


def physics_features(data, x_norm: np.ndarray) -> np.ndarray:
    phys = data.physical_inputs(x_norm)
    ch = {name: phys[:, i] for i, name in enumerate(data.inputs)}
    required = {"huss", "tas", "psl", "ua850", "va850", "ua500", "va500", "tlayer850_500", "hus850", "hus500"}
    missing = required - set(ch)
    if missing:
        raise KeyError(f"physics features need input channels {sorted(missing)}")
    feats = [
        relative_humidity(ch["huss"], ch["tas"], ch["psl"]),
        ch["ua500"] - ch["ua850"],
        ch["va500"] - ch["va850"],
        np.hypot(ch["ua500"] - ch["ua850"], ch["va500"] - ch["va850"]),
        np.hypot(ch["ua850"], ch["va850"]),
        np.hypot(ch["ua500"], ch["va500"]),
        ch["tas"] - ch["tlayer850_500"],
        ch["tlayer850_500"],
        (CP * ch["tas"] + LV * ch["huss"] / 1000.0) / 1000.0,
        ch["hus850"],
        ch["hus500"],
    ]
    out = np.stack(feats, axis=1)
    return out.reshape(out.shape[0], -1).astype(np.float32)


class Representer:
    """Callable mapping a batch dict (numpy) to an analysis representation (B, d)."""

    name: str = "representation"
    has_predictor: bool = False

    def __call__(self, batch: dict) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError

    def predict(self, batch: dict) -> np.ndarray:  # pragma: no cover - interface
        raise NotImplementedError


class ModelRepresenter(Representer):
    def __init__(self, model, device, name: str = "model", has_predictor: bool = True) -> None:
        self.model, self.device, self.name, self.has_predictor = model, device, name, has_predictor

    def _tensors(self, batch: dict):
        x = torch.from_numpy(np.ascontiguousarray(batch["x"])).to(self.device)
        p = torch.from_numpy(np.ascontiguousarray(batch["p"])).to(self.device)
        u = torch.from_numpy(np.ascontiguousarray(batch["u"])).to(self.device)
        return x, p, u

    @torch.no_grad()
    def __call__(self, batch: dict) -> np.ndarray:
        x, p, u = self._tensors(batch)
        z = self.model.encode(x, p, u)
        return self.model.analysis_latent(z).float().cpu().numpy()

    @torch.no_grad()
    def predict(self, batch: dict) -> np.ndarray:
        x, p, u = self._tensors(batch)
        return self.model.predict(x, p, u).float().cpu().numpy()


class BaselineRepresenter(Representer):
    def __init__(self, kind: str, data) -> None:
        if kind not in ("raw", "physics"):
            raise ValueError(f"Unknown baseline representation {kind!r}")
        self.kind, self.data, self.name = kind, data, kind

    def __call__(self, batch: dict) -> np.ndarray:
        if self.kind == "raw":
            return batch["x"].reshape(batch["x"].shape[0], -1).astype(np.float32)
        return physics_features(self.data, batch["x"])
