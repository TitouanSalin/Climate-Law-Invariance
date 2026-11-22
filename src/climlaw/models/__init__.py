"""Model zoo: CERA family and ClimaX."""

from __future__ import annotations

from .cera import CERAModel


def build_model(cfg: dict, data):
    """Instantiate the model described by ``cfg['model']`` for a :class:`PatchDataset`."""
    mcfg = cfg["model"]
    kind = mcfg.get("kind", "cera")
    if kind == "cera":
        return CERAModel(data.in_channels, data.spatial_shape, data.n_out, data.n_control, mcfg)
    if kind == "climax":
        from .climax import ClimaXModel

        return ClimaXModel(data.inputs, data.grid, data.n_out, data.n_control, mcfg)
    raise ValueError(f"Unknown model kind {kind!r}")


__all__ = ["CERAModel", "build_model"]
