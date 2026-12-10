"""Model zoo: CERA family, simple MLP baseline and ClimaX."""

from __future__ import annotations

from .baseline import MLPBaseline
from .cera import CERAModel


def build_model(cfg: dict, data):
    """Instantiate the model described by ``cfg['model']`` for a :class:`PatchDataset`.

    Predictions are clipped to the physical bounds of the target when the dataset defines them
    (``dataset.target_cap``)."""
    mcfg = cfg["model"]
    kind = mcfg.get("kind", "cera")
    if kind == "cera":
        model = CERAModel(data.in_channels, data.spatial_shape, data.n_out, data.n_control, mcfg)
    elif kind == "mlp_baseline":
        model = MLPBaseline(data.in_channels, data.spatial_shape, data.n_out, mcfg)
    elif kind == "climax":
        from .climax import ClimaXModel

        model = ClimaXModel(data.inputs, getattr(data, "input_grid", data.grid), data.n_out, data.n_control, mcfg)
    else:
        raise ValueError(f"Unknown model kind {kind!r}")
    bounds = data.target_bounds() if hasattr(data, "target_bounds") else None
    if bounds is not None and hasattr(model, "set_output_bounds"):
        model.set_output_bounds(*bounds)
    return model


__all__ = ["CERAModel", "MLPBaseline", "build_model"]
