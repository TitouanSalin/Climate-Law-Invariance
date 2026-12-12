"""Pieces shared by all models: historical-frame latent normalisation and physical output bounds."""

from __future__ import annotations

import torch
from torch import nn


class HistFrameNorm(nn.Module):
    """Standardise latents in the historical frame.

    Training: mean / variance of the *historical* rows of the batch (the first ``n_ref`` rows), with
    gradients through the statistics as in batch normalisation, so the latent scale is fixed by
    construction and cannot drift; the warm climate is free to shift relative to it.  Evaluation:
    running statistics accumulated on historical rows only.  No learnable affine parameters.
    """

    def __init__(self, dim: int, momentum: float = 0.05, eps: float = 1e-6) -> None:
        super().__init__()
        self.momentum, self.eps = momentum, eps
        self.register_buffer("running_mean", torch.zeros(dim))
        self.register_buffer("running_var", torch.ones(dim))

    def _denominator(self, var: torch.Tensor) -> torch.Tensor:
        # Floor *relative* to the mean variance: the normalisation stays exactly scale-invariant, so shrinking
        # the raw latent cannot reduce an alignment loss computed on the normalised latent (an absolute eps of
        # 1e-5 reopened that shortcut once the raw variance fell below it).
        return torch.sqrt(var + self.eps * var.mean().detach() + 1e-30)

    def forward(self, z: torch.Tensor, n_ref: int | None = None) -> torch.Tensor:
        if self.training and n_ref:
            ref = z[:n_ref]
            mean, var = ref.mean(dim=0), ref.var(dim=0, unbiased=False)
            with torch.no_grad():
                self.running_mean.lerp_(mean.detach(), self.momentum)
                self.running_var.lerp_(var.detach(), self.momentum)
        else:
            mean, var = self.running_mean, self.running_var
        return (z - mean) / self._denominator(var)


class OutputBounds:
    """Mixin: clip predictions to physical bounds given in normalised target units (e.g. precipitation
    between 0 and twice the historical maximum, in log space)."""

    out_lo: float | None = None
    out_hi: float | None = None

    def set_output_bounds(self, lo: float | None, hi: float | None) -> None:
        self.out_lo, self.out_hi = lo, hi

    def bound(self, y: torch.Tensor) -> torch.Tensor:
        if self.out_lo is None and self.out_hi is None:
            return y
        return torch.clamp(y, min=self.out_lo, max=self.out_hi)
