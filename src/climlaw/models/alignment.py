"""Distribution-alignment losses between historical and warm-climate latent batches.

* ``marginal`` — per-dimension 1-D Wasserstein-1 (sorted samples) averaged over dimensions.  This is
  the original CERA choice (Liu & O'Gorman: EMD computed separately for each latent channel and
  level, then averaged): only the *marginals* along the coordinate axes are matched.
* ``swd``      — sliced Wasserstein (random directions): matches the *joint* distribution.
* ``swdn``     — SWD after normalising both batches with the historical batch mean / RMS, which
  prevents the encoder from reducing the loss by shrinking the latent.

Both batches must have the same size (the trainer always uses equal halves).
"""

from __future__ import annotations

import torch


def sliced_wasserstein(z_a: torch.Tensor, z_b: torch.Tensor, n_projections: int = 64,
                       eps: float = 1e-12, generator: torch.Generator | None = None) -> torch.Tensor:
    d = z_a.shape[1]
    directions = torch.randn(n_projections, d, device=z_a.device, dtype=z_a.dtype, generator=generator)
    directions = directions / (directions.norm(dim=1, keepdim=True) + eps)
    pa, _ = torch.sort(z_a @ directions.T, dim=0)
    pb, _ = torch.sort(z_b @ directions.T, dim=0)
    m = min(pa.shape[0], pb.shape[0])
    if m == 0:
        return z_a.new_zeros(())
    return (pa[:m] - pb[:m]).abs().mean()


def normalized_sliced_wasserstein(z_a: torch.Tensor, z_b: torch.Tensor, n_projections: int = 64,
                                  eps: float = 1e-8, generator: torch.Generator | None = None) -> torch.Tensor:
    """SWDN: both batches standardised with the *historical* batch mean and per-dim RMS."""
    mu = z_a.mean(dim=0)
    rms = (z_a ** 2).mean(dim=0).sqrt()
    return sliced_wasserstein((z_a - mu) / (rms + eps), (z_b - mu) / (rms + eps), n_projections,
                              generator=generator)


def marginal_wasserstein(z_a: torch.Tensor, z_b: torch.Tensor, **_) -> torch.Tensor:
    sa, _ = torch.sort(z_a, dim=0)
    sb, _ = torch.sort(z_b, dim=0)
    m = min(sa.shape[0], sb.shape[0])
    if m == 0:
        return z_a.new_zeros(())
    return (sa[:m] - sb[:m]).abs().mean()


ALIGNMENT_LOSSES = {
    "marginal": marginal_wasserstein,
    "swd": sliced_wasserstein,
    "swdn": normalized_sliced_wasserstein,
}


def alignment_loss(method: str, z_a: torch.Tensor, z_b: torch.Tensor, n_projections: int = 64) -> torch.Tensor:
    if method in (None, "none"):
        return z_a.new_zeros(())
    if method not in ALIGNMENT_LOSSES:
        raise ValueError(f"Unknown alignment method {method!r}; choose from none/{'/'.join(ALIGNMENT_LOSSES)}")
    fn = ALIGNMENT_LOSSES[method]
    if method == "marginal":
        return fn(z_a, z_b)
    return fn(z_a, z_b, n_projections=n_projections)
