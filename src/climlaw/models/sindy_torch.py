"""Differentiable sparse latent dynamics for CERA-SINDy ("aligning laws, not distributions").

Discrete-time SINDy with control (Brunton et al. 2016; Champion et al. 2019 for the joint
learning of coordinates):    y_{t+1} - y_t = Theta(y_t, u_t) Xi

* ``PolynomialLibrary`` — monomials of the state up to ``degree`` (+ bias) and the control inputs
  (linear), with readable term names.
* ``SparseDynamics`` — coefficients ``Xi``; ``shared=True`` uses one Xi for all climates (law
  alignment), ``shared=False`` one Xi per climate (ablation: same capacity, no invariance).
  Sparsity: L1 penalty + sequential thresholding through a binary mask.
"""

from __future__ import annotations

from itertools import combinations_with_replacement

import torch
from torch import nn


class PolynomialLibrary(nn.Module):
    def __init__(self, n_state: int, n_control: int = 0, degree: int = 2, include_bias: bool = True,
                 state_names: list[str] | None = None, control_names: list[str] | None = None) -> None:
        super().__init__()
        if degree < 1 or degree > 3:
            raise ValueError("degree must be 1, 2 or 3")
        self.n_state, self.n_control, self.degree, self.include_bias = n_state, n_control, degree, include_bias
        state_names = state_names or [f"y{i}" for i in range(n_state)]
        control_names = control_names or [f"u{i}" for i in range(n_control)]
        self.monomials: list[tuple[int, ...]] = []
        for deg in range(1, degree + 1):
            self.monomials.extend(combinations_with_replacement(range(n_state), deg))
        names = ["1"] if include_bias else []
        names += ["*".join(state_names[i] for i in mono) for mono in self.monomials]
        names += list(control_names)
        self.names = names

    @property
    def n_terms(self) -> int:
        return len(self.names)

    def forward(self, y: torch.Tensor, u: torch.Tensor | None = None) -> torch.Tensor:
        cols = []
        if self.include_bias:
            cols.append(torch.ones(y.shape[0], 1, device=y.device, dtype=y.dtype))
        for mono in self.monomials:
            term = y[:, mono[0]]
            for i in mono[1:]:
                term = term * y[:, i]
            cols.append(term[:, None])
        if self.n_control:
            if u is None or u.shape[1] != self.n_control:
                raise ValueError(f"Library expects {self.n_control} control inputs")
            cols.append(u)
        return torch.cat(cols, dim=1)


class SparseDynamics(nn.Module):
    def __init__(self, library: PolynomialLibrary, n_state: int, n_sets: int = 1, init_scale: float = 1e-3) -> None:
        super().__init__()
        self.library = library
        self.n_state = n_state
        self.n_sets = n_sets
        self.xi = nn.Parameter(init_scale * torch.randn(n_sets, library.n_terms, n_state))
        self.register_buffer("mask", torch.ones(n_sets, library.n_terms, n_state))

    def coefficients(self) -> torch.Tensor:
        return self.xi * self.mask

    def forward(self, y: torch.Tensor, u: torch.Tensor | None, climate: int = 0) -> torch.Tensor:
        k = 0 if self.n_sets == 1 else int(climate)
        return self.library(y, u) @ self.coefficients()[k]

    def l1(self) -> torch.Tensor:
        return self.coefficients().abs().mean()

    @torch.no_grad()
    def threshold_(self, tau: float) -> int:
        keep = (self.xi.abs() >= tau).to(self.mask.dtype)
        self.mask.mul_(keep)
        self.xi.mul_(self.mask)
        return int(self.mask.sum().item())

    def n_active(self) -> int:
        return int(self.mask.sum().item())

    def table(self) -> list[dict]:
        coef = self.coefficients().detach().cpu()
        rows = []
        for s in range(self.n_sets):
            for i, name in enumerate(self.library.names):
                for j in range(self.n_state):
                    value = float(coef[s, i, j])
                    if value != 0.0:
                        rows.append({"set": s, "term": name, "target": f"y{j}", "coef": value})
        return rows


def dynamics_loss(dyn: SparseDynamics, pairs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
                  eps: float = 1e-6) -> torch.Tensor:
    """Fraction of unexplained increment variance, averaged over climates.

    ``pairs`` = [(z_t, z_{t+1}, u_t) for each climate]; the first entry is the historical climate,
    whose batch mean/std define a common frame of reference for *all* climates (so climates may
    keep different distributions — only the evolution law is shared).  Normalising by the
    historical statistics also removes the latent-shrinkage shortcut.
    """
    z_ref = pairs[0][0]
    mu = z_ref.mean(dim=0, keepdim=True)
    sd = z_ref.std(dim=0, keepdim=True) + eps
    total = z_ref.new_zeros(())
    for c, (z_t, z_t1, u_t) in enumerate(pairs):
        y_t, y_t1 = (z_t - mu) / sd, (z_t1 - mu) / sd
        incr = y_t1 - y_t
        pred = dyn(y_t, u_t, climate=c)
        total = total + ((incr - pred) ** 2).mean() / (incr.pow(2).mean() + eps)
    return total / len(pairs)
