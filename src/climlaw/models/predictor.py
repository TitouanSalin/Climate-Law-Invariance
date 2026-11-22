"""CERA predictor (5 hidden layers of 128 units, LeakyReLU 0.1), as in the Columbia code."""

from __future__ import annotations

import torch
from torch import nn


class CERAPredictor(nn.Module):
    def __init__(self, input_dim: int, output_dim: int, hidden_dim: int = 128, n_hidden: int = 5) -> None:
        super().__init__()
        layers, d = [], input_dim
        for _ in range(n_hidden):
            layers += [nn.Linear(d, hidden_dim), nn.LeakyReLU(negative_slope=0.1)]
            d = hidden_dim
        layers.append(nn.Linear(d, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)
