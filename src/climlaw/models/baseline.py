"""Simple baseline of the original project (``exp5_baseline_simple``): an MLP predictor applied
directly to the flattened raw input window (no autoencoder, no alignment), trained with historical
labels only.  Same depth/width as the CERA predictor (5 x 128, LeakyReLU 0.1).  Its last hidden
layer (128-d) is the representation analysed by D1/D2.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from .common import OutputBounds


class MLPBaseline(OutputBounds, nn.Module):
    uses_unlabeled = False
    needs_pairs = False

    def __init__(self, in_channels: int, spatial_shape: tuple[int, int], n_out: int, mcfg: dict) -> None:
        super().__init__()
        pc = mcfg.get("predictor", {}) or {}
        hidden, n_hidden = int(pc.get("hidden_dim", 128)), int(pc.get("n_hidden", 5))
        d, layers = int(in_channels * spatial_shape[0] * spatial_shape[1]), []
        for _ in range(n_hidden):
            layers += [nn.Linear(d, hidden), nn.LeakyReLU(negative_slope=0.1)]
            d = hidden
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(d, n_out)

    def encode(self, x: torch.Tensor, p=None, u=None) -> torch.Tensor:
        return self.body(torch.flatten(x, start_dim=1))

    def analysis_latent(self, z: torch.Tensor) -> torch.Tensor:
        return z

    def predict_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        return self.bound(self.head(z))

    def predict(self, x: torch.Tensor, p=None, u=None) -> torch.Tensor:
        return self.predict_from_latent(self.encode(x))

    def losses(self, batch: dict) -> dict:
        loss = F.mse_loss(self.predict(batch["x_h"]), batch["y_h"])
        return {"total": loss, "pred": loss}

    def optimizer_param_groups(self, lr: float, weight_decay: float) -> list[dict]:
        return [{"params": list(self.parameters()), "lr": lr, "weight_decay": weight_decay}]

    def checkpoint_state(self) -> dict:
        return self.state_dict()

    def load_checkpoint_state(self, state: dict) -> None:
        self.load_state_dict(state)
