"""Autoencoders ported from the Columbia CERA code (CNN2D and MLP variants).

The CNN architecture is unchanged (3x3 convolutions 32-32-64(stride 2)-128, linear projection
to the latent; mirrored decoder with bilinear upsampling) but accepts any (C, H, W) input,
so the same code serves the 13 x 10 x 7 CESM2 patches and 1 x 1 x W Lorenz-96 windows.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn


class CNNEncoder(nn.Module):
    def __init__(self, in_channels: int, spatial_shape: tuple[int, int], latent_dim: int, downsample: int = 1) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.spatial_shape = tuple(int(s) for s in spatial_shape)
        layers = [nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
                  nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True)]
        ch = 32
        for i in range(max(1, int(downsample))):  # stride-2 stages: 1 = Columbia patches, 2 = 24 x 24 windows
            out = 64 if i == 0 else 128
            layers += [nn.Conv2d(ch, out, kernel_size=3, stride=2, padding=1), nn.ReLU(inplace=True)]
            ch = out
        layers += [nn.Conv2d(ch, 128, kernel_size=3, padding=1), nn.ReLU(inplace=True)]
        self.features = nn.Sequential(*layers)
        with torch.no_grad():
            fmap = self.features(torch.zeros(1, self.in_channels, *self.spatial_shape))
        self.feature_shape = tuple(int(s) for s in fmap.shape[1:])
        self.projection = nn.Linear(int(np.prod(self.feature_shape)), latent_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 2:
            x = x.reshape(x.shape[0], self.in_channels, *self.spatial_shape)
        return self.projection(torch.flatten(self.features(x), start_dim=1))


class CNNDecoder(nn.Module):
    def __init__(self, out_channels: int, spatial_shape: tuple[int, int], latent_dim: int,
                 feature_shape: tuple[int, int, int]) -> None:
        super().__init__()
        self.out_channels = int(out_channels)
        self.spatial_shape = tuple(int(s) for s in spatial_shape)
        self.feature_shape = tuple(feature_shape)
        self.project = nn.Sequential(nn.Linear(latent_dim, int(np.prod(feature_shape))), nn.ReLU(inplace=True))
        self.refine = nn.Sequential(
            nn.Conv2d(feature_shape[0], 64, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Upsample(size=self.spatial_shape, mode="bilinear", align_corners=False),
            nn.Conv2d(64, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(32, self.out_channels, kernel_size=3, padding=1),
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.project(z).reshape(z.shape[0], *self.feature_shape)
        return self.refine(x)


class MLPEncoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int, hidden: tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden
        self.net = nn.Sequential(nn.Linear(input_dim, h1), nn.ReLU(), nn.Linear(h1, h2), nn.ReLU(),
                                 nn.Linear(h2, latent_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(torch.flatten(x, start_dim=1))


class MLPDecoder(nn.Module):
    def __init__(self, latent_dim: int, out_shape: tuple[int, int, int], hidden: tuple[int, int]) -> None:
        super().__init__()
        h1, h2 = hidden
        self.out_shape = tuple(out_shape)
        self.net = nn.Sequential(nn.Linear(latent_dim, h2), nn.ReLU(), nn.Linear(h2, h1), nn.ReLU(),
                                 nn.Linear(h1, int(np.prod(out_shape))))

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z).reshape(z.shape[0], *self.out_shape)


def default_mlp_hidden(input_dim: int) -> tuple[int, int]:
    """Same widths as the Columbia MLP autoencoder."""
    return max(256, min(1024, input_dim // 2)), max(128, min(512, input_dim // 8))


class AutoEncoder(nn.Module):
    """``forward(x) -> (x_hat, z)`` with x of shape (B, C, H, W)."""

    def __init__(self, kind: str, in_channels: int, spatial_shape: tuple[int, int], latent_dim: int,
                 hidden: tuple[int, int] | None = None, downsample: int = 1) -> None:
        super().__init__()
        self.kind = kind
        if kind == "cnn2d":
            self.encoder = CNNEncoder(in_channels, spatial_shape, latent_dim, downsample)
            self.decoder = CNNDecoder(in_channels, spatial_shape, latent_dim, self.encoder.feature_shape)
        elif kind == "mlp":
            input_dim = int(in_channels * spatial_shape[0] * spatial_shape[1])
            hidden = tuple(hidden) if hidden else default_mlp_hidden(input_dim)
            self.encoder = MLPEncoder(input_dim, latent_dim, hidden)
            self.decoder = MLPDecoder(latent_dim, (in_channels, *spatial_shape), hidden)
        else:
            raise ValueError(f"Unknown autoencoder kind {kind!r} (use 'cnn2d' or 'mlp')")

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        return self.decoder(z), z
