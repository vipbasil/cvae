from __future__ import annotations

import torch
import torch.nn as nn


def conv_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 4, 2, 1),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(0.2, inplace=True),
    )


def deconv_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.ConvTranspose2d(in_c, out_c, 4, 2, 1),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class CondEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        z_dim: int = 128,
        cond_dim: int = 13,
        image_size: int = 64,
        base_channels: int = 96,
    ):
        super().__init__()
        c1, c2, c3, c4 = (
            base_channels,
            base_channels * 2,
            base_channels * 4,
            base_channels * 8,
        )
        self.conv = nn.Sequential(
            conv_block(in_channels, c1),
            conv_block(c1, c2),
            conv_block(c2, c3),
            conv_block(c3, c4),
        )
        self.spatial = image_size // 16
        hidden = c4 * self.spatial * self.spatial + cond_dim
        self.fc_mu = nn.Linear(hidden, z_dim)
        self.fc_logvar = nn.Linear(hidden, z_dim)

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        h = self.conv(x)
        h = h.view(h.size(0), -1)
        h = torch.cat([h, cond], dim=1)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar


class CondDecoder(nn.Module):
    def __init__(
        self,
        z_dim: int = 128,
        cond_dim: int = 13,
        base_channels: int = 96,
        start_spatial: int = 4,
    ):
        super().__init__()
        self.c4 = base_channels * 8
        c3 = base_channels * 4
        c2 = base_channels * 2
        c1 = base_channels
        self.start_spatial = start_spatial
        self.fc = nn.Linear(z_dim + cond_dim, self.c4 * self.start_spatial * self.start_spatial)
        self.up = nn.Sequential(
            deconv_block(self.c4, c3),
            deconv_block(c3, c2),
            deconv_block(c2, c1),
            deconv_block(c1, c1),
        )

    def forward(self, z: torch.Tensor, cond: torch.Tensor):
        h = self.fc(torch.cat([z, cond], dim=1))
        h = h.view(z.size(0), self.c4, self.start_spatial, self.start_spatial)
        h = self.up(h)
        return h


class MapHead(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.out = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor):
        return self.out(x)


class MultiTexCVAE(nn.Module):
    def __init__(
        self,
        in_channels: int = 6,
        z_dim: int = 128,
        cond_dim: int = 13,
        image_size: int = 64,
        base_channels: int = 96,
    ):
        super().__init__()
        self.encoder = CondEncoder(
            in_channels,
            z_dim,
            cond_dim,
            image_size=image_size,
            base_channels=base_channels,
        )
        start_spatial = image_size // 16
        self.decoder = CondDecoder(
            z_dim,
            cond_dim,
            base_channels=base_channels,
            start_spatial=start_spatial,
        )
        self.head_albedo = MapHead(base_channels, 3)
        self.head_pattern = MapHead(base_channels, 1)
        self.head_rough = MapHead(base_channels, 1)
        self.head_ao = MapHead(base_channels, 1)

    def encode(self, x: torch.Tensor, cond: torch.Tensor):
        mu, logvar = self.encoder(x, cond)
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        z = mu + eps * std
        return z, mu, logvar

    def decode(self, z: torch.Tensor, cond: torch.Tensor):
        h = self.decoder(z, cond)
        return {
            "albedo": self.head_albedo(h),
            "pattern": self.head_pattern(h),
            "roughness": self.head_rough(h),
            "ao": self.head_ao(h),
        }

    def forward(self, x: torch.Tensor, cond: torch.Tensor):
        z, mu, logvar = self.encode(x, cond)
        maps = self.decode(z, cond)
        maps.update({"mu": mu, "logvar": logvar})
        return maps
