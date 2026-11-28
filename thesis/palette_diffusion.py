"""Train an image-conditioned Palette-style U-Net and generate clean Arabic rasters."""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


class Block(nn.Module):
    def __init__(self, incoming, channels, time_channels):
        super().__init__()
        self.first = nn.Conv2d(incoming, channels, 3, padding=1)
        self.norm_first = nn.GroupNorm(8, channels)
        self.time = nn.Linear(time_channels, channels)
        self.norm_second = nn.GroupNorm(8, channels)
        self.second = nn.Conv2d(channels, channels, 3, padding=1)
        self.skip = nn.Conv2d(incoming, channels, 1) if incoming != channels else nn.Identity()

    def forward(self, image, time):
        hidden = F.silu(self.norm_first(self.first(image)))
        hidden = hidden + self.time(time)[:, :, None, None]
        return self.skip(image) + self.second(F.silu(self.norm_second(hidden)))


class PaletteUNet(nn.Module):
    """Predict target noise from the noisy target, source photo and timestep."""

    def __init__(self, channels=32):
        super().__init__()
        if channels < 8 or channels % 8:
            raise ValueError("Base channels must be a positive multiple of eight")
        time_channels = channels * 4
        self.register_buffer("frequencies", torch.exp(-math.log(10000) * torch.arange(channels // 2)
                                                      / (channels // 2)), persistent=False)
        self.time = nn.Sequential(nn.Linear(channels, time_channels), nn.SiLU(),
                                  nn.Linear(time_channels, time_channels))
        self.entry = Block(2, channels, time_channels)
        self.down1 = Block(channels, channels * 2, time_channels)
        self.down2 = Block(channels * 2, channels * 4, time_channels)
        self.middle = Block(channels * 4, channels * 4, time_channels)
        self.up1 = Block(channels * 6, channels * 2, time_channels)
        self.up2 = Block(channels * 3, channels, time_channels)
        self.out = nn.Conv2d(channels, 1, 3, padding=1)

    def forward(self, noisy, source, timestep):
        angles = timestep[:, None] * self.frequencies
        time = self.time(torch.cat((angles.sin(), angles.cos()), dim=1))
        first = self.entry(torch.cat((noisy, source), dim=1), time)
        second = self.down1(F.avg_pool2d(first, 2), time)
        hidden = self.middle(self.down2(F.avg_pool2d(second, 2), time), time)
        hidden = self.up1(torch.cat((F.interpolate(hidden, size=second.shape[-2:]), second), dim=1), time)
        hidden = self.up2(torch.cat((F.interpolate(hidden, size=first.shape[-2:]), first), dim=1), time)
        return self.out(hidden)


class Diffusion(nn.Module):
    def __init__(self, steps):
        super().__init__()
        if steps < 2:
            raise ValueError("At least two diffusion steps are required")
        phase = (torch.linspace(0, 1, steps + 1, dtype=torch.float64) + .008) / 1.008
        curve = torch.cos(phase * math.pi / 2).square()
        betas = (1 - curve[1:] / curve[:-1]).clamp(max=.999)
        self.register_buffer("alpha", (1 - betas).cumprod(0).float())

    def loss(self, model, source, target, *, ink_weight=0):
        timestep = torch.randint(len(self.alpha), (len(source),), device=source.device)
        alpha = self.alpha[timestep, None, None, None]
        noise = torch.randn_like(target)
        noisy = alpha.sqrt() * target + (1 - alpha).sqrt() * noise
        prediction = model(noisy, source, timestep)
        if ink_weight:
            weights = 1 + ink_weight * ((1 - target) / 2)
            return ((prediction - noise).square() * weights).sum() / weights.sum()
        return F.mse_loss(prediction, noise)

    @torch.inference_mode()
    def sample(self, model, source, steps, generator):
        """Deterministic DDIM transitions given the initial random noise."""
        if not 2 <= steps <= len(self.alpha):
            raise ValueError("Sampling steps must be between 2 and training diffusion steps")
        noisy = torch.randn(source.shape, device=source.device, generator=generator)
        times = torch.linspace(len(self.alpha) - 1, 0, steps).round().long().tolist()
        for index, time in enumerate(times):
            alpha = self.alpha[time]
            timestep = torch.full((len(source),), time, device=source.device, dtype=torch.long)
            noise = model(noisy, source, timestep)
            clean = ((noisy - (1 - alpha).sqrt() * noise) / alpha.sqrt()).clamp(-1, 1)
            if index == len(times) - 1:
                return clean
            following = self.alpha[times[index + 1]]
            noise = (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()
            noisy = following.sqrt() * clean + (1 - following).sqrt() * noise
