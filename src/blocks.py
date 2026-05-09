"""
Building blocks pour le U-Net de diffusion.

Ameliorations vs version originale :
  - SinusoidalPosEmb : embedding temporel sinusoidal (vs Linear sur scalaire)
  - GroupNorm partout (vs BatchNorm, instable avec timesteps tres differents)
  - ResBlock avec VRAIE connexion residuelle interne (la version originale
    creait un Conv2d sur place dans forward, jamais entraine)
  - SiLU activation (= Swish) standard dans DDPM modernes
  - AttnBlock self-attention pour les basses resolutions
"""
from __future__ import annotations
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Time embedding
# ---------------------------------------------------------------------------
class SinusoidalPosEmb(nn.Module):
    """Embedding sinusoidal Transformer-style. Entree: t (B,) flottants."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("SinusoidalPosEmb dim must be even.")
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        device = t.device
        half = self.dim // 2
        # frequencies log-espacees
        emb = math.log(10000.0) / (half - 1)
        emb = torch.exp(torch.arange(half, device=device) * -emb)
        emb = t.float()[:, None] * emb[None, :]
        emb = torch.cat([emb.sin(), emb.cos()], dim=-1)
        return emb  # (B, dim)


class TimeMLP(nn.Module):
    """SinusoidalPosEmb -> Linear -> SiLU -> Linear."""

    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            SinusoidalPosEmb(dim),
            nn.Linear(dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.net(t)


# ---------------------------------------------------------------------------
# Class / context embedding
# ---------------------------------------------------------------------------
class ContextMLP(nn.Module):
    """Pour les vecteurs one-hot de classe -> embedding."""

    def __init__(self, num_classes: int, hidden_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(num_classes, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )

    def forward(self, c: torch.Tensor) -> torch.Tensor:
        return self.net(c)


# ---------------------------------------------------------------------------
# Residual block avec injection du temps
# ---------------------------------------------------------------------------
class ResBlock(nn.Module):
    """
    Bloc residuel ADM-style :
      x -> GN -> SiLU -> Conv3x3 -> + time_proj -> GN -> SiLU -> Dropout -> Conv3x3
        + residual (1x1 si changement de canaux)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        time_emb_dim: Optional[int] = None,
        groups: int = 8,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(num_groups=min(groups, in_channels), num_channels=in_channels)
        self.act1 = nn.SiLU()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)

        if time_emb_dim is not None:
            self.time_proj = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, out_channels))
        else:
            self.time_proj = None

        self.norm2 = nn.GroupNorm(num_groups=min(groups, out_channels), num_channels=out_channels)
        self.act2 = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)

        self.skip = (
            nn.Identity()
            if in_channels == out_channels
            else nn.Conv2d(in_channels, out_channels, kernel_size=1)
        )

    def forward(self, x: torch.Tensor, t_emb: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        if self.time_proj is not None and t_emb is not None:
            h = h + self.time_proj(t_emb).unsqueeze(-1).unsqueeze(-1)
        h = self.dropout(self.act2(self.norm2(h)))
        h = self.conv2(h)
        return h + self.skip(x)


# ---------------------------------------------------------------------------
# Self-attention (utilisee aux basses resolutions)
# ---------------------------------------------------------------------------
class AttnBlock(nn.Module):
    """Self-attention spatiale a une seule tete (style DDPM original)."""

    def __init__(self, channels: int, num_heads: int = 4, groups: int = 8) -> None:
        super().__init__()
        if channels % num_heads != 0:
            raise ValueError("channels must be divisible by num_heads")
        self.num_heads = num_heads
        self.norm = nn.GroupNorm(num_groups=min(groups, channels), num_channels=channels)
        self.qkv = nn.Conv2d(channels, channels * 3, kernel_size=1)
        self.proj = nn.Conv2d(channels, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        h = self.norm(x)
        qkv = self.qkv(h)
        q, k, v = qkv.chunk(3, dim=1)
        # reshape pour multi-head
        q = q.reshape(B, self.num_heads, C // self.num_heads, H * W)
        k = k.reshape(B, self.num_heads, C // self.num_heads, H * W)
        v = v.reshape(B, self.num_heads, C // self.num_heads, H * W)

        scale = (C // self.num_heads) ** -0.5
        attn = torch.einsum("bhci,bhcj->bhij", q, k) * scale
        attn = attn.softmax(dim=-1)
        out = torch.einsum("bhij,bhcj->bhci", attn, v)
        out = out.reshape(B, C, H, W)
        return x + self.proj(out)


# ---------------------------------------------------------------------------
# Down / Up
# ---------------------------------------------------------------------------
class Downsample(nn.Module):
    """Strided conv downsample (factor 2)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.op(x)


class Upsample(nn.Module):
    """Nearest-neighbor upsample puis conv 3x3 (evite les damiers du transposed conv)."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.op = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        return self.op(x)
