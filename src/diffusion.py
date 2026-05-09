from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple, Callable

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Schedules
# ---------------------------------------------------------------------------
def linear_beta_schedule(timesteps: int, beta_start: float = 1e-4, beta_end: float = 0.02) -> torch.Tensor:
    return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float64)


def cosine_beta_schedule(timesteps: int, s: float = 0.008) -> torch.Tensor:
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * torch.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return betas.clamp(min=1e-5, max=0.999)


def _extract(values: torch.Tensor, t: torch.Tensor, x_shape: Tuple[int, ...]) -> torch.Tensor:
    """Index values[t] et reshape pour broadcaster sur x_shape."""
    out = values.gather(0, t)
    return out.reshape(t.size(0), *([1] * (len(x_shape) - 1)))


# ---------------------------------------------------------------------------
# Gaussian diffusion
# ---------------------------------------------------------------------------
@dataclass
class DiffusionConfig:
    timesteps: int = 1000
    schedule: str = "cosine"            # "linear" ou "cosine"
    beta_start: float = 1e-4
    beta_end: float = 0.02


class GaussianDiffusion(nn.Module):

    def __init__(self, config: DiffusionConfig) -> None:
        super().__init__()
        self.config = config
        T = config.timesteps

        if config.schedule == "linear":
            betas = linear_beta_schedule(T, config.beta_start, config.beta_end)
        elif config.schedule == "cosine":
            betas = cosine_beta_schedule(T)
        else:
            raise ValueError(f"Unknown schedule: {config.schedule}")

        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.tensor([1.0], dtype=torch.float64), alphas_cumprod[:-1]])

        # On enregistre tout en float32 pour les calculs reseau.
        register = lambda name, val: self.register_buffer(name, val.float())
        register("betas", betas)
        register("alphas", alphas)
        register("alphas_cumprod", alphas_cumprod)
        register("alphas_cumprod_prev", alphas_cumprod_prev)
        register("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        register("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        register("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        # variance posterieure pour le sampler DDPM
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        register("posterior_variance", posterior_variance)
        register("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))

    @property
    def num_timesteps(self) -> int:
        return self.config.timesteps

    # ----- forward (training) -----
    def q_sample(
        self,
        x_start: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * eps."""
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_ab = _extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_om_ab = _extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_ab * x_start + sqrt_om_ab * noise

    def training_loss(
        self,
        model: nn.Module,
        x_start: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor] = None,
        loss_type: str = "l2",
    ) -> torch.Tensor:
        noise = torch.randn_like(x_start)
        x_noisy = self.q_sample(x_start, t, noise)
        pred = model(x_noisy, t.float(), cond)
        if loss_type == "l2":
            return F.mse_loss(pred, noise)
        elif loss_type == "l1":
            return F.l1_loss(pred, noise)
        else:
            raise ValueError(loss_type)

    # ----- DDPM sampler -----
    @torch.no_grad()
    def p_sample_ddpm(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        cond: Optional[torch.Tensor] = None,
        cfg_scale: float = 0.0,
        device: Optional[torch.device] = None,
        save_every: Optional[int] = None,
        progress: Optional[Callable[[int], None]] = None,
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Sampling DDPM standard. Si cfg_scale > 0 et cond est fourni, applique
        Classifier-Free Guidance : eps = (1+w) eps(c) - w eps(0).
        """
        if device is None:
            device = self.betas.device
        x = torch.randn(shape, device=device)
        intermediates: list[torch.Tensor] = []

        T = self.num_timesteps
        for i in reversed(range(T)):
            t = torch.full((shape[0],), i, device=device, dtype=torch.long)
            eps = self._predict_eps_with_cfg(model, x, t, cond, cfg_scale)

            sqrt_recip_a = _extract(self.sqrt_recip_alphas, t, x.shape)
            beta_t = _extract(self.betas, t, x.shape)
            sqrt_om_ab = _extract(self.sqrt_one_minus_alphas_cumprod, t, x.shape)

            mean = sqrt_recip_a * (x - beta_t * eps / sqrt_om_ab)
            if i > 0:
                noise = torch.randn_like(x)
                var = _extract(self.posterior_variance, t, x.shape)
                x = mean + var.sqrt() * noise
            else:
                x = mean

            if save_every is not None and (i % save_every == 0 or i == T - 1 or i < 8):
                intermediates.append(x.detach().cpu())
            if progress is not None:
                progress(i)

        return x, intermediates

    # ----- DDIM sampler -----
    @torch.no_grad()
    def p_sample_ddim(
        self,
        model: nn.Module,
        shape: Tuple[int, ...],
        num_steps: int = 50,
        eta: float = 0.0,
        cond: Optional[torch.Tensor] = None,
        cfg_scale: float = 0.0,
        device: Optional[torch.device] = None,
        save_every: Optional[int] = None,
    ) -> Tuple[torch.Tensor, list[torch.Tensor]]:
        """
        Sampling DDIM (Song et al. 2021). eta=0 -> deterministe, eta=1 -> DDPM.
        num_steps << timesteps : permet une generation 10-50x plus rapide.
        """
        if device is None:
            device = self.betas.device
        T = self.num_timesteps
        # sous-ensemble uniforme de timesteps
        step_indices = torch.linspace(0, T - 1, num_steps, dtype=torch.long, device=device).flip(0)

        x = torch.randn(shape, device=device)
        intermediates: list[torch.Tensor] = []

        for k, i in enumerate(step_indices):
            t = torch.full((shape[0],), int(i), device=device, dtype=torch.long)
            eps = self._predict_eps_with_cfg(model, x, t, cond, cfg_scale)

            ab_t = _extract(self.alphas_cumprod, t, x.shape)
            if k < len(step_indices) - 1:
                t_prev = torch.full((shape[0],), int(step_indices[k + 1]), device=device, dtype=torch.long)
                ab_prev = _extract(self.alphas_cumprod, t_prev, x.shape)
            else:
                ab_prev = torch.ones_like(ab_t)

            x0_pred = (x - (1.0 - ab_t).sqrt() * eps) / ab_t.sqrt()
            x0_pred = x0_pred.clamp(-1.0, 1.0)

            sigma = eta * ((1 - ab_prev) / (1 - ab_t)).sqrt() * (1 - ab_t / ab_prev).sqrt()
            dir_xt = (1 - ab_prev - sigma ** 2).clamp(min=0).sqrt() * eps
            noise = torch.randn_like(x) if eta > 0 else 0.0
            x = ab_prev.sqrt() * x0_pred + dir_xt + sigma * noise

            if save_every is not None and (k % save_every == 0 or k == len(step_indices) - 1):
                intermediates.append(x.detach().cpu())

        return x, intermediates

    # ----- helper CFG -----
    def _predict_eps_with_cfg(
        self,
        model: nn.Module,
        x: torch.Tensor,
        t: torch.Tensor,
        cond: Optional[torch.Tensor],
        cfg_scale: float,
    ) -> torch.Tensor:
        if cond is None or cfg_scale <= 0.0:
            return model(x, t.float(), cond)
        # double batch : [cond, uncond]
        eps_c = model(x, t.float(), cond)
        eps_u = model(x, t.float(), torch.zeros_like(cond))
        return (1.0 + cfg_scale) * eps_c - cfg_scale * eps_u
