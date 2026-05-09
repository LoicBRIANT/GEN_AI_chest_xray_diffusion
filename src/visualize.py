from __future__ import annotations
from pathlib import Path
from typing import Optional, Sequence

import torch
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from torchvision.utils import make_grid


def to_uint8_grid(samples: torch.Tensor, nrow: int = 8, value_range: tuple = (-1.0, 1.0)) -> np.ndarray:
    """Convertit (B, C, H, W) [-1, 1] -> grille HxWx3 uint8."""
    samples = samples.detach().cpu().clamp(*value_range)
    samples = (samples - value_range[0]) / (value_range[1] - value_range[0])  # [0, 1]
    grid = make_grid(samples, nrow=nrow, padding=2)
    img = (grid.permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    if img.shape[2] == 1:
        img = np.repeat(img, 3, axis=2)
    return img


def save_grid(samples: torch.Tensor, path: str | Path, nrow: int = 8, title: Optional[str] = None) -> None:
    img = to_uint8_grid(samples, nrow=nrow)
    fig, ax = plt.subplots(figsize=(nrow * 1.2, (samples.size(0) // nrow + 1) * 1.2))
    ax.imshow(img, cmap="gray")
    ax.axis("off")
    if title:
        ax.set_title(title)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=150)
    plt.close(fig)


def make_diffusion_gif(
    intermediates: Sequence[torch.Tensor],
    path: str | Path,
    nrow: int = 4,
    fps: int = 8,
) -> None:
    """Cree un GIF de l'evolution du sampling au fil des timesteps."""
    if len(intermediates) == 0:
        return
    n_sample = intermediates[0].size(0)
    ncols = nrow
    nrows = n_sample // ncols
    fig, axs = plt.subplots(nrows, ncols, figsize=(ncols * 1.2, nrows * 1.2))
    if nrows == 1:
        axs = np.expand_dims(axs, 0)
    if ncols == 1:
        axs = np.expand_dims(axs, 1)

    def render(frame_idx: int):
        x = intermediates[frame_idx].clamp(-1, 1)
        x = (x + 1) / 2
        x = x.numpy()
        plots = []
        for r in range(nrows):
            for c in range(ncols):
                axs[r, c].clear()
                axs[r, c].set_xticks([])
                axs[r, c].set_yticks([])
                idx = r * ncols + c
                if idx < x.shape[0]:
                    img = x[idx]
                    if img.shape[0] == 1:
                        plots.append(axs[r, c].imshow(img[0], cmap="gray", vmin=0, vmax=1))
                    else:
                        plots.append(axs[r, c].imshow(np.transpose(img, (1, 2, 0))))
        return plots

    ani = FuncAnimation(fig, render, frames=len(intermediates), interval=1000 // fps, blit=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ani.save(path, dpi=80, writer=PillowWriter(fps=fps))
    plt.close(fig)


def plot_loss(losses: Sequence[float], path: str | Path, title: str = "Training loss") -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.plot(losses)
    ax.set_xlabel("step")
    ax.set_ylabel("loss")
    ax.set_title(title)
    ax.grid(True, alpha=0.3)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight", dpi=120)
    plt.close(fig)
