from __future__ import annotations
from typing import Iterable, Optional

import torch
from torch.utils.data import DataLoader


def _prepare_for_inception(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] grayscale (B,1,H,W) -> uint8 RGB (B,3,H,W)."""
    x = x.clamp(-1, 1)
    x = (x + 1) / 2  # [0, 1]
    if x.size(1) == 1:
        x = x.repeat(1, 3, 1, 1)
    x = (x * 255.0).to(torch.uint8)
    return x


def compute_fid(
    real_loader: DataLoader,
    generate_fn,
    n_fake: int = 1000,
    batch_size: int = 32,
    device: Optional[torch.device] = None,
) -> float:
    try:
        from torchmetrics.image.fid import FrechetInceptionDistance
    except ImportError as e:
        raise ImportError(
            "torchmetrics n'est pas installe. pip install torchmetrics[image]"
        ) from e

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    fid = FrechetInceptionDistance(feature=2048, normalize=False).to(device)

    # reels
    n_real = 0
    for x, _ in real_loader:
        x = x.to(device)
        fid.update(_prepare_for_inception(x), real=True)
        n_real += x.size(0)
    print(f"[FID] {n_real} images reelles encodees")

    # synthetiques
    n_done = 0
    while n_done < n_fake:
        bs = min(batch_size, n_fake - n_done)
        fake = generate_fn(bs).to(device)
        fid.update(_prepare_for_inception(fake), real=False)
        n_done += bs
        print(f"[FID] {n_done}/{n_fake} synthetiques", end="\r")
    print()

    return float(fid.compute())
