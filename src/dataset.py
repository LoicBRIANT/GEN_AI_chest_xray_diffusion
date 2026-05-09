from __future__ import annotations
import os
from pathlib import Path
from typing import Callable, Optional, Tuple

import torch
from torch.utils.data import Dataset
import torchvision.transforms as T
from PIL import Image


CLASSES = ("NORMAL", "PNEUMONIA")
NUM_CLASSES = len(CLASSES)
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASSES)}


def build_transform(image_size: int = 128, train: bool = True) -> Callable:
    ops = [
        T.Grayscale(num_output_channels=1),
        T.Resize(image_size, antialias=True),
        T.CenterCrop(image_size),
        T.ToTensor(),                          # [0, 1]
        T.Normalize(mean=[0.5], std=[0.5]),    # [-1, 1]
    ]
    return T.Compose(ops)


class ChestXrayDataset(Dataset):

    def __init__(
        self,
        root: str | Path,
        image_size: int = 128,
        train: bool = True,
        valid_extensions: Tuple[str, ...] = (".jpg", ".jpeg", ".png"),
    ) -> None:
        super().__init__()
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Dataset root not found: {self.root}")

        self.transform = build_transform(image_size=image_size, train=train)

        self.samples: list[Tuple[str, int]] = []
        for cls in CLASSES:
            cls_dir = self.root / cls
            if not cls_dir.is_dir():
                continue
            for fname in sorted(os.listdir(cls_dir)):
                if fname.lower().endswith(valid_extensions):
                    self.samples.append((str(cls_dir / fname), CLASS_TO_IDX[cls]))

        if len(self.samples) == 0:
            raise RuntimeError(
                f"No images found under {self.root}. "
                f"Expected subfolders: {CLASSES}."
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        path, label = self.samples[idx]
        # ouverture directe en grayscale -> evite la double conversion
        img = Image.open(path).convert("L")
        img = self.transform(img)
        return img, label

    @property
    def class_counts(self) -> dict[str, int]:
        counts = {c: 0 for c in CLASSES}
        for _, lab in self.samples:
            counts[CLASSES[lab]] += 1
        return counts


def labels_to_one_hot(labels: torch.Tensor, num_classes: int = NUM_CLASSES) -> torch.Tensor:
    return torch.nn.functional.one_hot(labels, num_classes=num_classes).float()


def cfg_label_drop(
    one_hot: torch.Tensor, p_uncond: float = 0.1, generator: Optional[torch.Generator] = None
) -> torch.Tensor:
    if p_uncond <= 0.0:
        return one_hot
    mask = torch.rand(one_hot.size(0), device=one_hot.device, generator=generator) < p_uncond
    out = one_hot.clone()
    out[mask] = 0.0
    return out
