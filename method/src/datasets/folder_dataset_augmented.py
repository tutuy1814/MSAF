"""Folder dataset with CNNDetect-style training augmentations.

The folder layout and returned fields match FolderTwoLevelDataset, but training
samples may receive JPEG compression and Gaussian blur before tensor conversion.
This supports robustness-oriented baselines that intentionally expose the model
to low-level distortions during training while keeping evaluation samples
deterministic.
"""

from __future__ import annotations

import io
import random
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageFilter
from torch.utils.data import Dataset
from torchvision import transforms


class FolderAugmentedDataset(Dataset):
    def __init__(
        self,
        root: str,
        image_size: int = 256,
        max_per_class: int | None = None,
        generators: list[str] | None = None,
        jpeg_prob: float = 0.5,
        blur_prob: float = 0.5,
    ) -> None:
        self.root = Path(root)
        self.items: list[tuple[str, int, str]] = []
        exts = {".jpg", ".jpeg", ".png", ".bmp"}
        gens = generators if generators else [g.name for g in self.root.iterdir() if g.is_dir()]
        for g in sorted(gens):
            for cls, label in [("0_real", 0), ("1_fake", 1)]:
                cls_dir = self.root / g / cls
                if not cls_dir.is_dir():
                    continue
                files = sorted([f for f in cls_dir.iterdir() if f.suffix.lower() in exts])
                if max_per_class is not None:
                    files = files[:max_per_class]
                for f in files:
                    self.items.append((str(f), label, g))
        self.jpeg_prob = jpeg_prob
        self.blur_prob = blur_prob
        self.image_size = image_size
        self.tf = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def _aug(self, img: Image.Image) -> Image.Image:
        # 按 CNNDetect 原文:JPEG quality 30-100,Gaussian blur σ 0-3
        if random.random() < self.jpeg_prob:
            q = random.randint(30, 100)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=q)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        if random.random() < self.blur_prob:
            sigma = random.uniform(0.0, 3.0)
            img = img.filter(ImageFilter.GaussianBlur(radius=sigma))
        return img

    def __getitem__(self, idx: int):
        path, label, gen = self.items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))
        img = self._aug(img)
        return {
            "image": self.tf(img),
            "label": torch.tensor(float(label), dtype=torch.float32),
            "generator": gen,
            "path": path,
        }
