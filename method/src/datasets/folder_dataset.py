"""Folder dataset for AIDE-style two-level benchmark layouts.

Expected layout is {root}/{generator}/{0_real|1_fake} with image files inside
each class directory. The dataset scans all generators, maps real images to
label 0 and AI/fake images to label 1, applies the configured resize/normalize
transform, and returns image, label, generator, and path. External benchmark
evaluation scripts rely on this adapter for AIGCDetectBench, CO-SPYBench, and
DFBench-style folders.
"""

from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class FolderTwoLevelDataset(Dataset):
    def __init__(
        self,
        root: str,
        image_size: int = 256,
        max_per_class: int | None = None,
        generators: list[str] | None = None,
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
        self.transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        path, label, gen = self.items[idx]
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            img = Image.new("RGB", (256, 256))
        return {
            "image": self.transform(img),
            "label": torch.tensor(float(label), dtype=torch.float32),
            "generator": gen,
            "path": path,
        }
