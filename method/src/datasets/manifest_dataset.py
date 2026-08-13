"""Manifest-based image dataset for controlled train/eval splits.

This dataset reads a CSV manifest containing image paths, binary labels, and
optional generator names. It is useful when experiments require explicit
sample-level splits, leave-one-generator protocols, or cached metadata rather
than scanning folders at runtime. Returned samples follow the common project
format: image tensor, label, generator, and path.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ManifestImageDataset(Dataset):
    def __init__(self, manifest_path: str | Path, image_size: int) -> None:
        self.df = pd.read_csv(manifest_path)
        if "path" not in self.df.columns or "label" not in self.df.columns:
            raise ValueError("Manifest must contain 'path' and 'label' columns.")

        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        row = self.df.iloc[index]
        image = Image.open(row["path"]).convert("RGB")
        image = self.transform(image)
        item = {
            "image": image,
            "label": torch.tensor(float(row["label"]), dtype=torch.float32),
            "path": str(row["path"]),
        }
        if "generator" in row.index:
            item["generator"] = str(row["generator"])
        return item
