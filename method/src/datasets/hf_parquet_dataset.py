"""HuggingFace/Parquet dataset adapter for GenImage-style data.

This module loads local or remote parquet shards and converts their image and
label fields into the project's standard binary detection sample format. It
allows pilot experiments and larger GenImage-style runs to share the same model
training code while hiding storage-specific details such as shard names,
generator labels, and image decoding.
"""

from __future__ import annotations

from pathlib import Path

from datasets import load_dataset
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class HFParquetImageDataset(Dataset):
    def __init__(
        self,
        root: str | Path | None,
        split: str,
        image_size: int,
        repo_id: str | None = None,
        split_expr: str | None = None,
        shuffle_seed: int | None = None,
        start: int = 0,
        count: int | None = None,
    ) -> None:
        self.root = Path(root) if root else None
        self.repo_id = repo_id
        self.split_name = split
        split_to_load = split_expr or split
        if self.root and (self.root / "data").exists():
            data_files = {split: str(self.root / "data" / f"{split}-*.parquet")}
            self.ds = load_dataset("parquet", data_files=data_files, split=split_to_load)
            self.source_name = self.root.name
        elif repo_id:
            self.ds = load_dataset(repo_id, split=split_to_load)
            self.source_name = repo_id
        else:
            raise ValueError("Either a valid local hf root or an hf repo_id must be provided.")
        if shuffle_seed is not None:
            self.ds = self.ds.shuffle(seed=shuffle_seed)
        if start or count is not None:
            end = len(self.ds) if count is None else min(len(self.ds), start + count)
            self.ds = self.ds.select(range(start, end))
        self.transform = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor | str]:
        sample = self.ds[index]
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")

        # 统一约定:positive class = AI 生成,label=1;real/nature,label=0。
        # GenImage HF 镜像 (RohanRamesh/genimage-224) 的 ClassLabel 是 ['ai', 'nature'],
        # 即 0=ai, 1=nature,与论文惯例相反,这里通过 ClassLabel.int2str 解析后重新映射。
        raw_label = sample["label"]
        label_feature = self.ds.features.get("label")
        if label_feature is not None and hasattr(label_feature, "int2str") and not isinstance(raw_label, str):
            label_str = label_feature.int2str(int(raw_label))
        elif isinstance(raw_label, str):
            label_str = raw_label
        else:
            label_str = None
        if label_str is not None:
            label = 1 if str(label_str).lower() == "ai" else 0
        else:
            label = int(raw_label)
        generator = sample.get("generator", "unknown")
        if isinstance(generator, int):
            try:
                generator = self.ds.features["generator"].int2str(generator)
            except Exception:
                generator = str(generator)

        return {
            "image": self.transform(image),
            "label": torch.tensor(float(label), dtype=torch.float32),
            "path": f"{self.source_name}:{self.split_name}:{index}",
            "generator": str(generator),
        }
