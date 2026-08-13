"""Create a tiny synthetic dataset for smoke testing the pipeline.

This script generates a small folder/manifest-style image dataset with simple
real/fake visual differences. It is not used for paper results; its purpose is
to verify that data loading, training, evaluation, and file-writing code can run
end to end before expensive experiments are launched on real benchmarks.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image


def _make_image(size: int, label: int, seed: int) -> Image.Image:
    rng = np.random.default_rng(seed)
    image = rng.integers(0, 255, size=(size, size, 3), dtype=np.uint8)
    if label == 1:
        image[:, :, 0] = np.clip(image[:, :, 0] * 0.6 + 60, 0, 255)
    else:
        image[:, :, 1] = np.clip(image[:, :, 1] * 0.8 + 30, 0, 255)
    return Image.fromarray(image)


def main() -> None:
    parser = argparse.ArgumentParser(description="Create a tiny smoke-test dataset and manifests.")
    parser.add_argument("--root", type=Path, default=Path("data/smoke"))
    parser.add_argument("--manifest-dir", type=Path, default=Path("data/metadata/splits"))
    parser.add_argument("--image-size", type=int, default=128)
    args = parser.parse_args()

    args.root.mkdir(parents=True, exist_ok=True)
    args.manifest_dir.mkdir(parents=True, exist_ok=True)

    splits = {"train": 8, "val": 4, "test": 4}
    for split, count in splits.items():
        rows = []
        split_dir = args.root / split
        split_dir.mkdir(parents=True, exist_ok=True)
        for idx in range(count):
            label = idx % 2
            generator = "smoke_fake" if label == 1 else "real"
            image = _make_image(args.image_size, label, seed=idx + len(split))
            image_path = split_dir / f"{split}_{idx:03d}.png"
            image.save(image_path)
            rows.append(
                {
                    "path": str(image_path.resolve()),
                    "label": label,
                    "generator": generator,
                    "split": split,
                    "source_dataset": "smoke",
                }
            )
        pd.DataFrame(rows).to_csv(args.manifest_dir / f"smoke_{split}.csv", index=False)


if __name__ == "__main__":
    main()
