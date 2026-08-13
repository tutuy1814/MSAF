"""Evaluate robustness under common image degradations.

Given a trained checkpoint and test configuration, this script applies
controlled perturbations such as JPEG compression, Gaussian blur, and resize
degradation before inference. It reports how discrimination and calibration
metrics change relative to clean data, supporting the paper's analysis of
whether frequency/local artifacts remain detectable after post-processing.
"""

from __future__ import annotations

import argparse
import io
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageFilter
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.hf_parquet_dataset import HFParquetImageDataset
from src.models.detector import BaselineDetector, MSAFFSCDetector
from src.utils.config import load_config
from src.utils.metrics import compute_metrics


# ============================================================
# 退化算子
# ============================================================

def degrade_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def degrade_blur(img: Image.Image, sigma: float) -> Image.Image:
    return img.filter(ImageFilter.GaussianBlur(radius=float(sigma)))


def degrade_resize(img: Image.Image, scale: float, final_size: int) -> Image.Image:
    w, h = img.size
    small = img.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.BICUBIC)
    return small.resize((final_size, final_size), Image.BICUBIC)


# ============================================================
# 带退化的 dataset(基于 HFParquetImageDataset 数据源,在 PIL 域插入退化)
# ============================================================

class DegradedHFParquetDataset(Dataset):
    def __init__(self, base: HFParquetImageDataset, degrade_fn) -> None:
        self.ds = base.ds
        self.source_name = base.source_name
        self.split_name = base.split_name
        self.label_feature = self.ds.features.get("label")
        self.gen_feature = self.ds.features.get("generator")
        self.image_size = base.transform.transforms[0].size
        if isinstance(self.image_size, int):
            self.image_size = (self.image_size, self.image_size)
        self.degrade_fn = degrade_fn
        # 重用 base 的 normalize,transform 里改成:degrade → resize → toTensor → normalize
        self.transform = transforms.Compose([
            transforms.Resize(self.image_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, index: int):
        sample = self.ds[index]
        image = sample["image"]
        if not isinstance(image, Image.Image):
            image = Image.fromarray(image)
        image = image.convert("RGB")
        if self.degrade_fn is not None:
            image = self.degrade_fn(image)

        raw_label = sample["label"]
        if hasattr(self.label_feature, "int2str") and not isinstance(raw_label, str):
            label_str = self.label_feature.int2str(int(raw_label))
        else:
            label_str = str(raw_label)
        label = 1 if str(label_str).lower() == "ai" else 0

        generator = sample.get("generator", "unknown")
        if hasattr(self.gen_feature, "int2str") and not isinstance(generator, str):
            generator = self.gen_feature.int2str(int(generator))
        return {
            "image": self.transform(image),
            "label": torch.tensor(float(label), dtype=torch.float32),
            "path": f"{self.source_name}:{self.split_name}:{index}",
            "generator": str(generator),
        }


# ============================================================
# 载模型
# ============================================================

def build_model(checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(checkpoint_path, map_location=device)
    mcfg = ckpt["config"]["model"]
    if mcfg["name"] == "baseline_detector":
        model = BaselineDetector(
            semantic_backbone=mcfg["semantic_backbone"],
            branch_dim=mcfg["branch_dim"],
            patch_sizes=mcfg["multi_scale_patch_sizes"],
            topk_rich=mcfg["topk_rich"], topk_poor=mcfg["topk_poor"],
            semantic_pretrained=False,
        )
    else:
        model = MSAFFSCDetector(
            semantic_backbone=mcfg["semantic_backbone"],
            branch_dim=mcfg["branch_dim"],
            local_dim=mcfg.get("local_dim", mcfg["branch_dim"]),
            spectral_dim=mcfg.get("spectral_dim", mcfg["branch_dim"]),
            patch_sizes=mcfg["multi_scale_patch_sizes"],
            topk_rich=mcfg["topk_rich"], topk_poor=mcfg["topk_poor"],
            spectral_scales=mcfg.get("spectral_scales", [224, 320, 448]),
            quality_hidden_dim=mcfg.get("quality_hidden_dim", 64),
            use_spectral=mcfg.get("use_spectral", True),
            semantic_pretrained=False,
            use_adaptive_fusion=mcfg.get("use_adaptive_fusion", True),
        )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


# ============================================================
# 评测
# ============================================================

@torch.no_grad()
def run_eval(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    logits_all, labels_all = [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        images = batch["image"].to(device)
        labels = batch["label"].numpy()
        out = model(images)
        logits_all.append(out["logit"].squeeze(1).cpu().numpy())
        labels_all.append(labels)
    return np.concatenate(logits_all), np.concatenate(labels_all)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg["model"]["checkpoint"], device)

    data_cfg = cfg["data"]
    base_ds = HFParquetImageDataset(
        root=data_cfg.get("hf_root"),
        split="test",
        image_size=data_cfg["image_size"],
        split_expr=data_cfg["hf_splits"].get("test"),
        shuffle_seed=data_cfg.get("hf_shuffle_seed"),
        start=data_cfg.get("hf_slice", {}).get("test", {}).get("start", 0),
        count=data_cfg.get("hf_slice", {}).get("test", {}).get("count"),
    )

    degradations = [
        ("none", None),
        ("jpeg_qf90", lambda img: degrade_jpeg(img, 90)),
        ("jpeg_qf70", lambda img: degrade_jpeg(img, 70)),
        ("jpeg_qf50", lambda img: degrade_jpeg(img, 50)),
        ("blur_s1", lambda img: degrade_blur(img, 1.0)),
        ("blur_s2", lambda img: degrade_blur(img, 2.0)),
        ("blur_s3", lambda img: degrade_blur(img, 3.0)),
        ("resize_0.75", lambda img: degrade_resize(img, 0.75, data_cfg["image_size"])),
        ("resize_0.5", lambda img: degrade_resize(img, 0.5, data_cfg["image_size"])),
    ]

    rows = []
    for name, fn in degradations:
        ds = DegradedHFParquetDataset(base_ds, fn)
        loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True)
        logits, labels = run_eval(model, loader, device)
        m = compute_metrics(logits, labels, threshold=cfg["eval"]["threshold"]).__dict__
        m["degradation"] = name
        m["n"] = int(len(ds))
        rows.append(m)
        print(f"{name}: auc={m['auc']:.4f} f1={m['f1']:.4f} ece_b={m['ece_binary']:.4f}")

    df = pd.DataFrame(rows)
    cols = ["degradation", "n", "auc", "acc", "f1", "ap", "ece", "ece_binary", "brier"]
    df = df[cols]

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"# Robustness evaluation\n\nConfig: `{args.config}`\nCheckpoint: `{cfg['model']['checkpoint']}`\n\n")
        header = "| " + " | ".join(df.columns) + " |\n"
        sep = "| " + " | ".join("---" for _ in df.columns) + " |\n"
        lines = [header, sep]
        for _, r in df.iterrows():
            cells = []
            for c in df.columns:
                v = r[c]
                if isinstance(v, float):
                    cells.append(f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        f.write("\n".join(lines) + "\n")
    print(f"Wrote {len(df)} rows to {out_path}")


if __name__ == "__main__":
    main()
