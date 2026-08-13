"""Evaluate a trained MSAF-family checkpoint on an external benchmark.

This script adapts two-level benchmark folders of the form
{root}/{generator}/{0_real|1_fake}, runs inference with the configured model and
checkpoint, and writes both overall and per-generator metrics to CSV. It is the
main bridge from trained checkpoints to the paper's AIGCDetectBench,
CO-SPYBench, and DFBench external-test tables.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.datasets.folder_dataset import FolderTwoLevelDataset
from src.utils.config import load_config
from src.utils.metrics import compute_metrics
from train import build_model


@torch.no_grad()
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="MSAF 训练用的 config(用来构建模型)")
    parser.add_argument("--checkpoint", required=True, help="MSAF best.pth")
    parser.add_argument("--root", required=True, help="benchmark 根目录")
    parser.add_argument("--output", required=True)
    parser.add_argument("--image-size", type=int, default=None, help="覆盖 config 里的 image_size")
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--generators", nargs="*", default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    image_size = args.image_size or cfg["data"]["image_size"]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    ckpt = torch.load(args.checkpoint, map_location="cpu")
    state = ckpt["model"] if "model" in ckpt else ckpt
    state = {k.replace("module.", ""): v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(state, strict=False)
    print(f"loaded MSAF: missing={len(missing)} unexpected={len(unexpected)}")
    model.eval()

    ds = FolderTwoLevelDataset(args.root, image_size=image_size,
                                max_per_class=args.max_per_class, generators=args.generators)
    print(f"dataset size: {len(ds)}; generators: {sorted(set(x[2] for x in ds.items))}")
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, pin_memory=True)

    logits_all, labels_all, gens_all = [], [], []
    for batch in tqdm(loader, desc="eval", leave=False):
        images = batch["image"].to(device)
        out = model(images)
        logits = out["logit"].squeeze(1).cpu().numpy()
        logits_all.append(logits)
        labels_all.append(batch["label"].numpy().astype(np.int64))
        gens_all.extend(batch["generator"])

    logits = np.concatenate(logits_all)
    labels = np.concatenate(labels_all)
    gens = np.array(gens_all)

    rows = []
    overall = compute_metrics(logits, labels).__dict__
    overall.update(generator="__all__", n=len(labels),
                    pos=int((labels == 1).sum()), neg=int((labels == 0).sum()))
    rows.append(overall)
    for g in sorted(set(gens.tolist())):
        mask = gens == g
        if mask.sum() == 0:
            continue
        pos = int((labels[mask] == 1).sum()); neg = int((labels[mask] == 0).sum())
        if pos == 0 or neg == 0:
            row = {"auc": float("nan"), "acc": float("nan"), "f1": float("nan"),
                   "ap": float("nan"), "ece_binary": float("nan"), "brier": float("nan")}
        else:
            row = compute_metrics(logits[mask], labels[mask]).__dict__
        row.update(generator=g, n=int(mask.sum()), pos=pos, neg=neg)
        rows.append(row)

    df = pd.DataFrame(rows)
    cols = ["generator", "n", "pos", "neg", "auc", "acc", "f1", "ap", "ece_binary", "brier"]
    df = df[[c for c in cols if c in df.columns]]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"Wrote {len(df)} rows to {out_path}")
    print(df.to_string())

    # 同时保存 per-sample predictions(供 fewshot calibration 用)
    pred_path = out_path.with_name(out_path.stem + "_predictions.csv")
    pd.DataFrame({
        "logit": logits.astype(np.float32),
        "label": labels.astype(np.int64),
        "generator": gens.tolist(),
    }).to_csv(pred_path, index=False)
    print(f"Wrote per-sample predictions to {pred_path}")


if __name__ == "__main__":
    main()
