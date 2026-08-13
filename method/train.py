"""Training entry point for the MSAF-FSC paper code.

This script reads a YAML experiment configuration, builds the requested
detector family, prepares the training/validation datasets, and runs supervised
binary training for AI-generated image detection. It is the main executable used
for the paper's baseline runs, MSAF variants, MSAF final model, and
ablation configurations. The best checkpoint and metric CSV files are written
to the configured output directory, so downstream evaluation, few-shot
calibration, and plotting scripts all depend on its output format.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.datasets.folder_dataset import FolderTwoLevelDataset
from src.datasets.folder_dataset_augmented import FolderAugmentedDataset
from src.datasets.hf_parquet_dataset import HFParquetImageDataset
from src.datasets.manifest_dataset import ManifestImageDataset
from src.engine.evaluator import save_metrics
from src.engine.trainer import Trainer
from src.models.detector import BaselineDetector, MSAFFSCDetector, NaiveBackboneDetector
from src.models.sota_baselines import UnivFD, NPR, CNNDetect, FreqNet, FatFormer, RINE
from src.utils.config import ensure_dir, load_config
from src.utils.seed import set_seed


def build_model(cfg: dict) -> torch.nn.Module:
    model_cfg = cfg["model"]
    if model_cfg["name"] == "univfd":
        return UnivFD(
            backbone_name=model_cfg.get("backbone", "vit_base_patch16_224.mae"),
            pretrained=model_cfg.get("pretrained", True),
            freeze=model_cfg.get("freeze", True),
        )
    if model_cfg["name"] == "npr":
        return NPR(
            backbone_name=model_cfg.get("backbone", "resnet50"),
            pretrained=model_cfg.get("pretrained", False),
        )
    if model_cfg["name"] == "cnndetect":
        return CNNDetect(
            backbone_name=model_cfg.get("backbone", "resnet50"),
            pretrained=model_cfg.get("pretrained", True),
        )
    if model_cfg["name"] == "freqnet":
        return FreqNet(
            backbone_name=model_cfg.get("backbone", "resnet18"),
            pretrained=model_cfg.get("pretrained", False),
        )
    if model_cfg["name"] == "fatformer":
        return FatFormer(
            backbone_name=model_cfg.get("backbone", "vit_base_patch16_224.mae"),
            pretrained=model_cfg.get("pretrained", True),
            adapter_dim=model_cfg.get("adapter_dim", 64),
            num_adapters=model_cfg.get("num_adapters", 3),
        )
    if model_cfg["name"] == "rine":
        return RINE(
            backbone_name=model_cfg.get("backbone", "vit_base_patch16_224.mae"),
            pretrained=model_cfg.get("pretrained", True),
            num_layers=model_cfg.get("num_layers", 4),
        )
    if model_cfg["name"] == "naive_backbone":
        return NaiveBackboneDetector(
            backbone_name=model_cfg.get("semantic_backbone", "resnet50"),
            branch_dim=model_cfg.get("branch_dim", 256),
            pretrained=model_cfg.get("semantic_pretrained", True),
        )
    if model_cfg["name"] == "baseline_detector":
        return BaselineDetector(
            semantic_backbone=model_cfg["semantic_backbone"],
            branch_dim=model_cfg["branch_dim"],
            patch_sizes=model_cfg["multi_scale_patch_sizes"],
            topk_rich=model_cfg["topk_rich"],
            topk_poor=model_cfg["topk_poor"],
            semantic_pretrained=model_cfg.get("semantic_pretrained", True),
        )
    return MSAFFSCDetector(
        semantic_backbone=model_cfg["semantic_backbone"],
        branch_dim=model_cfg["branch_dim"],
        local_dim=model_cfg.get("local_dim", model_cfg["branch_dim"]),
        spectral_dim=model_cfg.get("spectral_dim", model_cfg["branch_dim"]),
        patch_sizes=model_cfg["multi_scale_patch_sizes"],
        topk_rich=model_cfg["topk_rich"],
        topk_poor=model_cfg["topk_poor"],
        spectral_scales=model_cfg.get("spectral_scales", [224, 320, 448]),
        quality_hidden_dim=model_cfg.get("quality_hidden_dim", 64),
        use_spectral=model_cfg.get("use_spectral", True),
        use_local=model_cfg.get("use_local", True),
        semantic_pretrained=model_cfg.get("semantic_pretrained", True),
        use_adaptive_fusion=model_cfg.get("use_adaptive_fusion", True),
        freeze_semantic=model_cfg.get("freeze_semantic", False),
        semantic_style=model_cfg.get("semantic_style", "vanilla"),
        rine_num_layers=model_cfg.get("rine_num_layers", 4),
    )


def make_loader(manifest: str, image_size: int, batch_size: int, num_workers: int, shuffle: bool) -> DataLoader:
    ds = ManifestImageDataset(manifest_path=manifest, image_size=image_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True)


def make_dataset(cfg: dict, split_name: str):
    data_cfg = cfg["data"]
    data_format = data_cfg.get("format", "manifest")
    image_size = data_cfg["image_size"]
    if data_format == "hf_parquet":
        return HFParquetImageDataset(
            root=data_cfg.get("hf_root"),
            split=split_name,
            image_size=image_size,
            repo_id=data_cfg.get("hf_repo_id"),
            split_expr=data_cfg.get("hf_splits", {}).get(split_name),
            shuffle_seed=data_cfg.get("hf_shuffle_seed"),
            start=data_cfg.get("hf_slice", {}).get(split_name, {}).get("start", 0),
            count=data_cfg.get("hf_slice", {}).get(split_name, {}).get("count"),
        )
    if data_format == "folder_two_level":
        roots = data_cfg.get("roots", {})
        slice_cfg = data_cfg.get("folder_slice", {}).get(split_name, {})
        return FolderTwoLevelDataset(
            root=roots[split_name],
            image_size=image_size,
            max_per_class=slice_cfg.get("max_per_class"),
            generators=slice_cfg.get("generators"),
        )
    if data_format == "folder_two_level_augmented":
        roots = data_cfg.get("roots", {})
        slice_cfg = data_cfg.get("folder_slice", {}).get(split_name, {})
        # val 不做 aug
        if split_name == "train":
            return FolderAugmentedDataset(
                root=roots[split_name],
                image_size=image_size,
                max_per_class=slice_cfg.get("max_per_class"),
                generators=slice_cfg.get("generators"),
                jpeg_prob=data_cfg.get("aug", {}).get("jpeg_prob", 0.5),
                blur_prob=data_cfg.get("aug", {}).get("blur_prob", 0.5),
            )
        return FolderTwoLevelDataset(
            root=roots[split_name],
            image_size=image_size,
            max_per_class=slice_cfg.get("max_per_class"),
            generators=slice_cfg.get("generators"),
        )
    manifest_key = f"{split_name}_manifest"
    return ManifestImageDataset(manifest_path=data_cfg[manifest_key], image_size=image_size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    set_seed(cfg["experiment"]["seed"])
    output_dir = ensure_dir(cfg["experiment"]["output_dir"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model(cfg).to(device)
    train_ds = make_dataset(cfg, "train")
    val_ds = make_dataset(cfg, "val")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=True,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg["train"]["batch_size"],
        shuffle=False,
        num_workers=cfg["data"]["num_workers"],
        pin_memory=True,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg["train"]["lr"],
        weight_decay=cfg["train"].get("weight_decay", 1e-4),
    )
    pos_weight_cfg = cfg.get("loss", {}).get("pos_weight", None)
    if pos_weight_cfg == "auto":
        if hasattr(train_ds, "ds"):
            raw_labels = list(train_ds.ds["label"])
        elif hasattr(train_ds, "items"):
            # FolderTwoLevelDataset: items 是 (path, label, generator) 的列表
            raw_labels = [it[1] for it in train_ds.items]
        elif hasattr(train_ds, "df"):
            # ManifestImageDataset: df 已经在内存
            raw_labels = list(train_ds.df["label"])
        else:
            raw_labels = [int(train_ds[i]["label"]) for i in range(len(train_ds))]
        num_pos = sum(1 for v in raw_labels if int(v) == 1)
        num_neg = sum(1 for v in raw_labels if int(v) == 0)
        pos_weight_value = num_neg / max(num_pos, 1)
        print(f"auto pos_weight = {pos_weight_value:.4f} (neg={num_neg} pos={num_pos})")
    elif pos_weight_cfg is None:
        pos_weight_value = None
    else:
        pos_weight_value = float(pos_weight_cfg)

    trainer = Trainer(
        model=model,
        optimizer=optimizer,
        device=device,
        output_dir=Path(output_dir),
        threshold=cfg["eval"]["threshold"],
        consistency_weight=cfg.get("loss", {}).get("consistency_weight", 0.0),
        diversity_weight=cfg.get("loss", {}).get("diversity_weight", 0.0),
        pos_weight=pos_weight_value,
    )
    best_auc = -1.0
    import time as _time
    history = []
    for epoch in range(cfg["train"]["epochs"]):
        t0 = _time.time()
        train_loss = trainer.train_one_epoch(train_loader)
        t1 = _time.time()
        metrics = trainer.evaluate(val_loader)
        t2 = _time.time()
        print(
            f"epoch={epoch} train_loss={train_loss:.4f} "
            f"val_auc={metrics['auc']:.4f} val_acc={metrics['acc']:.4f} val_f1={metrics['f1']:.4f} val_ap={metrics['ap']:.4f} "
            f"train_t={t1-t0:.1f}s eval_t={t2-t1:.1f}s",
            flush=True,
        )
        history.append({"epoch": epoch, "train_loss": train_loss, **metrics, "train_t": t1-t0, "eval_t": t2-t1})
        import pandas as _pd
        _pd.DataFrame(history).to_csv(Path(output_dir) / "history.csv", index=False)
        if metrics["auc"] > best_auc:
            best_auc = metrics["auc"]
            torch.save({"model": model.state_dict(), "config": cfg}, Path(output_dir) / "best.pth")
            save_metrics(metrics, Path(output_dir) / "best_metrics.csv")
            print(f"  -> saved new best: auc={best_auc:.4f}", flush=True)


if __name__ == "__main__":
    main()
