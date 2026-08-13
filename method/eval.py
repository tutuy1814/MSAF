"""Evaluation entry point for trained MSAF-FSC detectors.

The script rebuilds a model from its YAML configuration, loads a saved
checkpoint, and evaluates either a standard test set or a few-shot calibration
protocol. In standard mode it writes metrics and optional per-sample
predictions; in few-shot mode it delegates to the FSC engine to calibrate branch
embeddings on support samples and evaluate query samples. Its CSV outputs are
the bridge between model checkpoints and later analysis scripts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.datasets.hf_parquet_dataset import HFParquetImageDataset
from src.datasets.manifest_dataset import ManifestImageDataset
from src.engine.evaluator import save_metrics
from src.engine.fewshot import evaluate_fewshot
from src.engine.trainer import Trainer
from src.models.detector import BaselineDetector, MSAFFSCDetector
from src.utils.config import ensure_dir, load_config


def build_model_from_checkpoint(cfg: dict, device: torch.device) -> torch.nn.Module:
    model_cfg = cfg.get("model", {})
    checkpoint = torch.load(model_cfg["checkpoint"], map_location=device)
    model_config = checkpoint["config"]["model"]
    if checkpoint["config"]["model"]["name"] == "baseline_detector":
        model = BaselineDetector(
            semantic_backbone=model_config["semantic_backbone"],
            branch_dim=model_config["branch_dim"],
            patch_sizes=model_config["multi_scale_patch_sizes"],
            topk_rich=model_config["topk_rich"],
            topk_poor=model_config["topk_poor"],
            semantic_pretrained=False,
        )
    else:
        model = MSAFFSCDetector(
            semantic_backbone=model_config["semantic_backbone"],
            branch_dim=model_config["branch_dim"],
            local_dim=model_config.get("local_dim", model_config["branch_dim"]),
            spectral_dim=model_config.get("spectral_dim", model_config["branch_dim"]),
            patch_sizes=model_config["multi_scale_patch_sizes"],
            topk_rich=model_config["topk_rich"],
            topk_poor=model_config["topk_poor"],
            spectral_scales=model_config.get("spectral_scales", [224, 320, 448]),
            quality_hidden_dim=model_config.get("quality_hidden_dim", 64),
            use_spectral=model_config.get("use_spectral", True),
            semantic_pretrained=False,
            use_adaptive_fusion=model_config.get("use_adaptive_fusion", True),
        )
    model.load_state_dict(checkpoint["model"])
    return model.to(device)


def make_loader(manifest: str, image_size: int, batch_size: int, num_workers: int) -> DataLoader:
    ds = ManifestImageDataset(manifest_path=manifest, image_size=image_size)
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True)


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
    manifest_key = f"{split_name}_manifest"
    return ManifestImageDataset(manifest_path=data_cfg[manifest_key], image_size=image_size)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--mode", choices=["standard", "fewshot"], default="standard")
    args = parser.parse_args()

    cfg = load_config(args.config)
    output_dir = ensure_dir(cfg["experiment"]["output_dir"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_model_from_checkpoint(cfg, device)

    if args.mode == "fewshot":
        data_cfg = cfg["data"]
        if data_cfg.get("format", "manifest") == "hf_parquet":
            support_ds = HFParquetImageDataset(
                root=data_cfg.get("hf_root"),
                split=data_cfg["support_split"],
                image_size=data_cfg["image_size"],
                repo_id=data_cfg.get("hf_repo_id"),
                split_expr=data_cfg.get("hf_splits", {}).get(data_cfg["support_split"], data_cfg["support_split"]),
                shuffle_seed=data_cfg.get("hf_shuffle_seed"),
                start=data_cfg.get("hf_slice", {}).get(data_cfg["support_split"], {}).get("start", 0),
                count=data_cfg.get("hf_slice", {}).get(data_cfg["support_split"], {}).get("count"),
            )
            query_ds = HFParquetImageDataset(
                root=data_cfg.get("hf_root"),
                split=data_cfg["query_split"],
                image_size=data_cfg["image_size"],
                repo_id=data_cfg.get("hf_repo_id"),
                split_expr=data_cfg.get("hf_splits", {}).get(data_cfg["query_split"], data_cfg["query_split"]),
                shuffle_seed=data_cfg.get("hf_shuffle_seed"),
                start=data_cfg.get("hf_slice", {}).get(data_cfg["query_split"], {}).get("start", 0),
                count=data_cfg.get("hf_slice", {}).get(data_cfg["query_split"], {}).get("count"),
            )
        else:
            support_ds = ManifestImageDataset(manifest_path=data_cfg["support_manifest"], image_size=data_cfg["image_size"])
            query_ds = ManifestImageDataset(manifest_path=data_cfg["query_manifest"], image_size=data_cfg["image_size"])
        support_loader = DataLoader(support_ds, batch_size=16, shuffle=False, num_workers=data_cfg["num_workers"], pin_memory=True)
        query_loader = DataLoader(query_ds, batch_size=16, shuffle=False, num_workers=data_cfg["num_workers"], pin_memory=True)
        metrics = evaluate_fewshot(model, support_loader, query_loader, device)
    else:
        test_ds = make_dataset(cfg, "test")
        test_loader = DataLoader(test_ds, batch_size=16, shuffle=False, num_workers=cfg["data"]["num_workers"], pin_memory=True)
        trainer = Trainer(
            model=model,
            optimizer=torch.optim.AdamW(model.parameters(), lr=1e-4),
            device=device,
            output_dir=output_dir,
            threshold=cfg["eval"]["threshold"],
        )
        if cfg["eval"].get("save_logits", False):
            logits, labels, paths = trainer.predict(test_loader)
            from src.utils.metrics import compute_metrics
            metrics = compute_metrics(logits, labels, threshold=cfg["eval"]["threshold"]).__dict__
            generators = getattr(trainer, "last_generators", [])
            if len(generators) != len(logits):
                generators = [""] * len(logits)
            preds_df = pd.DataFrame({
                "path": paths or [""] * len(logits),
                "label": labels,
                "logit": logits,
                "generator": generators,
            })
            preds_df.to_csv(f"{output_dir}/predictions.csv", index=False)
        else:
            metrics = trainer.evaluate(test_loader)

    save_metrics(metrics, f"{output_dir}/eval_metrics.csv")
    print(metrics)


if __name__ == "__main__":
    main()
