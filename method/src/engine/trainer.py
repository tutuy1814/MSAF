"""Training and prediction engine shared by all detector configurations.

This module contains the epoch-level loops used by train.py: forward pass,
binary classification loss, optional branch consistency/diversity losses,
optimizer updates, validation prediction collection, and metric calculation. It
keeps the model-specific code out of the training loop so baselines, ablations,
and the full MSAF detector can be trained under the same protocol.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from src.losses.multi_branch import branch_consistency_loss, branch_diversity_loss
from src.utils.metrics import compute_metrics


class Trainer:
    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        output_dir: Path,
        threshold: float = 0.5,
        consistency_weight: float = 0.0,
        diversity_weight: float = 0.0,
        pos_weight: float | None = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.device = device
        self.output_dir = output_dir
        self.threshold = threshold
        self.consistency_weight = consistency_weight
        self.diversity_weight = diversity_weight
        if pos_weight is not None:
            pw = torch.tensor([float(pos_weight)], device=device)
            self.criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            self.criterion = nn.BCEWithLogitsLoss()

    def train_one_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        losses = []
        for batch in tqdm(loader, desc="train", leave=False):
            images = batch["image"].to(self.device)
            labels = batch["label"].to(self.device).unsqueeze(1)
            out = self.model(images)
            loss = self.criterion(out["logit"], labels)
            branch_logits = [out[key] for key in ["semantic_logit", "local_logit", "spectral_logit"] if key in out]
            branch_embs = [out[key] for key in ["semantic_embedding", "local_embedding", "spectral_embedding"] if key in out]
            if branch_logits and self.consistency_weight > 0:
                loss = loss + self.consistency_weight * branch_consistency_loss(branch_logits)
            if branch_embs and self.diversity_weight > 0:
                loss = loss + self.diversity_weight * branch_diversity_loss(branch_embs)
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            self.optimizer.step()
            losses.append(loss.item())
        return float(np.mean(losses))

    @torch.no_grad()
    def predict(self, loader: DataLoader) -> tuple[np.ndarray, np.ndarray, list[str]]:
        self.model.eval()
        logits_all = []
        labels_all = []
        paths_all: list[str] = []
        generators_all: list[str] = []
        for batch in tqdm(loader, desc="eval", leave=False):
            images = batch["image"].to(self.device)
            labels = batch["label"].numpy()
            out = self.model(images)
            logits_all.append(out["logit"].squeeze(1).cpu().numpy())
            labels_all.append(labels)
            if "path" in batch:
                paths_all.extend(batch["path"])
            if "generator" in batch:
                generators_all.extend(batch["generator"])
        logits = np.concatenate(logits_all)
        labels = np.concatenate(labels_all)
        self.last_generators = generators_all  # 供调用方按生成器切片
        return logits, labels, paths_all

    def evaluate(self, loader: DataLoader) -> dict[str, float]:
        logits, labels, _ = self.predict(loader)
        result = compute_metrics(logits, labels, threshold=self.threshold)
        return result.__dict__
