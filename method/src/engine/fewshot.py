"""Few-shot calibration execution logic for branch-embedding detectors.

The functions here collect semantic, local, and spectral embeddings from a
trained MSAF model on support/query loaders, fit the FSC calibrator on the
support set, and evaluate calibrated predictions on the query set. This module
connects the detector outputs with the calibration method described in the
paper, especially the K-shot experiments where no full retraining is allowed.
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.calibration.fewshot_calibrator import FewShotCalibrator
from src.utils.metrics import compute_metrics


@torch.no_grad()
def collect_branch_embeddings(model: torch.nn.Module, loader: DataLoader, device: torch.device) -> dict[str, torch.Tensor]:
    model.eval()
    outputs = {"semantic": [], "local": [], "spectral": [], "labels": []}
    for batch in loader:
        images = batch["image"].to(device)
        labels = batch["label"].to(device)
        out = model(images)
        outputs["semantic"].append(out["semantic_embedding"])
        outputs["local"].append(out["local_embedding"])
        outputs["spectral"].append(out["spectral_embedding"])
        outputs["labels"].append(labels)
    return {k: torch.cat(v, dim=0) for k, v in outputs.items()}


def evaluate_fewshot(model: torch.nn.Module, support_loader: DataLoader, query_loader: DataLoader, device: torch.device) -> dict[str, float]:
    support = collect_branch_embeddings(model, support_loader, device)
    query = collect_branch_embeddings(model, query_loader, device)
    calibrator = FewShotCalibrator(init_temperature=1.0).to(device)
    with torch.enable_grad():
        calibrator.fit(
            {
                "semantic": support["semantic"].detach(),
                "local": support["local"].detach(),
                "spectral": support["spectral"].detach(),
            },
            support["labels"],
        )
    logits = calibrator.predict(
        {
            "semantic": query["semantic"],
            "local": query["local"],
            "spectral": query["spectral"],
        }
    )
    labels = query["labels"].cpu().numpy()
    return compute_metrics(logits.squeeze(1).cpu().numpy(), labels).__dict__
