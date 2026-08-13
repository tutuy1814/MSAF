"""Three-branch few-shot calibration used by the FSC component.

Given support embeddings from semantic, local, and spectral branches, this
module builds class prototypes, computes per-branch prototype logits, and fits
calibration parameters including branch weights, temperatures, and bias. It is
the implementation behind the paper's claim that a frozen detector can be
adapted to a new benchmark or generator family with only a few labeled support
samples.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.calibration.prototype import build_prototypes, prototype_logit


@dataclass
class FewShotCalibrationResult:
    temperatures: torch.Tensor
    branch_weights: torch.Tensor
    bias: torch.Tensor


class FewShotCalibrator(nn.Module):
    def __init__(self, num_branches: int = 3, init_temperature: float = 1.0) -> None:
        super().__init__()
        self.temperatures = nn.Parameter(torch.full((num_branches,), init_temperature))
        self.branch_weights = nn.Parameter(torch.zeros(num_branches))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, branch_logits: list[torch.Tensor]) -> torch.Tensor:
        weights = torch.softmax(self.branch_weights, dim=0)
        calibrated = []
        for idx, logit in enumerate(branch_logits):
            calibrated.append(logit / self.temperatures[idx].clamp_min(1e-4))
        return sum(weights[idx] * calibrated[idx] for idx in range(len(calibrated))) + self.bias

    @staticmethod
    def build_branch_logits(embeddings: dict[str, torch.Tensor], labels: torch.Tensor) -> tuple[dict[str, torch.Tensor], dict[str, object]]:
        logits = {}
        states = {}
        for key in ["semantic", "local", "spectral"]:
            state = build_prototypes(embeddings[key], labels)
            logits[key] = prototype_logit(embeddings[key], state)
            states[key] = state
        return logits, states

    def fit(
        self,
        support_embeddings: dict[str, torch.Tensor],
        support_labels: torch.Tensor,
        steps: int = 100,
        lr: float = 0.01,
    ) -> FewShotCalibrationResult:
        support_logits, self.prototype_states = self.build_branch_logits(support_embeddings, support_labels)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)

        targets = support_labels.float().unsqueeze(1)
        branch_list = [support_logits["semantic"], support_logits["local"], support_logits["spectral"]]
        for _ in range(steps):
            logits = self.forward(branch_list)
            loss = criterion(logits, targets)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()

        return FewShotCalibrationResult(
            temperatures=self.temperatures.detach().clone(),
            branch_weights=torch.softmax(self.branch_weights.detach().clone(), dim=0),
            bias=self.bias.detach().clone(),
        )

    @torch.no_grad()
    def predict(self, query_embeddings: dict[str, torch.Tensor]) -> torch.Tensor:
        branch_logits = [
            prototype_logit(query_embeddings["semantic"], self.prototype_states["semantic"]),
            prototype_logit(query_embeddings["local"], self.prototype_states["local"]),
            prototype_logit(query_embeddings["spectral"], self.prototype_states["spectral"]),
        ]
        return self.forward(branch_logits)
