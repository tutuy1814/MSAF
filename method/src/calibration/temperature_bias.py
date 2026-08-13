"""Lightweight temperature-and-bias calibration for binary logits.

This calibrator is model-agnostic: it only needs raw logits and labels from a
support set, so it can be applied to MSAF outputs or to external baselines. It
fits two scalar parameters, temperature and bias, by minimizing support-set BCE,
then transforms query logits as (logit - bias) / temperature. It is used as a
simple calibration baseline against the paper's branch-prototype FSC method.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


@dataclass
class TemperatureBiasResult:
    temperature: float
    bias: float
    history: list[float]


class TemperatureBiasCalibrator(nn.Module):
    def __init__(self, init_temperature: float = 1.0, init_bias: float = 0.0) -> None:
        super().__init__()
        # 用 log_temperature 保证 T>0
        self.log_temperature = nn.Parameter(torch.tensor([float(np.log(init_temperature))]))
        self.bias = nn.Parameter(torch.tensor([float(init_bias)]))

    @property
    def temperature(self) -> torch.Tensor:
        return self.log_temperature.exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return (logits - self.bias) / self.temperature.clamp_min(1e-4)

    def fit(
        self,
        support_logits: torch.Tensor,
        support_labels: torch.Tensor,
        steps: int = 500,
        lr: float = 0.05,
        reg_lambda: float | None = None,
    ) -> TemperatureBiasResult:
        """在 support 集上 BCE 最小化拟合 T, bias。

        support_logits: [N] 原始 logit
        support_labels: [N] 0/1
        """
        if support_logits.dim() == 2 and support_logits.shape[1] == 1:
            support_logits = support_logits.squeeze(1)
        support_logits = support_logits.detach().float().clone()
        targets = support_labels.detach().float().clone()
        if reg_lambda is None:
            reg_lambda = 4.0 / max(int(targets.numel()), 1)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.LBFGS(self.parameters(), lr=lr, max_iter=steps)
        history: list[float] = []

        def closure():
            optimizer.zero_grad()
            out = self.forward(support_logits)
            loss = criterion(out, targets)
            reg = reg_lambda * (self.log_temperature.pow(2).sum() + 0.25 * self.bias.pow(2).sum())
            loss = loss + reg
            loss.backward()
            history.append(float(loss.item()))
            return loss

        optimizer.step(closure)
        return TemperatureBiasResult(
            temperature=float(self.temperature.detach().cpu().item()),
            bias=float(self.bias.detach().cpu().item()),
            history=history,
        )

    @torch.no_grad()
    def apply(self, logits: np.ndarray) -> np.ndarray:
        t = torch.as_tensor(logits, dtype=torch.float32)
        if t.dim() == 2 and t.shape[1] == 1:
            t = t.squeeze(1)
        return self.forward(t).cpu().numpy()
