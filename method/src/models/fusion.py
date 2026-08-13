"""Quality-aware adaptive fusion for the MSAF detector.

This file implements the fusion mechanism used by the paper's multi-branch
model. Image quality cues, branch probabilities, and branch uncertainty are
converted into softmax weights, and the final detector logit is obtained by
weighting semantic, local, and spectral branch logits. This is the code-level
definition of the adaptive fusion claim, so architecture diagrams and method
text should describe this behavior rather than a simple feature concatenation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def estimate_quality_features(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    resolution = torch.full((b, 1), float(h * w), device=x.device)

    gray = x.mean(dim=1, keepdim=True)
    lap_kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]],
        device=x.device,
    ).view(1, 1, 3, 3)
    lap = F.conv2d(gray, lap_kernel, padding=1)
    blur_score = lap.var(dim=(-2, -1), keepdim=False)

    fft = torch.fft.fft2(gray, norm="ortho")
    high_freq = fft.abs().mean(dim=(-2, -1))

    return torch.cat([resolution.log1p(), blur_score, high_freq], dim=1)


class QualityAwareAdaptiveFusion(nn.Module):
    def __init__(self, quality_dim: int = 3, hidden_dim: int = 64) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(quality_dim + 6, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, quality: torch.Tensor, branch_logits: list[torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        probs = [torch.sigmoid(logit) for logit in branch_logits]
        entropy = [-(p * (p + 1e-6).log() + (1 - p) * (1 - p + 1e-6).log()) for p in probs]
        fusion_input = torch.cat([quality] + [p.detach() for p in probs] + [e.detach() for e in entropy], dim=1)
        weights = torch.softmax(self.mlp(fusion_input), dim=1)
        fused = sum(weights[:, i : i + 1] * branch_logits[i] for i in range(3)) + self.bias
        return fused, weights
