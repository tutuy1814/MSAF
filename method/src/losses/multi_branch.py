"""Auxiliary losses for multi-branch MSAF training.

The main detector is supervised by binary classification loss, but the paper
also uses branch-level regularization to make the three evidence streams useful
together. Consistency loss discourages branch predictions from contradicting one
another too strongly, while diversity loss discourages branch embeddings from
collapsing to the same representation. These terms support the ablation
experiments that test whether multi-branch learning adds value.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def branch_consistency_loss(branch_logits: list[torch.Tensor]) -> torch.Tensor:
    if len(branch_logits) < 2:
        return torch.tensor(0.0, device=branch_logits[0].device)
    losses = []
    probs = [torch.sigmoid(logit) for logit in branch_logits]
    for i in range(len(probs)):
        for j in range(i + 1, len(probs)):
            losses.append(F.mse_loss(probs[i], probs[j]))
    return torch.stack(losses).mean()


def branch_diversity_loss(branch_embeddings: list[torch.Tensor]) -> torch.Tensor:
    if len(branch_embeddings) < 2:
        return torch.tensor(0.0, device=branch_embeddings[0].device)
    losses = []
    for i in range(len(branch_embeddings)):
        for j in range(i + 1, len(branch_embeddings)):
            a = branch_embeddings[i]
            b = branch_embeddings[j]
            min_dim = min(a.shape[1], b.shape[1])
            a = F.normalize(a[:, :min_dim], dim=1)
            b = F.normalize(b[:, :min_dim], dim=1)
            corr = (a * b).sum(dim=1).abs().mean()
            losses.append(corr)
    return torch.stack(losses).mean()
