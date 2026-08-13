"""Prototype utilities for few-shot real/fake calibration.

The FSC method represents the K-shot support set by class prototypes in branch
embedding space. This file builds normalized real and fake prototypes and
converts cosine-similarity differences into binary logits. The helpers are small
by design so the higher-level calibrator can reuse the same prototype logic for
semantic, local, and spectral branches.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class PrototypeState:
    real: torch.Tensor
    fake: torch.Tensor
    temperature: torch.Tensor


def build_prototypes(embeddings: torch.Tensor, labels: torch.Tensor, init_temperature: float = 1.0) -> PrototypeState:
    real_mask = labels == 0
    fake_mask = labels == 1
    real_proto = embeddings[real_mask].mean(dim=0, keepdim=True)
    fake_proto = embeddings[fake_mask].mean(dim=0, keepdim=True)
    temperature = torch.tensor([init_temperature], device=embeddings.device)
    return PrototypeState(real=real_proto, fake=fake_proto, temperature=temperature)


def prototype_logit(embeddings: torch.Tensor, state: PrototypeState) -> torch.Tensor:
    real_sim = F.cosine_similarity(embeddings, state.real.expand_as(embeddings), dim=1, eps=1e-6)
    fake_sim = F.cosine_similarity(embeddings, state.fake.expand_as(embeddings), dim=1, eps=1e-6)
    return ((fake_sim - real_sim) / state.temperature.clamp_min(1e-6)).unsqueeze(1)
