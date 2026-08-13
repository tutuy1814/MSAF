"""Detector wrappers that assemble backbones, branches, and fusion heads.

This module defines the model families exposed to the training configuration:
simple single-backbone detectors, two-branch baselines, and the full
MSAF-FSC/MSAF detector. The final model combines semantic, local, and
spectral evidence, returns branch-level logits and embeddings, and optionally
uses quality-aware adaptive fusion. Those returned tensors are also consumed by
the few-shot calibration code, making this file the central contract between
method implementation and experimental scripts.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.models.branches import MultiScaleLocalBranch, MultiScaleSpectralBranch, SemanticBranch, RINESemanticBranch
from src.models.fusion import QualityAwareAdaptiveFusion, estimate_quality_features


class NaiveBackboneDetector(nn.Module):
    """单 backbone + 二分类头(最朴素 baseline:一个 ImageNet-pretrained ResNet 直接 finetune)。"""

    def __init__(self, backbone_name: str = "resnet50", branch_dim: int = 256, pretrained: bool = True):
        super().__init__()
        self.semantic = SemanticBranch(backbone_name=backbone_name, out_dim=branch_dim, pretrained=pretrained)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.semantic(x)
        return {"logit": out["logit"]}


class BaselineDetector(nn.Module):
    def __init__(
        self,
        semantic_backbone: str,
        branch_dim: int,
        patch_sizes: list[int],
        topk_rich: int,
        topk_poor: int,
        semantic_pretrained: bool = True,
    ):
        super().__init__()
        self.semantic = SemanticBranch(backbone_name=semantic_backbone, out_dim=branch_dim, pretrained=semantic_pretrained)
        self.local = MultiScaleLocalBranch(patch_sizes=patch_sizes, topk_rich=topk_rich, topk_poor=topk_poor, out_dim=branch_dim)
        self.head = nn.Linear(branch_dim * 2, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        semantic_out = self.semantic(x)
        local_out = self.local(x)
        fused_emb = torch.cat([semantic_out["embedding"], local_out["embedding"]], dim=1)
        final_logit = self.head(fused_emb)
        return {
            "semantic_logit": semantic_out["logit"],
            "local_logit": local_out["logit"],
            "logit": final_logit,
        }


class MSAFFSCDetector(nn.Module):
    def __init__(
        self,
        semantic_backbone: str,
        branch_dim: int,
        local_dim: int,
        spectral_dim: int,
        patch_sizes: list[int],
        topk_rich: int,
        topk_poor: int,
        spectral_scales: list[int],
        quality_hidden_dim: int,
        use_spectral: bool = True,
        use_local: bool = True,
        semantic_pretrained: bool = True,
        use_adaptive_fusion: bool = True,
        freeze_semantic: bool = False,
        semantic_style: str = "vanilla",  # "vanilla" or "rine"
        rine_num_layers: int = 4,
    ) -> None:
        super().__init__()
        if semantic_style == "rine":
            self.semantic = RINESemanticBranch(backbone_name=semantic_backbone,
                                                 out_dim=branch_dim,
                                                 pretrained=semantic_pretrained,
                                                 num_layers=rine_num_layers)
        else:
            self.semantic = SemanticBranch(backbone_name=semantic_backbone, out_dim=branch_dim,
                                             pretrained=semantic_pretrained,
                                             freeze=freeze_semantic)
        self.local = MultiScaleLocalBranch(patch_sizes=patch_sizes, topk_rich=topk_rich, topk_poor=topk_poor, out_dim=local_dim) if use_local else None
        self.spectral = MultiScaleSpectralBranch(scales=spectral_scales, out_dim=spectral_dim) if use_spectral else None
        self.use_adaptive_fusion = use_adaptive_fusion
        if use_adaptive_fusion:
            self.fusion = QualityAwareAdaptiveFusion(hidden_dim=quality_hidden_dim)
        else:
            self.fusion = None
            self.static_bias = nn.Parameter(torch.zeros(1))

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        sem = self.semantic(x)
        if self.local is None:
            loc = {"embedding": torch.zeros(x.shape[0], self.semantic.proj.out_features, device=x.device),
                   "logit": torch.zeros_like(sem["logit"])}
        else:
            loc = self.local(x)
        if self.spectral is None:
            zero_logit = torch.zeros_like(sem["logit"])
            spec = {"embedding": torch.zeros_like(loc["embedding"]), "logit": zero_logit}
        else:
            spec = self.spectral(x)

        if self.use_adaptive_fusion:
            quality = estimate_quality_features(x)
            fused_logit, weights = self.fusion(quality, [sem["logit"], loc["logit"], spec["logit"]])
        else:
            # 静态等权平均(消融:无自适应融合)
            fused_logit = (sem["logit"] + loc["logit"] + spec["logit"]) / 3.0 + self.static_bias
            weights = torch.full((sem["logit"].shape[0], 3), 1.0 / 3.0, device=x.device)
        return {
            "semantic_logit": sem["logit"],
            "local_logit": loc["logit"],
            "spectral_logit": spec["logit"],
            "logit": fused_logit,
            "weights": weights,
            "semantic_embedding": sem["embedding"],
            "local_embedding": loc["embedding"],
            "spectral_embedding": spec["embedding"],
        }
