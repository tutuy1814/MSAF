"""Semantic, local, and spectral feature branches for MSAF.

The paper's detector is built from complementary evidence sources implemented
here. The semantic branch can use a standard timm backbone or a frozen MAE ViT
residual representation; the local branch samples multi-scale
patches to capture texture artifacts; and the spectral branch applies FFT-based
frequency analysis at multiple resolutions. Each branch returns both an
embedding and a binary logit so it can support adaptive fusion and FSC prototype
calibration.
"""

from __future__ import annotations

from typing import Iterable

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticBranch(nn.Module):
    def __init__(self, backbone_name: str = "convnext_tiny", out_dim: int = 256,
                 pretrained: bool = True, freeze: bool = False) -> None:
        super().__init__()
        # ViT-style 没有 global_pool="avg",需要 global_pool=""(返回 tokens)
        is_vit = any(k in backbone_name for k in ["vit_", "deit_"])
        if is_vit:
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                                num_classes=0, global_pool="token")
        else:
            self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                                num_classes=0, global_pool="avg")
        self.freeze = freeze
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
        self.proj = nn.Linear(self.backbone.num_features, out_dim)
        self.cls = nn.Linear(out_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # Auto-resize 224 if needed for ViT (patch16_224 is strict)
        if hasattr(self.backbone, "patch_embed") and x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        if self.freeze:
            with torch.no_grad():
                feat = self.backbone(x)
        else:
            feat = self.backbone(x)
        emb = self.proj(feat)
        logit = self.cls(emb)
        return {"embedding": emb, "logit": logit}


class RINESemanticBranch(nn.Module):
    """Frozen-MAE residual semantic branch: use the last N CLS residuals,
    attention pool → 作为 MSAF 的语义 embedding。
    相比普通 SemanticBranch 的 final-layer feat,这会更有判别力(forgery 相关
    patterns 集中在中间层差分)。
    """

    def __init__(self, backbone_name: str = "vit_base_patch16_224.mae",
                 out_dim: int = 256, pretrained: bool = True, num_layers: int = 4):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained,
                                            num_classes=0, global_pool="")
        for p in self.backbone.parameters():
            p.requires_grad = False
        feat_dim = self.backbone.num_features
        self.num_layers = num_layers
        self.attn_pool = nn.MultiheadAttention(feat_dim, num_heads=8, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, feat_dim) * 0.02)
        self.proj = nn.Linear(feat_dim, out_dim)
        self.cls = nn.Linear(out_dim, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        with torch.no_grad():
            feat = self.backbone.patch_embed(x)
            cls = self.backbone.cls_token.expand(feat.shape[0], -1, -1)
            feat = torch.cat([cls, feat], dim=1)
            pos = self.backbone.pos_embed
            if pos.shape[1] != feat.shape[1]:
                pos = pos[:, : feat.shape[1]]
            feat = feat + pos
            feat = self.backbone.norm_pre(feat)
            prev = None
            residuals = []
            n = len(self.backbone.blocks)
            for i, blk in enumerate(self.backbone.blocks):
                feat = blk(feat)
                cls_i = feat[:, 0]
                if i >= n - self.num_layers:
                    if prev is not None:
                        residuals.append(cls_i - prev)
                    else:
                        residuals.append(cls_i)
                prev = cls_i
        stacked = torch.stack(residuals, dim=1)
        q = self.query.expand(stacked.shape[0], -1, -1)
        pooled, _ = self.attn_pool(q, stacked, stacked)
        pooled = pooled.squeeze(1)
        emb = self.proj(pooled)
        logit = self.cls(emb)
        return {"embedding": emb, "logit": logit}


class _SmallPatchEncoder(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(128, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x).flatten(1)
        return self.fc(feat)


def _extract_patches(x: torch.Tensor, patch_size: int, topk: int, largest: bool) -> torch.Tensor:
    b, c, h, w = x.shape
    stride = max(patch_size // 2, 1)
    patches = F.unfold(x, kernel_size=patch_size, stride=stride)
    num_patches = patches.shape[-1]
    patches = patches.transpose(1, 2).reshape(b, num_patches, c, patch_size, patch_size)

    gray = x.mean(dim=1, keepdim=True)
    score_map = F.avg_pool2d((gray - gray.mean(dim=(-2, -1), keepdim=True)).abs(), patch_size, stride=stride)
    scores = score_map.flatten(1)
    k = min(topk, scores.shape[1])
    idx = scores.topk(k=k, dim=1, largest=largest).indices
    gather_idx = idx[..., None, None, None].expand(-1, -1, c, patch_size, patch_size)
    return torch.gather(patches, dim=1, index=gather_idx)


class MultiScaleLocalBranch(nn.Module):
    def __init__(self, patch_sizes: Iterable[int], topk_rich: int, topk_poor: int, out_dim: int = 128) -> None:
        super().__init__()
        self.patch_sizes = list(patch_sizes)
        self.topk_rich = topk_rich
        self.topk_poor = topk_poor
        self.encoder = _SmallPatchEncoder(out_dim)
        self.cls = nn.Linear(out_dim, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = []
        for patch_size in self.patch_sizes:
            rich = _extract_patches(x, patch_size, self.topk_rich, largest=True)
            poor = _extract_patches(x, patch_size, self.topk_poor, largest=False)
            patches = torch.cat([rich, poor], dim=1)
            b, n, c, h, w = patches.shape
            emb = self.encoder(patches.reshape(b * n, c, h, w)).reshape(b, n, -1).mean(dim=1)
            feats.append(emb)
        emb = torch.stack(feats, dim=1).mean(dim=1)
        logit = self.cls(emb)
        return {"embedding": emb, "logit": logit}


class _SpectralEncoder(nn.Module):
    def __init__(self, out_dim: int) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(16, 32, 3, 2, 1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, 2, 1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(64, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.net(x).flatten(1)
        return self.fc(feat)


class MultiScaleSpectralBranch(nn.Module):
    def __init__(self, scales: Iterable[int], out_dim: int = 128) -> None:
        super().__init__()
        self.scales = list(scales)
        self.encoder = _SpectralEncoder(out_dim)
        self.cls = nn.Linear(out_dim, 1)

    @staticmethod
    def _fft_mag(x: torch.Tensor) -> torch.Tensor:
        spec = torch.fft.fft2(x, norm="ortho")
        spec = torch.fft.fftshift(spec, dim=(-2, -1))
        mag = torch.log1p(spec.abs())
        return mag

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feats = []
        for scale in self.scales:
            resized = F.interpolate(x, size=(scale, scale), mode="bilinear", align_corners=False)
            mag = self._fft_mag(resized)
            feats.append(self.encoder(mag))
        emb = torch.stack(feats, dim=1).mean(dim=1)
        logit = self.cls(emb)
        return {"embedding": emb, "logit": logit}
