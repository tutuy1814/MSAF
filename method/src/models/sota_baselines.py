"""Reference detector implementations used as paper baselines.

The classes in this module reproduce or approximate common AI-generated image
detection baselines under one local interface: UnivFD, NPR, CNNDetect,
FatFormer, RINE, and FreqNet. They are built by train.py from baseline
configuration files so the proposed MSAF model can be compared against
semantic-only, frequency-only, residual, and transformer-based competitors with
consistent training and evaluation code.
"""

from __future__ import annotations

import timm
import torch
import torch.nn as nn
import torch.nn.functional as F


class UnivFD(nn.Module):
    """Frozen ViT-B/16-MAE + linear head(UnivFD-style,CVPR 2023)"""

    def __init__(self, backbone_name: str = "vit_base_patch16_224.mae", pretrained: bool = True,
                 freeze: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)
        feat_dim = self.backbone.num_features
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad = False
            self.backbone.eval()
        self.head = nn.Linear(feat_dim, 1)
        self.freeze = freeze

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze:
            self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        # 224 input required for this backbone
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        if self.freeze:
            with torch.no_grad():
                feat = self.backbone(x)
        else:
            feat = self.backbone(x)
        return {"logit": self.head(feat)}


class NPR(nn.Module):
    """NPR (Tan CVPR 2024):用 neighborhood pixel relation 预处理后过 ResNet50-fromscratch."""

    def __init__(self, backbone_name: str = "resnet50", pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.head = nn.Linear(self.backbone.num_features, 1)

    @staticmethod
    def _npr(x: torch.Tensor) -> torch.Tensor:
        # Neighborhood pixel relation: x[:,:,:-1,:-1] - x[:,:,1:,1:]
        # pad back to original size
        dx = x[..., :-1, :-1] - x[..., 1:, 1:]
        dx = F.pad(dx, (0, 1, 0, 1))  # pad right+bottom
        return dx

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        feat = self.backbone(self._npr(x))
        return {"logit": self.head(feat)}


class CNNDetect(nn.Module):
    """Wang et al. CVPR 2020:ResNet50 ImageNet + 强增广。augmentation 在 dataset 实现。"""

    def __init__(self, backbone_name: str = "resnet50", pretrained: bool = True):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0, global_pool="avg")
        self.head = nn.Linear(self.backbone.num_features, 1)

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {"logit": self.head(self.backbone(x))}


class FatFormer(nn.Module):
    """FatFormer (Liu et al. CVPR 2024):冻结 ViT + 插入 forgery-aware adapter(小 MLP bypass)
    + 最后 linear head。简化版:frozen MAE ViT-B/16 backbone,训练 3 个 transformer block
    后面的 adapter + CLS 头。我们基于 timm 实现时取 backbone 最后几层的 token 特征过 adapter。
    """

    def __init__(self, backbone_name: str = "vit_base_patch16_224.mae",
                 pretrained: bool = True, adapter_dim: int = 64, num_adapters: int = 3):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0,
                                            global_pool="")  # keep tokens
        for p in self.backbone.parameters():
            p.requires_grad = False
        feat_dim = self.backbone.num_features  # 768 for ViT-B
        # adapter = residual MLP(down-project → GELU → up-project)
        self.adapters = nn.ModuleList([
            nn.Sequential(
                nn.Linear(feat_dim, adapter_dim),
                nn.GELU(),
                nn.Linear(adapter_dim, feat_dim),
            ) for _ in range(num_adapters)
        ])
        # 取最后 num_adapters 个 block 的 [CLS] token
        self.num_adapters = num_adapters
        self.head = nn.Linear(feat_dim * num_adapters, 1)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        if x.shape[-1] != 224:
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        # 手动遍历 ViT block,拿最后 num_adapters 层的 CLS token
        with torch.no_grad():
            feat = self.backbone.patch_embed(x)
            cls = self.backbone.cls_token.expand(feat.shape[0], -1, -1)
            feat = torch.cat([cls, feat], dim=1)
            pos = self.backbone.pos_embed
            if pos.shape[1] != feat.shape[1]:
                # 适配 token 数
                pos = pos[:, : feat.shape[1]]
            feat = feat + pos
            feat = self.backbone.norm_pre(feat)
            tokens_list = []
            for i, blk in enumerate(self.backbone.blocks):
                feat = blk(feat)
                if i >= len(self.backbone.blocks) - self.num_adapters:
                    tokens_list.append(feat[:, 0])  # CLS
        # adapter 分别走 residual
        adapter_out = []
        for t, adp in zip(tokens_list, self.adapters):
            adapter_out.append(t + adp(t))
        merged = torch.cat(adapter_out, dim=-1)
        return {"logit": self.head(merged)}


class RINE(nn.Module):
    """RINE (Koutlis et al. ECCV 2024):利用 ViT 中间层的 residual features。
    简化实现:frozen MAE ViT 的每个 block 输出 CLS token,取相邻 block 之间的差值,
    堆叠作为 residual feature,再 linear head 分类。
    """

    def __init__(self, backbone_name: str = "vit_base_patch16_224.mae",
                 pretrained: bool = True, num_layers: int = 4):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0,
                                            global_pool="")
        for p in self.backbone.parameters():
            p.requires_grad = False
        feat_dim = self.backbone.num_features
        self.num_layers = num_layers
        # 输入是 num_layers 个 residual CLS token 拼接
        self.attn_pool = nn.MultiheadAttention(feat_dim, num_heads=8, batch_first=True)
        self.query = nn.Parameter(torch.randn(1, 1, feat_dim) * 0.02)
        self.head = nn.Linear(feat_dim, 1)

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
        # Residuals: [B, num_layers, D]
        stacked = torch.stack(residuals, dim=1)
        # Attention pool with learnable query
        q = self.query.expand(stacked.shape[0], -1, -1)
        pooled, _ = self.attn_pool(q, stacked, stacked)
        pooled = pooled.squeeze(1)
        return {"logit": self.head(pooled)}


class FreqNet(nn.Module):
    """FreqNet (Tan AAAI 2024):FFT magnitude → 小 CNN → linear head.

    简化实现:对输入做 2D FFT,取幅度谱 log-scale,作为 ResNet18 输入。
    """

    def __init__(self, backbone_name: str = "resnet18", pretrained: bool = False):
        super().__init__()
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0,
                                            global_pool="avg", in_chans=3)
        self.head = nn.Linear(self.backbone.num_features, 1)

    @staticmethod
    def _fft_mag(x: torch.Tensor) -> torch.Tensor:
        # x [B, 3, H, W] → log-mag spectrum [B, 3, H, W]
        f = torch.fft.fft2(x, norm="ortho")
        mag = torch.abs(f).clamp_min(1e-10)
        mag = torch.log(mag)
        # normalize per-sample per-channel
        mag = (mag - mag.mean(dim=(-2, -1), keepdim=True)) / (mag.std(dim=(-2, -1), keepdim=True) + 1e-6)
        return mag

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        mag = self._fft_mag(x)
        feat = self.backbone(mag)
        return {"logit": self.head(feat)}
