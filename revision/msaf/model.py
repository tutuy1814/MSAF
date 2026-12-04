"""MSAF reference branch heads and quality-conditioned logit fusion.

The semantic head consumes externally extracted MAE CLS tokens; this module
does not load weights, run an encoder, or implement a dataset/training runner.
Local patches use normalized RGB; spectra/statistics use grayscale in [0, 1].
Labels are 0=real and 1=fake, with branch order semantic/local/frequency.
See IMPLEMENTATION_NOTES.md for normalization constants and model conventions.
"""
from typing import Dict, List, Optional, Tuple
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class RINESemanticBranch(nn.Module):
    """
    RINE-style residual pooling head for externally supplied MAE CLS tokens.

    Default M=4 needs five adjacent block states, yielding four normalized
    residuals. A learned query pools them with four heads into a 256-D feature
    and a scalar logit. This is not the original CLIP-based RINE implementation.
    An optional backbone is registered/frozen but never called here; callers
    must manage extraction and evaluation mode. num_heads must divide embed_dim.
    """
    def __init__(
        self,
        embed_dim: int = 768,
        out_dim: int = 256,
        num_residual_blocks: int = 4,
        num_heads: int = 4,
        backbone: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.out_dim = out_dim
        self.num_residual_blocks = num_residual_blocks
        self.num_heads = num_heads
        self.backbone = backbone
        if self.backbone is not None:
            for p in self.backbone.parameters():
                p.requires_grad = False

        self.res_norms = nn.ModuleList([nn.LayerNorm(embed_dim) for _ in range(num_residual_blocks)])
        self.q_attn = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.q_attn, std=0.02)

        self.W_K = nn.Linear(embed_dim, embed_dim, bias=False)
        self.W_V = nn.Linear(embed_dim, embed_dim, bias=False)
        self.pool_norm = nn.LayerNorm(embed_dim)
        self.proj = nn.Linear(embed_dim, out_dim)
        self.act = nn.GELU()
        self.head = nn.Linear(out_dim, 1)

    def forward_from_cls_tokens(self, cls_tokens: List[torch.Tensor]) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            cls_tokens: Ordered list of at least M+1 tensors (B, embed_dim).
                With 12 block outputs and M=4, only the last five are used.
        Returns:
            h_sem: (B, 256) semantic embedding
            s_sem: (B,) branch logit
        """
        M = self.num_residual_blocks
        assert len(cls_tokens) >= M + 1, f"Need at least {M+1} block CLS tokens, got {len(cls_tokens)}"
        tail_tokens = cls_tokens[-(M + 1):]
        residuals = []
        for m in range(M):
            diff = tail_tokens[m + 1] - tail_tokens[m]
            residuals.append(self.res_norms[m](diff))
        # R: (B, M, 768)
        R = torch.stack(residuals, dim=1)
        B, _, D = R.shape
        H = self.num_heads
        dh = D // H

        q = self.q_attn.expand(B, 1, D).view(B, 1, H, dh).transpose(1, 2)  # (B, H, 1, dh)
        k = self.W_K(R).view(B, M, H, dh).transpose(1, 2)                  # (B, H, M, dh)
        v = self.W_V(R).view(B, M, H, dh).transpose(1, 2)                  # (B, H, M, dh)

        # Preserve the supplied full-embedding scale, not sqrt(per-head dim).
        attn = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(D)
        attn = F.softmax(attn, dim=-1)
        pooled = torch.matmul(attn, v).transpose(1, 2).contiguous().view(B, D)

        h_sem = self.act(self.proj(self.pool_norm(pooled)))
        s_sem = self.head(h_sem).squeeze(-1)
        return h_sem, s_sem


class MultiScaleLocalBranch(nn.Module):
    """
    Sobel-ranked high/low-response patches encoded by a shared CNN.

    Defaults use windows 56/112 with half-window strides, k=4 per response
    category, and 16 patches for 224-square images. Selection is nondifferentiable
    but the CNN/projection/head are trained normally. Effective k is limited by
    the number of windows; the image must admit at least two windows per scale.
    """
    def __init__(self, scales: Tuple[int, ...] = (56, 112), top_k: int = 4, out_dim: int = 128):
        super().__init__()
        self.scales = scales
        self.top_k = top_k
        self.out_dim = out_dim

        # Fixed Sobel filters for luminance gradient scoring
        sobel_u = torch.tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]).view(1, 1, 3, 3)
        sobel_v = torch.tensor([[-1.0, -2.0, -1.0], [0.0, 0.0, 0.0], [1.0, 2.0, 1.0]]).view(1, 1, 3, 3)
        self.register_buffer("sobel_u", sobel_u)
        self.register_buffer("sobel_v", sobel_v)

        self.encoder = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.GELU(),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(128, out_dim)
        self.head = nn.Linear(out_dim, 1)

    @torch.no_grad()
    def _select_extreme_patches(self, x: torch.Tensor, scale: int) -> torch.Tensor:
        """
        Extracts sliding-window patches of size (scale, scale) with stride scale//2,
        scores by Sobel gradient magnitude, and selects top-k high and top-k low patches.
        Scores use the supplied RGB tensor, including any channel normalization.
        Returns (B, 2*k_eff, 3, 56, 56), k_eff=min(top_k, n_windows//2).
        High/low selections are independent; ties can yield overlapping indices.
        """
        B, C, H, W = x.shape
        stride = scale // 2
        gray = 0.2989 * x[:, 0:1] + 0.5870 * x[:, 1:2] + 0.1140 * x[:, 2:3]
        grad_u = F.conv2d(gray, self.sobel_u, padding=1).abs()
        grad_v = F.conv2d(gray, self.sobel_v, padding=1).abs()
        grad_mag = grad_u + grad_v  # (B, 1, H, W)

        patches_rgb = x.unfold(2, scale, stride).unfold(3, scale, stride)
        patches_grad = grad_mag.unfold(2, scale, stride).unfold(3, scale, stride)
        # Reshape to (B, N_patches, ...)
        nh, nw = patches_rgb.shape[2], patches_rgb.shape[3]
        n_patches = nh * nw
        patches_rgb = patches_rgb.permute(0, 2, 3, 1, 4, 5).contiguous().view(B, n_patches, C, scale, scale)
        scores = patches_grad.contiguous().view(B, n_patches, -1).mean(dim=-1)  # (B, n_patches)

        k = min(self.top_k, n_patches // 2)
        _, idx_high = torch.topk(scores, k=k, dim=1, largest=True)
        _, idx_low = torch.topk(scores, k=k, dim=1, largest=False)
        idx = torch.cat([idx_high, idx_low], dim=1)  # (B, 2k)

        idx_exp = idx.view(B, 2 * k, 1, 1, 1).expand(-1, -1, C, scale, scale)
        selected = torch.gather(patches_rgb, dim=1, index=idx_exp)  # (B, 2k, 3, scale, scale)
        if scale != 56:
            selected = F.interpolate(
                selected.view(B * 2 * k, C, scale, scale),
                size=(56, 56),
                mode="bilinear",
                align_corners=False,
            ).view(B, 2 * k, C, 56, 56)
        return selected

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Encode normalized RGB (B, 3, H, W), then average patch embeddings."""
        B = x.shape[0]
        all_patches = [self._select_extreme_patches(x, s) for s in self.scales]
        patches = torch.cat(all_patches, dim=1)  # (B, N_total, 3, 56, 56)
        N_tot = patches.shape[1]
        feat = self.encoder(patches.view(B * N_tot, 3, 56, 56)).view(B, N_tot, 128).mean(dim=1)
        h_loc = F.gelu(self.proj(feat))
        s_loc = self.head(h_loc).squeeze(-1)
        return h_loc, s_loc


class MultiScaleFrequencyBranch(nn.Module):
    """
    Multi-scale frequency branch (Section 3.3.3, Eq. 4).
    Computes centered 2D-FFT log-magnitude spectra at resolutions R in {112, 224} and encodes
    with a 3-layer spectral CNN (16/32/64 channels).
    """
    def __init__(self, resolutions: Tuple[int, ...] = (112, 224), out_dim: int = 128):
        super().__init__()
        self.resolutions = resolutions
        self.out_dim = out_dim
        self.spectral_cnn = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GELU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.proj = nn.Linear(64, out_dim)
        self.head = nn.Linear(out_dim, 1)

    @staticmethod
    def compute_log_magnitude_spectrum(gray: torch.Tensor, res: int) -> torch.Tensor:
        """Return a centered, per-image standardized log spectrum (B, 1, res, res).

        Input is unnormalized grayscale. Resizing is bilinear; the FFT uses
        PyTorch's default normalization and the spatial standard deviation uses
        its default sample correction. No DC mask is applied in this branch.
        """
        if gray.shape[-1] != res or gray.shape[-2] != res:
            g = F.interpolate(gray, size=(res, res), mode="bilinear", align_corners=False)
        else:
            g = gray
        fft2 = torch.fft.fft2(g)
        shifted = torch.fft.fftshift(fft2, dim=(-2, -1))
        mag = torch.log1p(shifted.abs())
        mean = mag.mean(dim=(-2, -1), keepdim=True)
        std = mag.std(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
        return (mag - mean) / std

    def forward(self, x_gray: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Average projected spectral features across resolutions; return feature/logit."""
        scale_feats = []
        for r in self.resolutions:
            spec = self.compute_log_magnitude_spectrum(x_gray, r)
            feat = self.spectral_cnn(spec).flatten(1)
            scale_feats.append(F.gelu(self.proj(feat)))
        h_spec = torch.stack(scale_feats, dim=0).mean(dim=0)
        s_spec = self.head(h_spec).squeeze(-1)
        return h_spec, s_spec


class QualityAwareFusionGate(nn.Module):
    """
    Quality-Aware Adaptive Fusion Gate (Section 3.4, Eqs. 5-8).
    Extracts degradation-sensitive signal statistics q(x_raw, x) = [log(1+H0*W0), log(1+Var(Laplacian)), Mean(|F_AC|)]
    and combines them with stop-gradient branch probabilities sg(p) and binary entropies sg(h).
    These are signal descriptors, not a complete perceptual-quality estimator.
    q3 is mean absolute AC magnitude, not squared spectral energy. The supplied
    normalization buffers are not estimated here; see IMPLEMENTATION_NOTES.md.
    """
    def __init__(self, hidden_dim: int = 64, detach_branch_state: bool = True):
        super().__init__()
        self.detach_branch_state = detach_branch_state
        lap = torch.tensor([[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]]).view(1, 1, 3, 3)
        self.register_buffer("laplacian_kernel", lap)
        # Supplied constants retained for traceability, not verified source moments.
        # In particular, q_mean[1] is inconsistent with nonnegative log1p(variance).
        self.register_buffer("q_mean", torch.tensor([11.85, -3.40, 2.15]))
        self.register_buffer("q_std", torch.tensor([0.95, 1.10, 0.65]))

        self.mlp = nn.Sequential(
            nn.Linear(9, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 3),
        )
        self.fusion_bias = nn.Parameter(torch.zeros(1))

    def extract_quality_statistics(
        self,
        x_gray_unnorm: torch.Tensor,
        native_hw: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Args:
            x_gray_unnorm: (B, 1, 224, 224) luminance image in [0, 1]
            native_hw: Optional (B, 2) pre-resize (H0, W0), on the image device.
                If omitted, uses the actual input H/W (usually 224/224).
        Returns:
            q_norm: (B, 3) standardized degradation-sensitive statistics
        """
        B, _, H, W = x_gray_unnorm.shape
        if native_hw is not None:
            hw_prod = (native_hw[:, 0].float() * native_hw[:, 1].float()).clamp_min(1.0)
        else:
            hw_prod = torch.full((B,), float(H * W), device=x_gray_unnorm.device)
        q1 = torch.log1p(hw_prod)

        lap_resp = F.conv2d(x_gray_unnorm, self.laplacian_kernel, padding=1)
        q2 = torch.log1p(lap_resp.flatten(1).var(dim=1, unbiased=False))

        fft2 = torch.fft.fft2(x_gray_unnorm.squeeze(1))
        # Mask out zero-frequency DC component F(0, 0)
        fft2_ac = fft2.clone()
        fft2_ac[:, 0, 0] = 0.0
        q3 = fft2_ac.abs().flatten(1).mean(dim=1)

        q = torch.stack([q1, q2, q3], dim=1)
        return (q - self.q_mean) / self.q_std.clamp_min(1e-6)

    def forward(
        self,
        branch_logits: torch.Tensor,
        q_stats: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            branch_logits: (B, 3) tensor [s_sem, s_loc, s_spec]
            q_stats: (B, 3) standardized degradation statistics
        Returns:
            z_fused: (B,) fused logit
            alpha: (B, 3) simplex gate weights
        """
        # Detach only the state-input path; the weighted logits below still train
        # branches, and the fused loss still trains the MLP's own parameters.
        logits_for_state = branch_logits.detach() if self.detach_branch_state else branch_logits
        p = torch.sigmoid(logits_for_state).clamp(1e-6, 1.0 - 1e-6)
        h = -(p * torch.log(p) + (1.0 - p) * torch.log(1.0 - p))

        gate_in = torch.cat([q_stats, p, h], dim=1)  # (B, 9)
        alpha = F.softmax(self.mlp(gate_in), dim=-1)  # (B, 3)
        z_fused = (alpha * branch_logits).sum(dim=-1) + self.fusion_bias
        return z_fused, alpha


class MSAFDetector(nn.Module):
    """Three MSAF branch heads plus gate; MAE extraction is supplied externally.

    Default outputs have features of dimensions 256/128/128. This constructor
    creates no pretrained encoder; legacy method/ checkpoint compatibility has
    not been established.
    """
    def __init__(
        self,
        num_residual_blocks: int = 4,
        local_scales: Tuple[int, ...] = (56, 112),
        local_top_k: int = 4,
        freq_resolutions: Tuple[int, ...] = (112, 224),
        detach_gate_state: bool = True,
    ):
        super().__init__()
        self.semantic_branch = RINESemanticBranch(num_residual_blocks=num_residual_blocks)
        self.local_branch = MultiScaleLocalBranch(scales=local_scales, top_k=local_top_k)
        self.frequency_branch = MultiScaleFrequencyBranch(resolutions=freq_resolutions)
        self.fusion_gate = QualityAwareFusionGate(detach_branch_state=detach_gate_state)

    def forward(
        self,
        x_norm: torch.Tensor,
        x_gray_unnorm: torch.Tensor,
        cls_tokens: List[torch.Tensor],
        native_hw: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        """Fuse matching views of a batch; return logits, probabilities and features.

        x_norm is normalized RGB (B,3,224,224); x_gray_unnorm is grayscale
        (B,1,224,224) in [0,1]; cls_tokens contains ordered (B,768) states.
        native_hw carries pre-resize dimensions, not dimensions inferred after
        resizing. All tensors must share a device and refer to the same images.
        """
        h_sem, s_sem = self.semantic_branch.forward_from_cls_tokens(cls_tokens)
        h_loc, s_loc = self.local_branch(x_norm)
        h_spec, s_spec = self.frequency_branch(x_gray_unnorm)

        branch_logits = torch.stack([s_sem, s_loc, s_spec], dim=1)
        q_stats = self.fusion_gate.extract_quality_statistics(x_gray_unnorm, native_hw=native_hw)
        z_fused, alpha = self.fusion_gate(branch_logits, q_stats)

        return {
            "logit": z_fused,
            "prob": torch.sigmoid(z_fused),
            "branch_logits": branch_logits,
            "branch_probs": torch.sigmoid(branch_logits),
            "alpha": alpha,
            "q_stats": q_stats,
            "h_sem": h_sem,
            "h_loc": h_loc,
            "h_spec": h_spec,
        }
