"""
Stage 1 reference training objective:
  L_S1 = L_cls(z, y) + lambda_1 * L_cons(p) + lambda_2 * L_div(h_sem, h_loc, h_spec)

The criterion owns trainable feature projections. Include its parameters in
the optimizer and its state_dict in checkpoints along with the detector.
Consistency acts on scalar probabilities; diversity acts on projected feature
directions. These are distinct spaces, not contradictory penalties on one vector.
"""
from typing import Dict
import torch
import torch.nn as nn
import torch.nn.functional as F


class MSAFLoss(nn.Module):
    """Fused BCE plus branch consistency and three-pair cosine-margin diversity.

    Expects the MSAFDetector output dictionary and binary targets (B,).
    The default feature dimensions are 256/128/128; no extra per-branch BCE is
    added. A zero diversity term is possible when all similarities are below tau.
    """
    def __init__(
        self,
        lambda_cons: float = 0.1,
        lambda_div: float = 0.05,
        tau_div: float = 0.25,
        proj_dim: int = 128,
    ):
        super().__init__()
        self.lambda_cons = lambda_cons
        self.lambda_div = lambda_div
        self.tau_div = tau_div
        self.P_sem = nn.Linear(256, proj_dim, bias=False)
        self.P_loc = nn.Linear(128, proj_dim, bias=False)
        self.P_spec = nn.Linear(128, proj_dim, bias=False)

    def forward(self, outputs: Dict[str, torch.Tensor], targets: torch.Tensor) -> Dict[str, torch.Tensor]:
        """Return differentiable loss components; backpropagate the `loss` entry."""
        y = targets.float()
        l_cls = F.binary_cross_entropy_with_logits(outputs["logit"], y)

        # Decision-space consistency regularizer L_cons (Eq. 12)
        p = outputs["branch_probs"]  # (B, 3)
        p_mean = p.mean(dim=1, keepdim=True)
        l_cons = ((p - p_mean) ** 2).mean()

        # Feature-space diversity regularizer L_div (Eq. 13)
        u_sem = F.normalize(self.P_sem(outputs["h_sem"]), dim=-1)
        u_loc = F.normalize(self.P_loc(outputs["h_loc"]), dim=-1)
        u_spec = F.normalize(self.P_spec(outputs["h_spec"]), dim=-1)

        c12 = F.relu((u_sem * u_loc).sum(dim=-1).abs() - self.tau_div).mean()
        c13 = F.relu((u_sem * u_spec).sum(dim=-1).abs() - self.tau_div).mean()
        c23 = F.relu((u_loc * u_spec).sum(dim=-1).abs() - self.tau_div).mean()
        # Average three unordered pairs, not six ordered pairs.
        l_div = (c12 + c13 + c23) / 3.0

        total = l_cls + self.lambda_cons * l_cons + self.lambda_div * l_div
        return {"loss": total, "l_cls": l_cls, "l_cons": l_cons, "l_div": l_div}
