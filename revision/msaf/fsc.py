"""
Stage 2 reference post-hoc calibration of fixed scalar detector logits.
Implements:
  - FewShotCalibrator (Proposed FSC):
      1) Closed-form prototype anchoring: b_proto = (mu_1 + mu_0)/2, T_proto = clip((mu_1 - mu_0)/4, 0.5, 8.0)
      2) Full-batch Adam gradient fitting on support set (300 steps, lr=0.1) -> (T_g, b_g)
      3) Sample-size shrinkage by K: w(K) = K / (K + K0), K0 = 5
  - TemperatureScaling, PlattScaling, TempBiasCalibrator, and calibration metrics (ECE-binary, Brier, NLL)

Inputs must be finite, nonempty 1-D arrays with matching 0/1 labels. Fit on
support data only; query separation and repeated draws are caller responsibilities.
All fits use CPU float32 full-batch Adam, with no L2 penalty or early stopping.
These utilities neither retrain the detector nor correct shifted class priors.
"""
from typing import Dict, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def sigmoid_np(x: np.ndarray) -> np.ndarray:
    """Overflow-safe sigmoid with logits clipped to [-40, 40]."""
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_calibration_metrics(probs: np.ndarray, labels: np.ndarray, n_bins: int = 15) -> Dict[str, float]:
    """Compute sample-mean Brier/NLL and equal-width class-1 probability ECE.

    ECE compares bin-average probability to bin-average binary label, not
    argmax confidence to accuracy. Empty bins contribute zero; probabilities
    are clipped to [1e-7, 1-1e-7] before computing all three metrics.
    """
    probs = np.clip(probs, 1e-7, 1.0 - 1e-7)
    labels = labels.astype(np.float64)
    brier = float(np.mean((probs - labels) ** 2))
    nll = float(-np.mean(labels * np.log(probs) + (1.0 - labels) * np.log(1.0 - probs)))

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    N = len(labels)
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (probs >= bins[i]) & (probs <= bins[i + 1])
        else:
            mask = (probs >= bins[i]) & (probs < bins[i + 1])
        if np.any(mask):
            acc_bin = np.mean(labels[mask])
            conf_bin = np.mean(probs[mask])
            ece += (np.sum(mask) / N) * abs(acc_bin - conf_bin)
    return {"ece": float(ece), "brier": brier, "nll": nll}


class FewShotCalibrator:
    """Prototype-shrunk positive-temperature and bias calibration.

    For balanced support K denotes samples per class, not the total 2K.
    Bias is interpolated arithmetically, temperature geometrically. Fit before
    prediction; positive temperature preserves ordering except numerical ties.
    """
    def __init__(
        self,
        k0: float = 5.0,
        t_min: float = 0.5,
        t_max: float = 8.0,
        steps: int = 300,
        lr: float = 0.1,
    ):
        self.k0 = k0
        self.t_min = t_min
        self.t_max = t_max
        self.steps = steps
        self.lr = lr
        self.T_star = 1.0
        self.b_star = 0.0
        self.T_proto = 1.0
        self.b_proto = 0.0
        self.T_g = 1.0
        self.b_g = 0.0

    def _fit_gradient(self, z_sup: np.ndarray, y_sup: np.ndarray) -> Tuple[float, float]:
        """Fit BCE of (z-b)/T with Adam; clamp exp(log_T) in the forward pass.

        Clipping may stop temperature gradients at the bounds. No convergence
        guarantee or explicit regularization term is implemented.
        """
        z_t = torch.tensor(z_sup, dtype=torch.float32)
        y_t = torch.tensor(y_sup, dtype=torch.float32)
        log_T = torch.zeros(1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([log_T, b], lr=self.lr)

        for _ in range(self.steps):
            opt.zero_grad()
            T = torch.exp(log_T).clamp(self.t_min, self.t_max)
            logits_cal = (z_t - b) / T
            loss = F.binary_cross_entropy_with_logits(logits_cal, y_t)
            loss.backward()
            opt.step()

        T_g = float(torch.exp(log_T).clamp(self.t_min, self.t_max).item())
        b_g = float(b.item())
        return T_g, b_g

    def fit(self, z_sup: np.ndarray, y_sup: np.ndarray, k_per_class: Optional[float] = None) -> "FewShotCalibrator":
        """Fit only support logits; infer K=N/2 when k_per_class is omitted.

        N/2 is a per-class count only for balanced support. Missing one class
        triggers gradient-only fallback, not a statistically validated remedy.
        """
        z_sup = np.asarray(z_sup, dtype=np.float64)
        y_sup = np.asarray(y_sup, dtype=np.float64)
        pos_mask = y_sup == 1
        neg_mask = y_sup == 0

        self.T_g, self.b_g = self._fit_gradient(z_sup, y_sup)

        if np.any(pos_mask) and np.any(neg_mask):
            mu_1 = float(np.mean(z_sup[pos_mask]))
            mu_0 = float(np.mean(z_sup[neg_mask]))
            self.b_proto = 0.5 * (mu_1 + mu_0)
            self.T_proto = float(np.clip((mu_1 - mu_0) / 4.0, self.t_min, self.t_max))

            K_eff = float(k_per_class) if k_per_class is not None else 0.5 * len(y_sup)
            w = K_eff / (K_eff + self.k0)
            self.b_star = w * self.b_g + (1.0 - w) * self.b_proto
            self.T_star = float(np.exp(w * np.log(self.T_g) + (1.0 - w) * np.log(self.T_proto)))
        else:
            # Fallback to gradient fit if one class is absent
            self.b_proto, self.T_proto = self.b_g, self.T_g
            self.b_star, self.T_star = self.b_g, self.T_g
        return self

    def predict_proba(self, z_query: np.ndarray) -> np.ndarray:
        """Apply fitted FSC parameters to held-out logits without using labels."""
        return sigmoid_np((np.asarray(z_query, dtype=np.float64) - self.b_star) / self.T_star)


class TemperatureScaling:
    """Positive-temperature scaling, fitted here with bounded full-batch Adam.

    Unlike FSC/temperature+bias, this variant has no learned boundary shift.
    """
    def __init__(self, t_min: float = 0.5, t_max: float = 8.0, steps: int = 300, lr: float = 0.1):
        self.t_min = t_min
        self.t_max = t_max
        self.steps = steps
        self.lr = lr
        self.T = 1.0

    def fit(self, z_sup: np.ndarray, y_sup: np.ndarray) -> "TemperatureScaling":
        z_t = torch.tensor(z_sup, dtype=torch.float32)
        y_t = torch.tensor(y_sup, dtype=torch.float32)
        log_T = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([log_T], lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            T = torch.exp(log_T).clamp(self.t_min, self.t_max)
            loss = F.binary_cross_entropy_with_logits(z_t / T, y_t)
            loss.backward()
            opt.step()
        self.T = float(torch.exp(log_T).clamp(self.t_min, self.t_max).item())
        return self

    def predict_proba(self, z_query: np.ndarray) -> np.ndarray:
        return sigmoid_np(np.asarray(z_query, dtype=np.float64) / self.T)


class TempBiasCalibrator:
    """Temperature+bias gradient fit, using the same optimizer as FSC.

    No prototype shrinkage is applied. fit() must precede predict_proba(),
    because it initializes T and b.
    """
    def __init__(self, t_min: float = 0.5, t_max: float = 8.0, steps: int = 300, lr: float = 0.1):
        self.fsc = FewShotCalibrator(k0=0.0, t_min=t_min, t_max=t_max, steps=steps, lr=lr)

    def fit(self, z_sup: np.ndarray, y_sup: np.ndarray) -> "TempBiasCalibrator":
        self.T, self.b = self.fsc._fit_gradient(z_sup, y_sup)
        return self

    def predict_proba(self, z_query: np.ndarray) -> np.ndarray:
        return sigmoid_np((np.asarray(z_query, dtype=np.float64) - self.b) / self.T)


class PlattScaling:
    """Unconstrained logistic fit p = sigma(a*z+c), with hard binary targets.

    No original Platt target smoothing is implemented. a can become negative,
    so this variant is not guaranteed to preserve the detector's ranking.
    """
    def __init__(self, steps: int = 300, lr: float = 0.1):
        self.steps = steps
        self.lr = lr
        self.a = 1.0
        self.c = 0.0

    def fit(self, z_sup: np.ndarray, y_sup: np.ndarray) -> "PlattScaling":
        z_t = torch.tensor(z_sup, dtype=torch.float32)
        y_t = torch.tensor(y_sup, dtype=torch.float32)
        a = torch.ones(1, requires_grad=True)
        c = torch.zeros(1, requires_grad=True)
        opt = torch.optim.Adam([a, c], lr=self.lr)
        for _ in range(self.steps):
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(a * z_t + c, y_t)
            loss.backward()
            opt.step()
        self.a = float(a.item())
        self.c = float(c.item())
        return self

    def predict_proba(self, z_query: np.ndarray) -> np.ndarray:
        return sigmoid_np(self.a * np.asarray(z_query, dtype=np.float64) + self.c)
