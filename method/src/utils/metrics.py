"""Metric computation for binary AI-generated image detection.

This module standardizes the score-to-metric conversion used across training,
external benchmark evaluation, robustness testing, and calibration analysis. It
reports discrimination metrics such as AUC, accuracy, F1, and AP together with
calibration-oriented metrics such as binary ECE and Brier score, which are
important for the paper's FSC and reliability claims.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


@dataclass
class MetricResult:
    auc: float
    acc: float
    f1: float
    ap: float
    ece: float  # 旧正类概率口径,仅用于历史结果可比,不建议作为正文主指标
    ece_binary: float  # 标准二分类口径(max(p, 1-p) 作为 confidence)
    brier: float


def expected_calibration_error(probs: np.ndarray, labels: np.ndarray, num_bins: int = 15) -> float:
    """正类概率口径 ECE。按 prob 分 bin,confidence = mean(prob)。

    这是旧实现,保留用于历史可比。对大量被正确分到负类的样本,conf 会偏小,
    acc 会偏大,|acc-conf| 偏大 → ECE 数值偏高。因此 0.5 左右的数值在这里是工具偏差。
    """
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    for i in range(num_bins):
        left, right = bins[i], bins[i + 1]
        mask = (probs >= left) & (probs < right if i < num_bins - 1 else probs <= right)
        if not np.any(mask):
            continue
        bin_probs = probs[mask]
        bin_labels = labels[mask]
        acc = np.mean((bin_probs >= 0.5) == bin_labels)
        conf = np.mean(bin_probs)
        ece += np.abs(acc - conf) * (mask.sum() / len(probs))
    return float(ece)


def expected_calibration_error_binary(probs: np.ndarray, labels: np.ndarray, num_bins: int = 15) -> float:
    """标准二分类 ECE,confidence = max(p, 1-p),按 confidence 分 bin。

    这是 Guo et al. 2017 的 ECE 的二分类形式,也是 calibration 文献的标准做法。
    """
    preds = (probs >= 0.5).astype(np.int64)
    correct = (preds == labels).astype(np.float64)
    confidences = np.maximum(probs, 1.0 - probs)
    bins = np.linspace(0.0, 1.0, num_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(num_bins):
        left, right = bins[i], bins[i + 1]
        if i < num_bins - 1:
            mask = (confidences >= left) & (confidences < right)
        else:
            mask = (confidences >= left) & (confidences <= right)
        if not np.any(mask):
            continue
        bin_acc = float(correct[mask].mean())
        bin_conf = float(confidences[mask].mean())
        ece += abs(bin_acc - bin_conf) * (mask.sum() / n)
    return float(ece)


def brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    return float(np.mean((probs - labels.astype(np.float32)) ** 2))


def _stable_sigmoid(logits: np.ndarray) -> np.ndarray:
    out = np.empty_like(logits, dtype=np.float64)
    pos = logits >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-logits[pos]))
    exp_x = np.exp(logits[~pos])
    out[~pos] = exp_x / (1.0 + exp_x)
    return out


def compute_metrics(logits: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> MetricResult:
    probs = _stable_sigmoid(logits)
    preds = (probs >= threshold).astype(np.int64)
    return MetricResult(
        auc=float(roc_auc_score(labels, probs)),
        acc=float(accuracy_score(labels, preds)),
        f1=float(f1_score(labels, preds)),
        ap=float(average_precision_score(labels, probs)),
        ece=expected_calibration_error(probs, labels),
        ece_binary=expected_calibration_error_binary(probs, labels),
        brier=brier_score(probs, labels),
    )
