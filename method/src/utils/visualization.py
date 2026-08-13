"""Visualization helpers for experiment diagnostics.

This module contains lightweight plotting routines used by training or analysis
code when a quick reliability curve, score distribution, or metric trend is
needed. It is intentionally separate from the publication-quality figure scripts
in directory 4: functions here support development-time inspection, whereas the
paper figures are generated from aggregated CSV results.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def plot_reliability_diagram(
    probs: np.ndarray,
    labels: np.ndarray,
    output_path: str | Path,
    num_bins: int = 15,
    mode: str = "binary",
) -> None:
    """绘制可靠性图。

    mode="binary"(默认):标准二分类 reliability,confidence = max(p, 1-p),按 confidence 分 bin。
    mode="pos":旧口径,按正类概率分 bin(和 metrics.py 的旧 ECE 口径对齐)。
    """
    assert mode in ("binary", "pos")
    if mode == "binary":
        preds = (probs >= 0.5).astype(np.int64)
        confidences = np.maximum(probs, 1.0 - probs)
        correct = (preds == labels).astype(np.float64)
    else:
        confidences = probs
        correct = ((probs >= 0.5) == labels).astype(np.float64)

    bins = np.linspace(0.0, 1.0, num_bins + 1)
    bin_acc = []
    bin_conf = []
    for i in range(num_bins):
        left, right = bins[i], bins[i + 1]
        if i < num_bins - 1:
            mask = (confidences >= left) & (confidences < right)
        else:
            mask = (confidences >= left) & (confidences <= right)
        if not np.any(mask):
            bin_acc.append(0.0)
            bin_conf.append((left + right) / 2)
            continue
        bin_acc.append(float(correct[mask].mean()))
        bin_conf.append(float(confidences[mask].mean()))

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="perfect calibration")
    plt.bar(bin_conf, bin_acc, width=1.0 / num_bins, alpha=0.6, edgecolor="black", label=f"{mode}")
    plt.xlabel("Confidence" if mode == "binary" else "P(positive)")
    plt.ylabel("Accuracy")
    plt.title(f"Reliability Diagram ({mode})")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend(loc="upper left")
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()
