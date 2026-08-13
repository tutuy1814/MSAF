"""Evaluation helpers for converting model outputs into metrics.

This file provides reusable routines for running inference over a dataloader,
collecting logits, labels, paths, and generator names, then computing the common
metric dictionary. It is used by command-line evaluation scripts to ensure that
standard testing, external benchmark testing, and result export all follow the
same prediction format.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def save_metrics(metrics: dict[str, float], output_path: str | Path) -> None:
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([metrics]).to_csv(path, index=False)
