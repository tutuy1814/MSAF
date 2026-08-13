"""Plot a reliability diagram from saved prediction logits.

The script reads a predictions CSV, converts logits to probabilities, and calls
the shared visualization helper to draw binary or positive-class calibration
curves. It is mainly a diagnostic bridge between evaluation outputs and the
paper's calibration discussion, allowing quick checks of whether confidence is
aligned with empirical accuracy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.visualization import plot_reliability_diagram


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot reliability diagram from logits CSV.")
    parser.add_argument("--input-csv", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--logit-col", type=str, default="logit")
    parser.add_argument("--label-col", type=str, default="label")
    parser.add_argument("--mode", choices=["binary", "pos"], default="binary")
    args = parser.parse_args()

    df = pd.read_csv(args.input_csv)
    logits = df[args.logit_col].to_numpy().astype("float64")
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    labels = df[args.label_col].to_numpy().astype(int)
    plot_reliability_diagram(probs=probs, labels=labels, output_path=args.output, mode=args.mode)


if __name__ == "__main__":
    main()
