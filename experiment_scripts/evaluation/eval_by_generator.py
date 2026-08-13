"""Evaluate saved predictions separately for each generator.

The script reads a predictions CSV containing path, label, logit, and generator
columns, slices the test set by generator name, and computes AUC, ACC, F1, AP,
ECE, binary ECE, and Brier score for each slice. It supports the paper's
generator-level generalization analysis by exposing which synthesis families are
easy or difficult instead of reporting only one overall average.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.utils.metrics import compute_metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    if "generator" not in df.columns:
        raise SystemExit(f"{args.predictions} has no 'generator' column")

    rows = []
    # 先写一个 overall 行
    overall = compute_metrics(df["logit"].to_numpy(), df["label"].to_numpy(), threshold=args.threshold).__dict__
    overall["generator"] = "__all__"
    overall["n"] = int(len(df))
    overall["pos"] = int((df["label"] == 1).sum())
    overall["neg"] = int((df["label"] == 0).sum())
    rows.append(overall)

    for gen, sub in df.groupby("generator"):
        if len(sub) == 0:
            continue
        pos = int((sub["label"] == 1).sum())
        neg = int((sub["label"] == 0).sum())
        # 单类 bin 无法算 AUC,写 nan
        if pos == 0 or neg == 0:
            row = {"auc": float("nan"), "acc": float("nan"), "f1": float("nan"),
                   "ap": float("nan"), "ece": float("nan"), "ece_binary": float("nan"),
                   "brier": float("nan")}
        else:
            row = compute_metrics(sub["logit"].to_numpy(), sub["label"].to_numpy(), threshold=args.threshold).__dict__
        row["generator"] = str(gen)
        row["n"] = int(len(sub))
        row["pos"] = pos
        row["neg"] = neg
        rows.append(row)

    cols = ["generator", "n", "pos", "neg", "auc", "acc", "f1", "ap", "ece", "ece_binary", "brier"]
    out_df = pd.DataFrame(rows)[cols]
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = "| " + " | ".join(out_df.columns) + " |\n"
    sep = "| " + " | ".join("---" for _ in out_df.columns) + " |\n"
    body = []
    for _, r in out_df.iterrows():
        parts = []
        for c in out_df.columns:
            v = r[c]
            if isinstance(v, float):
                parts.append("nan" if np.isnan(v) else f"{v:.4f}")
            else:
                parts.append(str(v))
        body.append("| " + " | ".join(parts) + " |")
    text = f"# Per-generator metrics\n\nSource: `{args.predictions}`\nThreshold: {args.threshold}\n\n"
    text += header + sep + "\n".join(body) + "\n"
    out_path.write_text(text, encoding="utf-8")
    print(f"Wrote {len(out_df)} rows to {out_path}")


if __name__ == "__main__":
    main()
