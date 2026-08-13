"""Create deterministic train/validation/test manifest splits.

The script reads a sample manifest, shuffles it with a fixed seed, and writes
split CSV files according to the requested ratios. It supports reproducible
pilot experiments and generator-level protocols by keeping the split operation
explicit and auditable instead of hiding it inside a dataset class.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


def main() -> None:
    parser = argparse.ArgumentParser(description="Create deterministic split CSV files from a manifest.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-ratio", type=float, default=0.7)
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(args.manifest)
    required = {"path", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Manifest missing required columns: {sorted(missing)}")

    df = df.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    n = len(df)
    n_train = int(n * args.train_ratio)
    n_val = int(n * args.val_ratio)

    splits = {
        "train.csv": df.iloc[:n_train],
        "val.csv": df.iloc[n_train : n_train + n_val],
        "test.csv": df.iloc[n_train + n_val :],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, split_df in splits.items():
        split_df.to_csv(args.output_dir / name, index=False)


if __name__ == "__main__":
    main()
