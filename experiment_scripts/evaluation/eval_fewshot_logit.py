"""Run few-shot temperature/bias calibration on saved logits.

This post-hoc evaluation reads an existing predictions.csv, samples balanced
support sets for each K value, fits a scalar temperature-and-bias calibrator on
the support samples, and evaluates the remaining query samples. It is a
lightweight calibration baseline for the paper: no detector weights are updated,
and repeated seeds estimate how sensitive calibration is to the chosen support
examples.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.temperature_bias import TemperatureBiasCalibrator
from src.utils.metrics import compute_metrics


PRIMARY_METRICS = ["auc", "acc", "f1", "ap", "ece_binary", "brier"]
LEGACY_METRICS = ["ece"]


def sample_balanced_support(df: pd.DataFrame, k: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    """从 df 里近似均衡采样 K-shot,返回 (support, query=剩余)。"""
    if k == 0:
        return df.iloc[0:0], df
    pos_pool = df[df["label"] == 1]
    neg_pool = df[df["label"] == 0]

    # odd K must still use exactly K samples, otherwise 1/5-shot settings are invalid.
    pos_need = min((k + 1) // 2, len(pos_pool))
    neg_need = min(k - pos_need, len(neg_pool))
    remaining = k - (pos_need + neg_need)

    if remaining > 0:
        extra_pos = min(remaining, len(pos_pool) - pos_need)
        pos_need += extra_pos
        remaining -= extra_pos
    if remaining > 0:
        extra_neg = min(remaining, len(neg_pool) - neg_need)
        neg_need += extra_neg
        remaining -= extra_neg
    if remaining > 0:
        raise ValueError(
            f"Cannot sample {k} shots from predictions with only {len(pos_pool)} positives "
            f"and {len(neg_pool)} negatives."
        )

    pos_idx = rng.choice(pos_pool.index.to_numpy(), size=pos_need, replace=False)
    neg_idx = rng.choice(neg_pool.index.to_numpy(), size=neg_need, replace=False)
    support_idx = np.concatenate([pos_idx, neg_idx]).astype(np.int64)
    support = df.loc[support_idx]
    query = df.drop(support_idx)
    return support, query


def run_one(
    df: pd.DataFrame,
    k: int,
    seed: int,
    per_generator: bool,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    support, query = sample_balanced_support(df, k, rng)

    if k == 0:
        calibrated_logits = query["logit"].to_numpy().astype(np.float32)
    else:
        calib = TemperatureBiasCalibrator()
        support_logits = torch.tensor(support["logit"].to_numpy(copy=True), dtype=torch.float32)
        support_labels = torch.tensor(support["label"].to_numpy(copy=True), dtype=torch.long)
        calib.fit(support_logits, support_labels)
        calibrated_logits = calib.apply(query["logit"].to_numpy().astype(np.float32))

    labels = query["label"].to_numpy().astype(np.int64)
    overall = compute_metrics(calibrated_logits, labels).__dict__
    overall["support_n"] = int(len(support))
    result = {"__all__": overall}

    if per_generator and "generator" in query.columns:
        for gen, sub in query.assign(_logit=calibrated_logits).groupby("generator"):
            pos = int((sub["label"] == 1).sum())
            neg = int((sub["label"] == 0).sum())
            if pos == 0 or neg == 0:
                # 单类 AUC/ECE 无意义,只给 recall/acc
                preds = (sub["_logit"].to_numpy() >= 0.0).astype(np.int64)  # threshold on logit
                if pos > 0:
                    recall = float((preds == 1).sum() / pos)
                else:
                    recall = float((preds == 0).sum() / neg)
                result[str(gen)] = {"n": len(sub), "pos": pos, "neg": neg, "recall_majority": recall}
            else:
                m = compute_metrics(sub["_logit"].to_numpy(), sub["label"].to_numpy()).__dict__
                m["n"] = len(sub); m["pos"] = pos; m["neg"] = neg
                result[str(gen)] = m
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ks", nargs="*", type=int, default=[0, 1, 5, 10, 20])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    parser.add_argument("--no-per-generator", action="store_true")
    args = parser.parse_args()

    df = pd.read_csv(args.predictions)
    if "generator" not in df.columns:
        df["generator"] = ""

    all_rows: list[dict[str, object]] = []
    for k in args.ks:
        for seed in args.seeds:
            r = run_one(df, k=k, seed=seed, per_generator=not args.no_per_generator)
            for scope, metrics in r.items():
                row = {"k": k, "seed": seed, "scope": scope, **metrics}
                all_rows.append(row)

    out_df = pd.DataFrame(all_rows)
    value_cols = [c for c in out_df.columns if c not in ("k", "seed", "scope", "n", "pos", "neg")]
    for col in value_cols:
        out_df[col] = pd.to_numeric(out_df[col], errors="coerce")

    summary_stats = (
        out_df.groupby(["k", "scope"])[value_cols]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary_stats.columns = [
        col if isinstance(col, str) else f"{col[0]}_{col[1]}".rstrip("_")
        for col in summary_stats.columns.to_flat_index()
    ]

    overall_summary = summary_stats[summary_stats["scope"] == "__all__"].copy()
    per_generator_summary = summary_stats[summary_stats["scope"] != "__all__"].copy()

    def ordered_display_cols(df: pd.DataFrame, include_seed: bool = False) -> list[str]:
        base = ["k"] + (["seed"] if include_seed else []) + ["scope"]
        cols = base + [c for c in ["support_n", *PRIMARY_METRICS, "recall_majority"] if c in df.columns]
        legacy_cols = [c for c in LEGACY_METRICS if c in df.columns]
        return cols + legacy_cols

    def summary_display_cols(df: pd.DataFrame) -> list[str]:
        cols = ["k", "scope"]
        if "support_n_mean" in df.columns:
            cols.append("support_n_mean")
        for metric in PRIMARY_METRICS:
            mean_col = f"{metric}_mean"
            std_col = f"{metric}_std"
            if mean_col in df.columns:
                cols.append(mean_col)
            if std_col in df.columns:
                cols.append(std_col)
        if "recall_majority_mean" in df.columns:
            cols.append("recall_majority_mean")
        if "recall_majority_std" in df.columns:
            cols.append("recall_majority_std")
        for metric in LEGACY_METRICS:
            mean_col = f"{metric}_mean"
            std_col = f"{metric}_std"
            if mean_col in df.columns:
                cols.append(mean_col)
            if std_col in df.columns:
                cols.append(std_col)
        return cols

    def df_to_md(d: pd.DataFrame) -> str:
        if d.empty:
            return "_empty_\n"
        cols = list(d.columns)
        header = "| " + " | ".join(cols) + " |\n"
        sep = "| " + " | ".join("---" for _ in cols) + " |\n"
        body = []
        for _, row in d.iterrows():
            cells = []
            for c in cols:
                v = row[c]
                if isinstance(v, float) and not np.isnan(v):
                    cells.append(f"{v:.4f}")
                elif isinstance(v, float) and np.isnan(v):
                    cells.append("nan")
                else:
                    cells.append(str(v))
            body.append("| " + " | ".join(cells) + " |")
        return header + sep + "\n".join(body) + "\n"

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"# Few-shot calibration evaluation\n\n")
        f.write(f"Source: `{args.predictions}`\n\n")
        f.write(f"Ks: {args.ks}  Seeds: {args.seeds}\n\n")
        f.write("> Primary calibration metrics for正文/二区表格: standard ECE-binary and Brier. "
                "Legacy `ece` is kept only for backward comparability.\n\n")
        f.write("## Overall aggregated (mean ± std over seeds)\n\n")
        f.write(df_to_md(overall_summary[summary_display_cols(overall_summary)]))
        if not per_generator_summary.empty:
            f.write("\n## Per-generator aggregated (mean ± std over seeds)\n\n")
            f.write(df_to_md(per_generator_summary[summary_display_cols(per_generator_summary)]))
        f.write("\n## All seeds\n\n")
        f.write(df_to_md(out_df[ordered_display_cols(out_df, include_seed=True)]))
    print(f"Wrote results to {out_path}")


if __name__ == "__main__":
    main()
