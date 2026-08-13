"""Summarize leave-one-generator-out experiments into the E2 table.

This utility collects the per-generator LOO reports and prediction files, then
builds a Markdown table showing performance under different K-shot calibration
settings. Each held-out generator becomes one row, and the script also reports
cross-generator mean and standard deviation so the paper can discuss unseen
generator generalization rather than only aggregate test-set accuracy.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.temperature_bias import TemperatureBiasCalibrator
from src.utils.metrics import compute_metrics
import torch


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-root", default="/root/autodl-tmp/AIproject/logs")
    parser.add_argument("--generators", nargs="+", default=["adm", "midjourney", "sd15", "vqdm", "wukong"])
    parser.add_argument("--output", default="/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/e2_loo_main_table.md")
    parser.add_argument("--ks", nargs="*", type=int, default=[0, 16, 32, 64])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    rows: list[dict[str, object]] = []
    for gen in args.generators:
        pred_path = Path(args.logs_root) / f"loo_{gen}" / "predictions.csv"
        if not pred_path.exists():
            print(f"missing {pred_path}, skip")
            continue
        df = pd.read_csv(pred_path)
        logits_all = df["logit"].to_numpy().astype(np.float32)
        labels_all = df["label"].to_numpy().astype(np.int64)

        for k in args.ks:
            f1s, ece_bs, aucs, briers = [], [], [], []
            for seed in args.seeds:
                rng = np.random.default_rng(seed)
                if k == 0:
                    calibrated = logits_all
                    q_logits, q_labels = calibrated, labels_all
                else:
                    half = k // 2
                    pos_idx = np.where(labels_all == 1)[0]
                    neg_idx = np.where(labels_all == 0)[0]
                    sp = rng.choice(pos_idx, size=min(half, len(pos_idx)), replace=False)
                    sn = rng.choice(neg_idx, size=min(half, len(neg_idx)), replace=False)
                    support = np.concatenate([sp, sn])
                    query = np.setdiff1d(np.arange(len(labels_all)), support)
                    calib = TemperatureBiasCalibrator()
                    calib.fit(torch.as_tensor(logits_all[support], dtype=torch.float32),
                              torch.as_tensor(labels_all[support], dtype=torch.long))
                    q_logits = calib.apply(logits_all[query].astype(np.float32))
                    q_labels = labels_all[query]
                # 计算指标(只在两类都存在时报 auc / ece_binary)
                if len(np.unique(q_labels)) < 2:
                    f1 = np.nan
                    ece_b = np.nan
                    auc = np.nan
                    brier = np.nan
                else:
                    m = compute_metrics(q_logits, q_labels)
                    f1 = m.f1
                    ece_b = m.ece_binary
                    auc = m.auc
                    brier = m.brier
                f1s.append(f1); ece_bs.append(ece_b); aucs.append(auc); briers.append(brier)
            rows.append({
                "held_out": gen, "k": k,
                "auc_mean": float(np.nanmean(aucs)) if any(~np.isnan(aucs)) else np.nan,
                "auc_std": float(np.nanstd(aucs)) if any(~np.isnan(aucs)) else np.nan,
                "f1_mean": float(np.nanmean(f1s)) if any(~np.isnan(f1s)) else np.nan,
                "f1_std": float(np.nanstd(f1s)) if any(~np.isnan(f1s)) else np.nan,
                "ece_binary_mean": float(np.nanmean(ece_bs)) if any(~np.isnan(ece_bs)) else np.nan,
                "brier_mean": float(np.nanmean(briers)) if any(~np.isnan(briers)) else np.nan,
            })

    df = pd.DataFrame(rows)

    # 跨生成器平均行
    overall_rows = []
    for k in args.ks:
        sub = df[df["k"] == k]
        if sub.empty:
            continue
        overall_rows.append({
            "held_out": "__avg__", "k": k,
            "auc_mean": float(np.nanmean(sub["auc_mean"])),
            "auc_std": float(np.nanmean(sub["auc_std"])),
            "f1_mean": float(np.nanmean(sub["f1_mean"])),
            "f1_std": float(np.nanmean(sub["f1_std"])),
            "ece_binary_mean": float(np.nanmean(sub["ece_binary_mean"])),
            "brier_mean": float(np.nanmean(sub["brier_mean"])),
        })
    df = pd.concat([df, pd.DataFrame(overall_rows)], ignore_index=True)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = ["# E2 LOO Main Table", "",
             f"Generators: {args.generators}",
             f"Ks: {args.ks}  Seeds: {args.seeds}",
             f"Source: `{args.logs_root}/loo_*/predictions.csv`", ""]
    cols = ["held_out", "k", "auc_mean", "auc_std", "f1_mean", "f1_std", "ece_binary_mean", "brier_mean"]
    lines.append("| " + " | ".join(cols) + " |")
    lines.append("| " + " | ".join("---" for _ in cols) + " |")
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, float):
                cells.append("nan" if np.isnan(v) else f"{v:.4f}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote to {out_path}")


if __name__ == "__main__":
    main()
