"""Run paired significance tests and multi-seed stability summaries.

This script compares MSAF with strong baselines on the main external
benchmarks using bootstrap AUC differences, confidence intervals, and available
multi-seed statistics. The output is meant to support the paper's claim that
the observed improvements are not only numerically larger but also statistically
more reliable across seeds and datasets.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments")
PRIMARY_METRICS = ["auc", "acc", "f1", "ap", "ece_binary", "brier"]


def load_predictions(path: Path) -> tuple[np.ndarray, np.ndarray]:
    df = pd.read_csv(path)
    return df["logit"].to_numpy(), df["label"].to_numpy()


def bootstrap_auc(logits, labels, n_boot=1000, seed=42) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(labels)
    aucs = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        try:
            aucs.append(roc_auc_score(labels[idx], logits[idx]))
        except Exception:
            pass
    aucs = np.array(aucs)
    return aucs.mean(), np.percentile(aucs, 2.5), np.percentile(aucs, 97.5)






def paired_bootstrap_auc_diff(logits_a, logits_b, labels, n_boot=1000, seed=42) -> tuple[float, float]:
    """Paired bootstrap: on each resample compute AUC_a - AUC_b; return mean diff + p-value."""
    rng = np.random.default_rng(seed)
    n = len(labels)
    diffs = []
    for _ in range(n_boot):
        idx = rng.choice(n, n, replace=True)
        try:
            a = roc_auc_score(labels[idx], logits_a[idx])
            b = roc_auc_score(labels[idx], logits_b[idx])
            diffs.append(a - b)
        except Exception:
            pass
    diffs = np.array(diffs)
    mean_diff = diffs.mean()
    p_value = min(np.mean(diffs <= 0), np.mean(diffs >= 0)) * 2
    return mean_diff, p_value


def load_overall_row(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    return df[df["generator"] == "__all__"].iloc[0]


def collect_seed_rows(paths: dict[int, Path]) -> list[tuple[int, pd.Series]]:
    rows: list[tuple[int, pd.Series]] = []
    for seed, path in paths.items():
        if path.exists():
            rows.append((seed, load_overall_row(path)))
    return rows


def append_multiseed_section(lines: list[str], title: str, paths: dict[int, Path], metrics: list[str]) -> None:
    lines.append(f"## {title}\n\n")
    rows = collect_seed_rows(paths)
    if not rows:
        lines.append("_multi-seed metrics missing_\n\n")
        return

    header_metrics = [m.upper() if m != "ece_binary" else "ECE" for m in metrics]
    lines.append("| Seed | " + " | ".join(header_metrics) + " |\n")
    lines.append("|---|" + "---|" * len(header_metrics) + "\n")
    for seed, row in rows:
        vals = [f"{float(row[m]):.4f}" if m in row else "-" for m in metrics]
        lines.append(f"| {seed} | " + " | ".join(vals) + " |\n")

    summary_cells = []
    for metric in metrics:
        metric_vals = [float(row[metric]) for _, row in rows if metric in row]
        if metric_vals:
            arr = np.array(metric_vals, dtype=np.float64)
            summary_cells.append(f"**{arr.mean():.4f} ± {arr.std():.4f}**")
        else:
            summary_cells.append("-")
    lines.append(f"| **Mean ± Std** | " + " | ".join(summary_cells) + " |\n\n")


BENCHMARKS = {
    "AIGCDetectBench": {
        "MSAF": ROOT / "main_results" / "msaf_on_aigcdetectbench_predictions.csv",
        "RINE": ROOT / "cross_bench" / "aide_scale_rine_on_aigcdetectbench_predictions.csv",
        "FatFormer": ROOT / "cross_bench" / "aide_scale_fatformer_on_aigcdetectbench_predictions.csv",
        "AIDE": ROOT / "main_results" / "aide_on_aigcdetectbench_predictions.csv",
        "CNNDetect": ROOT / "cross_bench" / "aide_scale_cnndetect_on_aigcdetectbench_predictions.csv",
    },
    "CO-SPYBench": {
        "MSAF": ROOT / "h5_cospy" / "msaf_on_cospy_predictions.csv",
        "RINE": ROOT / "h5_cospy" / "rine_on_cospy_predictions.csv",
        "FatFormer": ROOT / "h5_cospy" / "fatformer_on_cospy_predictions.csv",
        "AIDE": ROOT / "h5_cospy" / "aide_on_cospy_predictions.csv",
        "CNNDetect": ROOT / "h5_cospy" / "cnndetect_on_cospy_predictions.csv",
    },
    "DFBench": {
        "MSAF": ROOT / "dfbench" / "msaf_on_dfbench_predictions.csv",
        "RINE": ROOT / "dfbench" / "rine_on_dfbench_predictions.csv",
        "FatFormer": ROOT / "dfbench" / "fatformer_on_dfbench_predictions.csv",
        "AIDE": ROOT / "dfbench" / "aide_on_dfbench_predictions.csv",
        "CNNDetect": ROOT / "dfbench" / "cnndetect_on_dfbench_predictions.csv",
    },
}


MULTISEED_PATHS = {
    "AIGCDetectBench": {
        42: ROOT / "main_results" / "msaf_on_aigcdetectbench.csv",
        123: ROOT / "main_results" / "msaf_seed123_on_aigcdetectbench.csv",
        777: ROOT / "main_results" / "msaf_seed777_on_aigcdetectbench.csv",
    },
    "CO-SPYBench": {
        42: ROOT / "h5_cospy" / "msaf_on_cospy.csv",
        123: ROOT / "h5_cospy" / "msaf_seed123_on_cospy.csv",
        777: ROOT / "h5_cospy" / "msaf_seed777_on_cospy.csv",
    },
    "DFBench": {
        42: ROOT / "dfbench" / "msaf_on_dfbench.csv",
        123: ROOT / "dfbench" / "msaf_seed123_on_dfbench.csv",
        777: ROOT / "dfbench" / "msaf_seed777_on_dfbench.csv",
    },
}


def main() -> None:
    lines = ["# 显著性检验结果(paired bootstrap AUC diff, 1000 resamples)\n\n"]
    for bench, methods in BENCHMARKS.items():
        if "MSAF" not in methods or not methods["MSAF"].exists():
            lines.append(f"## {bench}: MSAF predictions missing, skip\n\n")
            continue
        lines.append(f"## {bench}\n\n")
        our_logits, labels = load_predictions(methods["MSAF"])
        our_auc, lo, hi = bootstrap_auc(our_logits, labels)
        lines.append(f"**MSAF AUC = {our_auc:.4f} [95% CI: {lo:.4f}, {hi:.4f}]**\n\n")
        lines.append("| Method | AUC | 95% CI | AUC diff vs ours | p-value |\n")
        lines.append("|---|---|---|---|---|\n")
        for other_name, other_path in methods.items():
            if other_name == "MSAF" or not other_path.exists():
                continue
            logits, labels_ = load_predictions(other_path)
            if len(labels_) != len(labels):
                lines.append(f"| {other_name} | - | - | shape mismatch | - |\n")
                continue
            auc, lo2, hi2 = bootstrap_auc(logits, labels)
            diff, p = paired_bootstrap_auc_diff(our_logits, logits, labels)
            significance = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
            lines.append(f"| {other_name} | {auc:.4f} | [{lo2:.4f}, {hi2:.4f}] | {diff:+.4f} | {p:.4f} {significance} |\n")
        lines.append("\n")

    for bench in ["AIGCDetectBench", "CO-SPYBench", "DFBench"]:
        append_multiseed_section(
            lines,
            f"Multi-seed MSAF ({bench})",
            MULTISEED_PATHS[bench],
            PRIMARY_METRICS if bench == "AIGCDetectBench" else ["auc"],
        )

    out = ROOT.parent / "experiments" / "summary" / "significance.md"
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out}")
    print("".join(lines))


if __name__ == "__main__":
    main()
