"""Generate the figure and table artifacts for FSC analysis.

The script consumes cross-dataset calibration CSV files and produces the main
FSC Markdown table, ECE-vs-K curves, reliability diagrams, and component
ablation summaries. It is the visualization counterpart to the few-shot
calibration scripts in directory 2, translating repeated K-shot runs into
paper-ready evidence about calibration quality and sample efficiency.
"""

from __future__ import annotations
import numpy as np
import pandas as pd
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
sys.path.insert(0, "/root/autodl-tmp/AIproject/msaf_fsc_project/scripts")
from fsc_cross_dataset import (
    _sigmoid, ece_binary, brier_score, nll, auc_score,
    fit_temperature, fit_temp_bias, fit_fsc, sample_support, calibrate, METHODS,
)

MR = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/main_results")
CB = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/cross_bench")
OUT = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/fsc_cross")
FIG = Path("/root/autodl-tmp/AIproject/figures")
OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

DATASETS = [
    ("AIGCDetectBench", MR / "msaf_on_aigcdetectbench_predictions.csv"),
    ("CO-SPYBench",     MR / "msaf_on_cospybench_predictions.csv"),
    ("DFBench",         MR / "msaf_on_dfbench_predictions.csv"),
    ("HydraFake-test_id", CB / "msaf_on_hydrafake_id_predictions.csv"),
]
KS = [0, 1, 5, 10, 20]
NDRAW = 10

C_OURS = "#D2492A"
GRID = dict(color="#DDDDDD", linewidth=0.6, linestyle="-")
plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans",
    "axes.grid": True, "grid.alpha": 0.45,
    "axes.spines.top": False, "axes.spines.right": False,
    "savefig.facecolor": "white",
})

METHOD_LABEL = {
    "Uncalibrated": "Uncalibrated",
    "TemperatureScaling": "Temp. Scaling (TS)",
    "PlattScaling": "Platt Scaling",
    "IsotonicRegression": "Isotonic Reg.",
    "TempBias": "Temp + Bias",
    "FSC": "FSC (ours)",
}
METHOD_COLOR = {
    "Uncalibrated": "#999999",
    "TemperatureScaling": "#1F4E79",
    "PlattScaling": "#5A8FBF",
    "IsotonicRegression": "#9C6B30",
    "TempBias": "#3D7068",
    "FSC": C_OURS,
}


def load_df(p):
    df = pd.read_csv(p).dropna(subset=["logit", "label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    return df


# ============================================================
# 1. Main table  (read pre-computed fsc_cross/*.csv)
# ============================================================
def build_main_table():
    csv_map = {
        "AIGCDetectBench": OUT / "fsc_aigcdetectbench.csv",
        "CO-SPYBench": OUT / "fsc_cospybench.csv",
        "DFBench": OUT / "fsc_dfbench.csv",
        "HydraFake-test_id": OUT / "fsc_hydrafake_id.csv",
    }
    lines = []
    lines.append("# FSC 跨数据集校准主表\n")
    lines.append("> 后处理校准，主模型 MSAF 权重冻结。每格为 query 集（去掉 K 个 support 后）"
                 "的指标，10 次随机 support 抽样的 mean ± std。ECE = ECE-binary（15 bins）。\n")
    for metric, mname in [("ece", "ECE-binary"), ("brier", "Brier"), ("nll", "NLL")]:
        lines.append(f"\n## {mname}（越低越好）\n")
        header = "| 数据集 | 方法 | K=1 | K=5 | K=10 | K=20 |"
        sep = "|---|---|---:|---:|---:|---:|"
        lines.append(header); lines.append(sep)
        for ds, csv in csv_map.items():
            res = pd.read_csv(csv)
            # uncalibrated reference (K=0)
            unc = res[(res.method == "Uncalibrated") & (res.K == 0)]
            unc_str = f"{unc[f'{metric}_mean'].iloc[0]:.4f}" if len(unc) else "-"
            lines.append(f"| {ds} (K=0 ref: {unc_str}) |  |  |  |  |  |")
            for method in ["TemperatureScaling", "PlattScaling", "IsotonicRegression", "TempBias", "FSC"]:
                cells = []
                for k in [1, 5, 10, 20]:
                    r = res[(res.method == method) & (res.K == k)]
                    if len(r):
                        m = r[f"{metric}_mean"].iloc[0]
                        s = r[f"{metric}_std"].iloc[0]
                        cells.append(f"{m:.4f}±{s:.3f}")
                    else:
                        cells.append("-")
                lab = METHOD_LABEL[method]
                bold = "**" if method == "FSC" else ""
                lines.append(f"| | {bold}{lab}{bold} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
        lines.append("")
    txt = "\n".join(lines)
    (OUT / "fsc_main_table.md").write_text(txt)
    print("[table1] fsc_main_table.md")


# ============================================================
# 2. ECE vs K curve (4-panel)
# ============================================================
def fig_ece_vs_k():
    csv_map = {
        "AIGCDetectBench": OUT / "fsc_aigcdetectbench.csv",
        "CO-SPYBench": OUT / "fsc_cospybench.csv",
        "DFBench": OUT / "fsc_dfbench.csv",
        "HydraFake-test_id": OUT / "fsc_hydrafake_id.csv",
    }
    fig, axes = plt.subplots(1, 4, figsize=(20, 5), sharey=False)
    methods_to_plot = ["TemperatureScaling", "PlattScaling", "IsotonicRegression", "TempBias", "FSC"]
    for ax, (ds, csv) in zip(axes, csv_map.items()):
        res = pd.read_csv(csv)
        unc = res[(res.method == "Uncalibrated") & (res.K == 0)]
        if len(unc):
            ax.axhline(unc["ece_mean"].iloc[0], color="#999", linestyle=":", linewidth=1.5,
                       label="Uncalibrated (K=0)")
        for method in methods_to_plot:
            sub = res[res.method == method].sort_values("K")
            sub = sub[sub.K > 0]
            if len(sub) == 0:
                continue
            ks = sub["K"].to_numpy()
            mean = sub["ece_mean"].to_numpy()
            std = sub["ece_std"].to_numpy()
            is_ours = method == "FSC"
            ax.plot(ks, mean, marker="*" if is_ours else "o",
                    markersize=12 if is_ours else 7,
                    linewidth=2.6 if is_ours else 1.5,
                    color=METHOD_COLOR[method], label=METHOD_LABEL[method],
                    zorder=5 if is_ours else 3)
            ax.fill_between(ks, mean - std, mean + std, color=METHOD_COLOR[method], alpha=0.12)
        ax.set_xticks([1, 5, 10, 20])
        ax.set_xlabel("K (support shots / class)", fontsize=11)
        ax.set_ylabel("ECE-binary", fontsize=11)
        ax.set_title(ds, fontsize=12, fontweight="bold")
        ax.grid(True, **GRID); ax.set_axisbelow(True)
    axes[0].legend(loc="upper right", fontsize=9, framealpha=0.95)
    fig.suptitle("ECE vs K — few-shot calibration across 4 datasets (mean ± std over 10 support draws)",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG / "fig_fsc_ece_vs_k.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("[fig] fig_fsc_ece_vs_k.png")


# ============================================================
# 3. Cross-dataset reliability diagram (4-panel, K=10)
# ============================================================
def _reliability_bins(probs, labels, n_bins=12):
    conf = np.maximum(probs, 1 - probs)
    pred = (probs >= 0.5).astype(int)
    correct = (pred == labels).astype(float)
    bins = np.linspace(0, 1, n_bins + 1)
    xs, ys = [], []
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi)
        if m.sum() < 5:
            continue
        xs.append(conf[m].mean()); ys.append(correct[m].mean())
    return np.array(xs), np.array(ys)


def fig_reliability():
    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    K = 10
    for ax, (ds, pred_csv) in zip(axes, DATASETS):
        df = load_df(pred_csv)
        rng = np.random.default_rng(42)
        support, query = sample_support(df, K, rng)
        sl, sy = support["logit"].to_numpy(), support["label"].to_numpy()
        ql, qy = query["logit"].to_numpy(), query["label"].to_numpy()
        variants = [
            ("Uncalibrated", _sigmoid(ql), "#999999", "o"),
            ("Temp. Scaling", calibrate("TemperatureScaling", sl, sy, ql, K), "#1F4E79", "s"),
            ("FSC (ours)", calibrate("FSC", sl, sy, ql, K), C_OURS, "*"),
        ]
        ax.plot([0.5, 1], [0.5, 1], color="#444", linestyle="--", linewidth=1, label="perfect")
        for name, probs, color, marker in variants:
            xs, ys = _reliability_bins(probs, qy)
            e = ece_binary(probs, qy)
            ax.plot(xs, ys, marker=marker, color=color,
                    markersize=11 if "ours" in name else 7,
                    linewidth=2.4 if "ours" in name else 1.4,
                    label=f"{name} (ECE={e:.3f})", zorder=5 if "ours" in name else 3)
        ax.set_xlim(0.5, 1.0); ax.set_ylim(0.3, 1.02)
        ax.set_xlabel("Confidence", fontsize=11)
        ax.set_ylabel("Accuracy", fontsize=11)
        ax.set_title(f"{ds} (K={K})", fontsize=12, fontweight="bold")
        ax.legend(loc="upper left", fontsize=8.5, framealpha=0.95)
        ax.grid(True, **GRID); ax.set_axisbelow(True)
    fig.suptitle("Cross-dataset reliability diagrams at K=10 — Uncalibrated vs Temperature Scaling vs FSC",
                 fontsize=13.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(FIG / "fig_fsc_reliability.png", dpi=200, bbox_inches="tight")
    plt.close()
    print("[fig] fig_fsc_reliability.png")


# ============================================================
# 4. Component ablation: 4 variants x 4 datasets x K{5,20}
# ============================================================
def ablation_calibrate(variant, sl, sy, ql, K):
    if variant == "temp_only":          # TS
        T = fit_temperature(sl, sy)
        return _sigmoid(ql / T)
    if variant == "temp_bias":          # + gradient bias, no prototype
        T, b = fit_temp_bias(sl, sy)
        return _sigmoid((ql - b) / T)
    if variant == "proto_temp":         # prototype bias (closed form) + temp, no shrinkage
        pos, neg = sl[sy == 1], sl[sy == 0]
        if len(pos) and len(neg):
            b = 0.5 * (pos.mean() + neg.mean())
        else:
            b = 0.0
        T = fit_temperature(sl - b, sy)
        return _sigmoid((ql - b) / T)
    if variant == "full_fsc":           # prototype + temp + bias + shrinkage
        T, b = fit_fsc(sl, sy, K)
        return _sigmoid((ql - b) / T)
    raise ValueError(variant)


def build_ablation_table():
    variants = [
        ("temp_only", "Temp only (= TS)"),
        ("temp_bias", "+ Bias (gradient)"),
        ("proto_temp", "+ Prototype anchor"),
        ("full_fsc", "Full FSC (+ shrinkage)"),
    ]
    rows = []
    for ds, pred_csv in DATASETS:
        df = load_df(pred_csv)
        for vk, vlabel in variants:
            for K in [5, 20]:
                eces, briers, nlls = [], [], []
                for d in range(NDRAW):
                    rng = np.random.default_rng(1000 * d + K)
                    support, query = sample_support(df, K, rng)
                    sl, sy = support["logit"].to_numpy(), support["label"].to_numpy()
                    ql, qy = query["logit"].to_numpy(), query["label"].to_numpy()
                    probs = ablation_calibrate(vk, sl, sy, ql, K)
                    eces.append(ece_binary(probs, qy))
                    briers.append(brier_score(probs, qy))
                    nlls.append(nll(probs, qy))
                rows.append({
                    "dataset": ds, "variant": vlabel, "K": K,
                    "ece_mean": np.mean(eces), "ece_std": np.std(eces),
                    "brier_mean": np.mean(briers), "brier_std": np.std(briers),
                    "nll_mean": np.mean(nlls), "nll_std": np.std(nlls),
                })
    abdf = pd.DataFrame(rows)
    abdf.to_csv(OUT / "fsc_ablation.csv", index=False)
    # markdown
    lines = ["# FSC 组件消融表\n",
             "> 4 个数据集 × K∈{5,20}，10 次 support 抽样 mean ± std。逐行累加组件，验证每个部件的贡献。\n"]
    for metric, mname in [("ece", "ECE-binary"), ("brier", "Brier"), ("nll", "NLL")]:
        lines.append(f"\n## {mname}（越低越好）\n")
        lines.append("| 数据集 | K | Temp only (TS) | + Bias | + Prototype | Full FSC |")
        lines.append("|---|---:|---:|---:|---:|---:|")
        for ds, _ in DATASETS:
            for K in [5, 20]:
                cells = []
                for _, vlabel in variants:
                    r = abdf[(abdf.dataset == ds) & (abdf.variant == vlabel) & (abdf.K == K)]
                    m = r[f"{metric}_mean"].iloc[0]; s = r[f"{metric}_std"].iloc[0]
                    cells.append(f"{m:.4f}±{s:.3f}")
                lines.append(f"| {ds} | {K} | {cells[0]} | {cells[1]} | {cells[2]} | **{cells[3]}** |")
        lines.append("")
    (OUT / "fsc_ablation.md").write_text("\n".join(lines))
    print("[table2] fsc_ablation.md + fsc_ablation.csv")


if __name__ == "__main__":
    build_main_table()
    fig_ece_vs_k()
    fig_reliability()
    build_ablation_table()
    print("FSC deliverables done.")
