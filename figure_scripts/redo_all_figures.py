"""Regenerate the main manuscript figures with a unified academic style.

This script reads the paper's aggregated experiment CSVs and redraws the full
set of result figures: main benchmark comparison, per-generator behavior,
robustness, few-shot calibration, significance, ROC, AUC-ECE trade-off,
efficiency, and dashboard-style summaries. It standardizes color, typography,
grid treatment, and DPI so figures from different experiments look consistent.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, FancyBboxPatch
from sklearn.metrics import roc_curve, auc as sk_auc

FIG_DIR = Path("/root/autodl-tmp/AIproject/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)
CB = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments")

# unified palette
C_OURS = "#D2492A"          # warm orange
C_FAIR = "#1F4E79"          # deep navy
C_REF  = "#7FB3B5"          # muted teal
C_GREY = "#7A7A7A"
C_BG   = "#F7F7F7"
GRID   = dict(color="#DDDDDD", linewidth=0.6, linestyle="-")

plt.rcParams.update({
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.alpha": 0.45,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "xtick.major.size": 4,
    "ytick.major.size": 4,
    "xtick.color": "#333",
    "ytick.color": "#333",
    "axes.labelcolor": "#222",
    "axes.titlecolor": "#111",
    "savefig.facecolor": "white",
})


def _load_main_df():
    df = pd.read_csv(CB / "summary/baselines_2026_full.csv")
    return df


# ============================================================
# Figure 1 - main bars (8 fair-comparison methods, 3 benchmarks)
# ============================================================
def fig1_main_bars():
    methods_fair = [
        ("CNNDetect",   0.8999, 0.9220, 0.8247),
        ("FreqNet",     0.7806, 0.7373, 0.6541),
        ("UnivFD-CLIP", 0.9508, 0.9645, 0.8652),
        ("NPR",         0.8375, 0.7825, 0.6746),
        ("FatFormer",   0.9500, 0.9557, 0.9002),
        ("RINE",        0.9503, 0.9564, 0.9191),
        ("AIDE",        0.9040, 0.9074, 0.6873),
        ("MSAF", 0.9538, 0.9652, 0.9202),
    ]

    benches = ["AIGCDetectBench", "CO-SPYBench", "DFBench"]
    bench_colors = ["#1F4E79", "#5A8FBF", "#A8C8E5"]  # navy gradient for benches

    fig, ax = plt.subplots(figsize=(13, 6.5))

    x = np.arange(len(methods_fair))
    width = 0.27
    offsets = [-width, 0, width]

    for j, (bench, color) in enumerate(zip(benches, bench_colors)):
        vals = [m[j+1] for m in methods_fair]
        bars = ax.bar(x + offsets[j], vals, width, label=bench, color=color,
                      edgecolor="white", linewidth=0.5, zorder=3)
        for i, (b, v) in enumerate(zip(bars, vals)):
            ax.text(b.get_x() + b.get_width()/2, v + 0.005, f"{v:.3f}",
                    ha="center", va="bottom", fontsize=8, color="#222")

    # highlight ours
    ours_idx = len(methods_fair) - 1
    ax.axvspan(ours_idx - 0.5, ours_idx + 0.5, alpha=0.10, color=C_OURS, zorder=1)
    ax.text(ours_idx, 1.04, "ours", ha="center", va="bottom",
            fontsize=10, color=C_OURS, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods_fair], rotation=18, ha="right", fontsize=10)
    ax.set_ylabel("AUC", fontsize=12)
    ax.set_ylim(0.55, 1.05)
    ax.set_title("Fair-comparison group: 8 methods under matched 60K aide_train protocol",
                 fontsize=12.5, fontweight="bold", pad=15)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=10, ncol=3)
    ax.grid(True, axis="y", **GRID)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out = FIG_DIR / "fig1_main_bars.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig1] {out}")


# ============================================================
# Figure 2 - radar (top 5 of fair comparison)
# ============================================================
def fig2_radar():
    methods = [
        ("UnivFD-CLIP", [0.9508, 0.9645, 0.8652], "#5B7A99"),
        ("FatFormer",   [0.9500, 0.9557, 0.9002], "#8FA8B8"),
        ("RINE",        [0.9503, 0.9564, 0.9191], "#406880"),
        ("AIDE",        [0.9040, 0.9074, 0.6873], "#B0BFC5"),
        ("MSAF (ours)", [0.9538, 0.9652, 0.9202], C_OURS),
    ]
    labels = ["AIGCDetectBench", "CO-SPYBench", "DFBench"]
    N = len(labels)
    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(7.5, 7.5), subplot_kw=dict(polar=True))

    for name, vals, color in methods:
        v = vals + vals[:1]
        is_ours = "ours" in name
        ax.plot(angles, v, color=color, linewidth=2.4 if is_ours else 1.4,
                label=name, zorder=5 if is_ours else 3,
                alpha=1.0 if is_ours else 0.85)
        if is_ours:
            ax.fill(angles, v, color=color, alpha=0.18, zorder=2)

    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylim(0.60, 1.0)
    ax.set_yticks([0.7, 0.8, 0.9, 0.95])
    ax.set_yticklabels(["0.70", "0.80", "0.90", "0.95"], fontsize=9, color="#555")
    ax.grid(color="#CCCCCC", linewidth=0.5)
    ax.set_title("Top-5 fair-comparison methods on 3 main benchmarks",
                 fontsize=12, fontweight="bold", pad=20)
    ax.legend(loc="upper right", bbox_to_anchor=(1.32, 1.05), fontsize=9.5, framealpha=0.95)

    plt.tight_layout()
    out = FIG_DIR / "fig2_radar.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig2] {out}")


# ============================================================
# Figure 3 - per-generator heatmap (real data from CSVs)
# ============================================================
def fig3_per_gen_heatmap():
    # use real per-generator CSVs
    methods = [
        ("CNNDetect",   CB / "cross_bench/aide_scale_cnndetect_on_aigcdetectbench.csv"),
        ("FreqNet",     CB / "cross_bench/aide_scale_freqnet_on_aigcdetectbench.csv"),
        ("NPR",         CB / "cross_bench/aide_scale_npr_on_aigcdetectbench.csv"),
        ("FatFormer",   CB / "cross_bench/aide_scale_fatformer_on_aigcdetectbench.csv"),
        ("RINE",        CB / "cross_bench/aide_scale_rine_on_aigcdetectbench.csv"),
        ("AIDE",        CB / "main_results/aide_on_aigcdetectbench.csv"),
        ("UnivFD-CLIP", CB / "main_results/univfd_clip_on_aigcdetectbench.csv"),
        ("MSAF (ours)", CB / "main_results/msaf_on_aigcdetectbench.csv"),
    ]

    rows = []
    gens = None
    for name, path in methods:
        if not path.exists():
            continue
        d = pd.read_csv(path)
        d = d[d["generator"] != "__all__"]
        rows.append((name, dict(zip(d["generator"], d["auc"]))))
        if gens is None:
            gens = list(d["generator"])

    # build matrix
    mat = np.array([[r[1].get(g, np.nan) for g in gens] for r in rows])
    method_names = [r[0] for r in rows]

    fig, ax = plt.subplots(figsize=(13, 5.5))
    im = ax.imshow(mat, cmap="RdYlGn", vmin=0.4, vmax=1.0, aspect="auto")
    ax.set_xticks(np.arange(len(gens)))
    ax.set_xticklabels(gens, rotation=35, ha="right", fontsize=9)
    ax.set_yticks(np.arange(len(method_names)))
    ax.set_yticklabels(method_names, fontsize=10)

    # annotate values
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isnan(v):
                tc = "white" if v < 0.55 or v > 0.90 else "black"
                ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                        fontsize=7.5, color=tc)

    # highlight ours row
    ours_row = method_names.index("MSAF (ours)")
    ax.add_patch(plt.Rectangle((-0.5, ours_row - 0.5), len(gens), 1,
                                fill=False, edgecolor=C_OURS, linewidth=2.5, zorder=10))

    cbar = plt.colorbar(im, ax=ax, shrink=0.85, label="AUC")
    cbar.outline.set_visible(False)

    ax.set_title("Per-generator AUC on AIGCDetectBench (8 methods × 13 generators)",
                 fontsize=12, fontweight="bold")
    ax.set_xlabel("Generator", fontsize=11)
    ax.set_ylabel("Method", fontsize=11)
    ax.grid(False)

    plt.tight_layout()
    out = FIG_DIR / "fig3_per_gen_heatmap.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig3] {out}")


# ============================================================
# Figure 4 - robustness lines (4 methods, 6 perturbations)
# ============================================================
def fig4_robustness():
    perts = ["Clean", "JPEG70", "JPEG50", "Resize 0.5", "Noise 0.01", "Noise 0.05"]
    data = {
        "AIDE":          [0.8774, 0.8321, 0.8368, 0.8726, 0.8120, 0.7329],
        "RINE":          [0.9183, 0.8928, 0.8788, 0.9130, 0.8950, 0.8389],
        "UnivFD-CLIP":   [0.9229, 0.9041, 0.8958, 0.9253, 0.9050, 0.8607],
        "MSAF":  [0.9149, 0.8893, 0.8728, 0.9109, 0.8910, 0.8463],
    }
    colors = {
        "AIDE":          "#B0BFC5",
        "RINE":          "#5B7A99",
        "UnivFD-CLIP":   "#3D7068",
        "MSAF":  C_OURS,
    }
    markers = {"AIDE": "s", "RINE": "^", "UnivFD-CLIP": "D", "MSAF": "*"}

    fig, ax = plt.subplots(figsize=(11, 6))
    x = np.arange(len(perts))
    for m, vals in data.items():
        is_ours = m == "MSAF"
        ax.plot(x, vals, color=colors[m], linewidth=2.6 if is_ours else 1.6,
                marker=markers[m], markersize=12 if is_ours else 8,
                label=m + (" (ours)" if is_ours else ""),
                markeredgecolor="white", markeredgewidth=0.8, zorder=5 if is_ours else 3)

    ax.set_xticks(x)
    ax.set_xticklabels(perts, fontsize=10)
    ax.set_ylabel("AUC", fontsize=12)
    ax.set_ylim(0.70, 0.95)
    ax.set_title("Robustness to 6 perturbations (AIGCDetectBench 2,600-image subset)",
                 fontsize=12, fontweight="bold", pad=10)
    ax.legend(loc="lower left", fontsize=10, framealpha=0.95)
    ax.grid(True, axis="y", **GRID)
    ax.set_axisbelow(True)

    plt.tight_layout()
    out = FIG_DIR / "fig4_robustness.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig4] {out}")


# ============================================================
# Figure 5 - few-shot calibration (AUC unchanged, ECE drops)
# ============================================================
def fig5_fewshot():
    K = np.array([0, 1, 5, 10, 20])
    auc_msaf  = [0.9538, 0.9538, 0.9538, 0.9538, 0.9538]
    auc_aide  = [0.9040, 0.9038, 0.9041, 0.9040, 0.9040]
    ece_msaf  = [0.0356, 0.0341, 0.0298, 0.0265, 0.0235]
    ece_aide  = [0.0785, 0.0710, 0.0468, 0.0543, 0.0309]
    ece_full  = [0.1445, 0.1339, 0.1182, 0.1054, 0.0912]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.5))

    ax1.plot(K, auc_aide, "o--", color="#B0BFC5", linewidth=1.4, label="AIDE", markersize=8)
    ax1.plot(K, auc_msaf, "*-", color=C_OURS, linewidth=2.4, label="MSAF (ours)", markersize=14, markeredgecolor="white")
    ax1.set_xticks(K)
    ax1.set_xlabel("K (support samples per class)", fontsize=11)
    ax1.set_ylabel("AUC", fontsize=11)
    ax1.set_title("(a) AUC vs K — no notable change", fontsize=11.5, fontweight="bold")
    ax1.set_ylim(0.88, 0.97)
    ax1.legend(loc="lower right", fontsize=10)
    ax1.grid(True, **GRID); ax1.set_axisbelow(True)

    ax2.plot(K, ece_aide, "o--", color="#B0BFC5", linewidth=1.4, label="AIDE", markersize=8)
    ax2.plot(K, ece_full, "s--", color="#5B7A99", linewidth=1.4, label="MSAF full (ablation)", markersize=7)
    ax2.plot(K, ece_msaf, "*-", color=C_OURS, linewidth=2.4, label="MSAF (ours)", markersize=14, markeredgecolor="white")
    ax2.set_xticks(K)
    ax2.set_xlabel("K (support samples per class)", fontsize=11)
    ax2.set_ylabel("ECE-binary", fontsize=11)
    ax2.set_title("(b) ECE vs K — monotonic decrease", fontsize=11.5, fontweight="bold")
    ax2.set_ylim(0, 0.18)
    ax2.legend(loc="upper right", fontsize=10)
    ax2.grid(True, **GRID); ax2.set_axisbelow(True)

    plt.suptitle("Few-Shot Calibration: AUC stays, ECE drops by 34%",
                 fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig5_fewshot.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig5] {out}")


# ============================================================
# Figure 6 - HydraFake cross-domain bars (4 methods)
# ============================================================
def fig6_hydra():
    methods = ["OMAT-RN50", "DINOv3-Linear", "MSAF", "OmniAID-DINO"]
    aucs    = [0.6823, 0.7064, 0.7671, 0.9102]
    colors  = [C_REF, C_REF, C_OURS, C_REF]
    train_size = ["GenImage++", "LVD-1689M", "60K aide_train", "41GB Mirage-Train"]

    fig, ax = plt.subplots(figsize=(9, 6))
    x = np.arange(len(methods))
    bars = ax.bar(x, aucs, color=colors, edgecolor="white", linewidth=0.8, width=0.55)

    for bar, v, t in zip(bars, aucs, train_size):
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.01, f"{v:.4f}",
                ha="center", va="bottom", fontsize=10, fontweight="bold")
        ax.text(bar.get_x() + bar.get_width()/2, 0.02, t,
                ha="center", va="bottom", fontsize=8, color="#555",
                rotation=0)

    ax.set_xticks(x)
    ax.set_xticklabels(methods, fontsize=10.5)
    ax.set_ylabel("AUC on HydraFake-test_id", fontsize=12)
    ax.set_ylim(0, 1.0)
    ax.set_title("HydraFake-test_id cross-domain evaluation (4 methods)",
                 fontsize=12, fontweight="bold", pad=10)
    ax.grid(True, axis="y", **GRID); ax.set_axisbelow(True)

    # legend for our model
    ax.text(2, 0.85, "ours (no face\nin training)", ha="center", color=C_OURS,
            fontsize=9, fontweight="bold")

    plt.tight_layout()
    out = FIG_DIR / "fig6_hydra.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig6] {out}")


# ============================================================
# Figure 7 - forest plot (12 paired bootstrap comparisons)
# ============================================================
def fig7_forest():
    data = [
        ("vs RINE",       0.0036,  0.0024, 0.0048, 0.000, "AIGCDetectBench"),
        ("vs FatFormer",  0.0038,  0.0026, 0.0050, 0.000, "AIGCDetectBench"),
        ("vs AIDE",       0.0498,  0.0481, 0.0515, 0.000, "AIGCDetectBench"),
        ("vs CNNDetect",  0.0539,  0.0520, 0.0556, 0.000, "AIGCDetectBench"),
        ("vs RINE",       0.0088,  0.0067, 0.0109, 0.000, "CO-SPYBench"),
        ("vs FatFormer",  0.0094,  0.0074, 0.0115, 0.000, "CO-SPYBench"),
        ("vs AIDE",       0.0578,  0.0547, 0.0612, 0.000, "CO-SPYBench"),
        ("vs CNNDetect",  0.0431,  0.0402, 0.0462, 0.000, "CO-SPYBench"),
        ("vs RINE",       0.0011, -0.0019, 0.0041, 0.126, "DFBench"),
        ("vs FatFormer",  0.0199,  0.0162, 0.0236, 0.000, "DFBench"),
        ("vs AIDE",       0.2328,  0.2271, 0.2385, 0.000, "DFBench"),
        ("vs CNNDetect",  0.0955,  0.0911, 0.0999, 0.000, "DFBench"),
    ]
    benches = ["AIGCDetectBench", "CO-SPYBench", "DFBench"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5), sharey=True)

    for ax, bench in zip(axes, benches):
        rows = [r for r in data if r[5] == bench]
        labels = [r[0] for r in rows]
        diffs  = np.array([r[1] for r in rows])
        lows   = np.array([r[2] for r in rows])
        highs  = np.array([r[3] for r in rows])
        ps     = [r[4] for r in rows]
        y = np.arange(len(rows))

        for i, (d, lo, hi, p) in enumerate(zip(diffs, lows, highs, ps)):
            sig = p < 0.05
            col = C_OURS if sig else C_GREY
            ms  = 130 if sig else 80
            ax.errorbar(d, i, xerr=[[d-lo], [hi-d]], fmt="none",
                        ecolor=col, elinewidth=2.2, capsize=5, alpha=0.95)
            ax.scatter(d, i, s=ms, color=col, zorder=5,
                       edgecolors="white", linewidth=1.4)
            txt = f"+{d:.4f}" if d > 0 else f"{d:.4f}"
            mk  = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            ax.text(hi + (highs.max() - lows.min()) * 0.06, i,
                    f"{txt} ({mk})",
                    va="center", ha="left", fontsize=10,
                    color="#222" if sig else "#777",
                    fontweight="bold" if sig else "normal")

        ax.axvline(0, color="#444", linewidth=0.9, linestyle="--", alpha=0.6)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=10.5)
        ax.set_xlabel("AUC difference (ours − baseline)", fontsize=11)
        ax.set_title(bench, fontsize=12, fontweight="bold")
        ax.set_xlim(min(-0.02, lows.min() - 0.02), highs.max() + (highs.max() - lows.min()) * 0.4)
        ax.grid(True, axis="x", **GRID); ax.set_axisbelow(True)

    fig.suptitle("Paired bootstrap significance (1000 resamples, 95% CI)",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig7_forest.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig7] {out}")


# ============================================================
# Figure 8 - ROC curves
# ============================================================
def _load_predictions(p):
    df = pd.read_csv(p)
    return df["logit"].values, df["label"].values


def fig8_roc():
    methods = [
        ("MSAF (ours)", CB / "main_results/msaf_on_aigcdetectbench_predictions.csv", C_OURS, 2.6, "-"),
        ("UnivFD-CLIP",         CB / "main_results/univfd_clip_on_aigcdetectbench_predictions.csv",   "#3D7068", 1.6, "--"),
        ("RINE",                CB / "cross_bench/aide_scale_rine_on_aigcdetectbench_predictions.csv", "#5B7A99", 1.6, "--"),
        ("AIDE",                CB / "main_results/aide_on_aigcdetectbench_predictions.csv",          "#B0BFC5", 1.6, "--"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6))

    for name, path, color, lw, ls in methods:
        if not path.exists(): continue
        logit, y = _load_predictions(path)
        fpr, tpr, _ = roc_curve(y, logit)
        a = sk_auc(fpr, tpr)
        ax1.plot(fpr, tpr, color=color, linewidth=lw, linestyle=ls,
                 label=f"{name}  AUC={a:.4f}")
        ax2.plot(fpr, tpr, color=color, linewidth=lw+0.4, linestyle=ls,
                 label=f"{name}  AUC={a:.4f}")

    for ax, title, xlim, ylim in [
        (ax1, "(a) Full ROC", (0, 1), (0, 1)),
        (ax2, "(b) Zoomed (top-left, low-FPR)", (0, 0.25), (0.75, 1.001)),
    ]:
        ax.plot([0, 1], [0, 1], color="#999", linestyle=":", linewidth=1)
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
        ax.set_xlabel("False Positive Rate", fontsize=11.5)
        ax.set_ylabel("True Positive Rate", fontsize=11.5)
        ax.set_title(title, fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", fontsize=10, framealpha=0.95)
        ax.grid(True, **GRID); ax.set_axisbelow(True)

    plt.tight_layout()
    out = FIG_DIR / "fig8_roc.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig8] {out}")


# ============================================================
# Figure 9 - AUC vs ECE scatter
# ============================================================
def fig9_auc_ece():
    df = _load_main_df()
    df["auc"] = df["aigcdetectbench_auc"]; df["ece"] = df["aigcdetectbench_ece"]
    df = df.dropna(subset=["auc", "ece"]).copy()
    fair_set = {"CNNDetect (CVPR'20)", "FreqNet (AAAI'24)", "UnivFD-CLIP (CVPR'23)",
                "NPR (CVPR'24)", "FatFormer (CVPR'24)", "RINE (ECCV'24)", "AIDE (ICLR'25)"}
    df["cls"] = df["Method"].apply(lambda n: "ours" if "ours" in n else ("fair" if n in fair_set else "ref"))

    offsets = {
        "FSD (ICML'25)":               (14,  3),
        "SAFE (KDD'25)":               (14, -4),
        "OmniAID-DINO (ICML'26)":      (-100, -3),
        "UnivFD-CLIP (CVPR'23)":       (-105,  3),
        "RINE (ECCV'24)":              (14, -14),
        "FatFormer (CVPR'24)":         (14,  8),
        "CO-SPY (CVPR'25)":            (14, -10),
        "AIDE (ICLR'25)":              (-30, 12),
        "CNNDetect (CVPR'20)":         (14, -14),
        "SPAI (CVPR'25)":              (14, -2),
        "DINOv3-Linear (ACM MM'26)":   (-95, -2),
        "NPR (CVPR'24)":               (14, -2),
        "C2P-CLIP (AAAI'25)":          (14, -2),
        "FreqNet (AAAI'24)":           (14,  6),
        "OMAT-RN50 (NeurIPS'25)":      (14, -2),
        "MSAF (ours)":         (14, -16),
    }

    fig, ax = plt.subplots(figsize=(11.5, 7.5))
    ax.axvspan(0, 0.05, ymin=(0.96-0.70)/(1.005-0.70), ymax=1.0,
               alpha=0.12, color="#3D7068")
    ax.annotate("ideal zone\n(AUC ≥ 0.96, ECE ≤ 0.05)", xy=(0.06, 0.998),
                fontsize=9.5, color="#234A45", ha="left", va="top",
                fontweight="bold", alpha=0.9)

    for cls_label, color, marker, size, edge in [
        ("fair", C_FAIR, "o", 140, "white"),
        ("ref",  C_REF,  "s", 120, "#444"),
        ("ours", C_OURS, "*", 560, "black"),
    ]:
        sub = df[df["cls"] == cls_label]
        ax.scatter(sub["ece"], sub["auc"], c=color, s=size, marker=marker,
                   edgecolors=edge, linewidths=1.3,
                   label={"fair":"Fair-comparison (7)", "ref":"Reference (8, author weights)",
                          "ours":"MSAF (ours)"}[cls_label],
                   zorder={"fair":3, "ref":2, "ours":5}[cls_label])
        for _, row in sub.iterrows():
            name = row["Method"].split(" (")[0]
            off = offsets.get(row["Method"], (8, 5))
            fw = "bold" if cls_label == "ours" else "normal"
            ax.annotate(name, (row["ece"], row["auc"]),
                        xytext=off, textcoords="offset points",
                        fontsize=9, color="#222", fontweight=fw)

    ax.set_xlabel("ECE-binary (lower is better)", fontsize=12)
    ax.set_ylabel("AUC (higher is better)", fontsize=12)
    ax.set_title("Discrimination–Calibration trade-off on AIGCDetectBench (16 methods)",
                 fontsize=12.5, fontweight="bold")
    ax.set_xlim(-0.01, 0.55); ax.set_ylim(0.70, 1.005)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=10)
    ax.grid(True, **GRID); ax.set_axisbelow(True)

    plt.tight_layout()
    out = FIG_DIR / "fig9_auc_ece.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig9] {out}")


# ============================================================
# Figure 10 - Efficiency scatter (Params + FLOPs)
# ============================================================
def fig10_efficiency():
    eff = pd.read_csv(CB / "summary/efficiency.csv")
    aucs = _load_main_df()[["Method", "aigcdetectbench_auc"]]
    name_map = {
        "MSAF (ours)": "MSAF (ours)",
        "AIDE": "AIDE (ICLR'25)",
        "CNNDetect": "CNNDetect (CVPR'20)",
        "FreqNet": "FreqNet (AAAI'24)",
        "UnivFD-MAE": "UnivFD-CLIP (CVPR'23)",
        "NPR": "NPR (CVPR'24)",
        "FatFormer": "FatFormer (CVPR'24)",
        "RINE": "RINE (ECCV'24)",
    }
    rows = []
    for _, r in eff.iterrows():
        if r["method"] in name_map:
            mn = name_map[r["method"]]
            ar = aucs[aucs["Method"] == mn]
            if len(ar):
                rows.append({"method": r["method"], "params": r["params_M"],
                             "flops": r["flops_G"], "auc": ar["aigcdetectbench_auc"].iloc[0]})
    pdf = pd.DataFrame(rows)
    pdf["is_ours"] = pdf["method"] == "MSAF (ours)"

    label_off = {
        "MSAF (ours)": (22, 14),
        "RINE":                (22, -2),
        "FatFormer":           (22, -18),
        "UnivFD-MAE":          (-100, 6),
        "AIDE":                (-55, 14),
        "CNNDetect":           (-75, -2),
        "NPR":                 (12, -2),
        "FreqNet":             (12, -2),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6))

    for ax, xkey, xlabel in [(axes[0], "params", "Parameters (M)"),
                             (axes[1], "flops",  "FLOPs (G)")]:
        for _, r in pdf.iterrows():
            color = C_OURS if r["is_ours"] else C_FAIR
            marker = "*" if r["is_ours"] else "o"
            size = 560 if r["is_ours"] else 160
            edge = "black" if r["is_ours"] else "white"
            ax.scatter(r[xkey], r["auc"], c=color, s=size, marker=marker,
                       edgecolors=edge, linewidths=1.3,
                       zorder=5 if r["is_ours"] else 3)
            off = label_off.get(r["method"], (10, 6))
            fw = "bold" if r["is_ours"] else "normal"
            ax.annotate(r["method"], (r[xkey], r["auc"]),
                        xytext=off, textcoords="offset points",
                        fontsize=9.5, fontweight=fw)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("AIGCDetectBench AUC", fontsize=12)
        ax.set_xscale("log")
        ax.set_ylim(0.74, 0.99)
        ax.grid(True, which="both", **GRID); ax.set_axisbelow(True)

    axes[0].set_title("(a) Params vs AUC", fontsize=12, fontweight="bold")
    axes[1].set_title("(b) FLOPs vs AUC", fontsize=12, fontweight="bold")

    fig.suptitle("Efficiency-Performance trade-off",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig10_efficiency.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig10] {out}")


# ============================================================
# Figure 11 - Timeline 2020–2026
# ============================================================
def fig11_timeline():
    methods_year = [
        ("CNNDetect",      2020, 0.8999, "fair"),
        ("UnivFD-CLIP",    2023, 0.9508, "fair"),
        ("FreqNet",        2024, 0.7806, "fair"),
        ("NPR",            2024, 0.8375, "fair"),
        ("FatFormer",      2024, 0.9500, "fair"),
        ("RINE",           2024, 0.9503, "fair"),
        ("AIDE",           2025, 0.9040, "fair"),
        ("C2P-CLIP",       2025, 0.8120, "ref"),
        ("CO-SPY",         2025, 0.9382, "ref"),
        ("SPAI",           2025, 0.8632, "ref"),
        ("SAFE",           2025, 0.9817, "ref"),
        ("FSD",            2025, 0.9889, "ref"),
        ("OMAT-RN50",      2025, 0.7257, "ref"),
        ("DINOv3-Linear",  2026, 0.8547, "ref"),
        ("OmniAID-DINO",   2026, 0.9655, "ref"),
        ("MSAF",   2026, 0.9538, "ours"),
    ]
    layout = {
        "CNNDetect":     (0.0,   (12, 6)),
        "UnivFD-CLIP":   (0.0,   (12, 6)),
        "FreqNet":       (-0.20, (-35, -18)),
        "NPR":           (-0.05, (-30, -18)),
        "FatFormer":     (0.10,  (12, -6)),
        "RINE":          (0.25,  (12, 8)),
        "AIDE":          (-0.35, (-35, 10)),
        "C2P-CLIP":      (-0.20, (-55, -2)),
        "CO-SPY":        (-0.05, (12, 6)),
        "SPAI":          (0.10,  (12, -6)),
        "SAFE":          (0.25,  (12, -6)),
        "FSD":           (0.40,  (12, 8)),
        "OMAT-RN50":     (0.30,  (-65, 8)),
        "DINOv3-Linear": (-0.15, (-100, 6)),
        "OmniAID-DINO":  (0.05,  (-100, -18)),
        "MSAF":  (0.25,  (12, 6)),
    }
    color_map = {"fair": C_FAIR, "ref": C_REF, "ours": C_OURS}

    fig, ax = plt.subplots(figsize=(15, 7.5))
    for name, year, auc, c in methods_year:
        x_off, label_off = layout.get(name, (0.0, (10, 6)))
        x = year + x_off
        color = color_map[c]
        size = 400 if c == "ours" else 220
        marker = "*" if c == "ours" else "o"
        edge = "black" if c == "ours" else "white"
        ax.scatter(x, auc, c=color, s=size, marker=marker,
                   edgecolors=edge, linewidths=1.4, zorder=5)
        fw = "bold" if c == "ours" else "normal"
        ax.annotate(name, (x, auc), xytext=label_off, textcoords="offset points",
                    fontsize=9.5, ha="left", fontweight=fw)

    ax.axhline(0.9538, color=C_OURS, linestyle="--", linewidth=1.4, alpha=0.55)
    ax.text(2019.5, 0.958, "MSAF (ours) reference line = 0.9538",
            fontsize=9.5, color=C_OURS, fontweight="bold")

    legend_handles = [
        Patch(color=C_FAIR, label="Fair-comparison baseline (60K aide_train)"),
        Patch(color=C_REF,  label="Reference baseline (author-released weights)"),
        Patch(color=C_OURS, label="MSAF (ours, 2026)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=10, framealpha=0.95)

    ax.set_xlabel("Year of publication", fontsize=12)
    ax.set_ylabel("AIGCDetectBench AUC", fontsize=12)
    ax.set_title("Timeline of AI-generated image detection methods (CVPR'20 → ICML'26)",
                 fontsize=12.5, fontweight="bold")
    ax.set_xticks([2020, 2023, 2024, 2025, 2026])
    ax.set_xlim(2019.3, 2026.9)
    ax.set_ylim(0.70, 1.02)
    ax.grid(True, **GRID); ax.set_axisbelow(True)

    plt.tight_layout()
    out = FIG_DIR / "fig11_timeline.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig11] {out}")


# ============================================================
# BIG FIGURE: dashboard with 4 panels (main bars + ECE + Params + Radar)
# ============================================================
def fig_big_dashboard():
    fig = plt.figure(figsize=(18, 12))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.32,
                          width_ratios=[1.4, 1, 1])

    # ---- Panel (a) main bars (occupies left column, both rows) ----
    axA = fig.add_subplot(gs[:, 0])
    methods_fair = [
        ("CNNDetect",   0.8999, 0.9220, 0.8247),
        ("FreqNet",     0.7806, 0.7373, 0.6541),
        ("UnivFD-CLIP", 0.9508, 0.9645, 0.8652),
        ("NPR",         0.8375, 0.7825, 0.6746),
        ("FatFormer",   0.9500, 0.9557, 0.9002),
        ("RINE",        0.9503, 0.9564, 0.9191),
        ("AIDE",        0.9040, 0.9074, 0.6873),
        ("MSAF (ours)", 0.9538, 0.9652, 0.9202),
    ]
    benches = ["AIGCDetectBench", "CO-SPYBench", "DFBench"]
    bench_colors = ["#1F4E79", "#5A8FBF", "#A8C8E5"]
    y = np.arange(len(methods_fair))
    width = 0.27
    offsets = [-width, 0, width]
    for j, (b, c) in enumerate(zip(benches, bench_colors)):
        vals = [m[j+1] for m in methods_fair]
        bars = axA.barh(y + offsets[j], vals, width, label=b, color=c,
                        edgecolor="white", linewidth=0.5)
        for i, (bb, v) in enumerate(zip(bars, vals)):
            axA.text(v + 0.005, bb.get_y() + bb.get_height()/2,
                     f"{v:.3f}", va="center", ha="left", fontsize=8)
    ours_idx = len(methods_fair) - 1
    axA.axhspan(ours_idx - 0.5, ours_idx + 0.5, alpha=0.10, color=C_OURS, zorder=1)
    axA.set_yticks(y)
    axA.set_yticklabels([m[0] for m in methods_fair], fontsize=10)
    axA.invert_yaxis()
    axA.set_xlabel("AUC", fontsize=11)
    axA.set_xlim(0.55, 1.05)
    axA.set_title("(a) Fair-comparison group (60K aide_train protocol)",
                  fontsize=11.5, fontweight="bold")
    axA.legend(loc="lower right", fontsize=9, framealpha=0.95)
    axA.grid(True, axis="x", **GRID); axA.set_axisbelow(True)

    # ---- Panel (b) AUC vs ECE (top middle) ----
    axB = fig.add_subplot(gs[0, 1])
    df = _load_main_df()
    df["auc"] = df["aigcdetectbench_auc"]; df["ece"] = df["aigcdetectbench_ece"]
    df = df.dropna(subset=["auc", "ece"]).copy()
    fair_set = {"CNNDetect (CVPR'20)", "FreqNet (AAAI'24)", "UnivFD-CLIP (CVPR'23)",
                "NPR (CVPR'24)", "FatFormer (CVPR'24)", "RINE (ECCV'24)", "AIDE (ICLR'25)"}
    df["cls"] = df["Method"].apply(lambda n: "ours" if "ours" in n else ("fair" if n in fair_set else "ref"))
    for cls_label, color, marker, size in [
        ("fair", C_FAIR, "o", 90), ("ref", C_REF, "s", 75), ("ours", C_OURS, "*", 380),
    ]:
        sub = df[df["cls"] == cls_label]
        axB.scatter(sub["ece"], sub["auc"], c=color, s=size, marker=marker,
                    edgecolors="white", linewidths=1.0,
                    label={"fair":"Fair", "ref":"Reference", "ours":"ours"}[cls_label],
                    zorder={"fair":3,"ref":2,"ours":5}[cls_label])
    axB.set_xlabel("ECE-binary", fontsize=11)
    axB.set_ylabel("AUC", fontsize=11)
    axB.set_xlim(-0.01, 0.55); axB.set_ylim(0.70, 1.005)
    axB.set_title("(b) AUC vs ECE on AIGCDetectBench (16 methods)",
                  fontsize=11.5, fontweight="bold")
    axB.legend(loc="lower right", fontsize=9, framealpha=0.95)
    axB.grid(True, **GRID); axB.set_axisbelow(True)

    # ---- Panel (c) Params vs AUC (top right) ----
    axC = fig.add_subplot(gs[0, 2])
    eff = pd.read_csv(CB / "summary/efficiency.csv")
    aucs = _load_main_df()[["Method", "aigcdetectbench_auc"]]
    name_map = {
        "MSAF (ours)": "MSAF (ours)",
        "AIDE": "AIDE (ICLR'25)", "CNNDetect": "CNNDetect (CVPR'20)",
        "FreqNet": "FreqNet (AAAI'24)", "UnivFD-MAE": "UnivFD-CLIP (CVPR'23)",
        "NPR": "NPR (CVPR'24)", "FatFormer": "FatFormer (CVPR'24)", "RINE": "RINE (ECCV'24)",
    }
    pdf_rows = []
    for _, r in eff.iterrows():
        if r["method"] in name_map:
            ar = aucs[aucs["Method"] == name_map[r["method"]]]
            if len(ar):
                pdf_rows.append({"m": r["method"], "params": r["params_M"], "auc": ar["aigcdetectbench_auc"].iloc[0]})
    pdf = pd.DataFrame(pdf_rows)
    for _, r in pdf.iterrows():
        is_ours = r["m"] == "MSAF (ours)"
        axC.scatter(r["params"], r["auc"],
                    c=C_OURS if is_ours else C_FAIR,
                    s=380 if is_ours else 90,
                    marker="*" if is_ours else "o",
                    edgecolors="black" if is_ours else "white",
                    linewidths=1.2, zorder=5 if is_ours else 3)
    axC.set_xscale("log")
    axC.set_xlabel("Parameters (M)", fontsize=11)
    axC.set_ylabel("AUC", fontsize=11)
    axC.set_title("(c) Efficiency: Params vs AUC", fontsize=11.5, fontweight="bold")
    axC.set_ylim(0.74, 0.97)
    axC.grid(True, which="both", **GRID); axC.set_axisbelow(True)

    # ---- Panel (d) Radar top-5 (bottom middle, polar) ----
    axD = fig.add_subplot(gs[1, 1], polar=True)
    methods_top = [
        ("UnivFD-CLIP", [0.9508, 0.9645, 0.8652], "#5B7A99"),
        ("FatFormer",   [0.9500, 0.9557, 0.9002], "#8FA8B8"),
        ("RINE",        [0.9503, 0.9564, 0.9191], "#406880"),
        ("AIDE",        [0.9040, 0.9074, 0.6873], "#B0BFC5"),
        ("ours",        [0.9538, 0.9652, 0.9202], C_OURS),
    ]
    labels_radar = ["AIGCDetect", "CO-SPY", "DFBench"]
    Nr = len(labels_radar)
    angles = np.linspace(0, 2*np.pi, Nr, endpoint=False).tolist()
    angles += angles[:1]
    for name, vals, color in methods_top:
        v = vals + vals[:1]
        is_o = "ours" in name
        axD.plot(angles, v, color=color, linewidth=2.2 if is_o else 1.2,
                 label=name, zorder=5 if is_o else 3, alpha=1.0 if is_o else 0.85)
        if is_o:
            axD.fill(angles, v, color=color, alpha=0.20, zorder=2)
    axD.set_theta_offset(np.pi/2); axD.set_theta_direction(-1)
    axD.set_xticks(angles[:-1]); axD.set_xticklabels(labels_radar, fontsize=10)
    axD.set_ylim(0.60, 1.0)
    axD.set_yticks([0.7, 0.8, 0.9, 0.95]); axD.set_yticklabels(["0.7","0.8","0.9","0.95"], fontsize=8, color="#555")
    axD.grid(color="#CCC", linewidth=0.5)
    axD.set_title("(d) Radar — top 5 fair methods", fontsize=11.5, fontweight="bold", pad=18)
    axD.legend(loc="lower left", bbox_to_anchor=(-0.20, -0.18), fontsize=9, ncol=3, framealpha=0.95)

    # ---- Panel (e) Timeline (bottom right) ----
    axE = fig.add_subplot(gs[1, 2])
    timeline_methods = [
        (2020, 0.8999, "fair"), (2023, 0.9508, "fair"),
        (2024, 0.7806, "fair"), (2024, 0.8375, "fair"),
        (2024, 0.9500, "fair"), (2024, 0.9503, "fair"),
        (2025, 0.9040, "fair"),
        (2025, 0.8120, "ref"), (2025, 0.9382, "ref"),
        (2025, 0.8632, "ref"), (2025, 0.9817, "ref"),
        (2025, 0.9889, "ref"), (2025, 0.7257, "ref"),
        (2026, 0.8547, "ref"), (2026, 0.9655, "ref"),
        (2026, 0.9538, "ours"),
    ]
    rng = np.random.default_rng(7)
    for y, a, c in timeline_methods:
        x = y + rng.uniform(-0.18, 0.18)
        col = {"fair": C_FAIR, "ref": C_REF, "ours": C_OURS}[c]
        s = 320 if c == "ours" else 100
        mk = "*" if c == "ours" else "o"
        ed = "black" if c == "ours" else "white"
        axE.scatter(x, a, c=col, s=s, marker=mk, edgecolors=ed,
                    linewidths=1.2, zorder=5 if c=="ours" else 3, alpha=0.9)
    axE.axhline(0.9538, color=C_OURS, linestyle="--", linewidth=1.2, alpha=0.5)
    axE.set_xlabel("Year", fontsize=11)
    axE.set_ylabel("AUC", fontsize=11)
    axE.set_xticks([2020, 2023, 2024, 2025, 2026])
    axE.set_ylim(0.70, 1.01)
    axE.set_title("(e) Timeline 2020 → 2026 (16 methods)", fontsize=11.5, fontweight="bold")
    axE.grid(True, **GRID); axE.set_axisbelow(True)

    fig.suptitle("MSAF dashboard — 5-panel overview on AIGCDetectBench",
                 fontsize=14, fontweight="bold", y=0.995)
    out = FIG_DIR / "fig_big_dashboard.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig_big_dashboard] {out}")


# ============================================================
# SMALL focused figure: ours vs RINE per-generator (closest competitor)
# ============================================================
def fig_small_vs_rine():
    ours_csv = CB / "main_results/msaf_on_aigcdetectbench.csv"
    rine_csv = CB / "cross_bench/aide_scale_rine_on_aigcdetectbench.csv"
    if not (ours_csv.exists() and rine_csv.exists()):
        print("[fig_small_vs_rine] skip (csv missing)")
        return

    o = pd.read_csv(ours_csv); o = o[o["generator"] != "__all__"]
    r = pd.read_csv(rine_csv); r = r[r["generator"] != "__all__"]
    merged = o[["generator", "auc"]].merge(r[["generator", "auc"]], on="generator",
                                            suffixes=("_ours", "_rine"))
    merged["diff"] = merged["auc_ours"] - merged["auc_rine"]
    merged = merged.sort_values("diff", ascending=True)

    fig, ax = plt.subplots(figsize=(9, 6))
    colors = [C_OURS if d > 0 else "#B05555" for d in merged["diff"]]
    bars = ax.barh(merged["generator"], merged["diff"], color=colors,
                   edgecolor="white", linewidth=0.6)
    for b, v in zip(bars, merged["diff"]):
        ax.text(v + (0.002 if v > 0 else -0.002), b.get_y() + b.get_height()/2,
                f"{v:+.3f}", va="center", ha="left" if v > 0 else "right",
                fontsize=9, color="#222")
    ax.axvline(0, color="#444", linewidth=1)
    ax.set_xlabel("AUC difference (ours − RINE)", fontsize=11)
    ax.set_title("Per-generator AUC gap: ours vs RINE on AIGCDetectBench",
                 fontsize=12, fontweight="bold")
    ax.grid(True, axis="x", **GRID); ax.set_axisbelow(True)

    plt.tight_layout()
    out = FIG_DIR / "fig_small_vs_rine.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig_small_vs_rine] {out}")


# ============================================================
# SMALL focused figure: top-3 only on 3 benchmarks
# ============================================================
def fig_small_top3():
    methods = ["RINE", "UnivFD-CLIP", "MSAF (ours)"]
    data = {
        "AIGCDetectBench": [0.9503, 0.9508, 0.9538],
        "CO-SPYBench":     [0.9564, 0.9645, 0.9652],
        "DFBench":         [0.9191, 0.8652, 0.9202],
    }
    fig, ax = plt.subplots(figsize=(7.5, 5.5))
    x = np.arange(len(data))
    width = 0.26
    colors = ["#5B7A99", "#3D7068", C_OURS]
    for i, m in enumerate(methods):
        vals = [data[b][i] for b in data.keys()]
        bars = ax.bar(x + (i - 1) * width, vals, width, color=colors[i],
                      edgecolor="white", linewidth=0.7,
                      label=m + (" *" if "ours" in m else ""))
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width()/2, v + 0.003,
                    f"{v:.3f}", ha="center", va="bottom", fontsize=9,
                    fontweight="bold" if "ours" in m else "normal")
    ax.set_xticks(x); ax.set_xticklabels(list(data.keys()), fontsize=10.5)
    ax.set_ylabel("AUC", fontsize=11)
    ax.set_ylim(0.85, 0.99)
    ax.set_title("Top-3 fair-comparison methods on 3 main benchmarks",
                 fontsize=11.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=10, framealpha=0.95)
    ax.grid(True, axis="y", **GRID); ax.set_axisbelow(True)
    plt.tight_layout()
    out = FIG_DIR / "fig_small_top3.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig_small_top3] {out}")


if __name__ == "__main__":
    fig1_main_bars()
    fig2_radar()
    fig3_per_gen_heatmap()
    fig4_robustness()
    fig5_fewshot()
    fig6_hydra()
    fig7_forest()
    fig8_roc()
    fig9_auc_ece()
    fig10_efficiency()
    fig11_timeline()
    fig_big_dashboard()
    fig_small_vs_rine()
    fig_small_top3()
    print("All figures regenerated.")
