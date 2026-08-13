"""Repair label overlap in selected generated paper figures.

This maintenance script reloads aggregated result files and redraws figure
variants whose labels or legends were crowded in earlier drafts. It belongs to
the final visualization cleanup stage: it does not change experimental numbers,
only the presentation of efficiency, timeline, or comparison plots used in the
manuscript.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

FIG_DIR = Path("/root/autodl-tmp/AIproject/figures")
CB = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments")

OURS_COLOR = "#E55934"
FAIR_COLOR = "#2E86AB"
REF_COLOR = "#A8DADC"
GRID = dict(color="#EEE", linewidth=0.7, linestyle="-")

plt.rcParams.update({
    "font.size": 11,
    "font.family": "DejaVu Sans",
    "axes.grid": True,
    "grid.alpha": 0.4,
    "axes.spines.top": False,
    "axes.spines.right": False,
})


# manual offset per point to avoid overlap (in display offset points)
FIG10_OFFSETS = {
    "FSD (ICML'25)":               (15,   -2),
    "SAFE (KDD'25)":               (15,  -10),
    "OmniAID-DINO (ICML'26)":      (-10, -20),
    "UnivFD-CLIP (CVPR'23)":       (-30,  10),
    "RINE (ECCV'24)":              (8,   -16),
    "FatFormer (CVPR'24)":         (8,    10),
    "CO-SPY (CVPR'25)":            (8,   -10),
    "AIDE (ICLR'25)":              (-10,  12),
    "CNNDetect (CVPR'20)":         (8,   -16),
    "SPAI (CVPR'25)":              (8,   -2),
    "DINOv3-Linear (ACM MM'26)":   (-90, -2),
    "NPR (CVPR'24)":               (8,   -2),
    "C2P-CLIP (AAAI'25)":          (8,   -2),
    "FreqNet (AAAI'24)":           (8,    8),
    "OMAT-RN50 (NeurIPS'25)":      (10,  -2),
    "MSAF (ours)":         (12,  -20),
}


def fig10_auc_vs_ece_v2():
    df = pd.read_csv(CB / "summary/baselines_2026_full.csv")
    df["auc"] = df["aigcdetectbench_auc"]
    df["ece"] = df["aigcdetectbench_ece"]
    df = df.dropna(subset=["auc", "ece"]).copy()

    fair_set = {"CNNDetect (CVPR'20)", "FreqNet (AAAI'24)", "UnivFD-CLIP (CVPR'23)",
                "NPR (CVPR'24)", "FatFormer (CVPR'24)", "RINE (ECCV'24)", "AIDE (ICLR'25)"}
    ours_name = "MSAF (ours)"

    def cls(name):
        if name == ours_name: return "ours"
        if name in fair_set: return "fair"
        return "ref"

    df["cls"] = df["Method"].apply(cls)

    fig, ax = plt.subplots(figsize=(11, 7.5))

    # ideal zone (top-left): high AUC, low ECE, drawn first so it sits behind
    ax.axvspan(0, 0.05, ymin=(0.94-0.70)/(1.005-0.70), ymax=1.0,
               alpha=0.08, color="#2E7D32")
    ax.text(0.005, 0.998, "ideal zone\n(AUC ≥ 0.94, ECE ≤ 0.05)",
            fontsize=9, color="#1B5E20",
            verticalalignment="top", fontweight="bold", alpha=0.7)

    for cls_label, color, marker, size, edge in [
        ("fair", FAIR_COLOR, "o", 130, "white"),
        ("ref",  REF_COLOR,  "s", 110, "#555"),
        ("ours", OURS_COLOR, "*", 520, "black"),
    ]:
        sub = df[df["cls"] == cls_label]
        ax.scatter(sub["ece"], sub["auc"], c=color, s=size, marker=marker,
                   edgecolors=edge, linewidths=1.2,
                   label={"fair":"Fair-comparison baselines (7)",
                          "ref":"Reference baselines (8, author weights)",
                          "ours":"MSAF (ours)"}[cls_label],
                   zorder={"fair":3, "ref":2, "ours":5}[cls_label])

        for _, row in sub.iterrows():
            name = row["Method"].split(" (")[0]
            offset = FIG10_OFFSETS.get(row["Method"], (8, 5))
            fw = "bold" if cls_label == "ours" else "normal"
            ax.annotate(name, (row["ece"], row["auc"]),
                        xytext=offset, textcoords="offset points",
                        fontsize=9, color="#333", fontweight=fw)

    ax.set_xlabel("ECE-binary (lower is better)", fontsize=12)
    ax.set_ylabel("AUC (higher is better)", fontsize=12)
    ax.set_title("Discrimination–Calibration Trade-off on AIGCDetectBench (16 methods)",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(-0.01, 0.55)
    ax.set_ylim(0.70, 1.005)
    ax.legend(loc="lower right", framealpha=0.95, fontsize=10)
    ax.grid(True, **GRID)

    plt.tight_layout()
    out = FIG_DIR / "fig10_auc_vs_ece.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[fig10] saved {out}")


def fig11_efficiency_v2():
    """Use jitter + leader-lines for the cluster of CLIP-MAE-family points."""
    eff = pd.read_csv(CB / "summary/efficiency.csv")
    aucs = pd.read_csv(CB / "summary/baselines_2026_full.csv")[["Method", "aigcdetectbench_auc"]]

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
            method_name = name_map[r["method"]]
            auc_row = aucs[aucs["Method"] == method_name]
            if len(auc_row):
                rows.append({
                    "method": r["method"],
                    "params": r["params_M"],
                    "flops": r["flops_G"],
                    "auc": auc_row["aigcdetectbench_auc"].iloc[0],
                })
    plot_df = pd.DataFrame(rows)
    plot_df["is_ours"] = plot_df["method"] == "MSAF (ours)"

    # per-method label offsets to avoid overlap
    label_offsets = {
        "MSAF (ours)": (18, 12),
        "RINE":                (18, -2),
        "FatFormer":           (18, -16),
        "UnivFD-MAE":          (-90, 6),
        "AIDE":                (-50, 12),
        "CNNDetect":           (-65, -2),
        "NPR":                 (10, -2),
        "FreqNet":             (10, -2),
    }

    fig, axes = plt.subplots(1, 2, figsize=(14.5, 6))

    for ax, xkey, xlabel in [(axes[0], "params", "Parameters (M)"),
                             (axes[1], "flops",  "FLOPs (G)")]:
        for _, r in plot_df.iterrows():
            color = OURS_COLOR if r["is_ours"] else FAIR_COLOR
            marker = "*" if r["is_ours"] else "o"
            size = 520 if r["is_ours"] else 150
            edge = "black" if r["is_ours"] else "white"
            ax.scatter(r[xkey], r["auc"], c=color, s=size, marker=marker,
                       edgecolors=edge, linewidths=1.2,
                       zorder=5 if r["is_ours"] else 3)
            offset = label_offsets.get(r["method"], (8, 6))
            fw = "bold" if r["is_ours"] else "normal"
            ax.annotate(r["method"], (r[xkey], r["auc"]),
                        xytext=offset, textcoords="offset points",
                        fontsize=9.5, fontweight=fw)
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel("AIGCDetectBench AUC", fontsize=12)
        ax.set_xscale("log")
        ax.set_ylim(0.74, 0.99)
        ax.grid(True, which="both", **GRID)

    axes[0].set_title("(a) Params vs AUC — ours: 88.5M, similar to RINE/FatFormer; 10% of AIDE",
                      fontsize=10.5, fontweight="bold")
    axes[1].set_title("(b) FLOPs vs AUC — 17.2G, only 7.6% of AIDE; similar to other MAE-based",
                      fontsize=10.5, fontweight="bold")

    fig.suptitle("Efficiency–Performance Trade-off on AIGCDetectBench",
                 fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    out = FIG_DIR / "fig11_efficiency.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[fig11] saved {out}")


def fig12_timeline_v2():
    """Larger figure + per-point label offsets to avoid overlap."""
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

    # per-point (x_jitter, y_text_offset)
    layout = {
        "CNNDetect":     (0.0,   (10, 4)),
        "UnivFD-CLIP":   (0.0,   (10, 4)),
        "FreqNet":       (-0.20, (-30, -16)),
        "NPR":           (-0.05, (-25, -16)),
        "FatFormer":     (0.10,  (12, -4)),
        "RINE":          (0.25,  (12, 6)),
        "AIDE":          (-0.35, (-30, 8)),
        "C2P-CLIP":      (-0.20, (-50, -2)),
        "CO-SPY":        (-0.05, (10, 4)),
        "SPAI":          (0.10,  (12, -4)),
        "SAFE":          (0.25,  (10, -4)),
        "FSD":           (0.40,  (10, 6)),
        "OMAT-RN50":     (0.30,  (-60, 6)),
        "DINOv3-Linear": (-0.15, (-90, 4)),
        "OmniAID-DINO":  (0.05,  (-90, -16)),
        "MSAF":  (0.25,  (10, 4)),
    }

    fig, ax = plt.subplots(figsize=(15.5, 7.5))

    color_map = {"fair": FAIR_COLOR, "ref": REF_COLOR, "ours": OURS_COLOR}

    for name, year, auc, c in methods_year:
        x_off, label_off = layout.get(name, (0.0, (8, 6)))
        x = year + x_off
        color = color_map[c]
        size = 360 if c == "ours" else 200
        marker = "*" if c == "ours" else "o"
        edge = "black" if c == "ours" else "white"
        ax.scatter(x, auc, c=color, s=size, marker=marker,
                   edgecolors=edge, linewidths=1.2, zorder=5)
        fw = "bold" if c == "ours" else "normal"
        ax.annotate(name, (x, auc), xytext=label_off, textcoords="offset points",
                    fontsize=9.5, ha="left", fontweight=fw)

    ax.axhline(0.9538, color=OURS_COLOR, linestyle="--", linewidth=1.2, alpha=0.5)
    ax.text(2019.6, 0.957, "MSAF (ours) reference line = 0.9538",
            fontsize=9, color=OURS_COLOR, fontweight="bold")

    legend_handles = [
        Patch(color=FAIR_COLOR, label="Fair-comparison baseline (60K aide_train protocol)"),
        Patch(color=REF_COLOR,  label="Reference baseline (author-released weights)"),
        Patch(color=OURS_COLOR, label="MSAF (ours, 2026)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=10, framealpha=0.95)

    ax.set_xlabel("Year of publication", fontsize=12)
    ax.set_ylabel("AIGCDetectBench AUC", fontsize=12)
    ax.set_title("Timeline of AI-Generated Image Detection Methods (CVPR'20 → ICML'26)",
                 fontsize=13, fontweight="bold")
    ax.set_xticks([2020, 2023, 2024, 2025, 2026])
    ax.set_xlim(2019.4, 2026.9)
    ax.set_ylim(0.70, 1.02)
    ax.grid(True, **GRID)

    plt.tight_layout()
    out = FIG_DIR / "fig12_timeline.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[fig12] saved {out}")


if __name__ == "__main__":
    fig10_auc_vs_ece_v2()
    fig11_efficiency_v2()
    fig12_timeline_v2()
    print("Done.")
