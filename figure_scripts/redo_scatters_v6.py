"""Replace crowded scatter-style figures with cleaner final layouts.

This late-stage figure script redraws selected visualizations whose earlier
scatter versions were hard to read, especially the AUC-ECE trade-off,
efficiency comparison, and dashboard panels. It preserves the underlying
experiment values while changing the visual encoding to reduce label collisions
and improve readability in the final PDF.
"""

from __future__ import annotations
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from adjustText import adjust_text

FIG_DIR = Path("/root/autodl-tmp/AIproject/figures")
CB = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments")

C_OURS = "#D2492A"
C_FAIR = "#1F4E79"
C_REF  = "#7FB3B5"
GRID   = dict(color="#DDDDDD", linewidth=0.6, linestyle="-")

plt.rcParams.update({
    "font.size": 11, "font.family": "DejaVu Sans",
    "axes.grid": True, "grid.alpha": 0.45,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.linewidth": 0.8,
    "savefig.facecolor": "white",
})

AUCECE = [
    ("CNNDetect",        0.8999, 0.0723, "fair"),
    ("FreqNet",          0.7806, 0.1010, "fair"),
    ("UnivFD-CLIP",      0.9508, 0.0166, "fair"),
    ("NPR",              0.8375, 0.1382, "fair"),
    ("FatFormer",        0.9500, 0.1043, "fair"),
    ("RINE",             0.9503, 0.0458, "fair"),
    ("AIDE",             0.9040, 0.0785, "fair"),
    ("SAFE*",            0.6472, 0.0394, "fair"),
    ("CO-SPY*",          0.9048, 0.0797, "fair"),
    ("FSD*",             0.9452, 0.0745, "fair"),
    ("MSAF",     0.9538, 0.0356, "ours"),
    ("OMAT-RN50",        0.7257, 0.1354, "ref"),
    ("DINOv3-Linear",    0.8547, 0.1920, "ref"),
    ("OmniAID-DINO",     0.9655, 0.3149, "ref"),
    ("C2P-CLIP",         0.8120, 0.1259, "ref"),
    ("SPAI",             0.8632, 0.2454, "ref"),
]


# ==================================================================
# fig9 (REPLACEMENT): horizontal bar chart sorted by AUC,
# with ECE shown as color saturation
# ==================================================================
def fig9_bars_replace():
    df = sorted(AUCECE, key=lambda x: x[1])  # sort by AUC ascending
    names = [d[0] for d in df]
    aucs  = [d[1] for d in df]
    eces  = [d[2] for d in df]
    grps  = [d[3] for d in df]

    fig, ax = plt.subplots(figsize=(13, 8))
    # base bar color by group; ECE shown as side annotation
    colors = []
    for g in grps:
        if g == "ours": colors.append(C_OURS)
        elif g == "fair": colors.append(C_FAIR)
        else: colors.append(C_REF)

    y = np.arange(len(names))
    bars = ax.barh(y, aucs, color=colors, edgecolor="white", linewidth=0.6, height=0.7)
    for i, (b, auc, ece, g, name) in enumerate(zip(bars, aucs, eces, grps, names)):
        # AUC value at bar end
        ax.text(auc + 0.005, b.get_y() + b.get_height()/2,
                f"AUC {auc:.3f}", va="center", ha="left",
                fontsize=9, fontweight="bold" if g == "ours" else "normal",
                color="#222")
        # ECE inside bar (right side, white text for contrast)
        ax.text(auc - 0.005, b.get_y() + b.get_height()/2,
                f"ECE {ece:.3f}", va="center", ha="right",
                fontsize=8.5, color="white",
                fontweight="bold" if g == "ours" else "normal")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=10.5)
    ax.set_xlim(0.0, 1.10)
    ax.set_xlabel("AUC on AIGCDetectBench", fontsize=12)
    ax.set_title("16 methods sorted by AUC, with ECE annotated inside bars",
                 fontsize=12.5, fontweight="bold", pad=10)
    legend_handles = [
        Patch(color=C_FAIR, label="Fair-comparison (10, 60K aide_train)"),
        Patch(color=C_REF,  label="Reference (5, author weights)"),
        Patch(color=C_OURS, label="MSAF (ours)"),
    ]
    ax.legend(handles=legend_handles, loc="lower right", fontsize=10, framealpha=0.95)
    ax.grid(True, axis="x", **GRID); ax.set_axisbelow(True)
    plt.tight_layout()
    out = FIG_DIR / "fig9_auc_ece.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig9 replaced] {out}")


# ==================================================================
# fig10 (SIMPLIFIED): single FLOPs vs AUC panel with adjustText
# ==================================================================
def fig10_simplified():
    eff = pd.read_csv(CB / "summary/efficiency.csv")
    main = pd.read_csv(CB / "summary/baselines_2026_full.csv")[["Method", "aigcdetectbench_auc"]]
    name_map = {
        "MSAF (ours)": ("ours", "MSAF (ours)"),
        "AIDE": ("AIDE", "AIDE (ICLR'25)"),
        "CNNDetect": ("CNNDetect", "CNNDetect (CVPR'20)"),
        "FreqNet": ("FreqNet", "FreqNet (AAAI'24)"),
        "UnivFD-MAE": ("UnivFD-CLIP", "UnivFD-CLIP (CVPR'23)"),
        "NPR": ("NPR", "NPR (CVPR'24)"),
        "FatFormer": ("FatFormer", "FatFormer (CVPR'24)"),
        "RINE": ("RINE", "RINE (ECCV'24)"),
    }
    rows = []
    for _, r in eff.iterrows():
        if r["method"] in name_map:
            short, full = name_map[r["method"]]
            ar = main[main["Method"] == full]
            if len(ar):
                rows.append({"label": short, "flops": r["flops_G"], "auc": ar["aigcdetectbench_auc"].iloc[0]})
    pdf = pd.DataFrame(rows)
    pdf["is_ours"] = pdf["label"] == "MSAF (ours)"

    fig, ax = plt.subplots(figsize=(11, 6.5))
    texts = []
    for _, r in pdf.iterrows():
        color = C_OURS if r["is_ours"] else C_FAIR
        marker = "*" if r["is_ours"] else "o"
        size = 520 if r["is_ours"] else 170
        edge = "black" if r["is_ours"] else "white"
        ax.scatter(r["flops"], r["auc"], c=color, s=size, marker=marker,
                   edgecolors=edge, linewidths=1.3,
                   zorder=5 if r["is_ours"] else 3)
        t = ax.text(r["flops"], r["auc"], r["label"], fontsize=10,
                    fontweight="bold" if r["is_ours"] else "normal")
        texts.append(t)

    adjust_text(texts,
                arrowprops=dict(arrowstyle="-", color="#777", lw=0.6),
                ax=ax,
                expand_text=(1.2, 1.4),
                expand_points=(1.4, 1.6))

    ax.set_xscale("log")
    ax.set_xlabel("FLOPs (G, log scale)", fontsize=12)
    ax.set_ylabel("AIGCDetectBench AUC", fontsize=12)
    ax.set_ylim(0.74, 0.97)
    ax.set_title("Efficiency–Performance trade-off (FLOPs vs AUC, 8 methods)",
                 fontsize=12, fontweight="bold")
    ax.grid(True, which="both", **GRID); ax.set_axisbelow(True)
    plt.tight_layout()
    out = FIG_DIR / "fig10_efficiency.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig10 simplified] {out}")


# ==================================================================
# fig_big_dashboard (REDESIGN): no scatter inside, replace with bars/heatmap
# ==================================================================
def fig_big_dashboard_redesign():
    FAIR = [
        ("CNNDetect",   0.8999, 0.9220, 0.8247),
        ("FreqNet",     0.7806, 0.7373, 0.6541),
        ("UnivFD-CLIP", 0.9508, 0.9645, 0.8652),
        ("NPR",         0.8375, 0.7825, 0.6746),
        ("FatFormer",   0.9500, 0.9557, 0.9002),
        ("RINE",        0.9503, 0.9564, 0.9191),
        ("AIDE",        0.9040, 0.9074, 0.6873),
        ("SAFE*",       0.6472, 0.5468, 0.5208),
        ("CO-SPY*",     0.9048, 0.8921, 0.7926),
        ("FSD*",        0.9452, 0.9055, 0.8972),
        ("MSAF (ours)", 0.9538, 0.9652, 0.9202),
    ]

    fig = plt.figure(figsize=(20, 13))
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.32, width_ratios=[1.6, 1, 1])

    # Panel A: fair bars (horizontal, ours highlighted) — same as before
    axA = fig.add_subplot(gs[:, 0])
    y = np.arange(len(FAIR))
    width = 0.27
    offsets = [-width, 0, width]
    bench_colors = ["#1F4E79", "#5A8FBF", "#A8C8E5"]
    benches = ["AIGCDetectBench", "CO-SPYBench", "DFBench"]
    for j, (b, c) in enumerate(zip(benches, bench_colors)):
        vals = [m[j+1] for m in FAIR]
        bars = axA.barh(y + offsets[j], vals, width, label=b, color=c,
                        edgecolor="white", linewidth=0.5)
        for bb, v in zip(bars, vals):
            axA.text(v + 0.005, bb.get_y() + bb.get_height()/2,
                     f"{v:.3f}", va="center", ha="left", fontsize=7.5)
    ours_idx = len(FAIR) - 1
    axA.axhspan(ours_idx - 0.5, ours_idx + 0.5, alpha=0.10, color=C_OURS, zorder=1)
    axA.set_yticks(y)
    axA.set_yticklabels([m[0] for m in FAIR], fontsize=10)
    axA.invert_yaxis()
    axA.set_xlabel("AUC", fontsize=11)
    axA.set_xlim(0.45, 1.05)
    axA.set_title("(a) Fair-comparison group (11 methods including ours)",
                  fontsize=11.5, fontweight="bold")
    axA.legend(loc="lower right", fontsize=9, framealpha=0.95)
    axA.grid(True, axis="x", **GRID); axA.set_axisbelow(True)

    # Panel B (REDESIGN): sorted horizontal bar of AUC for top 8 (no scatter)
    axB = fig.add_subplot(gs[0, 1])
    sorted_data = sorted(AUCECE, key=lambda x: -x[1])[:10]  # top 10 by AUC
    names_b = [d[0] for d in sorted_data]
    aucs_b = [d[1] for d in sorted_data]
    groups_b = [d[3] for d in sorted_data]
    cols_b = [C_OURS if g == "ours" else (C_FAIR if g == "fair" else C_REF) for g in groups_b]
    yb = np.arange(len(names_b))
    barsb = axB.barh(yb, aucs_b, color=cols_b, edgecolor="white", linewidth=0.5)
    for bb, v, n, g in zip(barsb, aucs_b, names_b, groups_b):
        axB.text(v + 0.003, bb.get_y() + bb.get_height()/2, f"{v:.3f}",
                 va="center", ha="left", fontsize=8.5,
                 fontweight="bold" if g == "ours" else "normal")
    axB.set_yticks(yb)
    axB.set_yticklabels(names_b, fontsize=9.5)
    axB.invert_yaxis()
    axB.set_xlim(0.65, 1.02)
    axB.set_xlabel("AUC", fontsize=11)
    axB.set_title("(b) Top-10 AUC on AIGCDetectBench (all 16 methods ranked)",
                  fontsize=11.5, fontweight="bold")
    axB.grid(True, axis="x", **GRID); axB.set_axisbelow(True)

    # Panel C: HydraFake bars (already non-scatter)
    axC = fig.add_subplot(gs[0, 2])
    hydra = [
        ("SAFE*", 0.1638, C_FAIR), ("CO-SPY*", 0.3078, C_FAIR),
        ("OMAT", 0.6823, C_REF), ("DINOv3", 0.7064, C_REF),
        ("ours", 0.7671, C_OURS), ("FSD*", 0.7726, C_FAIR),
        ("OmniAID", 0.9102, C_REF),
    ]
    xh = np.arange(len(hydra))
    bars = axC.bar(xh, [h[1] for h in hydra], color=[h[2] for h in hydra],
                   edgecolor="white", linewidth=0.7, width=0.7)
    for b, h in zip(bars, hydra):
        axC.text(b.get_x() + b.get_width()/2, h[1] + 0.015, f"{h[1]:.3f}",
                 ha="center", va="bottom", fontsize=8,
                 fontweight="bold" if h[0] == "ours" else "normal")
    axC.set_xticks(xh)
    axC.set_xticklabels([h[0] for h in hydra], rotation=20, ha="right", fontsize=9)
    axC.set_ylabel("AUC", fontsize=11)
    axC.set_ylim(0, 1.05)
    axC.set_title("(c) HydraFake cross-domain (7 methods)",
                  fontsize=11.5, fontweight="bold")
    axC.grid(True, axis="y", **GRID); axC.set_axisbelow(True)

    # Panel D: Radar (already polar, not scatter)
    axD = fig.add_subplot(gs[1, 1], polar=True)
    top5 = [
        ("UnivFD-CLIP", [0.9508, 0.9645, 0.8652], "#5B7A99"),
        ("RINE",        [0.9503, 0.9564, 0.9191], "#406880"),
        ("FatFormer",   [0.9500, 0.9557, 0.9002], "#8FA8B8"),
        ("FSD*",        [0.9452, 0.9055, 0.8972], "#7B5C99"),
        ("ours",        [0.9538, 0.9652, 0.9202], C_OURS),
    ]
    labels = ["AIGCDetect", "CO-SPY", "DFBench"]
    Nr = len(labels)
    angles = np.linspace(0, 2*np.pi, Nr, endpoint=False).tolist()
    angles += angles[:1]
    for name, vals, color in top5:
        v = vals + vals[:1]
        is_o = "ours" in name
        axD.plot(angles, v, color=color, linewidth=2.2 if is_o else 1.2,
                 label=name, zorder=5 if is_o else 3, alpha=1.0 if is_o else 0.85)
        if is_o:
            axD.fill(angles, v, color=color, alpha=0.20, zorder=2)
    axD.set_theta_offset(np.pi/2); axD.set_theta_direction(-1)
    axD.set_xticks(angles[:-1]); axD.set_xticklabels(labels, fontsize=10)
    axD.set_ylim(0.6, 1.0)
    axD.set_yticks([0.7, 0.8, 0.9, 0.95])
    axD.set_yticklabels(["0.7","0.8","0.9","0.95"], fontsize=8, color="#555")
    axD.grid(color="#CCC", linewidth=0.5)
    axD.set_title("(d) Radar — top 5 fair methods", fontsize=11.5, fontweight="bold", pad=18)
    axD.legend(loc="lower left", bbox_to_anchor=(-0.20, -0.18), fontsize=9, ncol=3, framealpha=0.95)

    # Panel E (REDESIGN): group means as 4-benchmark heatmap (no scatter)
    axE = fig.add_subplot(gs[1, 2])
    bench_full = [
        ("AIGCDetect", 0.9538), ("CO-SPY", 0.9652), ("DFBench", 0.9202), ("HydraFake", 0.7671),
    ]
    bench_names = [b[0] for b in bench_full]
    ours_vals = [b[1] for b in bench_full]
    next_best = [0.9508, 0.9645, 0.9191, 0.7726]  # UnivFD, UnivFD, RINE, FSD*
    diff = [a - b for a, b in zip(ours_vals, next_best)]
    xe = np.arange(len(bench_full))
    bw = 0.38
    ax_b1 = axE.bar(xe - bw/2, ours_vals, bw, label="MSAF (ours)", color=C_OURS, edgecolor="white")
    ax_b2 = axE.bar(xe + bw/2, next_best, bw, label="next-best fair method", color=C_FAIR, edgecolor="white")
    for b, v in zip(ax_b1, ours_vals):
        axE.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8, fontweight="bold")
    for b, v in zip(ax_b2, next_best):
        axE.text(b.get_x() + b.get_width()/2, v + 0.01, f"{v:.3f}", ha="center", fontsize=8)
    for x, d in zip(xe, diff):
        sign = "+" if d > 0 else ""
        col = "#2E7D32" if d > 0 else "#B05555"
        axE.text(x, 1.06, f"{sign}{d:.3f}", ha="center", fontsize=9, fontweight="bold", color=col)
    axE.set_xticks(xe)
    axE.set_xticklabels(bench_names, fontsize=10)
    axE.set_ylim(0, 1.15)
    axE.set_ylabel("AUC", fontsize=11)
    axE.set_title("(e) ours vs next-best fair method on 4 benchmarks",
                  fontsize=11, fontweight="bold")
    axE.legend(loc="lower right", fontsize=9, framealpha=0.95)
    axE.grid(True, axis="y", **GRID); axE.set_axisbelow(True)

    fig.suptitle("MSAF dashboard — 5-panel overview (v6: no overlapping scatter labels)",
                 fontsize=13.5, fontweight="bold", y=0.995)
    out = FIG_DIR / "fig_big_dashboard.png"
    plt.savefig(out, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[fig_big_dashboard redesigned] {out}")


if __name__ == "__main__":
    fig9_bars_replace()
    fig10_simplified()
    fig_big_dashboard_redesign()
    # delete fig11
    p = FIG_DIR / "fig11_timeline.png"
    if p.exists():
        p.unlink()
        print(f"[deleted] {p}")
    print("v6 done.")
