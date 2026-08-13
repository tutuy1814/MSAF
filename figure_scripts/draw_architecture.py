"""Draw the method and FSC workflow diagrams for the manuscript.

This plotting script manually lays out the paper's architecture figure and the
few-shot calibration flowchart with matplotlib primitives. It is intended for
publication graphics rather than experiment computation: the boxes, arrows, and
labels should be kept synchronized with the actual detector and FSC
implementation in directory 1 before final submission.
"""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

FIG_DIR = Path("/root/autodl-tmp/AIproject/figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def draw_box(ax, x, y, w, h, text, color="#ffffff", edge="#333", fontsize=9, fontweight="normal"):
    box = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02",
                         linewidth=1.5, edgecolor=edge, facecolor=color)
    ax.add_patch(box)
    ax.text(x + w/2, y + h/2, text, ha="center", va="center",
            fontsize=fontsize, fontweight=fontweight, wrap=True)


def draw_arrow(ax, x1, y1, x2, y2, color="#333", lw=1.5, style="->"):
    arrow = FancyArrowPatch((x1, y1), (x2, y2),
                            arrowstyle=style, color=color, lw=lw,
                            mutation_scale=15)
    ax.add_patch(arrow)


def draw_architecture():
    fig, ax = plt.subplots(figsize=(14, 9))
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")

    # Title
    ax.text(7, 8.6, "MSAF: Multi-Scale Adaptive Fusion with Few-Shot Calibration",
            ha="center", fontsize=13, fontweight="bold")
    ax.text(7, 8.2, "(3-branch multi-domain features + quality-aware adaptive fusion + 2-stage training)",
            ha="center", fontsize=10, color="#555")

    # Input
    draw_box(ax, 0.3, 4.0, 1.4, 1.0, "Input\nimage\n224×224", color="#ffe5d9",
             fontsize=10, fontweight="bold")
    draw_arrow(ax, 1.7, 4.5, 2.5, 6.5)   # → semantic
    draw_arrow(ax, 1.7, 4.5, 2.5, 4.5)   # → local
    draw_arrow(ax, 1.7, 4.5, 2.5, 2.5)   # → spectral

    # Branch 1: Semantic
    draw_box(ax, 2.5, 6.0, 3.5, 1.5,
             "Branch 1: Semantic\n[Frozen MAE ViT-B/16 + RINE residuals]\n→ z_sem ∈ R^768",
             color="#e8f5e9", fontsize=9)

    # Branch 2: Local patches
    draw_box(ax, 2.5, 4.0, 3.5, 1.5,
             "Branch 2: Multi-Scale Local\n[Patches {56, 112}, CNN encoder]\n→ z_loc ∈ R^512",
             color="#e3f2fd", fontsize=9)

    # Branch 3: Spectral
    draw_box(ax, 2.5, 2.0, 3.5, 1.5,
             "Branch 3: Multi-Scale Spectral\n[FFT magnitude {112, 224}, spec encoder]\n→ z_spec ∈ R^256",
             color="#fff3e0", fontsize=9)

    # Quality estimator
    draw_box(ax, 0.3, 1.0, 1.7, 1.0,
             "Quality\nestimator\nq(x)", color="#fce4ec", fontsize=9)
    draw_arrow(ax, 2.0, 1.5, 7.0, 4.0)

    # Adaptive fusion
    draw_box(ax, 7.0, 3.5, 3.5, 2.0,
             "Adaptive Fusion Gate\nw = softmax(MLP([z_sem; z_loc; z_spec; q]))\nz_fused = w_1·z_sem + w_2·z_loc + w_3·z_spec",
             color="#fff8e1", fontsize=9, fontweight="bold")
    draw_arrow(ax, 6.0, 6.7, 7.0, 5.0)
    draw_arrow(ax, 6.0, 4.7, 7.0, 4.5)
    draw_arrow(ax, 6.0, 2.7, 7.0, 4.0)

    # Output
    draw_box(ax, 11.0, 4.0, 2.5, 1.0,
             "Classifier\nlogit → sigmoid\n→ p(fake)",
             color="#ffebee", fontsize=9, fontweight="bold")
    draw_arrow(ax, 10.5, 4.5, 11.0, 4.5)

    # ----- Stage 2: Few-shot calibration -----
    # Bracket box
    fsc_box = FancyBboxPatch((6.5, 0.3), 7.0, 1.4, boxstyle="round,pad=0.05",
                             linewidth=1.5, edgecolor="#9c27b0", facecolor="#f3e5f5",
                             linestyle="dashed")
    ax.add_patch(fsc_box)
    ax.text(10.0, 1.55, "Stage 2: Few-Shot Calibration (FSC)",
            ha="center", fontsize=10, fontweight="bold", color="#6a1b9a")
    ax.text(10.0, 1.1, "Given K support images per class:",
            ha="center", fontsize=8.5)
    ax.text(10.0, 0.75, "(1) update prototypes  (2) fit temperature T  (3) fit fusion bias b",
            ha="center", fontsize=8.5)
    ax.text(10.0, 0.45, "→ improves ECE-binary & Brier without retraining backbone",
            ha="center", fontsize=8, style="italic")

    # Arrow from FSC to fusion
    draw_arrow(ax, 10.0, 1.7, 8.5, 3.5, color="#6a1b9a", lw=1.2, style="->")

    # Legend for stages
    ax.text(0.3, 0.5, "Stage 1: train all branches + fusion gate end-to-end with L = L_cls + λ_1·L_cons + λ_2·L_div",
            ha="left", fontsize=8.5, style="italic", color="#444")

    plt.tight_layout()
    out = FIG_DIR / "fig_architecture.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[arch] saved {out}")


def draw_fsc_flow():
    """Detailed Few-Shot Calibration flow."""
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5)
    ax.axis("off")
    ax.text(6, 4.5, "Few-Shot Calibration (FSC) Flow",
            ha="center", fontsize=13, fontweight="bold")

    # Support set
    draw_box(ax, 0.3, 2.0, 2.2, 1.4,
             "Support set\nK images real + K images fake\nfrom target generator",
             color="#e8f5e9", fontsize=9)
    # Step 1
    draw_box(ax, 3.0, 2.0, 2.2, 1.4,
             "(1) Update prototypes\np_real, p_fake\n= mean of branch features",
             color="#fff3e0", fontsize=9)
    draw_arrow(ax, 2.5, 2.7, 3.0, 2.7)

    # Step 2
    draw_box(ax, 5.7, 2.0, 2.2, 1.4,
             "(2) Fit temperature T\nminimize NLL on\nsupport logits",
             color="#fff3e0", fontsize=9)
    draw_arrow(ax, 5.2, 2.7, 5.7, 2.7)

    # Step 3
    draw_box(ax, 8.4, 2.0, 2.2, 1.4,
             "(3) Fit fusion bias b\nadjust gate weights\nvia gradient on L_ece",
             color="#fff3e0", fontsize=9)
    draw_arrow(ax, 7.9, 2.7, 8.4, 2.7)

    # Output
    draw_box(ax, 11.0, 2.0, 0.7, 1.4,
             "Cal-\nibrated\nmodel",
             color="#ffebee", fontsize=8)
    draw_arrow(ax, 10.6, 2.7, 11.0, 2.7)

    # Bottom annotation
    ax.text(6, 1.2, "Test-time inference uses the calibrated model;",
            ha="center", fontsize=10)
    ax.text(6, 0.7, "no backbone retraining, no support/query leakage.",
            ha="center", fontsize=10, style="italic", color="#555")

    plt.tight_layout()
    out = FIG_DIR / "fig_fsc_flow.png"
    plt.savefig(out, dpi=200, bbox_inches="tight")
    plt.close()
    print(f"[fsc] saved {out}")


if __name__ == "__main__":
    draw_architecture()
    draw_fsc_flow()
