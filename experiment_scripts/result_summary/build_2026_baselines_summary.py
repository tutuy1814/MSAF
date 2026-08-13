"""Summarize newer and existing baselines across multiple benchmarks.

This analysis script reads available cross-benchmark CSV files and produces a
Markdown table comparing the proposed method with both established detectors
and newer candidate baselines. It is intended for literature-positioning and
submission polishing rather than model training: missing CSVs are skipped, while
available results are normalized into one reviewer-readable summary.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parent.parent
CB_DIR = PROJ_ROOT / "experiments" / "cross_bench"
OUT_DIR = PROJ_ROOT / "experiments" / "summary"
OUT_DIR.mkdir(parents=True, exist_ok=True)

# (method, source-tag, csv_name_per_bench)
METHODS = [
    ("CNNDetect (CVPR'20)", "legacy", {
        "aigcdetectbench": "aide_scale_cnndetect_on_aigcdetectbench.csv",
        "cospybench": "cnndetect_on_cospy.csv",
        "dfbench": "cnndetect_on_dfbench.csv",
    }),
    ("FreqNet (AAAI'24)", "2024", {
        "aigcdetectbench": "aide_scale_freqnet_on_aigcdetectbench.csv",
        "cospybench": "freqnet_on_cospy.csv",
        "dfbench": "freqnet_on_dfbench.csv",
    }),
    ("UnivFD-CLIP (CVPR'23)", "2023", {
        "aigcdetectbench": "univfd_clip_on_aigcdetectbench.csv",
        "cospybench": "univfd_clip_on_cospy.csv",
        "dfbench": "univfd_clip_on_dfbench.csv",
    }),
    ("NPR (CVPR'24)", "2024", {
        "aigcdetectbench": "aide_scale_npr_on_aigcdetectbench.csv",
        "cospybench": "npr_on_cospy.csv",
        "dfbench": "npr_on_dfbench.csv",
    }),
    ("FatFormer (CVPR'24)", "2024", {
        "aigcdetectbench": "aide_scale_fatformer_on_aigcdetectbench.csv",
        "cospybench": "fatformer_on_cospy.csv",
        "dfbench": "fatformer_on_dfbench.csv",
    }),
    ("RINE (ECCV'24)", "2024", {
        "aigcdetectbench": "aide_scale_rine_on_aigcdetectbench.csv",
        "cospybench": "rine_on_cospy.csv",
        "dfbench": "rine_on_dfbench.csv",
    }),
    ("AIDE (ICLR'25)", "2025", {
        "aigcdetectbench": "aide_on_aigcdetectbench.csv",
        "cospybench": "aide_on_cospy.csv",
        "dfbench": "aide_on_dfbench.csv",
    }),
    ("C2P-CLIP (AAAI'25)", "2025", {
        "aigcdetectbench": "c2pclip_on_aigcdetectbench.csv",
        "cospybench": "c2pclip_on_cospybench.csv",
        "dfbench": "c2pclip_on_dfbench.csv",
    }),
    ("CO-SPY (CVPR'25)", "2025", {
        "aigcdetectbench": "cospy_on_aigcdetectbench.csv",
        "cospybench": "cospy_on_cospybench.csv",
        "dfbench": "cospy_on_dfbench.csv",
    }),
    ("SPAI (CVPR'25)", "2025", {
        "aigcdetectbench": "spai_on_aigcdetectbench.csv",
        "cospybench": "spai_on_cospybench.csv",
        "dfbench": "spai_on_dfbench.csv",
    }),
    ("SAFE (KDD'25)", "2025", {
        "aigcdetectbench": "safe_on_aigcdetectbench.csv",
        "cospybench": "safe_on_cospybench.csv",
        "dfbench": "safe_on_dfbench.csv",
    }),
    ("FSD (ICML'25)", "2025", {
        "aigcdetectbench": "fsd_on_aigcdetectbench.csv",
        "cospybench": "fsd_on_cospybench.csv",
        "dfbench": "fsd_on_dfbench.csv",
    }),
    # --- 2026 NEW ---
    ("OMAT-RN50 (NeurIPS'25)", "2026-new", {
        "aigcdetectbench": "omat_rn50_on_aigcdetectbench.csv",
        "cospybench": "omat_rn50_on_cospybench.csv",
        "dfbench": "omat_rn50_on_dfbench.csv",
        "hydrafake_id": "omat_rn50_on_hydrafake_id.csv",
    }),
    ("OMAT-CLIP (NeurIPS'25)", "2026-new", {
        "aigcdetectbench": "omat_clip_on_aigcdetectbench.csv",
        "cospybench": "omat_clip_on_cospybench.csv",
        "dfbench": "omat_clip_on_dfbench.csv",
        "hydrafake_id": "omat_clip_on_hydrafake_id.csv",
    }),
    ("DINOv3-Linear (ACM MM'26)", "2026-new", {
        "aigcdetectbench": "dinov3_linear_on_aigcdetectbench.csv",
        "cospybench": "dinov3_linear_on_cospybench.csv",
        "dfbench": "dinov3_linear_on_dfbench.csv",
        "hydrafake_id": "dinov3_linear_on_hydrafake_id.csv",
    }),
    ("OmniAID-DINO (ICML'26)", "2026-new", {
        "aigcdetectbench": "omniaid_dino_on_aigcdetectbench.csv",
        "cospybench": "omniaid_dino_on_cospybench.csv",
        "dfbench": "omniaid_dino_on_dfbench.csv",
        "hydrafake_id": "omniaid_dino_on_hydrafake_id.csv",
    }),
    ("Effort (ICML'25)", "2026-new", {
        "aigcdetectbench": "effort_on_aigcdetectbench.csv",
        "cospybench": "effort_on_cospybench.csv",
        "dfbench": "effort_on_dfbench.csv",
        "hydrafake_id": "effort_on_hydrafake_id.csv",
    }),
    # --- Ours ---
    ("MSAF (ours)", "ours", {
        "aigcdetectbench": "msaf_on_aigcdetectbench.csv",
        "cospybench": "msaf_on_cospy.csv",
        "dfbench": "msaf_on_dfbench.csv",
        "hydrafake_id": "msaf_on_hydrafake_id.csv",
    }),
]

# Source dirs for existing methods that live in main_results / h5_cospy / dfbench
ALT_SOURCES = [
    PROJ_ROOT / "experiments" / "cross_bench",
    PROJ_ROOT / "experiments" / "main_results",
    PROJ_ROOT / "experiments" / "h5_cospy",
    PROJ_ROOT / "experiments" / "dfbench",
]


def find_csv(name: str):
    for d in ALT_SOURCES:
        p = d / name
        if p.exists():
            return p
    return None


def read_overall(name: str):
    p = find_csv(name)
    if p is None:
        return None
    try:
        df = pd.read_csv(p)
        row = df[df["generator"] == "__all__"]
        if len(row) == 0:
            return None
        r = row.iloc[0]
        return {
            "auc": float(r.get("auc", float("nan"))),
            "acc": float(r.get("acc", float("nan"))),
            "f1": float(r.get("f1", float("nan"))),
            "ap": float(r.get("ap", float("nan"))),
            "ece_binary": float(r.get("ece_binary", float("nan"))),
            "brier": float(r.get("brier", float("nan"))),
            "n": int(r.get("n", 0)),
        }
    except Exception as e:
        print(f"[warn] failed to read {p}: {e}")
        return None


def main():
    benches = ["aigcdetectbench", "cospybench", "dfbench", "hydrafake_id"]
    table_auc = []
    table_full = []
    for method, tag, csvs in METHODS:
        row_auc = {"Method": method, "Source": tag}
        row_full = {"Method": method, "Source": tag}
        for b in benches:
            csv_name = csvs.get(b)
            if csv_name is None:
                row_auc[b] = None
                row_full[f"{b}_auc"] = None
                continue
            m = read_overall(csv_name)
            if m is None:
                row_auc[b] = None
                row_full[f"{b}_auc"] = None
                continue
            row_auc[b] = round(m["auc"], 4)
            row_full[f"{b}_auc"] = round(m["auc"], 4)
            row_full[f"{b}_acc"] = round(m["acc"], 4)
            row_full[f"{b}_f1"] = round(m["f1"], 4)
            row_full[f"{b}_ap"] = round(m["ap"], 4)
            row_full[f"{b}_ece"] = round(m["ece_binary"], 4)
            row_full[f"{b}_brier"] = round(m["brier"], 4)
        table_auc.append(row_auc)
        table_full.append(row_full)

    df_auc = pd.DataFrame(table_auc)
    df_full = pd.DataFrame(table_full)

    out_md = OUT_DIR / "baselines_2026_results.md"
    lines = []
    lines.append("# 2026-补强主表（含 NeurIPS'25 / ICML'26 / ACM MM'26 SOTA）\n")
    lines.append(f"自动生成于 `{Path(__file__).name}`。所有 AUC 取自 `{CB_DIR.relative_to(PROJ_ROOT)}/<method>_on_<bench>.csv` 的 `__all__` 行。\n")
    lines.append("\n## AUC 横向对比\n")
    # Pretty markdown
    lines.append("| Method | Source | AIGCDetectBench | CO-SPYBench | DFBench | HydraFake_id |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for r in table_auc:
        def fmt(v):
            return f"{v:.4f}" if v is not None else "—"
        lines.append(
            f"| {r['Method']} | {r['Source']} | {fmt(r['aigcdetectbench'])} "
            f"| {fmt(r['cospybench'])} | {fmt(r['dfbench'])} | {fmt(r['hydrafake_id'])} |"
        )
    out_md.write_text("\n".join(lines) + "\n")
    print(f"[summary] wrote {out_md}")
    df_full.to_csv(OUT_DIR / "baselines_2026_full.csv", index=False)
    print(f"[summary] wrote {OUT_DIR/'baselines_2026_full.csv'}")
    print()
    print(df_auc.to_string(index=False))


if __name__ == "__main__":
    main()
