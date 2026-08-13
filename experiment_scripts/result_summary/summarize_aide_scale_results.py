"""Collect AIDE-scale fair-comparison results into paper summary tables.

The script reads the CSV files produced by main-result, cross-benchmark, and
ablation evaluations, then writes Markdown tables for the primary comparison,
CO-SPY/DFBench transfer checks, and variant analysis. It is a reporting layer:
it assumes predictions and metrics already exist and focuses on presenting them
consistently for manuscript drafting.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd


ROOT = Path("/root/autodl-tmp/AIproject/msaf_fsc_project")
OUT = ROOT / "experiments" / "summary"
OUT.mkdir(parents=True, exist_ok=True)


def fmt(v):
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return str(v)


def load_csv(path: Path | None) -> pd.DataFrame | None:
    if path is None or not path.exists():
        return None
    return pd.read_csv(path)


def extract_overall(df: pd.DataFrame | None) -> dict:
    if df is None:
        return {}
    row = df[df["generator"] == "__all__"]
    if row.empty:
        return {}
    r = row.iloc[0]
    return {k: r[k] for k in ["auc", "acc", "f1", "ap", "ece_binary", "brier"] if k in r}


def first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


def main() -> None:
    # ====== 1. 主表:所有方法在 AIGCDetectBench 上的 overall 对比 ======
    table_paths = {
        "CNNDetect (CVPR'20)": ROOT / "experiments" / "cross_bench" / "aide_scale_cnndetect_on_aigcdetectbench.csv",
        "FreqNet (AAAI'24)": ROOT / "experiments" / "cross_bench" / "aide_scale_freqnet_on_aigcdetectbench.csv",
        "UnivFD-style (CVPR'23)": ROOT / "experiments" / "cross_bench" / "aide_scale_univfd_on_aigcdetectbench.csv",
        "NPR (CVPR'24)": ROOT / "experiments" / "cross_bench" / "aide_scale_npr_on_aigcdetectbench.csv",
        "NaiveResNet50": ROOT / "experiments" / "cross_bench" / "aide_scale_naive_resnet50_on_aigcdetectbench.csv",
        "BaselineDetector (sem+local)": ROOT / "experiments" / "cross_bench" / "aide_scale_baseline_on_aigcdetectbench.csv",
        "MSAF no-spectral": ROOT / "experiments" / "cross_bench" / "aide_scale_no_spectral_on_aigcdetectbench.csv",
        "MSAF no-adaptive-fusion": ROOT / "experiments" / "cross_bench" / "aide_scale_no_adaptive_on_aigcdetectbench.csv",
        "AIDE E0 (ICLR'25)": ROOT / "experiments" / "main_results" / "aide_on_aigcdetectbench.csv",
        "MSAF full (ours)": ROOT / "experiments" / "main_results" / "msaf_on_aigcdetectbench.csv",
        "MSAF-MAE frozen": ROOT / "experiments" / "main_results" / "msaf_mae_frozen_on_aigcdetectbench.csv",
        "MSAF (ours)": ROOT / "experiments" / "main_results" / "msaf_on_aigcdetectbench.csv",
    }
    rows = []
    for name, p in table_paths.items():
        df = load_csv(p)
        over = extract_overall(df)
        rec = {"method": name, **over}
        rec["exists"] = "yes" if df is not None else "no"
        rows.append(rec)

    md = ["# AIDE-scale 公平对比主表\n\n",
          "所有方法都在 aide_train (60k, 6 generators × 2 classes × 5000) 上训练,",
          "在 AIGCDetectBench test set(~11.4 万样本,13 generators)上评测。\n\n",
          "> 论文主线说明：MSAF 是最终 headline 模型；MSAF full 仅用于框架验证与 ablation 分析。\n\n"]
    md.append("| Method | AUC | ACC | F1 | AP | ECE | Brier |\n")
    md.append("|---|---|---|---|---|---|---|\n")
    for r in rows:
        md.append(f"| {r['method']} | {fmt(r.get('auc', ''))} | {fmt(r.get('acc', ''))} | {fmt(r.get('f1', ''))} | "
                  f"{fmt(r.get('ap', ''))} | {fmt(r.get('ece_binary', ''))} | {fmt(r.get('brier', ''))} |\n")

    # ====== 2. Per-generator 对比(AIDE vs MSAF full, framework behavior only) ======
    md.append("\n## Framework behavior analysis: AIDE vs MSAF full per-generator AUC\n\n")
    aide = load_csv(ROOT / "experiments" / "main_results" / "aide_on_aigcdetectbench.csv")
    msaf = load_csv(ROOT / "experiments" / "main_results" / "msaf_on_aigcdetectbench.csv")
    if aide is not None and msaf is not None:
        a = aide.set_index("generator")["auc"]
        m = msaf.set_index("generator")["auc"]
        gens = sorted(set(a.index) & set(m.index) - {"__all__"})
        md.append("| Generator | AIDE AUC | MSAF AUC | Δ |\n|---|---|---|---|\n")
        for g in gens:
            delta = float(m[g]) - float(a[g])
            tag = "🟢" if delta > 0.02 else ("🔴" if delta < -0.02 else "≈")
            md.append(f"| {g} | {fmt(a[g])} | {fmt(m[g])} | {delta:+.4f} {tag} |\n")

    # ====== 3. Ablation(aide_val 1000 张的 best metrics) ======
    md.append("\n## Ablation(on-domain val = adm 1000)\n\n")
    ab_paths = {
        "MSAF full": ROOT / "experiments" / "main_results" / "msaf_full_aide_scale" / "best_metrics.csv",
        "- no spectral": ROOT / "experiments" / "ablation" / "aide_scale_no_spectral" / "best_metrics.csv",
        "- no adaptive fusion": ROOT / "experiments" / "ablation" / "aide_scale_no_adaptive" / "best_metrics.csv",
        "- no spectral & no fusion (baseline_detector)": ROOT / "experiments" / "ablation" / "aide_scale_baseline" / "best_metrics.csv",
        "NaiveResNet50 only": ROOT / "experiments" / "baseline" / "aide_scale_naive_resnet50" / "best_metrics.csv",
    }
    md.append("| Variant | AUC | ACC | F1 | AP | ECE | Brier |\n|---|---|---|---|---|---|---|\n")
    for name, p in ab_paths.items():
        df = load_csv(p)
        if df is None or df.empty:
            md.append(f"| {name} | – | – | – | – | – | – |\n")
            continue
        r = df.iloc[0]
        md.append(f"| {name} | {fmt(r.get('auc', ''))} | {fmt(r.get('acc', ''))} | {fmt(r.get('f1', ''))} | "
                  f"{fmt(r.get('ap', ''))} | {fmt(r.get('ece_binary', ''))} | {fmt(r.get('brier', ''))} |\n")

    # ====== 4. Few-shot calibration ======
    for tag, p in [
        ("AIDE", "fewshot_aide_aigcdetectbench_q2.md"),
        ("MSAF", "fewshot_msaf_aigcdetectbench_q2.md"),
        ("MSAF", "fewshot_msaf_aigcdetectbench_q2.md"),
    ]:
        fp = ROOT / "experiments" / "calibration" / p
        if not fp.exists():
            legacy = {
                "fewshot_aide_aigcdetectbench_q2.md": "fewshot_aide_aigcdetectbench.md",
                "fewshot_msaf_aigcdetectbench_q2.md": "fewshot_msaf_aigcdetectbench.md",
                "fewshot_msaf_aigcdetectbench_q2.md": "fewshot_msaf_aigcdetectbench.md",
            }
            fp = ROOT / "experiments" / "calibration" / legacy.get(p, p)
        if fp.exists():
            md.append(f"\n## Few-shot calibration({tag})\n\n")
            md.append(fp.read_text(encoding="utf-8"))

    # ====== 5. Robustness ======
    rb = load_csv(
        first_existing(
            ROOT / "experiments" / "robustness" / "q2_robustness.csv",
            ROOT / "experiments" / "robustness" / "aide_msaf_robustness.csv",
        )
    )
    if rb is not None:
        md.append("\n## Robustness (AIGCDetectBench subset, 100/class)\n\n")
        md.append("| Model | Perturbation | AUC | ACC | F1 | AP | ECE |\n|---|---|---|---|---|---|---|\n")
        for _, r in rb.iterrows():
            md.append(f"| {r['model']} | {r['perturbation']} | {fmt(r['auc'])} | {fmt(r['acc'])} | "
                      f"{fmt(r['f1'])} | {fmt(r['ap'])} | {fmt(r.get('ece_binary', ''))} |\n")

    # ====== 6. H5 CO-SPYBench ======
    md.append("\n## H5: CO-SPYBench real-world generators\n\n")
    md.append("AI 图来自 CO-SPYBench (FLUX.1-schnell/SD-v1.5/SD-2.1, 5000 each),真实图从 AIGCDetectBench 真实池配对。\n\n")
    md.append("| Method | Generator | AUC | ACC | F1 | AP |\n|---|---|---|---|---|---|\n")
    for name, fn in [("AIDE E0 (ICLR'25)", "aide_on_cospy.csv"),
                      ("MSAF full (ours)", "msaf_on_cospy.csv"),
                      ("NaiveResNet50", "naive_resnet50_on_cospy.csv"),
                      ("CNNDetect (CVPR'20)", "cnndetect_on_cospy.csv"),
                      ("FreqNet (AAAI'24)", "freqnet_on_cospy.csv"),
                      ("UnivFD-style (CVPR'23)", "univfd_on_cospy.csv"),
                      ("NPR (CVPR'24)", "npr_on_cospy.csv")]:
        df = load_csv(ROOT / "experiments" / "h5_cospy" / fn)
        if df is None:
            md.append(f"| {name} | – | – | – | – | – |\n")
            continue
        for _, r in df.iterrows():
            md.append(f"| {name} | {r['generator']} | {fmt(r['auc'])} | {fmt(r['acc'])} | "
                      f"{fmt(r['f1'])} | {fmt(r['ap'])} |\n")

    # ====== 7. DFBench(ACM MM 2025, 现代 2024-2025 生成器) ======
    md.append("\n## DFBench: modern 2024-2025 generators(3rd cross-dataset)\n\n")
    md.append("AI 图来自 DFBench (sd3_5_large / ali_flux_schnell / Kolors, 5000 each),真实图来自 koniq10k/kadid10k/Flick8k 池子。\n\n")
    md.append("| Method | Generator | AUC | ACC | F1 | AP |\n|---|---|---|---|---|---|\n")
    for name, fn in [("AIDE E0 (ICLR'25)", "aide_on_dfbench.csv"),
                      ("MSAF full (ours)", "msaf_on_dfbench.csv"),
                      ("NaiveResNet50", "naive_resnet50_on_dfbench.csv"),
                      ("CNNDetect (CVPR'20)", "cnndetect_on_dfbench.csv"),
                      ("FreqNet (AAAI'24)", "freqnet_on_dfbench.csv"),
                      ("UnivFD-style (CVPR'23)", "univfd_on_dfbench.csv"),
                      ("NPR (CVPR'24)", "npr_on_dfbench.csv"),
                      ("FatFormer (CVPR'24)", "fatformer_on_dfbench.csv"),
                      ("RINE (ECCV'24)", "rine_on_dfbench.csv"),
                      ("MSAF-MAE frozen", "msaf_mae_frozen_on_dfbench.csv"),
                      ("MSAF (ours)", "msaf_on_dfbench.csv")]:
        df = load_csv(ROOT / "experiments" / "dfbench" / fn)
        if df is None:
            md.append(f"| {name} | – | – | – | – | – |\n")
            continue
        for _, r in df.iterrows():
            md.append(f"| {name} | {r['generator']} | {fmt(r['auc'])} | {fmt(r['acc'])} | "
                      f"{fmt(r['f1'])} | {fmt(r['ap'])} |\n")

    # ====== 8. 三 benchmark 综合排名(overall AUC __all__ 平均) ======
    md.append("\n## 三 Benchmark 综合排名\n\n")
    bench_dirs = {
        "AIGCDetectBench": ROOT / "experiments" / "cross_bench",
        "CO-SPYBench": ROOT / "experiments" / "h5_cospy",
        "DFBench": ROOT / "experiments" / "dfbench",
    }
    method_overall = {}
    for method, base_fn in [
        ("AIDE (ICLR'25)", {"AIGCDetectBench": ROOT / "experiments" / "main_results" / "aide_on_aigcdetectbench.csv",
                            "CO-SPYBench": ROOT / "experiments" / "h5_cospy" / "aide_on_cospy.csv",
                            "DFBench": ROOT / "experiments" / "dfbench" / "aide_on_dfbench.csv"}),
        ("MSAF (ours)", {"AIGCDetectBench": ROOT / "experiments" / "main_results" / "msaf_on_aigcdetectbench.csv",
                         "CO-SPYBench": ROOT / "experiments" / "h5_cospy" / "msaf_on_cospy.csv",
                         "DFBench": ROOT / "experiments" / "dfbench" / "msaf_on_dfbench.csv"}),
        ("MSAF-MAE frozen", {"AIGCDetectBench": ROOT / "experiments" / "main_results" / "msaf_mae_frozen_on_aigcdetectbench.csv",
                         "CO-SPYBench": ROOT / "experiments" / "h5_cospy" / "msaf_mae_frozen_on_cospy.csv",
                         "DFBench": ROOT / "experiments" / "dfbench" / "msaf_mae_frozen_on_dfbench.csv"}),
        ("MSAF (ours)", {"AIGCDetectBench": ROOT / "experiments" / "main_results" / "msaf_on_aigcdetectbench.csv",
                         "CO-SPYBench": ROOT / "experiments" / "h5_cospy" / "msaf_on_cospy.csv",
                         "DFBench": ROOT / "experiments" / "dfbench" / "msaf_on_dfbench.csv"}),
        ("CNNDetect (CVPR'20)", {"AIGCDetectBench": bench_dirs["AIGCDetectBench"] / "aide_scale_cnndetect_on_aigcdetectbench.csv",
                                   "CO-SPYBench": bench_dirs["CO-SPYBench"] / "cnndetect_on_cospy.csv",
                                   "DFBench": bench_dirs["DFBench"] / "cnndetect_on_dfbench.csv"}),
        ("UnivFD (CVPR'23)", {"AIGCDetectBench": bench_dirs["AIGCDetectBench"] / "aide_scale_univfd_on_aigcdetectbench.csv",
                                "CO-SPYBench": bench_dirs["CO-SPYBench"] / "univfd_on_cospy.csv",
                                "DFBench": bench_dirs["DFBench"] / "univfd_on_dfbench.csv"}),
        ("NPR (CVPR'24)", {"AIGCDetectBench": bench_dirs["AIGCDetectBench"] / "aide_scale_npr_on_aigcdetectbench.csv",
                              "CO-SPYBench": bench_dirs["CO-SPYBench"] / "npr_on_cospy.csv",
                              "DFBench": bench_dirs["DFBench"] / "npr_on_dfbench.csv"}),
        ("FreqNet (AAAI'24)", {"AIGCDetectBench": bench_dirs["AIGCDetectBench"] / "aide_scale_freqnet_on_aigcdetectbench.csv",
                                 "CO-SPYBench": bench_dirs["CO-SPYBench"] / "freqnet_on_cospy.csv",
                                 "DFBench": bench_dirs["DFBench"] / "freqnet_on_dfbench.csv"}),
        ("FatFormer (CVPR'24)", {"AIGCDetectBench": bench_dirs["AIGCDetectBench"] / "aide_scale_fatformer_on_aigcdetectbench.csv",
                                   "CO-SPYBench": bench_dirs["CO-SPYBench"] / "fatformer_on_cospy.csv",
                                   "DFBench": bench_dirs["DFBench"] / "fatformer_on_dfbench.csv"}),
        ("RINE (ECCV'24)", {"AIGCDetectBench": bench_dirs["AIGCDetectBench"] / "aide_scale_rine_on_aigcdetectbench.csv",
                              "CO-SPYBench": bench_dirs["CO-SPYBench"] / "rine_on_cospy.csv",
                              "DFBench": bench_dirs["DFBench"] / "rine_on_dfbench.csv"}),
        ("NaiveResNet50", {"AIGCDetectBench": bench_dirs["AIGCDetectBench"] / "aide_scale_naive_resnet50_on_aigcdetectbench.csv",
                             "CO-SPYBench": bench_dirs["CO-SPYBench"] / "naive_resnet50_on_cospy.csv",
                             "DFBench": bench_dirs["DFBench"] / "naive_resnet50_on_dfbench.csv"}),
    ]:
        over = {}
        for bench, pth in base_fn.items():
            df = load_csv(pth)
            if df is not None:
                row = df[df["generator"] == "__all__"]
                if not row.empty:
                    over[bench] = float(row.iloc[0]["auc"])
        method_overall[method] = over

    md.append("| Method | AIGCDetectBench AUC | CO-SPYBench AUC | DFBench AUC | Mean AUC |\n|---|---|---|---|---|\n")
    for method, over in method_overall.items():
        vals = [over.get(b, float("nan")) for b in ["AIGCDetectBench", "CO-SPYBench", "DFBench"]]
        import math
        mean_auc = sum(v for v in vals if not math.isnan(v)) / max(sum(1 for v in vals if not math.isnan(v)), 1)
        md.append(f"| {method} | {fmt(vals[0])} | {fmt(vals[1])} | {fmt(vals[2])} | {fmt(mean_auc)} |\n")

    out_path = OUT / "main_table.md"
    out_path.write_text("".join(md), encoding="utf-8")
    print(f"Wrote summary to {out_path}")
    print("".join(md[:50]))


if __name__ == "__main__":
    main()
