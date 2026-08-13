"""Build compact publication-ready tables from the full experiment outputs.

This script collects the key CSV/Markdown artifacts produced by the main
pipeline and writes a shorter summary aimed at a stronger journal submission.
It keeps the final MSAF results, selected baselines, calibration
summaries, robustness entries, and significance snippets in one curated file so
the paper tables can be checked without rereading every raw experiment output.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path("/root/autodl-tmp/AIproject/msaf_fsc_project")
EXP = ROOT / "experiments"
SUMMARY = EXP / "summary"


def load_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)


def overall_row(path: Path) -> pd.Series:
    df = load_csv(path)
    return df[df["generator"] == "__all__"].iloc[0]


def extract_md_table(md_path: Path, title: str) -> list[str]:
    text = md_path.read_text(encoding="utf-8")
    start = text.find(title)
    if start == -1:
        return []
    lines = text[start:].splitlines()
    out: list[str] = []
    in_table = False
    for line in lines[1:]:
        if line.startswith("|"):
            out.append(line)
            in_table = True
        elif in_table and line.strip():
            break
    return out


def format_table(lines: list[str]) -> str:
    return "\n".join(lines) + "\n" if lines else "_missing_\n"


def extract_multiseed_mean_std(sig_md: Path, section_title: str) -> str:
    text = sig_md.read_text(encoding="utf-8") if sig_md.exists() else ""
    start = text.find(section_title)
    if start == -1:
        return "-"
    lines = text[start:].splitlines()
    for line in lines:
        if line.startswith("| **Mean ± Std** |"):
            cells = [c.strip() for c in line.strip("|").split("|")]
            return cells[1] if len(cells) > 1 else "-"
    return "-"


def main() -> None:
    SUMMARY.mkdir(parents=True, exist_ok=True)

    aigc_methods = {
        "CNNDetect (CVPR'20)": EXP / "cross_bench" / "aide_scale_cnndetect_on_aigcdetectbench.csv",
        "AIDE E0 (ICLR'25)": EXP / "main_results" / "aide_on_aigcdetectbench.csv",
        "UnivFD-CLIP": EXP / "main_results" / "univfd_clip_on_aigcdetectbench.csv",
        "RINE (ECCV'24)": EXP / "cross_bench" / "aide_scale_rine_on_aigcdetectbench.csv",
        "MSAF (ours)": EXP / "main_results" / "msaf_on_aigcdetectbench.csv",
    }

    sig_md = SUMMARY / "significance.md"
    stability_aigc = extract_multiseed_mean_std(sig_md, "## Multi-seed MSAF (AIGCDetectBench)")

    lines = [
        "# 二区版实验主表草案\n\n",
        "> 自动生成于二区流水线；仅保留当前投稿主线使用的结果。\n",
        "> 主线说明：MSAF full 仅作为框架验证/ablation anchor，MSAF 作为最终主结果模型。\n",
        f"> 日期：{pd.Timestamp.utcnow().strftime('%Y-%m-%d %H:%M UTC')}\n\n",
        "## 表 1 主对比实验（AIGCDetectBench）\n\n",
        f"> MSAF multi-seed AUC stability: {stability_aigc}\n\n",
        "| Method | AUC | ACC | F1 | AP | ECE | Brier |\n",
        "| --- | --- | --- | --- | --- | --- | --- |\n",
    ]
    for name, path in aigc_methods.items():
        row = overall_row(path)
        lines.append(
            f"| {name} | {row['auc']:.4f} | {row['acc']:.4f} | {row['f1']:.4f} | "
            f"{row['ap']:.4f} | {row['ece_binary']:.4f} | {row['brier']:.4f} |\n"
        )

    lines.append("\n## 表 1b 框架验证（非 headline）\n\n")
    msaf_full = overall_row(EXP / "main_results" / "msaf_on_aigcdetectbench.csv")
    lines.append("| Variant | AUC | ACC | F1 | AP | ECE | Brier | Role |\n")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- |\n")
    lines.append(
        f"| MSAF full (ours) | {msaf_full['auc']:.4f} | {msaf_full['acc']:.4f} | {msaf_full['f1']:.4f} | "
        f"{msaf_full['ap']:.4f} | {msaf_full['ece_binary']:.4f} | {msaf_full['brier']:.4f} | framework validation / ablation anchor |\n"
    )

    lines.append("\n## 表 2 显著性与稳定性\n\n")
    for section in [
        "## AIGCDetectBench",
        "## CO-SPYBench",
        "## DFBench",
        "## Multi-seed MSAF (AIGCDetectBench)",
        "## Multi-seed MSAF (CO-SPYBench)",
        "## Multi-seed MSAF (DFBench)",
    ]:
        lines.append(section + "\n\n")
        lines.append(format_table(extract_md_table(sig_md, section)))
        lines.append("\n")

    lines.append("## 表 3 标准 Few-shot（AIGCDetectBench）\n\n")
    fewshot_md = first_existing(
        SUMMARY / "fewshot_compare_aigcdetectbench_q2.md",
        SUMMARY / "fewshot_compare_aigcdetectbench.md",
    )
    if fewshot_md is not None:
        for section in [
            "## Overall AUC (__all__)",
            "## Overall ECE-binary (__all__)",
            "## Overall Brier (__all__)",
        ]:
            lines.append(section + "\n\n")
            lines.append(format_table(extract_md_table(fewshot_md, section)))
            lines.append("\n")
    else:
        lines.append("_few-shot summary missing_\n\n")

    lines.append("## 表 4 鲁棒性（AIGCDetectBench subset）\n\n")
    rb_path = first_existing(
        EXP / "robustness" / "q2_robustness.csv",
        EXP / "robustness" / "aide_msaf_robustness.csv",
    )
    if rb_path is not None:
        rb = load_csv(rb_path)
        keep = rb[rb["model"].isin(["AIDE", "MSAF", "MSAF full", "MSAF", "UnivFD-CLIP", "RINE"])]
        lines.append("| Model | Perturbation | AUC | ACC | F1 | AP | ECE |\n")
        lines.append("| --- | --- | --- | --- | --- | --- | --- |\n")
        for _, row in keep.iterrows():
            lines.append(
                f"| {row['model']} | {row['perturbation']} | {row['auc']:.4f} | {row['acc']:.4f} | "
                f"{row['f1']:.4f} | {row['ap']:.4f} | {row['ece_binary']:.4f} |\n"
            )
    else:
        lines.append("_robustness summary missing_\n")

    out = SUMMARY / "q2_ready_experiment_tables.md"
    out.write_text("".join(lines), encoding="utf-8")
    print(f"Wrote {out}")


def first_existing(*paths: Path) -> Path | None:
    for path in paths:
        if path.exists():
            return path
    return None


if __name__ == "__main__":
    main()
