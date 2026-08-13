"""Summarize individual experiment folders into one Markdown result table.

The script scans a logs directory, reads each run's validation and test metric
CSVs when present, and writes a consolidated Markdown table. It is useful after
many baseline or ablation jobs have finished because it provides a quick
overview of which checkpoints succeeded and which metrics are available before
the final paper tables are manually selected.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METRIC_ORDER = ["auc", "acc", "f1", "ap", "ece", "ece_binary", "brier"]
SPLIT_FILES = [("val", "best_metrics.csv"), ("test", "eval_metrics.csv")]


def _read_csv(path: Path) -> dict[str, float] | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if df.empty:
        return None
    return df.iloc[0].to_dict()


def collect(logs_root: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for exp_dir in sorted(p for p in logs_root.iterdir() if p.is_dir()):
        for split, filename in SPLIT_FILES:
            metrics = _read_csv(exp_dir / filename)
            if metrics is None:
                continue
            row: dict[str, object] = {"experiment": exp_dir.name, "split": split}
            for key in METRIC_ORDER:
                value = metrics.get(key)
                if value is None:
                    row[key] = None
                else:
                    row[key] = float(value)
            rows.append(row)
    return pd.DataFrame(rows, columns=["experiment", "split"] + METRIC_ORDER)


def render_markdown(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no results found_\n"
    header = "| " + " | ".join(df.columns) + " |\n"
    sep = "| " + " | ".join("---" for _ in df.columns) + " |\n"
    body_lines = []
    for _, row in df.iterrows():
        cells = []
        for col in df.columns:
            v = row[col]
            if isinstance(v, float):
                cells.append(f"{v:.4f}")
            elif v is None:
                cells.append("-")
            else:
                cells.append(str(v))
        body_lines.append("| " + " | ".join(cells) + " |")
    return header + sep + "\n".join(body_lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--logs-root", type=str, default="/root/autodl-tmp/AIproject/logs")
    parser.add_argument(
        "--output",
        type=str,
        default="/root/autodl-tmp/AIproject/msaf_fsc_project/experiments/results_summary.md",
    )
    args = parser.parse_args()

    logs_root = Path(args.logs_root)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    df = collect(logs_root)
    text = (
        "# Results Summary\n\n"
        f"Source logs root: `{logs_root}`  \n"
        f"Rows: {len(df)}\n\n"
    )
    text += render_markdown(df)
    output_path.write_text(text, encoding="utf-8")
    print(f"Wrote {len(df)} rows to {output_path}")


if __name__ == "__main__":
    main()
