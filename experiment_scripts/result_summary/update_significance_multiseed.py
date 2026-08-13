"""Append multi-seed RINE/FatFormer evidence to the significance report.

The base significance script focuses on paired comparisons for available
prediction files. This extension gathers seed-42/123/777 runs for MSAF,
RINE, and FatFormer, reports per-seed and mean/std AUC values, and optionally
compares seed-averaged logits. It strengthens the paper's stability discussion
by separating one-run gains from repeatable multi-seed behavior.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

ROOT = Path("/root/autodl-tmp/AIproject/msaf_fsc_project/experiments")


def load_pred(path: Path):
    if not path.exists():
        return None, None
    df = pd.read_csv(path)
    return df["logit"].to_numpy(), df["label"].to_numpy()


def overall_metrics(path: Path):
    if not path.exists():
        return None
    df = pd.read_csv(path)
    row = df[df["generator"] == "__all__"].iloc[0]
    return {
        "auc": float(row["auc"]),
        "acc": float(row["acc"]),
        "f1": float(row["f1"]),
        "ap": float(row["ap"]),
        "ece": float(row["ece_binary"]),
        "brier": float(row["brier"]),
    }


def paired_bootstrap(logits_a, logits_b, labels, n_boot=1000, seed=42):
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
    return diffs.mean(), min((diffs <= 0).mean(), (diffs >= 0).mean()) * 2


SEEDS = [42, 123, 777]


def build_paths(method: str, bench: str, suffix: str = "") -> dict[int, Path]:
    if method == "MSAF":
        base = ROOT / "main_results"
        tmpl = {
            "aigcdetectbench": "msaf{seed_suffix}_on_aigcdetectbench{suf}.csv",
            "co_spy":          "msaf{seed_suffix}_on_cospy{suf}.csv",
            "dfbench":         "msaf{seed_suffix}_on_dfbench{suf}.csv",
        }
        base_map = {"aigcdetectbench": ROOT / "main_results",
                    "co_spy": ROOT / "h5_cospy",
                    "dfbench": ROOT / "dfbench"}
        paths = {}
        for seed in SEEDS:
            sufseed = "" if seed == 42 else f"_seed{seed}"
            fname = tmpl[bench].format(seed_suffix=sufseed, suf=suffix)
            paths[seed] = base_map[bench] / fname
        return paths

    if method == "RINE":
        base_map = {"aigcdetectbench": ROOT / "cross_bench",
                    "co_spy": ROOT / "h5_cospy",
                    "dfbench": ROOT / "dfbench"}
        paths = {}
        for seed in SEEDS:
            if seed == 42:
                tmpl = {
                    "aigcdetectbench": f"aide_scale_rine_on_aigcdetectbench{suffix}.csv",
                    "co_spy":          f"rine_on_cospy{suffix}.csv",
                    "dfbench":         f"rine_on_dfbench{suffix}.csv",
                }
            else:
                tmpl = {
                    "aigcdetectbench": f"aide_scale_rine_seed{seed}_on_aigcdetectbench{suffix}.csv",
                    "co_spy":          f"rine_seed{seed}_on_cospy{suffix}.csv",
                    "dfbench":         f"rine_seed{seed}_on_dfbench{suffix}.csv",
                }
            paths[seed] = base_map[bench] / tmpl[bench]
        return paths

    if method == "FatFormer":
        base_map = {"aigcdetectbench": ROOT / "cross_bench",
                    "co_spy": ROOT / "h5_cospy",
                    "dfbench": ROOT / "dfbench"}
        paths = {}
        for seed in SEEDS:
            if seed == 42:
                tmpl = {
                    "aigcdetectbench": f"aide_scale_fatformer_on_aigcdetectbench{suffix}.csv",
                    "co_spy":          f"fatformer_on_cospy{suffix}.csv",
                    "dfbench":         f"fatformer_on_dfbench{suffix}.csv",
                }
            else:
                tmpl = {
                    "aigcdetectbench": f"aide_scale_fatformer_seed{seed}_on_aigcdetectbench{suffix}.csv",
                    "co_spy":          f"fatformer_seed{seed}_on_cospy{suffix}.csv",
                    "dfbench":         f"fatformer_seed{seed}_on_dfbench{suffix}.csv",
                }
            paths[seed] = base_map[bench] / tmpl[bench]
        return paths
    raise ValueError(method)


BENCH_TITLES = {"aigcdetectbench": "AIGCDetectBench",
                "co_spy": "CO-SPYBench",
                "dfbench": "DFBench"}

out = []
out.append("# Multi-seed significance (fair mean-to-mean comparison)\n\n")
out.append("Generated as a follow-up to the reviewer concern that single-seed best-result tables "
           "may exaggerate the gap. For each of MSAF / RINE / FatFormer we retrained on "
           "seeds {42, 123, 777} and report per-seed AUC, mean ± std, and ensemble (seed-averaged "
           "logits) paired bootstrap.\n\n")

for bench in ["aigcdetectbench", "co_spy", "dfbench"]:
    out.append(f"## {BENCH_TITLES[bench]}\n\n")
    out.append("### Per-seed AUC\n\n")
    out.append("| Method | seed 42 | seed 123 | seed 777 | Mean ± Std | Min | Max |\n")
    out.append("|---|---|---|---|---|---|---|\n")
    seed_aucs = {}
    for method in ["MSAF", "RINE", "FatFormer"]:
        paths = build_paths(method, bench)
        aucs = []
        cells = []
        for seed in SEEDS:
            m = overall_metrics(paths[seed])
            if m is None:
                cells.append("-")
            else:
                cells.append(f"{m['auc']:.4f}")
                aucs.append(m['auc'])
        if aucs:
            arr = np.array(aucs)
            mean_cell = f"{arr.mean():.4f} ± {arr.std():.4f}"
            min_cell = f"{arr.min():.4f}"
            max_cell = f"{arr.max():.4f}"
        else:
            mean_cell = min_cell = max_cell = "-"
        seed_aucs[method] = aucs
        out.append(f"| {method} | " + " | ".join(cells) + f" | {mean_cell} | {min_cell} | {max_cell} |\n")

    out.append("\n### Ensemble (seed-averaged logits) paired bootstrap vs MSAF ensemble\n\n")
    # Ensemble logits = mean of logits across available seeds
    pred_paths = {m: build_paths(m, bench, suffix="_predictions") for m in ["MSAF", "RINE", "FatFormer"]}

    def ensemble_logits(paths):
        all_logits = []
        labels = None
        for seed, p in paths.items():
            if p.exists():
                lg, lb = load_pred(p)
                if lg is None:
                    continue
                if labels is None:
                    labels = lb
                if len(lb) != len(labels):
                    continue
                all_logits.append(lg)
        if not all_logits:
            return None, None
        return np.mean(np.stack(all_logits), axis=0), labels

    our_logits, labels = ensemble_logits(pred_paths["MSAF"])
    if our_logits is None:
        out.append("_MSAF ensemble predictions missing_\n\n")
        continue
    our_auc = roc_auc_score(labels, our_logits)
    out.append(f"MSAF ensemble AUC = **{our_auc:.4f}** (across {len(pred_paths['MSAF'])} seeds)\n\n")
    out.append("| Method | Ensemble AUC | Δ (ours − method) | p-value |\n")
    out.append("|---|---|---|---|\n")
    for method in ["RINE", "FatFormer"]:
        other_logits, other_labels = ensemble_logits(pred_paths[method])
        if other_logits is None or len(other_labels) != len(labels):
            out.append(f"| {method} | - | predictions missing | - |\n")
            continue
        other_auc = roc_auc_score(labels, other_logits)
        diff, p = paired_bootstrap(our_logits, other_logits, labels)
        significance = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "ns"
        out.append(f"| {method} | {other_auc:.4f} | {diff:+.4f} | {p:.4f} {significance} |\n")
    out.append("\n")

text = "".join(out)
out_path = ROOT / "summary" / "multiseed_significance.md"
out_path.write_text(text)
print(f"Wrote {out_path}")
print("---")
print(text)
