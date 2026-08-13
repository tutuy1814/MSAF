"""Compare true three-branch FSC with single-logit calibration.

The script loads a trained MSAF checkpoint, collects semantic/local/spectral
embeddings plus fused logits, samples K-shot support/query splits, and evaluates
two calibration strategies: simple temperature-bias on the fused logit and the
paper's prototype-based FewShotCalibrator over all three branches. It directly
tests whether FSC benefits from branch embeddings rather than only from scalar
logit recalibration.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.calibration.fewshot_calibrator import FewShotCalibrator
from src.calibration.temperature_bias import TemperatureBiasCalibrator
from src.datasets.hf_parquet_dataset import HFParquetImageDataset
from src.models.detector import MSAFFSCDetector
from src.utils.config import load_config
from src.utils.metrics import compute_metrics


def load_model(ckpt_path: str, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(ckpt_path, map_location=device)
    mcfg = ckpt["config"]["model"]
    model = MSAFFSCDetector(
        semantic_backbone=mcfg["semantic_backbone"],
        branch_dim=mcfg["branch_dim"],
        local_dim=mcfg.get("local_dim", mcfg["branch_dim"]),
        spectral_dim=mcfg.get("spectral_dim", mcfg["branch_dim"]),
        patch_sizes=mcfg["multi_scale_patch_sizes"],
        topk_rich=mcfg["topk_rich"], topk_poor=mcfg["topk_poor"],
        spectral_scales=mcfg.get("spectral_scales", [224, 320, 448]),
        quality_hidden_dim=mcfg.get("quality_hidden_dim", 64),
        use_spectral=mcfg.get("use_spectral", True),
        semantic_pretrained=False,
        use_adaptive_fusion=mcfg.get("use_adaptive_fusion", True),
    )
    model.load_state_dict(ckpt["model"])
    return model.to(device).eval()


@torch.no_grad()
def collect(model, loader, device):
    sem, loc, spec, logits, labels = [], [], [], [], []
    for batch in tqdm(loader, desc="collect", leave=False):
        images = batch["image"].to(device)
        out = model(images)
        sem.append(out["semantic_embedding"].cpu())
        loc.append(out["local_embedding"].cpu())
        spec.append(out["spectral_embedding"].cpu())
        logits.append(out["logit"].squeeze(1).cpu().numpy())
        labels.append(batch["label"].numpy())
    return {
        "semantic": torch.cat(sem, 0),
        "local": torch.cat(loc, 0),
        "spectral": torch.cat(spec, 0),
        "logit": np.concatenate(logits),
        "label": np.concatenate(labels).astype(np.int64),
    }


def sample_balanced(labels: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    pos_idx = np.where(labels == 1)[0]
    neg_idx = np.where(labels == 0)[0]
    half = k // 2
    sp = rng.choice(pos_idx, size=min(half, len(pos_idx)), replace=False)
    sn = rng.choice(neg_idx, size=min(half, len(neg_idx)), replace=False)
    return np.concatenate([sp, sn])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--ks", nargs="*", type=int, default=[16, 32, 64])
    parser.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = parser.parse_args()

    cfg = load_config(args.config)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model(cfg["model"]["checkpoint"], device)

    data_cfg = cfg["data"]
    test_ds = HFParquetImageDataset(
        root=data_cfg.get("hf_root"), split="test",
        image_size=data_cfg["image_size"],
        split_expr=data_cfg["hf_splits"].get("test"),
        shuffle_seed=data_cfg.get("hf_shuffle_seed"),
        start=data_cfg.get("hf_slice", {}).get("test", {}).get("start", 0),
        count=data_cfg.get("hf_slice", {}).get("test", {}).get("count"),
    )
    loader = DataLoader(test_ds, batch_size=32, shuffle=False, num_workers=4, pin_memory=True)
    data = collect(model, loader, device)

    all_idx = np.arange(len(data["label"]))
    rows = []
    for k in args.ks:
        for seed in args.seeds:
            rng = np.random.default_rng(seed)
            support_idx = sample_balanced(data["label"], k, rng)
            query_idx = np.setdiff1d(all_idx, support_idx, assume_unique=False)

            # -- (a) TemperatureBiasCalibrator (single logit) --
            tcal = TemperatureBiasCalibrator()
            tcal.fit(torch.as_tensor(data["logit"][support_idx], dtype=torch.float32),
                     torch.as_tensor(data["label"][support_idx], dtype=torch.long))
            calibrated_t = tcal.apply(data["logit"][query_idx].astype(np.float32))
            m_t = compute_metrics(calibrated_t, data["label"][query_idx]).__dict__
            m_t.update(k=k, seed=seed, method="temp_bias")
            rows.append(m_t)

            # -- (b) FewShotCalibrator (three-branch prototype) --
            try:
                fcal = FewShotCalibrator(num_branches=3, init_temperature=1.0).to(device)
                fcal.fit(
                    support_embeddings={
                        "semantic": data["semantic"][support_idx].to(device),
                        "local": data["local"][support_idx].to(device),
                        "spectral": data["spectral"][support_idx].to(device),
                    },
                    support_labels=torch.as_tensor(data["label"][support_idx], device=device, dtype=torch.long),
                )
                with torch.no_grad():
                    q_logit = fcal.predict({
                        "semantic": data["semantic"][query_idx].to(device),
                        "local": data["local"][query_idx].to(device),
                        "spectral": data["spectral"][query_idx].to(device),
                    }).squeeze(1).cpu().numpy()
                m_f = compute_metrics(q_logit, data["label"][query_idx]).__dict__
                m_f.update(k=k, seed=seed, method="3branch_proto")
                rows.append(m_f)
            except Exception as e:
                print(f"3branch failed at k={k} seed={seed}: {e}")

    df = pd.DataFrame(rows)
    agg = df.groupby(["k", "method"]).agg(
        auc=("auc", "mean"), acc=("acc", "mean"),
        f1=("f1", "mean"), ap=("ap", "mean"),
        ece_binary=("ece_binary", "mean"),
        brier=("brier", "mean"),
    ).reset_index()

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    def df_to_md(d: pd.DataFrame) -> str:
        cols = list(d.columns)
        lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join("---" for _ in cols) + " |"]
        for _, r in d.iterrows():
            cells = []
            for c in cols:
                v = r[c]
                if isinstance(v, float):
                    cells.append("nan" if np.isnan(v) else f"{v:.4f}")
                else:
                    cells.append(str(v))
            lines.append("| " + " | ".join(cells) + " |")
        return "\n".join(lines) + "\n"

    with out_path.open("w", encoding="utf-8") as f:
        f.write(f"# 3-branch prototype vs temperature-bias calibrator\n\n")
        f.write(f"Config: `{args.config}`\nCheckpoint: `{cfg['model']['checkpoint']}`\n\n")
        f.write("## Aggregated (mean over seeds)\n\n")
        f.write(df_to_md(agg))
        f.write("\n## All runs\n\n")
        f.write(df_to_md(df[["k", "seed", "method", "auc", "acc", "f1", "ap", "ece_binary", "brier"]]))
    print(f"Wrote to {out_path}")


if __name__ == "__main__":
    main()
