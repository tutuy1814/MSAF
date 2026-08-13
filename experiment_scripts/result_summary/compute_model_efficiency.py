"""Compute parameter, FLOP, latency, and memory statistics for compared models.

This script builds the paper's detector variants and baselines, runs lightweight
profiling on a dummy input, and writes an efficiency CSV for the complexity
analysis table. It complements accuracy metrics with practical deployment
signals such as trainable parameter count, inference latency, and GPU memory
footprint. Paths to third-party baselines may need adjustment outside the
original server environment.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, "/root/autodl-tmp/AIproject/baseline_aide")

from src.utils.config import load_config
from train import build_model


def count_flops(model: torch.nn.Module, x: torch.Tensor) -> float:
    try:
        from fvcore.nn import FlopCountAnalysis
        flops = FlopCountAnalysis(model, x).total()
        return flops / 1e9  # GFLOPs
    except Exception as e:
        print(f"  fvcore fail: {e}")
    try:
        from thop import profile
        macs, _ = profile(model, inputs=(x,), verbose=False)
        return macs * 2 / 1e9  # MACs->FLOPs, in G
    except Exception as e:
        print(f"  thop fail: {e}")
    return float("nan")


def measure_inference(model, x, warmup=5, runs=20):
    model.eval()
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
        torch.cuda.synchronize()
        t0 = time.time()
        for _ in range(runs):
            model(x)
        torch.cuda.synchronize()
        return (time.time() - t0) / runs * 1000  # ms


def measure_memory(model, x):
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(x)
    return torch.cuda.max_memory_allocated() / 1024 ** 2  # MB


ROOT = Path("/root/autodl-tmp/AIproject/msaf_fsc_project")


MODELS_TO_TEST = [
    ("MSAF full (RN50)", "configs/fusion/msaf_full_aide_scale.yaml", 256),
    ("MSAF (ours)", "configs/fusion/msaf.yaml", 224),
    ("MSAF-MAE", "configs/fusion/msaf_mae_frozen.yaml", 224),
    ("AIDE", None, 256),  # handled separately
    ("NaiveResNet50", "configs/baseline/aide_scale_naive_resnet50.yaml", 256),
    ("BaselineDetector", "configs/ablation/aide_scale_baseline.yaml", 256),
    ("CNNDetect", "configs/baseline/cnndetect.yaml", 256),
    ("FreqNet", "configs/baseline/freqnet.yaml", 256),
    ("UnivFD-MAE", "configs/baseline/univfd.yaml", 224),
    ("NPR", "configs/baseline/npr.yaml", 256),
    ("FatFormer", "configs/baseline/fatformer.yaml", 224),
    ("RINE", "configs/baseline/rine.yaml", 224),
]


def load_aide():
    sys.path.insert(0, "/root/autodl-tmp/AIproject/baseline_aide")
    import models.AIDE as AIDE
    m = AIDE.AIDE(
        resnet_path="/root/autodl-tmp/AIproject/msaf_fsc_project/pretrained_ckpts/resnet50.pth",
        convnext_path="/root/autodl-tmp/AIproject/msaf_fsc_project/pretrained_ckpts/open_clip_pytorch_model.bin",
    )
    return m


def main():
    device = torch.device("cuda")
    rows = []
    for name, cfg_path, img_size in MODELS_TO_TEST:
        print(f"=== {name} ===")
        try:
            if name == "AIDE":
                m = load_aide().to(device).eval()
                x = torch.randn(1, 5, 3, img_size, img_size, device=device)
            else:
                cfg = load_config(str(ROOT / cfg_path))
                m = build_model(cfg).to(device).eval()
                x = torch.randn(1, 3, img_size, img_size, device=device)
            n_total = sum(p.numel() for p in m.parameters()) / 1e6
            n_trainable = sum(p.numel() for p in m.parameters() if p.requires_grad) / 1e6
            flops = count_flops(m, x)
            mem = measure_memory(m, x)
            t = measure_inference(m, x)
            rows.append({
                "method": name,
                "params_M": n_total,
                "trainable_M": n_trainable,
                "flops_G": flops,
                "mem_MB": mem,
                "latency_ms": t,
                "image_size": img_size,
            })
            print(f"  params={n_total:.2f}M trainable={n_trainable:.2f}M FLOPs={flops:.2f}G mem={mem:.0f}MB lat={t:.2f}ms")
            del m
            torch.cuda.empty_cache()
        except Exception as e:
            print(f"  ERROR: {e}")
            rows.append({"method": name, "error": str(e)[:100]})
    df = pd.DataFrame(rows)
    out_path = ROOT / "experiments" / "summary" / "efficiency.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nWrote {out_path}")
    print(df.to_string())


if __name__ == "__main__":
    main()
