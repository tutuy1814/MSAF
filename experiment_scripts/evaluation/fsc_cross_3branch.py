"""Run true three-branch FSC across external datasets.

This script loads cached branch embeddings, samples balanced K-shot support
sets, and compares logit-space calibration baselines with the paper's
prototype-based FSC over semantic, local, and spectral branches. All methods use
the same query split for a given seed, so the resulting CSVs fairly isolate the
benefit of branch-aware calibration from support-set randomness.
"""

from __future__ import annotations
import argparse, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, "/root/autodl-tmp/AIproject/msaf_fsc_project")
sys.path.insert(0, "/root/autodl-tmp/AIproject/msaf_fsc_project/scripts")
from src.calibration.fewshot_calibrator import FewShotCalibrator
# reuse logit-space metrics + baselines from the logit script
from fsc_cross_dataset import (
    _sigmoid, ece_binary, brier_score, nll, auc_score, calibrate as logit_calibrate,
)


def sample_idx(labels, k, rng):
    if k == 0:
        return np.array([], dtype=int), np.arange(len(labels))
    pos = np.where(labels == 1)[0]
    neg = np.where(labels == 0)[0]
    npos = min((k + 1) // 2, len(pos))
    nneg = min(k - npos, len(neg))
    s = np.concatenate([rng.choice(pos, npos, replace=False),
                        rng.choice(neg, nneg, replace=False)])
    q = np.setdiff1d(np.arange(len(labels)), s)
    return s, q


def fsc_3branch_probs(emb, sidx, qidx, labels):
    """True 3-branch FSC: prototype per branch + FewShotCalibrator."""
    sup = {
        "semantic": torch.tensor(emb["sem"][sidx], dtype=torch.float32),
        "local": torch.tensor(emb["loc"][sidx], dtype=torch.float32),
        "spectral": torch.tensor(emb["spec"][sidx], dtype=torch.float32),
    }
    qry = {
        "semantic": torch.tensor(emb["sem"][qidx], dtype=torch.float32),
        "local": torch.tensor(emb["loc"][qidx], dtype=torch.float32),
        "spectral": torch.tensor(emb["spec"][qidx], dtype=torch.float32),
    }
    sy = torch.tensor(labels[sidx], dtype=torch.long)
    calib = FewShotCalibrator(num_branches=3)
    calib.fit(sup, sy, steps=100, lr=0.05)
    with torch.no_grad():
        logit = calib.predict(qry).squeeze(-1).numpy()
    return _sigmoid(logit)


METHODS = ["Uncalibrated", "TemperatureScaling", "PlattScaling",
           "IsotonicRegression", "TempBias", "FSC"]


def run(npz_path, dataset, ks, ndraw):
    emb = np.load(npz_path, allow_pickle=True)
    # cast embeddings to float32 views once
    emb = {"sem": emb["sem"].astype(np.float32), "loc": emb["loc"].astype(np.float32),
           "spec": emb["spec"].astype(np.float32), "logit": emb["logit"].astype(np.float32),
           "label": emb["label"].astype(int)}
    labels = emb["label"]
    fused = emb["logit"]
    rows = []
    for method in METHODS:
        for k in ks:
            d_ece, d_brier, d_nll, d_auc = [], [], [], []
            ndr = 1 if (k == 0 and method == "Uncalibrated") else ndraw
            for d in range(ndr):
                if k == 0 and method != "Uncalibrated":
                    continue
                rng = np.random.default_rng(1000 * d + k)
                sidx, qidx = sample_idx(labels, k, rng)
                qy = labels[qidx]
                if method == "FSC":
                    if k == 0:
                        continue
                    probs = fsc_3branch_probs(emb, sidx, qidx, labels)
                else:
                    sl = fused[sidx] if k > 0 else np.array([])
                    sy = labels[sidx] if k > 0 else np.array([])
                    probs = logit_calibrate(method, sl, sy, fused[qidx], k)
                d_ece.append(ece_binary(probs, qy))
                d_brier.append(brier_score(probs, qy))
                d_nll.append(nll(probs, qy))
                d_auc.append(auc_score(probs, qy))
            if not d_ece:
                continue
            row = {"method": method, "K": k}
            for nm, arr in [("ece", d_ece), ("brier", d_brier), ("nll", d_nll), ("auc", d_auc)]:
                a = np.array(arr)
                row[f"{nm}_mean"] = float(a.mean()); row[f"{nm}_std"] = float(a.std())
            rows.append(row)
    res = pd.DataFrame(rows)
    res.insert(0, "dataset", dataset)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--npz", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ks", nargs="*", type=int, default=[0, 1, 5, 10, 20])
    ap.add_argument("--draws", type=int, default=10)
    args = ap.parse_args()
    res = run(args.npz, args.dataset, args.ks, args.draws)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.output, index=False)
    print(f"wrote {args.output} ({len(res)} rows)")
    piv = res[res.K == 10].set_index("method")[["ece_mean", "brier_mean", "nll_mean"]]
    print(f"--- {args.dataset} @ K=10 (3-branch FSC) ---")
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
