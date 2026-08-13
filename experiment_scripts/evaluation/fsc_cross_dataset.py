"""Run cross-dataset few-shot calibration on frozen detector logits.

This post-hoc protocol starts from saved logit predictions, repeatedly samples
balanced K-shot support sets, fits several calibration methods, and evaluates
ECE, Brier, NLL, and AUC on the remaining query samples. It is the scalar-logit
counterpart to the true three-branch FSC script and provides a clean baseline
for deciding whether prototype anchoring offers more than ordinary calibration.
"""

from __future__ import annotations
import argparse
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


# ----------------------------- metrics -----------------------------
def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -50, 50)))


def ece_binary(probs, labels, n_bins=15):
    """Standard binary ECE: confidence = max(p, 1-p)."""
    conf = np.maximum(probs, 1.0 - probs)
    pred = (probs >= 0.5).astype(np.int64)
    correct = (pred == labels).astype(np.float64)
    bins = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(probs)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        m = (conf > lo) & (conf <= hi) if i > 0 else (conf >= lo) & (conf <= hi)
        if m.sum() == 0:
            continue
        ece += abs(correct[m].mean() - conf[m].mean()) * (m.sum() / n)
    return float(ece)


def brier_score(probs, labels):
    return float(np.mean((probs - labels) ** 2))


def nll(probs, labels):
    p = np.clip(probs, 1e-7, 1 - 1e-7)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


def auc_score(probs, labels):
    # rank-based AUC
    order = np.argsort(probs)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(probs) + 1)
    n_pos = labels.sum()
    n_neg = len(labels) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    return float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


# --------------------------- calibrators ---------------------------
def fit_temperature(sl, sy, steps=200):
    """Fit T>0 minimizing BCE of sigmoid(z/T). Returns T."""
    sl = sl.astype(np.float64)
    logT = 0.0
    lr = 0.1
    for _ in range(steps):
        T = np.exp(logT)
        p = _sigmoid(sl / T)
        # dBCE/dT via dlogit/dT = -z/T^2 ; grad wrt logT
        grad = np.mean((p - sy) * (-sl / T)) * T  # chain: dz'/dlogT = -z/T
        logT -= lr * grad
        logT = np.clip(logT, -3, 3)
    return float(np.exp(logT))


def fit_temp_bias(sl, sy, steps=300, l2=None):
    """Fit (T,b): sigmoid((z-b)/T) by BCE + optional L2 toward (T0,b0)."""
    sl = sl.astype(np.float64)
    if l2 is None:
        l2 = 4.0 / max(len(sy), 1)
    logT, b = 0.0, 0.0
    b0 = 0.0
    lr = 0.1
    for _ in range(steps):
        T = np.exp(logT)
        z = (sl - b) / T
        p = _sigmoid(z)
        err = p - sy
        # grads
        g_b = np.mean(err * (-1.0 / T)) + l2 * 0.5 * (b - b0)
        g_logT = np.mean(err * (-(sl - b) / T)) + l2 * logT
        b -= lr * g_b
        logT -= lr * g_logT
        logT = np.clip(logT, -3, 3)
    return float(np.exp(logT)), float(b)


def fit_fsc(sl, sy, K):
    """FSC (ours): prototype-anchored + shrunk temperature+bias.

    1. prototype anchor (closed form, low variance at low K):
       mu1=mean(z|y=1), mu0=mean(z|y=0); b_proto=(mu1+mu0)/2 (boundary midpoint),
       T_proto = (mu1-mu0)/4 clamped (maps class separation to ~+/-2 logit).
    2. gradient fit (T_g, b_g) by BCE.
    3. shrinkage by support size: w = K/(K+K0), K0=5.
       b* = w*b_g + (1-w)*b_proto ; logT* = w*logT_g + (1-w)*logT_proto.
    At K=1, prototype dominates (robust); at K=20, data fit dominates.
    """
    sl = sl.astype(np.float64)
    pos = sl[sy == 1]
    neg = sl[sy == 0]
    if len(pos) == 0 or len(neg) == 0:
        T, b = fit_temp_bias(sl, sy)
        return T, b
    mu1, mu0 = pos.mean(), neg.mean()
    b_proto = 0.5 * (mu1 + mu0)
    sep = max(abs(mu1 - mu0), 1e-3)
    T_proto = float(np.clip(sep / 4.0, 0.5, 8.0))
    T_g, b_g = fit_temp_bias(sl, sy)
    K0 = 5.0
    w = K / (K + K0)
    b_star = w * b_g + (1 - w) * b_proto
    logT_star = w * np.log(max(T_g, 1e-3)) + (1 - w) * np.log(T_proto)
    return float(np.exp(logT_star)), float(b_star)


def calibrate(method, sl, sy, ql, K):
    """Return calibrated probabilities for query logits ql."""
    if method == "Uncalibrated":
        return _sigmoid(ql)
    if method == "TemperatureScaling":
        T = fit_temperature(sl, sy)
        return _sigmoid(ql / T)
    if method == "PlattScaling":
        # logistic regression on the scalar logit
        lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000)
        try:
            lr.fit(sl.reshape(-1, 1), sy)
            return lr.predict_proba(ql.reshape(-1, 1))[:, 1]
        except Exception:
            return _sigmoid(ql)
    if method == "IsotonicRegression":
        iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
        try:
            iso.fit(sl, sy)
            return np.clip(iso.predict(ql), 1e-6, 1 - 1e-6)
        except Exception:
            return _sigmoid(ql)
    if method == "TempBias":
        T, b = fit_temp_bias(sl, sy)
        return _sigmoid((ql - b) / T)
    if method == "FSC":
        T, b = fit_fsc(sl, sy, K)
        return _sigmoid((ql - b) / T)
    raise ValueError(method)


METHODS = ["Uncalibrated", "TemperatureScaling", "PlattScaling",
           "IsotonicRegression", "TempBias", "FSC"]


# ------------------------- support sampling ------------------------
def sample_support(df, k, rng):
    if k == 0:
        return df.iloc[0:0], df
    pos = df[df.label == 1]
    neg = df[df.label == 0]
    npos = min((k + 1) // 2, len(pos))
    nneg = min(k - npos, len(neg))
    pos_idx = rng.choice(pos.index.to_numpy(), size=npos, replace=False)
    neg_idx = rng.choice(neg.index.to_numpy(), size=nneg, replace=False)
    sidx = np.concatenate([pos_idx, neg_idx])
    return df.loc[sidx], df.drop(sidx)


def run_dataset(pred_csv, ks, n_draws, methods=METHODS):
    df = pd.read_csv(pred_csv)
    df = df.dropna(subset=["logit", "label"]).reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    rows = []
    for method in methods:
        for k in ks:
            draws = {"ece": [], "brier": [], "nll": [], "auc": []}
            ndraw = 1 if (k == 0 and method == "Uncalibrated") else n_draws
            for d in range(ndraw):
                rng = np.random.default_rng(1000 * d + k)
                support, query = sample_support(df, k, rng)
                sl = support["logit"].to_numpy() if k > 0 else np.array([])
                sy = support["label"].to_numpy() if k > 0 else np.array([])
                ql = query["logit"].to_numpy()
                qy = query["label"].to_numpy()
                if k == 0 and method != "Uncalibrated":
                    # methods need support; K=0 only valid for Uncalibrated
                    continue
                probs = calibrate(method, sl, sy, ql, k)
                draws["ece"].append(ece_binary(probs, qy))
                draws["brier"].append(brier_score(probs, qy))
                draws["nll"].append(nll(probs, qy))
                draws["auc"].append(auc_score(probs, qy))
            if not draws["ece"]:
                continue
            row = {"method": method, "K": k}
            for m in ["ece", "brier", "nll", "auc"]:
                arr = np.array(draws[m])
                row[f"{m}_mean"] = float(arr.mean())
                row[f"{m}_std"] = float(arr.std())
            rows.append(row)
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--ks", nargs="*", type=int, default=[0, 1, 5, 10, 20])
    ap.add_argument("--draws", type=int, default=10)
    args = ap.parse_args()
    res = run_dataset(args.predictions, args.ks, args.draws)
    res.insert(0, "dataset", args.dataset)
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(args.output, index=False)
    print(f"wrote {args.output}  ({len(res)} rows)")
    # quick view: ECE by method at K=10
    piv = res[res.K == 10].set_index("method")[["ece_mean", "brier_mean", "nll_mean"]]
    print(f"--- {args.dataset} @ K=10 ---")
    print(piv.round(4).to_string())


if __name__ == "__main__":
    main()
