"""Synthetic integration smoke check, not a manuscript benchmark runner.

Checks detector/loss shapes, finite gradients, and a nested support/query demo.
Random CLS tokens replace MAE extraction, and simulated logits replace real
predictions. Printed scores are illustrative; no accuracy claim or latency
measurement is made. Unit tests separately check stop-gradient behavior.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch
from msaf.model import MSAFDetector
from msaf.losses import MSAFLoss
from msaf.fsc import FewShotCalibrator, TemperatureScaling, TempBiasCalibrator, PlattScaling, compute_calibration_metrics


def parse_args():
    """Select compute device and reproducible demo settings, not training settings."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--threads", type=int, default=2, help="Positive CPU thread count.")
    parser.add_argument("--calibration-steps", type=int, default=300)
    args = parser.parse_args()
    if args.threads < 1 or args.calibration_steps < 1:
        parser.error("threads and calibration-steps must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable in this PyTorch environment")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    device_name = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    device = torch.device(device_name)
    print("Synthetic smoke check only: no pretrained MAE, benchmark data, or timing.")
    print(f"[1/3] Initializing MSAFDetector and MSAFLoss on device: {device}")
    model = MSAFDetector().to(device)
    criterion = MSAFLoss(lambda_cons=0.1, lambda_div=0.05, tau_div=0.25).to(device)

    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"      Trainable MSAF head/branch/gate parameters (excluding frozen MAE): {trainable_params / 1e6:.3f} M")

    B = 4
    # Matching RGB/grayscale views; random tokens are not real MAE features.
    rgb = torch.rand(B, 3, 224, 224, device=device)
    x_norm = (rgb - 0.5) / 0.5
    x_gray = 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
    cls_tokens = [torch.randn(B, 768, device=device) for _ in range(12)]
    native_hw = torch.tensor([[512, 512], [1024, 1024], [768, 512], [256, 256]], device=device)
    targets = torch.tensor([1, 0, 1, 0], device=device)

    outputs = model(x_norm, x_gray, cls_tokens, native_hw=native_hw)
    loss_dict = criterion(outputs, targets)
    loss_dict["loss"].backward()

    assert outputs["logit"].shape == (B,)
    for key, dim in (("alpha", 3), ("branch_logits", 3), ("h_sem", 256),
                     ("h_loc", 128), ("h_spec", 128)):
        assert outputs[key].shape == (B, dim), key
    for value in list(outputs.values()) + list(loss_dict.values()):
        assert torch.isfinite(value).all(), "Nonfinite model output/loss"
    torch.testing.assert_close(outputs["alpha"].sum(-1), torch.ones(B, device=device))
    assert (outputs["alpha"] >= 0).all()
    for name, module in (("detector", model), ("loss", criterion)):
        for param_name, parameter in module.named_parameters():
            if parameter.requires_grad:
                assert parameter.grad is not None, f"No gradient: {name}.{param_name}"
                assert torch.isfinite(parameter.grad).all(), f"Nonfinite gradient: {param_name}"

    print(f"      Fused logit shape: {tuple(outputs['logit'].shape)}, Gate weights alpha shape: {tuple(outputs['alpha'].shape)}")
    print(f"      Mean gate weights alpha: {outputs['alpha'].detach().mean(dim=0).cpu().numpy().round(4)}")
    print(f"      Composite loss: {loss_dict['loss'].item():.4f} (cls={loss_dict['l_cls'].item():.4f}, "
          f"cons={loss_dict['l_cons'].item():.4f}, div={loss_dict['l_div'].item():.4f})")

    print("\n[2/3] Synthetic calibration demo with nested support and a fixed query set")
    rng = np.random.default_rng(args.seed)
    N = 5000
    y_all = rng.integers(0, 2, size=N)
    # Simulate domain-shifted uncalibrated logits (overconfident + boundary shift)
    z_all = np.where(y_all == 1, rng.normal(2.4, 1.5, size=N), rng.normal(-1.1, 1.5, size=N))

    pos_idx = np.where(y_all == 1)[0]
    neg_idx = np.where(y_all == 0)[0]
    pos_pool = rng.choice(pos_idx, size=20, replace=False)
    neg_pool = rng.choice(neg_idx, size=20, replace=False)
    sup_pool_mask = np.zeros(N, dtype=bool)
    sup_pool_mask[pos_pool] = True
    sup_pool_mask[neg_pool] = True
    z_query, y_query = z_all[~sup_pool_mask], y_all[~sup_pool_mask]
    query_idx = np.flatnonzero(~sup_pool_mask)
    assert len(query_idx) == N - 40

    uncal_metrics = compute_calibration_metrics(1.0 / (1.0 + np.exp(-z_query)), y_query)
    print(f"      Uncalibrated (K=0): ECE={uncal_metrics['ece']:.4f}, Brier={uncal_metrics['brier']:.4f}, NLL={uncal_metrics['nll']:.4f}")

    for K in [1, 5, 10, 20]:
        support_idx = np.concatenate([pos_pool[:K], neg_pool[:K]])
        assert np.intersect1d(support_idx, query_idx).size == 0
        z_sup, y_sup = z_all[support_idx], y_all[support_idx]
        assert np.count_nonzero(y_sup == 0) == np.count_nonzero(y_sup == 1) == K

        ts = TemperatureScaling(steps=args.calibration_steps).fit(z_sup, y_sup)
        tb = TempBiasCalibrator(steps=args.calibration_steps).fit(z_sup, y_sup)
        platt = PlattScaling(steps=args.calibration_steps).fit(z_sup, y_sup)
        fsc = FewShotCalibrator(k0=5.0, steps=args.calibration_steps).fit(z_sup, y_sup, k_per_class=K)

        for calibrator in (ts, tb, platt, fsc):
            probs = calibrator.predict_proba(z_query)
            assert probs.shape == z_query.shape
            assert np.isfinite(probs).all() and ((probs >= 0) & (probs <= 1)).all()
        assert fsc.t_min <= fsc.T_star <= fsc.t_max + 1e-6

        m_ts = compute_calibration_metrics(ts.predict_proba(z_query), y_query)
        m_tb = compute_calibration_metrics(tb.predict_proba(z_query), y_query)
        m_fsc = compute_calibration_metrics(fsc.predict_proba(z_query), y_query)
        print(f"      K={K:2d} | TS ECE={m_ts['ece']:.4f} | Temp+Bias ECE={m_tb['ece']:.4f} | "
              f"Proposed (FSC) ECE={m_fsc['ece']:.4f}, NLL={m_fsc['nll']:.4f} (T*={fsc.T_star:.3f}, b*={fsc.b_star:.3f})")

    print("\n[3/3] Synthetic smoke assertions passed; paper results were not reproduced.")


if __name__ == "__main__":
    main()
