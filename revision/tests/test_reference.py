"""CPU software checks using synthetic inputs, not paper-result reproduction."""

import math
from pathlib import Path
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from msaf import (
    FewShotCalibrator,
    MSAFDetector,
    MSAFLoss,
    MultiScaleFrequencyBranch,
    MultiScaleLocalBranch,
    PlattScaling,
    QualityAwareFusionGate,
    RINESemanticBranch,
    TempBiasCalibrator,
    TemperatureScaling,
)
from msaf.fsc import compute_calibration_metrics, sigmoid_np


def setUpModule():
    torch.set_num_threads(2)


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_semantic_shape_and_required_states(self):
        branch = RINESemanticBranch()
        states = [torch.randn(2, 768) for _ in range(5)]
        features, logits = branch.forward_from_cls_tokens(states)
        self.assertEqual(tuple(features.shape), (2, 256))
        self.assertEqual(tuple(logits.shape), (2,))
        with self.assertRaises(AssertionError):
            branch.forward_from_cls_tokens(states[:4])

    def test_semantic_uses_only_tail_states(self):
        branch = RINESemanticBranch()
        states = [torch.randn(2, 768) for _ in range(12)]
        full = branch.forward_from_cls_tokens(states)
        tail = branch.forward_from_cls_tokens(states[-5:])
        for actual, expected in zip(full, tail):
            torch.testing.assert_close(actual, expected)

    def test_optional_backbone_parameters_frozen(self):
        backbone = torch.nn.Linear(3, 4)
        branch = RINESemanticBranch(backbone=backbone)
        self.assertTrue(all(not p.requires_grad for p in backbone.parameters()))
        self.assertTrue(branch.q_attn.requires_grad)

    def test_local_selection_count_and_clipping(self):
        branch = MultiScaleLocalBranch(top_k=8)
        x = torch.randn(1, 3, 224, 224, requires_grad=True)
        small = branch._select_extreme_patches(x, 56)
        large = branch._select_extreme_patches(x, 112)
        self.assertEqual(tuple(small.shape), (1, 16, 3, 56, 56))
        self.assertEqual(tuple(large.shape), (1, 8, 3, 56, 56))
        self.assertFalse(small.requires_grad)

    def test_spectrum_standardization_and_zero_input(self):
        branch = MultiScaleFrequencyBranch()
        spec = branch.compute_log_magnitude_spectrum(torch.rand(2, 1, 64, 64), 112)
        self.assertEqual(tuple(spec.shape), (2, 1, 112, 112))
        torch.testing.assert_close(spec.mean((-2, -1)), torch.zeros(2, 1), atol=1e-6, rtol=0)
        torch.testing.assert_close(spec.std((-2, -1)), torch.ones(2, 1))
        zero = branch.compute_log_magnitude_spectrum(torch.zeros(1, 1, 64, 64), 112)
        self.assertTrue(torch.isfinite(zero).all())
        self.assertEqual(torch.count_nonzero(zero).item(), 0)

    def test_quality_uses_native_dimensions_and_masks_dc(self):
        gate = QualityAwareFusionGate()
        gray = torch.ones(2, 1, 224, 224)
        native = torch.tensor([[512, 512], [768, 1024]])
        raw = gate.extract_quality_statistics(gray, native) * gate.q_std + gate.q_mean
        torch.testing.assert_close(raw[:, 0], torch.log1p(native.prod(1).float()))
        torch.testing.assert_close(raw[:, 2], torch.zeros(2), atol=1e-6, rtol=0)
        fallback = gate.extract_quality_statistics(gray) * gate.q_std + gate.q_mean
        torch.testing.assert_close(fallback[:, 0], torch.full((2,), math.log1p(224 * 224)))

    def test_detached_gate_keeps_direct_branch_and_mlp_gradients(self):
        gate = QualityAwareFusionGate(detach_branch_state=True)
        logits = torch.tensor([[0.2, -0.5, 1.3], [0.7, -0.3, 0.1]], requires_grad=True)
        fused, alpha = gate(logits, torch.randn(2, 3))
        torch.testing.assert_close(alpha.sum(-1), torch.ones(2))
        state_grad = torch.autograd.grad(alpha[:, 0].sum(), logits, allow_unused=True, retain_graph=True)[0]
        self.assertIsNone(state_grad)
        direct_grad = torch.autograd.grad(fused.sum(), logits, retain_graph=True)[0]
        torch.testing.assert_close(direct_grad, alpha)
        fused.sum().backward()
        self.assertGreater(gate.mlp[0].weight.grad.abs().sum().item(), 0)

    def test_non_detached_gate_adds_state_gradient(self):
        gate = QualityAwareFusionGate(detach_branch_state=False)
        logits = torch.tensor([[0.2, -0.5, 1.3], [0.7, -0.3, 0.1]], requires_grad=True)
        _, alpha = gate(logits, torch.randn(2, 3))
        gradient = torch.autograd.grad(alpha[:, 0].sum(), logits)[0]
        self.assertGreater(gradient.abs().sum().item(), 0)

    def test_detector_and_loss_backward(self):
        model = MSAFDetector()
        criterion = MSAFLoss(tau_div=0.0)
        rgb = torch.rand(2, 3, 224, 224)
        gray = 0.2989 * rgb[:, 0:1] + 0.5870 * rgb[:, 1:2] + 0.1140 * rgb[:, 2:3]
        outputs = model((rgb - 0.5) / 0.5, gray, [torch.randn(2, 768) for _ in range(5)])
        for key, dim in (("branch_probs", 3), ("h_sem", 256), ("h_loc", 128), ("h_spec", 128)):
            self.assertEqual(tuple(outputs[key].shape), (2, dim))
        torch.testing.assert_close(outputs["prob"], torch.sigmoid(outputs["logit"]))
        losses = criterion(outputs, torch.tensor([0, 1]))
        expected = losses["l_cls"] + 0.1 * losses["l_cons"] + 0.05 * losses["l_div"]
        torch.testing.assert_close(losses["loss"], expected)
        losses["loss"].backward()
        for parameter in list(model.parameters()) + list(criterion.parameters()):
            self.assertIsNotNone(parameter.grad)
            self.assertTrue(torch.isfinite(parameter.grad).all())
        self.assertGreater(criterion.P_sem.weight.grad.abs().sum().item(), 0)

    def test_consistency_is_zero_for_identical_probabilities(self):
        criterion = MSAFLoss()
        outputs = {
            "logit": torch.zeros(2),
            "branch_probs": torch.full((2, 3), 0.5),
            "h_sem": torch.randn(2, 256),
            "h_loc": torch.randn(2, 128),
            "h_spec": torch.randn(2, 128),
        }
        losses = criterion(outputs, torch.tensor([0, 1]))
        self.assertEqual(losses["l_cons"].item(), 0.0)
        self.assertAlmostEqual(losses["l_cls"].item(), math.log(2), places=6)


class CalibrationTests(unittest.TestCase):
    def setUp(self):
        self.z = np.array([-2.0, -1.0, 2.0, 3.0])
        self.y = np.array([0, 0, 1, 1])

    def test_metrics_against_known_values(self):
        metrics = compute_calibration_metrics(np.array([0.2, 0.8]), np.array([0, 1]))
        self.assertAlmostEqual(metrics["brier"], 0.04)
        self.assertAlmostEqual(metrics["nll"], -math.log(0.8))
        self.assertAlmostEqual(metrics["ece"], 0.2)

    def test_metrics_handle_probability_endpoints(self):
        metrics = compute_calibration_metrics(np.array([0.0, 1.0]), np.array([0, 1]))
        self.assertTrue(all(np.isfinite(v) and v >= 0 for v in metrics.values()))

    def test_sigmoid_avoids_overflow(self):
        with np.errstate(over="raise"):
            probabilities = sigmoid_np(np.array([-1e9, 0, 1e9]))
        self.assertTrue(np.isfinite(probabilities).all())
        self.assertAlmostEqual(probabilities[1], 0.5)

    def test_fsc_prototype_and_shrinkage(self):
        fsc = FewShotCalibrator(steps=30).fit(self.z, self.y, k_per_class=2)
        self.assertAlmostEqual(fsc.b_proto, 0.5)
        self.assertAlmostEqual(fsc.T_proto, 1.0)
        w = 2 / 7
        self.assertAlmostEqual(fsc.b_star, w * fsc.b_g + (1 - w) * fsc.b_proto)
        self.assertAlmostEqual(math.log(fsc.T_star), w * math.log(fsc.T_g) + (1 - w) * math.log(fsc.T_proto))
        self.assertTrue(0.5 <= fsc.T_star <= 8.0)
        probabilities = fsc.predict_proba(np.linspace(-5, 5, 100))
        self.assertTrue((np.diff(probabilities) >= 0).all())

    def test_inferred_balanced_k_matches_explicit_k(self):
        inferred = FewShotCalibrator(steps=30).fit(self.z, self.y)
        explicit = FewShotCalibrator(steps=30).fit(self.z, self.y, k_per_class=2)
        np.testing.assert_allclose(inferred.predict_proba(self.z), explicit.predict_proba(self.z))

    def test_zero_shrinkage_matches_temp_bias(self):
        fsc = FewShotCalibrator(k0=0, steps=30).fit(self.z, self.y)
        tb = TempBiasCalibrator(steps=30).fit(self.z, self.y)
        np.testing.assert_allclose(fsc.predict_proba(self.z), tb.predict_proba(self.z))

    def test_single_class_fallback_is_gradient_fit(self):
        fsc = FewShotCalibrator(steps=30).fit(self.z, np.ones(4))
        self.assertEqual(fsc.b_star, fsc.b_g)
        self.assertEqual(fsc.T_star, fsc.T_g)
        self.assertTrue(np.isfinite(fsc.predict_proba(self.z)).all())

    def test_all_calibrator_probability_contracts(self):
        for cls in (FewShotCalibrator, TemperatureScaling, TempBiasCalibrator, PlattScaling):
            with self.subTest(calibrator=cls.__name__):
                probabilities = cls(steps=30).fit(self.z, self.y).predict_proba(self.z)
                self.assertEqual(probabilities.shape, self.z.shape)
                self.assertTrue(np.isfinite(probabilities).all())
                self.assertTrue(((probabilities >= 0) & (probabilities <= 1)).all())

    def test_unconstrained_platt_can_reverse_order(self):
        calibrator = PlattScaling()
        calibrator.a, calibrator.c = -1.0, 0.0
        self.assertTrue((np.diff(calibrator.predict_proba(self.z)) < 0).all())


if __name__ == "__main__":
    unittest.main()
