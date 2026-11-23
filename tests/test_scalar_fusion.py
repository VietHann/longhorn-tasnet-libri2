"""Regression tests for global Learnable Directional Fusion (LDF)."""

import unittest

import torch

from modules.mamba.bilonghorn import Longhorn
from modules.mamba_blocks import MambaBlocksSequential


class DirectionalFusionTests(unittest.TestCase):
    def test_single_parameter_shared_by_all_blocks(self):
        model = MambaBlocksSequential(
            n_mamba=3, bidirectional=True, d_model=8, d_state=4,
            expand=1, d_conv=2, fused_add_norm=False, rms_norm=True,
            use_scalar_gate=True,
        )
        a = model.fusion_gate_f
        self.assertEqual(a.ndim, 0)
        self.assertEqual(a.item(), 0.0)
        self.assertAlmostEqual(torch.sigmoid(a).item(), 0.5)
        for block in model.layers:
            self.assertIs(block.mixer.fusion_gate_f, a)
        self.assertEqual(sum(param is a for param in model.parameters()), 1)

        output = model(torch.randn(1, 8, 8))
        output.mean().backward()
        self.assertIsNotNone(a.grad)
        self.assertTrue(torch.isfinite(a.grad).all())

    def test_complementary_weights_follow_formula(self):
        model = Longhorn(
            d_model=8, d_state=4, expand=1, d_conv=2,
            bilonghorn_type="v2", use_scalar_gate=True,
        )
        with torch.no_grad():
            model.fusion_gate_f.fill_(torch.logit(torch.tensor(0.8)))
        forward = torch.tensor([1.0, 3.0], requires_grad=True)
        backward = torch.tensor([5.0, 2.0], requires_grad=True)
        actual = model._combine_directions(forward, backward)
        expected = 0.8 * forward + 0.2 * backward
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertIsNotNone(model.fusion_gate_f.grad)
        self.assertTrue(torch.isfinite(model.fusion_gate_f.grad).all())

    def test_disabled_gate_preserves_original_sum(self):
        model = Longhorn(d_model=8, d_state=4, expand=1, d_conv=2)
        a = torch.tensor([1.0, 2.0])
        b = torch.tensor([3.0, 4.0])
        torch.testing.assert_close(model._combine_directions(a, b), a + b)


if __name__ == "__main__":
    unittest.main()
