"""CPU equivalence checks. Run: python -m unittest tests.test_tpu_scan -v"""

import unittest

import torch

from modules.mamba.longhorn_scan_interface import selective_scan_online7_ref
from tpu.scan import selective_scan_tpu


class TestTpuScan(unittest.TestCase):
    def _check(self, length, chunk, use_z):
        torch.manual_seed(17)
        b, d, n = 2, 3, 4
        base = [
            torch.randn(b, d, length, dtype=torch.float32),
            torch.randn(b, n, length, dtype=torch.float32),
            torch.randn(b, n, length, dtype=torch.float32),
            torch.randn(b, d, length, dtype=torch.float32),
            torch.randn(d, dtype=torch.float32),
            torch.randn(d, dtype=torch.float32),
        ]
        if use_z:
            base.append(torch.randn(b, d, length))
        inputs_a = [t.clone().requires_grad_() for t in base]
        inputs_b = [t.clone().requires_grad_() for t in base]
        args_a = inputs_a[:6] + ([inputs_a[6]] if use_z else [None])
        args_b = inputs_b[:6] + ([inputs_b[6]] if use_z else [None])
        output_a, state_a = selective_scan_online7_ref(
            *args_a, return_last_state=True
        )
        output_b, state_b = selective_scan_tpu(
            *args_b, return_last_state=True, chunk_size=chunk
        )
        torch.testing.assert_close(output_b, output_a, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(state_b, state_a, rtol=2e-4, atol=2e-5)
        (output_a.square().mean() + state_a.square().mean()).backward()
        (output_b.square().mean() + state_b.square().mean()).backward()
        for a, b in zip(inputs_a, inputs_b):
            torch.testing.assert_close(
                b.grad, a.grad, rtol=5e-4, atol=5e-5
            )

    def test_chunk_boundaries_and_gradients(self):
        for length, chunk in ((1, 1), (7, 3), (19, 8), (65, 32)):
            with self.subTest(length=length, chunk=chunk):
                self._check(length, chunk, use_z=True)

    def test_without_optional_gate(self):
        self._check(17, 4, use_z=False)

    def test_shape_guard(self):
        with self.assertRaises(ValueError):
            selective_scan_tpu(
                torch.zeros(1, 2, 4), torch.zeros(1, 3, 3),
                torch.zeros(1, 3, 4), torch.zeros(1, 2, 4)
            )


if __name__ == "__main__":
    unittest.main()
