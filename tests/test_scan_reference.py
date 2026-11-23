import unittest
import torch
from modules.mamba.longhorn_scan_interface import selective_scan_online7_ref


class ReferenceScanTests(unittest.TestCase):
    def test_shape_gradient_and_finite_values(self):
        u = torch.randn(1, 4, 7, requires_grad=True)
        q = torch.randn(1, 3, 7, requires_grad=True)
        k = torch.randn(1, 3, 7, requires_grad=True)
        t = torch.randn(1, 4, 7, requires_grad=True)
        y = selective_scan_online7_ref(u, q, k, t)
        self.assertEqual(tuple(y.shape), (1, 4, 7))
        self.assertTrue(torch.isfinite(y).all())
        y.square().mean().backward()
        for v in (u, q, k, t):
            self.assertIsNotNone(v.grad)
            self.assertTrue(torch.isfinite(v.grad).all())


if __name__ == "__main__":
    unittest.main()
