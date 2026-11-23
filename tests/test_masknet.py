import unittest
import torch
from modules.mamba_masknet import MaskNet

class MaskShapeTests(unittest.TestCase):
    def test_softmax_normalizes_across_sources(self):
        net = MaskNet(enc_dim=8, bot_dim=8, d_model=8, n_mamba=0,
                      mask_nonlinear="softmax", n_spk=2)
        x = torch.randn(2, 8, 32)
        with torch.no_grad():
            masks = net(x)
        self.assertEqual(tuple(masks.shape), (2, 2, 8, 32))
        torch.testing.assert_close(masks.sum(0), torch.ones_like(masks[0]))

if __name__ == "__main__":
    unittest.main()
