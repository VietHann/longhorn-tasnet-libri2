import unittest
import torch
from utils.audio_crop import crop_aligned


class CropTests(unittest.TestCase):
    def test_crop_full_valid(self):
        torch.manual_seed(1)
        x = torch.arange(1000, dtype=torch.float32).reshape(2, 500)
        y = torch.stack((x, -x), dim=-1)
        x2, y2, ratio = crop_aligned(x, y, torch.tensor([1., .25]), 100)
        self.assertEqual(tuple(x2.shape), (2, 100))
        self.assertEqual(tuple(y2.shape), (2, 100, 2))
        torch.testing.assert_close(y2[..., 0], x2)
        torch.testing.assert_close(ratio, torch.ones_like(ratio))

    def test_short_utterance_uses_length_mask(self):
        x = torch.randn(2, 500)
        y = torch.stack((x, -x), dim=-1)
        _, _, ratio = crop_aligned(x, y, torch.tensor([1., .1]), 100)
        torch.testing.assert_close(ratio, torch.tensor([1., .5]))


if __name__ == "__main__":
    unittest.main()
