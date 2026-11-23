import unittest
import torch
from utils.chunked_inference import separate_in_chunks


class ChunkedInferenceTests(unittest.TestCase):
    def test_lengths_and_permutation_alignment(self):
        torch.manual_seed(42)
        for length in (7, 31, 100, 301, 767):
            mixture = torch.randn(length)
            calls = [0]
            def dummy(x):
                part = torch.stack([x, -x], dim=-1)
                if calls[0] % 2:
                    part = part[..., [1, 0]]
                calls[0] += 1
                return part
            output = separate_in_chunks(mixture, dummy, chunk_samples=128,
                    overlap_samples=32, num_speakers=2)
            expected = torch.stack((mixture, -mixture), dim=-1)
            torch.testing.assert_close(output, expected, rtol=2e-5, atol=2e-6)

    def test_invalid_arguments(self):
        bad = torch.ones(100)
        with self.assertRaises(ValueError):
            separate_in_chunks(bad, lambda x: x, chunk_samples=64,
                               overlap_samples=64, num_speakers=2)
        with self.assertRaises(ValueError):
            separate_in_chunks(bad.unsqueeze(0), lambda x: x, chunk_samples=64,
                               overlap_samples=16, num_speakers=2)


if __name__ == "__main__":
    unittest.main()
