import random
import unittest
import numpy as np
import torch

from utils.reproducibility import seed_training


class SeedTests(unittest.TestCase):
    def test_per_rank_and_repeatability(self):
        def draw(rank):
            seed_training(100, rank)
            return (random.random(), float(np.random.rand()), float(torch.rand(1)))
        self.assertEqual(draw(0), draw(0))
        self.assertNotEqual(draw(0), draw(1))


if __name__ == "__main__":
    unittest.main()
