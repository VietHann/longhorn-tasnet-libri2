"""Seed training and DataLoader augmentation consistently across DDP ranks."""

import random
import numpy as np
import torch


def seed_training(base_seed, rank=0):
    seed = int(base_seed) + int(rank)
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


def seed_dataloader_worker(worker_id):
    """Seed NumPy/Python per worker using PyTorch's worker-specific seed."""
    seed = torch.initial_seed() % (2**32)
    np.random.seed(seed)
    random.seed(seed)
