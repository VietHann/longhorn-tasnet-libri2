"""Resumable step-based learning-rate schedule for separation training."""

import math

from torch.optim.lr_scheduler import LambdaLR


def make_warmup_cosine_scheduler(optimizer, *, warmup_steps, total_steps, min_factor=0.01):
    """Linear warmup followed by cosine decay to ``min_factor`` of base LR.

    The scheduler must be stepped after each successful optimizer update.
    Its state and the optimizer state must be stored together in checkpoints.
    """
    if total_steps < 1 or warmup_steps < 0:
        raise ValueError("total_steps must be positive and warmup_steps nonnegative")
    if not 0 <= min_factor <= 1:
        raise ValueError("min_factor must be in [0, 1]")
    warmup_steps = min(warmup_steps, total_steps)

    def factor(step):
        if warmup_steps and step < warmup_steps:
            return max(1.0 / warmup_steps, (step + 1) / warmup_steps)
        progress = min(1.0, max(0.0, (step - warmup_steps) / max(1, total_steps - warmup_steps)))
        return min_factor + (1.0 - min_factor) * (1.0 + math.cos(math.pi * progress)) / 2.0

    return LambdaLR(optimizer, lr_lambda=factor)
