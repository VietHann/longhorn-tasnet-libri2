"""Cropping for padded multichannel separation batches."""

import torch


def crop_aligned(mixture, targets, relative_lengths, target_samples):
    """Apply the same random crop to mixture and sources, updating valid lengths.

    The offset is constrained by the shortest utterance in the batch so that
    padding is never chosen when a full valid crop is available.
    """
    if mixture.ndim != 2 or targets.ndim != 3 or targets.shape[:2] != mixture.shape:
        raise ValueError("mixture and targets must be [B,T] and [B,T,S]")
    b, t = mixture.shape
    if b < 1 or t < 1 or target_samples <= 0:
        raise ValueError("batch, signal length and crop length must be positive")
    if relative_lengths.ndim != 1 or relative_lengths.numel() != b:
        raise ValueError("relative_lengths must have one value per utterance")
    if not torch.isfinite(relative_lengths).all() or torch.any(relative_lengths <= 0) or torch.any(relative_lengths > 1):
        raise ValueError("relative_lengths must be in (0,1]")
    crop = min(int(target_samples), t)
    abs_lens = (relative_lengths * t).round().long().clamp(min=1, max=t)
    max_start = max(0, int(abs_lens.min().item()) - crop)
    start = int(torch.randint(0, max_start + 1, (1,)).item())
    end = start + crop
    lens = (abs_lens - start).clamp(min=1, max=crop).to(dtype=relative_lengths.dtype) / crop
    return mixture[:, start:end], targets[:, start:end, :], lens
