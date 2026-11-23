"""PIT loss that excludes padded tails without changing SpeechBrain's loss.

For uniform-length batches this calls the original PIT loss exactly once. For
variable-length batches it evaluates each utterance on its valid samples,
which is exact but has per-item overhead; training batches are typically small.
"""

import torch


def pit_loss_with_lengths(targets, estimates, lengths, loss_fn):
    """Return one PIT loss per utterance, ignoring right padding.

    Args:
        targets, estimates: tensors with identical [batch, time, speakers].
        lengths: relative lengths in (0, 1], or None when no padding exists.
        loss_fn: callable such as get_si_snr_with_pitwrapper.
    """
    if targets.shape != estimates.shape or targets.ndim != 3:
        raise ValueError("targets and estimates must be [batch, time, speakers] with matching shapes")
    batch, duration, _ = targets.shape
    if duration < 1:
        raise ValueError("Audio must contain at least one sample")
    if lengths is None:
        return loss_fn(targets, estimates).reshape(batch)

    rel_lengths = torch.as_tensor(lengths, device=targets.device)
    if rel_lengths.ndim != 1 or rel_lengths.numel() != batch:
        raise ValueError("lengths must contain one relative duration per utterance")
    if not torch.isfinite(rel_lengths).all() or torch.any(rel_lengths <= 0) or torch.any(rel_lengths > 1):
        raise ValueError("relative lengths must be finite values in (0, 1]")
    sizes = torch.round(rel_lengths * duration).long().clamp_(min=1, max=duration)
    if torch.all(sizes == duration):
        return loss_fn(targets, estimates).reshape(batch)

    return torch.cat([
        loss_fn(targets[index:index + 1, :valid_samples],
                estimates[index:index + 1, :valid_samples]).reshape(1)
        for index, valid_samples in enumerate(sizes.tolist())
    ])
