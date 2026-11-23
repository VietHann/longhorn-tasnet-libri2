"""GPU-memory-bounded *offline* separation with overlap-add speaker alignment.

This is not a causal/streaming model: bidirectional Longhorn sees a finite
context in every chunk, so chunked output may differ from full-file output.
"""

import itertools

import torch


def _permutation_for_overlap(reference, candidate, eps=1e-8):
    """Find the channel order with the highest waveform cosine similarity."""
    speakers = reference.size(-1)
    if speakers == 1:
        return (0,)
    if reference.square().sum() <= eps or candidate.square().sum() <= eps:
        return tuple(range(speakers))
    dot = reference.transpose(0, 1) @ candidate
    reference_norm = reference.square().sum(dim=0).sqrt()
    candidate_norm = candidate.square().sum(dim=0).sqrt()
    similarity = dot / (reference_norm[:, None] * candidate_norm[None, :]).clamp_min(eps)
    permutations = itertools.permutations(range(speakers))
    return max(permutations, key=lambda perm: sum(similarity[i, j].item() for i, j in enumerate(perm)))


@torch.no_grad()
def separate_in_chunks(waveform, separate_fn, *, chunk_samples, overlap_samples, num_speakers):
    """Separate mono [T] audio on CPU while only sending chunks to the model.

    separate_fn accepts [1, T] and returns [1, T, num_speakers].
    Returned audio has shape [T, num_speakers] on CPU.
    """
    if waveform.ndim != 1:
        raise ValueError("waveform must contain one channel [time]")
    if chunk_samples <= 0 or not (0 < overlap_samples < chunk_samples):
        raise ValueError("require 0 < overlap_samples < chunk_samples")
    if num_speakers not in (2, 3):
        raise ValueError("num_speakers must be 2 or 3")
    length = waveform.numel()
    if length == 0:
        raise ValueError("Cannot separate an empty audio file")
    waveform = waveform.detach().float().cpu()

    def predict(start, end):
        part = separate_fn(waveform[None, start:end])
        if part.ndim != 3 or part.shape != (1, end - start, num_speakers):
            raise ValueError(f"unexpected model output shape {tuple(part.shape)}")
        if not torch.isfinite(part).all():
            raise FloatingPointError("Model produced non-finite audio")
        return part[0].float().cpu()

    if length <= chunk_samples:
        return predict(0, length)

    stride = chunk_samples - overlap_samples
    positions = [0]
    while positions[-1] + chunk_samples < length:
        next_start = min(positions[-1] + stride, length - chunk_samples)
        if next_start <= positions[-1]:
            break
        positions.append(next_start)

    result = torch.zeros((length, num_speakers), dtype=torch.float32)
    weight_sum = torch.zeros((length, 1), dtype=torch.float32)
    previous_end = 0
    for i, start in enumerate(positions):
        end = min(length, start + chunk_samples)
        estimate = predict(start, end)
        overlap = max(0, previous_end - start)
        if overlap:
            prior = result[start:previous_end] / weight_sum[start:previous_end].clamp_min(1e-8)
            order = _permutation_for_overlap(prior, estimate[:overlap])
            estimate = estimate[:, list(order)]

        weight = torch.ones((end - start, 1), dtype=torch.float32)
        if i > 0 and overlap:
            fade_in = torch.linspace(0, 1, overlap + 2, dtype=torch.float32)[1:-1]
            weight[:overlap] *= fade_in[:, None]
        if i + 1 < len(positions):
            right_overlap = end - positions[i + 1]
            fade_out = torch.linspace(0, 1, right_overlap + 2, dtype=torch.float32)[1:-1]
            weight[-right_overlap:] *= fade_out.flip(0)[:, None]

        result[start:end] += estimate * weight
        weight_sum[start:end] += weight
        previous_end = end

    if (weight_sum <= 0).any():
        raise RuntimeError("Overlap-add left uncovered samples")
    return result / weight_sum
