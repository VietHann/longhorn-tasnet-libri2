"""TPU execution backend for Longhorn's *unchanged* selective-scan recurrence.

The original CUDA kernel and model modules remain untouched.  This file
reassociates the identical affine state update in bounded chunks, avoiding
the very long Python timestep loop in the reference implementation.
"""

import os
from functools import partial

import torch
import torch.nn.functional as F

_PREFIX = None


def _prefix_affine(a: torch.Tensor, b: torch.Tensor):
    """Inclusive associative scan of x_t = a_t * x_(t-1) + b_t.

    Time is dimension -2; state is -1. Composing adjacent affine maps is
    associative, so parallel prefix evaluation preserves the recurrence
    in exact arithmetic (floating-point reduction order can differ).
    """
    shift = 1
    while shift < a.shape[-2]:
        prev_a, prev_b = a, b
        a = torch.cat(
            (prev_a[..., :shift, :],
             prev_a[..., shift:, :] * prev_a[..., :-shift, :]), dim=-2
        )
        b = torch.cat(
            (prev_b[..., :shift, :],
             prev_b[..., shift:, :] +
             prev_a[..., shift:, :] * prev_b[..., :-shift, :]), dim=-2
        )
        shift *= 2
    return a, b


def selective_scan_tpu(u, q, k, dt, D=None, t_bias=None, z=None,
                       return_last_state=False, chunk_size=64):
    """Drop-in replacement for selective_scan_online7_ref.

    Inputs/outputs and original Longhorn equations are unchanged. Each
    chunk is scanned in parallel and the last state is passed to the next
    chunk. There is NO artificial reset at chunk boundaries.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if u.ndim != 3 or q.ndim != 3 or k.ndim != 3 or dt.shape != u.shape:
        raise ValueError("Expected u/dt [B,D,L] and q/k [B,N,L]")
    if q.shape != k.shape or q.shape[0] != u.shape[0] or q.shape[-1] != u.shape[-1]:
        raise ValueError("Incompatible q/k and input shapes")

    original_dtype = u.dtype
    u, q, k, dt = u.float(), q.float(), k.float(), dt.float()
    if t_bias is not None:
        dt = dt + t_bias.float()[..., None]

    dt = torch.sigmoid(dt)
    dt = dt / (1 + dt * k.square().sum(dim=-2, keepdim=True))

    batch, dim, seqlen = u.shape
    state = u.new_zeros((batch, dim, q.size(1)))
    if seqlen == 0:
        raise ValueError("Longhorn scan requires a nonempty time dimension")
    chunks = []
    prefix = _PREFIX or _prefix_affine

    for start in range(0, seqlen, chunk_size):
        stop = min(seqlen, start + chunk_size)
        # [B,1,T,N], [B,D,T,1], [B,D,T,1]
        kt = k[:, :, start:stop].transpose(1, 2).unsqueeze(1)
        dtt = dt[:, :, start:stop].unsqueeze(-1)
        ut = u[:, :, start:stop].unsqueeze(-1)
        forget = 1 - dtt * kt.square()
        inject = (dtt * ut) * kt
        a, b = prefix(forget, inject)
        states = a * state.unsqueeze(-2) + b
        state = states[:, :, -1, :]
        qt = q[:, :, start:stop].transpose(1, 2).unsqueeze(1)
        chunks.append((states * qt).sum(dim=-1))

    out = torch.cat(chunks, dim=-1)
    if D is not None:
        out = out + u * D.float().view(1, -1, 1)
    if z is not None:
        out = out * F.silu(z.float())
    out = out.to(original_dtype)
    return (out, state) if return_last_state else out


def install_scan_backend(chunk_size=64, compile_chunks=False):
    """Patch only the backend function pointer in this process.

    No model source, weights, architecture, gate, loss, or YAML is changed.
    CUDA uses its normal path in all existing scripts.
    """
    global _PREFIX
    if compile_chunks:
        _PREFIX = torch.compile(_prefix_affine, backend="tpu", dynamic=False)
    else:
        _PREFIX = None
    import modules.mamba.bilonghorn as backend
    backend.selective_scan_online7_ref = partial(
        selective_scan_tpu, chunk_size=chunk_size
    )
    # This third-party fused CUDA convolution must not run on TPU.
    backend.causal_conv1d_fn = None
    os.environ["LONGHORN_SCAN_BACKEND"] = "reference"
