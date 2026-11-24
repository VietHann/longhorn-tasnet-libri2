"""
Longhorn Online Selective Scan Interface.

This is the Longhorn equivalent of Mamba's selective_scan_interface.py.
It provides CUDA-accelerated and pure-PyTorch reference implementations
of the Longhorn online selective scan.

===========================================================================
Mapping from Mamba → Longhorn (parameter-by-parameter):
===========================================================================

  Mamba selective_scan_fn(u, delta, A, B, C, D, z, delta_bias, delta_softplus)
                                    ↓ ↓ ↓ ↓ ↓ ↓          ↓       ↓
  Longhorn  online_scan_fn(u,  T,  -, K, Q, D, z, t_bias,  -)

  ┌──────────────┬────────────────────────────────────────────────────────┐
  │ Mamba param   │ Longhorn equivalent + explanation                     │
  ├──────────────┼────────────────────────────────────────────────────────┤
  │ delta (B,D,L) │ T (B,D,L) — raw time gate (before sigmoid+norm)      │
  │ A (D,N)       │ REMOVED — forget gate is fully data-dependent via K   │
  │ B (B,N,L)     │ K (B,N,L) — key: controls forget AND input gates     │
  │ C (B,N,L)     │ Q (B,N,L) — query: extracts info from state          │
  │ delta_bias (D) │ t_bias (D) — bias for time gate                      │
  │ delta_softplus │ REMOVED — uses sigmoid + normalization instead       │
  └──────────────┴────────────────────────────────────────────────────────┘

===========================================================================
Recurrence comparison:
===========================================================================

  Mamba (per state n, per time t):
    Δ_t = softplus(delta_raw + delta_bias)
    Ā_t = exp(Δ_t * A_n)              ← fixed A, modulated by Δ
    x_{n,t} = Ā_t * x_{n,t-1} + Δ_t * B_{n,t} * u_t
    y_t = Σ_n C_{n,t} * x_{n,t} + D * u_t

  Longhorn (per state n, per time t):
    T_t = sigmoid(T_raw_t + t_bias)
    T_t = T_t / (1 + T_t * Σ_n K²_{n,t})   ← normalization for stability
    x_{n,t} = (1 - T_t * K²_{n,t}) * x_{n,t-1} + T_t * u_t * K_{n,t}
    y_t = Σ_n Q_{n,t} * x_{n,t} + D * u_t

  Key insight: K plays DUAL role (forget gate via K² AND input via u*K),
  whereas Mamba's B and C have separate roles (input vs output).

===========================================================================
Gradient difference (backward pass):
===========================================================================

  Mamba: dA, dB, dC are independent gradients.

  Longhorn: T and K are coupled via normalization T/(1 + T*||K||²).
  The CUDA backward returns an extra dTK tensor. The corrected gradient is:
    dK_final = dK_direct + Σ_d(dTK) * 2 * K

Reference: "State Space Models Are Amortized Online Learners"
           https://github.com/Cranial-XIX/longhorn
"""

import torch
import torch.nn.functional as F
from einops import rearrange

try:
    import online_selective_scan_cuda
except ImportError:
    online_selective_scan_cuda = None


# ---------------------------------------------------------------------------
#  Gradient helper: correct dK for T-K coupling in normalization
# ---------------------------------------------------------------------------

@torch.jit.script
def get_dk(dTK: torch.Tensor, dK: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Correct dK gradient for the T-K coupling in normalization.

    Because T_norm = T / (1 + T * ||K||²), the gradient of T_norm w.r.t. K
    introduces a cross-term dTK that must be folded back into dK:

        dK_corrected = dK + sum_over_d(dTK) * 2 * K

    This has no equivalent in Mamba's backward (since Mamba's A is not
    coupled with B or C through any normalization).
    """
    return dK + dTK.sum(1, keepdim=True).unsqueeze(1) * 2.0 * K


# ---------------------------------------------------------------------------
#  Autograd Function: wraps online_selective_scan_cuda
# ---------------------------------------------------------------------------
#  Compare with Mamba's SelectiveScanFn which wraps selective_scan_cuda:
#    Mamba:    selective_scan_cuda.fwd(u, delta, A, B, C, D, z, delta_bias, delta_softplus)
#    Longhorn: online_selective_scan_cuda.online_fwd(u, Q, K, T, D, t_bias, z)
# ---------------------------------------------------------------------------

class SelectiveScanOnline7Fn(torch.autograd.Function):
    """Autograd wrapper for the Longhorn online selective scan CUDA kernel.

    Compared to Mamba's SelectiveScanFn:
    - Takes (u, Q, K, T, D, t_bias) instead of (u, delta, A, B, C, D, delta_bias)
    - No delta_softplus flag (sigmoid+norm is handled in the kernel)
    - Backward returns extra dTK for gradient correction
    - No gradient for A (since A doesn't exist in Longhorn)
    """

    @staticmethod
    def forward(ctx, u, Q, K, T, D=None, t_bias=None, z=None, return_last_state=False):
        # Ensure contiguity (same pattern as Mamba's SelectiveScanFn)
        if u.stride(-1) != 1:
            u = u.contiguous()
        if T.stride(-1) != 1:
            T = T.contiguous()
        if z is not None and z.stride(-1) != 1:
            z = z.contiguous()

        # Add group dimension if needed: (B, N, L) → (B, 1, N, L)
        # Same pattern as Mamba handling B/C: 3D → 4D
        if K.dim() == 3:
            K = rearrange(K, "b dstate l -> b 1 dstate l")
            ctx.squeeze_K = True
        if Q.dim() == 3:
            Q = rearrange(Q, "b dstate l -> b 1 dstate l")
            ctx.squeeze_Q = True

        if K.stride(-1) != 1:
            K = K.contiguous()
        if Q.stride(-1) != 1:
            Q = Q.contiguous()

        # CUDA forward
        # Mamba equivalent: selective_scan_cuda.fwd(u, delta, A, B, C, D, z, delta_bias, delta_softplus)
        out, x, *rest = online_selective_scan_cuda.online_fwd(u, Q, K, T, D, t_bias, z)

        ctx.has_z = z is not None
        ctx.return_last_state = return_last_state
        last_state = x[:, :, -1, 1::2]  # (batch, dim, dstate)
        # Mamba saves: (u, delta, A, B, C, D, [z], delta_bias, x, [out])
        # Longhorn saves: (u, Q, K, T, D, t_bias, x, z, out)
        ctx.save_for_backward(u, Q, K, T, D, t_bias, x, z, out)

        if not ctx.has_z:
            return out if not return_last_state else (out, last_state)
        else:
            out_z = rest[0]
            return out_z if not return_last_state else (out_z, last_state)

    @staticmethod
    def backward(ctx, dout, *args):
        if ctx.return_last_state:
            raise NotImplementedError(
                "backward with return_last_state is not implemented"
            )
        u, Q, K, T, D, t_bias, x, z, out = ctx.saved_tensors
        if dout.stride(-1) != 1:
            dout = dout.contiguous()

        # CUDA backward
        # Mamba: du, ddelta, dA, dB, dC, dD, ddelta_bias, *rest = selective_scan_cuda.bwd(...)
        # Longhorn: du, dQ, dK, dT, dD, dz, dt_bias, dTK = online_bwd(...)
        #           ↑ NO dA (A doesn't exist)   ↑ EXTRA dTK (T-K coupling)
        du, dQ, dK, dT, dD, dz, dt_bias, dTK = online_selective_scan_cuda.online_bwd(
            u, Q, K, T, D, t_bias, z, dout, x, out, None
        )

        # Apply gradient correction for T-K coupling — unique to Longhorn
        # (Mamba has no equivalent; dA, dB, dC are independent)
        dK = get_dk(dTK, dK, K).to(K)

        # Unsqueeze if we squeezed earlier
        dK = dK.squeeze(1) if getattr(ctx, "squeeze_K", False) else dK
        dQ = dQ.squeeze(1) if getattr(ctx, "squeeze_Q", False) else dQ

        # Mamba returns: (du, ddelta, dA, dB, dC, dD, dz, ddelta_bias, None, None)
        # Longhorn returns: (du, dQ, dK, dT, dD, dt_bias, dz, None)
        return (
            du, dQ, dK, dT,
            dD if D is not None else None,
            dt_bias,
            dz if z is not None else None,
            None,  # return_last_state
        )


# ---------------------------------------------------------------------------
#  Convenience wrappers (like Mamba's selective_scan_fn)
# ---------------------------------------------------------------------------

def selective_scan_online7_fn(u, Q, K, T, D=None, t_bias=None, z=None,
                              return_last_state=False):
    """Longhorn online selective scan — CUDA accelerated.

    This is the Longhorn equivalent of Mamba's selective_scan_fn().

    Args:
        u:     (B, D, L)   input signal         [same as Mamba]
        Q:     (B, N, L)   query vectors         [replaces C in Mamba]
        K:     (B, N, L)   key vectors           [replaces B in Mamba, also replaces A]
        T:     (B, D, L)   raw time gate         [replaces delta in Mamba]
        D:     (D,)        skip connection        [same as Mamba]
        t_bias:(D,)        time gate bias         [replaces delta_bias in Mamba]
        z:     (B, D, L)   optional gating        [same as Mamba]
        return_last_state: bool                   [same as Mamba]

    Returns:
        out:        (B, D, L)
        last_state: (B, D, N) [optional]
    """
    length = u.size(-1)
    # The upstream backward kernel subtracts an unsigned thread index from
    # the tail length when guarding gradient stores. A tail shorter than
    # one thread block can wrap that check and write past dQ or dK.
    padding = 0
    if torch.is_grad_enabled() and not return_last_state:
        if 0 < length < 32:
            padding = 32 - length
        elif length > 1024:
            tail = length % 2048
            if 0 < tail < 128:
                padding = 128 - tail

    if not padding:
        return SelectiveScanOnline7Fn.apply(u, Q, K, T, D, t_bias, z, return_last_state)

    # A right tail with zero keys leaves the recurrent state unchanged.
    # The slice drops the synthetic outputs before the rest of the model.
    u, Q, K, T = (F.pad(value, (0, padding)) for value in (u, Q, K, T))
    if z is not None:
        z = F.pad(z, (0, padding))
    return SelectiveScanOnline7Fn.apply(u, Q, K, T, D, t_bias, z, False)[..., :length]


# ---------------------------------------------------------------------------
#  Pure-PyTorch reference (like Mamba's selective_scan_ref)
# ---------------------------------------------------------------------------

def selective_scan_online7_ref(u, q, k, dt, D=None, t_bias=None, z=None,
                               return_last_state=False):
    """Pure-PyTorch reference implementation of Longhorn online selective scan.

    Use when online_selective_scan_cuda is not available. Numerically equivalent
    to the CUDA version but O(L) sequential (no parallelism over time steps).

    Compare with Mamba's selective_scan_ref:
    ┌──────────────────────────────────┬──────────────────────────────────────┐
    │ Mamba selective_scan_ref          │ Longhorn selective_scan_online7_ref  │
    ├──────────────────────────────────┼──────────────────────────────────────┤
    │ delta = softplus(delta + bias)   │ T = sigmoid(T + bias)               │
    │                                  │ T = T / (1 + T * ||K||²)            │
    │ dA = exp(delta * A)              │ forget = 1 - T * K²                 │
    │ dBu = delta * B * u              │ input = T * u * K                   │
    │ x = dA * x + dBu                │ x = forget * x + input              │
    │ y = C^T * x                      │ y = Q^T * x                         │
    └──────────────────────────────────┴──────────────────────────────────────┘
    """
    dtype_in = u.dtype
    u = u.float()
    q = q.float()
    k = k.float()
    dt = dt.float()

    # Apply bias (same position as Mamba's delta_bias)
    if t_bias is not None:
        dt = dt + t_bias.float()[..., None]

    # Activation: sigmoid instead of Mamba's softplus
    dt = torch.sigmoid(dt)
    # Normalization: T / (1 + T * ||K||²)
    # This ensures forget gate (1 - T*K²) ≥ 0 for stability.
    # Mamba has no equivalent — exp(delta*A) is inherently ≥ 0 since A < 0.
    dt = dt / (1 + dt * k.square().sum(dim=-2, keepdim=True))

    # Recur with per-time-step gates. Do NOT materialize [B, D, L, N]
    # tensors: they can consume hundreds of MiB even for a short recording.
    # This reference remains sequential; production training should use CUDA.
    batch, dim, seqlen = u.shape
    dstate = q.shape[1]
    x = u.new_zeros((batch, dim, dstate))
    ys = []

    for i in range(seqlen):
        k_t = k[:, :, i].unsqueeze(1)        # (B, 1, N)
        dt_t = dt[:, :, i].unsqueeze(-1)     # (B, D, 1)
        x = (1 - dt_t * k_t.square()) * x + (dt_t * u[:, :, i].unsqueeze(-1)) * k_t
        ys.append((x * q[:, :, i].unsqueeze(1)).sum(dim=-1))

    last_state = x
    y = torch.stack(ys, dim=-1)              # (B, D, L)

    # Skip connection (identical to Mamba)
    out = y if D is None else y + u * rearrange(D, "d -> d 1")

    # z-gating (identical to Mamba)
    if z is not None:
        out = out * F.silu(z.float())

    out = out.to(dtype=dtype_in)
    return out if not return_last_state else (out, last_state)


# ---------------------------------------------------------------------------
#  Utility: RMSNorm reference (used by bilonghorn.py for per-direction norm)
# ---------------------------------------------------------------------------
#  This has no equivalent in Mamba's selective_scan_interface.py because
#  Mamba doesn't apply per-direction normalization.

def rms_norm_ref(x, weight, eps=1e-6):
    """Reference RMSNorm: x * weight / sqrt(mean(x²) + eps)."""
    rstd = torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + eps)
    return (x * rstd * weight).to(x.dtype)
