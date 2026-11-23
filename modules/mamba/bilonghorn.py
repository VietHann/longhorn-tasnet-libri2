"""
Bidirectional Longhorn module for speech separation.

This is the Longhorn equivalent of Mamba's bimamba.py.
It replaces Mamba's selective scan with Longhorn's online selective scan,
while preserving the same high-level architecture (in_proj → conv1d →
x_proj → SSM scan → out_proj).

===========================================================================
Line-by-line mapping: class Mamba (bimamba.py) → class Longhorn (this file)
===========================================================================

  ┌─────────────────────┬───────────────────────┬──────────────────────────┐
  │ Component            │ Mamba (bimamba.py)     │ Longhorn (this file)     │
  ├─────────────────────┼───────────────────────┼──────────────────────────┤
  │ __init__ params      │                       │                          │
  │   A matrix           │ A_log (D,N) learnable │ REMOVED entirely         │
  │   A backward         │ A_b_log (D,N)         │ REMOVED entirely         │
  │   Per-dir norm       │ —                     │ norm_weight (D,)         │
  │   Per-dir norm bwd   │ —                     │ norm_weight_b (D,)       │
  │   use_norm flag      │ —                     │ use_norm=True            │
  │                      │                       │                          │
  │ __init__ dt_bias     │                       │                          │
  │   activation         │ softplus              │ sigmoid                  │
  │   inverse init       │ dt + log(-expm1(-dt)) │ log(dt / (1-dt))         │
  │                      │                       │                          │
  │ x_proj outputs       │ [dt_rank, B, C]       │ [dt_rank, K, Q]          │
  │   B → K role         │ input matrix          │ forget + input (dual)    │
  │   C → Q role         │ output matrix         │ query (output)           │
  │                      │                       │                          │
  │ forward scan         │ selective_scan_fn(     │ selective_scan_online7(  │
  │                      │   u,delta,A,B,C,D,z,  │   u,Q,K,T,D,t_bias,     │
  │                      │   delta_bias,softplus) │   z=None)                │
  │                      │                       │                          │
  │ forward fast_path    │ mamba_inner_fn_no_out  │ _run_direction (unfused) │
  │   (fused kernel)     │ (fully fused in CUDA)  │ (sequential ops + CUDA)  │
  │                      │                       │                          │
  │ forward z-gate       │ Inside scan kernel    │ After combining dirs     │
  │ forward per-dir norm │ —                     │ RMSNorm before combine   │
  │ forward combine      │ out_z_f + out_z_b     │ norm_f + norm_b then *z  │
  └─────────────────────┴───────────────────────┴──────────────────────────┘

Bidirectional modes (bilonghorn_type):
  "none" — Unidirectional Longhorn
  "v1"   — Bidirectional, shared params (flip sequence for backward)
  "v2"   — Bidirectional, separate conv/proj/D per direction (more capacity)

  In Mamba's bimamba.py, these are called bimamba_type "none"/"v1"/"v2".
  The v2 mode is used by default in both Mamba-TasNet and LongHorn-TasNet.

References:
  - Longhorn: "State Space Models Are Amortized Online Learners"
    https://github.com/Cranial-XIX/longhorn
  - biMamba (Vim): https://github.com/hustvl/Vim
"""

import math
import os
import warnings
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor

from einops import rearrange, repeat

try:
    from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
except ImportError:
    causal_conv1d_fn, causal_conv1d_update = None, None

try:
    from modules.mamba.longhorn_scan_interface import (
        selective_scan_online7_fn,
        selective_scan_online7_ref,
        rms_norm_ref,
    )
except ImportError:
    selective_scan_online7_fn = None
    selective_scan_online7_ref = None
    rms_norm_ref = None

try:
    import online_selective_scan_cuda
except ImportError:
    online_selective_scan_cuda = None

try:
    from mamba_ssm.ops.triton.layernorm import RMSNorm, layer_norm_fn, rms_norm_fn
except ImportError:
    RMSNorm, layer_norm_fn, rms_norm_fn = None, None, None


# ---------------------------------------------------------------------------
#  dt_proj initialization: Longhorn uses inverse-sigmoid (logit)
# ---------------------------------------------------------------------------
#  Compare Mamba's dt_proj initialization inside Mamba.__init__:
#    dt = torch.exp(rand * (log(dt_max) - log(dt_min)) + log(dt_min))
#    inv_dt = dt + torch.log(-torch.expm1(-dt))    ← inverse softplus
#
#  Longhorn changes only the last line:
#    inv_dt = torch.log(dt / (1 - dt))              ← inverse sigmoid (logit)
#
#  This is because Mamba applies softplus(delta) to get positive step size,
#  while Longhorn applies sigmoid(T) to get T ∈ (0, 1) before normalization.
# ---------------------------------------------------------------------------

def _init_dt_proj(dt_proj, d_inner, dt_rank, dt_scale, dt_init, dt_min, dt_max,
                  dt_init_floor, factory_kwargs):
    """Initialize the time-gate projection for Longhorn.

    Identical to Mamba's dt_proj init EXCEPT the inverse function:
    - Mamba:    inv_dt = dt + log(-expm1(-dt))     (inverse softplus)
    - Longhorn: inv_dt = log(dt / (1 - dt))        (inverse sigmoid / logit)
    """
    dt_init_std = dt_rank**-0.5 * dt_scale
    if dt_init == "constant":
        nn.init.constant_(dt_proj.weight, dt_init_std)
    elif dt_init == "random":
        nn.init.uniform_(dt_proj.weight, -dt_init_std, dt_init_std)
    else:
        raise NotImplementedError

    dt = torch.exp(
        torch.rand(d_inner, **factory_kwargs)
        * (math.log(dt_max) - math.log(dt_min))
        + math.log(dt_min)
    ).clamp(min=dt_init_floor)

    # Inverse sigmoid (logit) — Mamba uses inverse softplus here
    inv_dt = torch.log(dt / (1 - dt).clamp(min=1e-8))
    with torch.no_grad():
        dt_proj.bias.copy_(inv_dt)
    dt_proj.bias._no_reinit = True


class Longhorn(nn.Module):
    """Bidirectional Longhorn SSM module.

    This class mirrors Mamba (from bimamba.py) but replaces:
    - The learnable A matrix with data-dependent forget gates via K
    - softplus(delta) with sigmoid(T) + normalization
    - [dt, B, C] projection with [dt, K, Q] projection
    - Per-direction z-gating with post-combine z-gating
    - No per-direction norm with learnable RMSNorm per direction

    The forward pipeline for each direction:
        x → causal_conv1d + SiLU
          → x_proj → [dt_rank_feats, K, Q]    (Mamba: [dt_rank, B, C])
          → dt_proj(dt_rank_feats) → T          (Mamba: → delta)
          → online_scan(x, Q, K, T, D, t_bias)  (Mamba: selective_scan(x, delta, A, B, C, D, z))
          → y  (raw, no z-gating)                (Mamba: out_z, already z-gated)

    Bidirectional combination:
        y_f = RMSNorm(scan_fwd, w_f)            (Mamba: no norm)
        y_b = RMSNorm(scan_bwd, w_b)            (Mamba: no norm)
        combined = y_f + y_b                     (Mamba: out_z_f + out_z_b)
        out = out_proj(combined * SiLU(z))       (Mamba: F.linear(out_z_f+out_z_b))
    """

    def __init__(
        self,
        d_model,
        d_state=16,
        d_conv=4,
        expand=2,
        dt_rank="auto",
        dt_min=0.001,
        dt_max=0.1,
        dt_init="random",
        dt_scale=1.0,
        dt_init_floor=1e-4,
        conv_bias=True,
        bias=False,
        use_fast_path=True,
        layer_idx=None,
        device=None,
        dtype=None,
        bilonghorn_type="v2",
        if_divide_out=False,
        init_layer_scale=None,
        use_norm=True,
        use_scalar_gate=False,
        shared_fusion_gate_f=None,
    ):
        factory_kwargs = {"device": device, "dtype": dtype}
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        self.d_inner = int(self.expand * self.d_model)
        self.dt_rank = math.ceil(self.d_model / 16) if dt_rank == "auto" else dt_rank
        self.use_fast_path = use_fast_path
        self.layer_idx = layer_idx
        self.bilonghorn_type = bilonghorn_type
        self.if_divide_out = if_divide_out
        self.use_norm = use_norm
        self.use_scalar_gate = use_scalar_gate
        if use_scalar_gate:
            if bilonghorn_type not in ("v1", "v2"):
                raise ValueError("LDF requires bidirectional Longhorn")
            if not use_norm:
                raise ValueError("LDF requires per-direction RMSNorm")
            # All Longhorn blocks receive the same Parameter from the parent.
            self.fusion_gate_f = (
                shared_fusion_gate_f
                if shared_fusion_gate_f is not None
                else nn.Parameter(torch.zeros((), **factory_kwargs))
            )
        else:
            self.register_parameter("fusion_gate_f", None)

        self.init_layer_scale = init_layer_scale
        if init_layer_scale is not None:
            self.gamma = nn.Parameter(
                init_layer_scale * torch.ones((d_model)), requires_grad=True
            )

        # ======================== SHARED LAYERS ========================
        # (Identical structure to Mamba.__init__)

        # in_proj: (d_model) → (2 * d_inner) for x and z branches
        self.in_proj = nn.Linear(self.d_model, self.d_inner * 2, bias=bias,
                                 **factory_kwargs)

        # Depthwise causal conv1d
        self.conv1d = nn.Conv1d(
            in_channels=self.d_inner,
            out_channels=self.d_inner,
            bias=conv_bias,
            kernel_size=d_conv,
            groups=self.d_inner,
            padding=d_conv - 1,
            **factory_kwargs,
        )

        self.activation = "silu"
        self.act = nn.SiLU()

        # x_proj: d_inner → [dt_rank, d_state, d_state]
        #   Mamba:    output semantics = [dt_rank, B(input), C(output)]
        #   Longhorn: output semantics = [dt_rank, K(key),   Q(query)]
        self.x_proj = nn.Linear(
            self.d_inner, self.dt_rank + self.d_state * 2, bias=False,
            **factory_kwargs,
        )

        # dt_proj: low-rank → d_inner for time gate
        self.dt_proj = nn.Linear(self.dt_rank, self.d_inner, bias=True,
                                 **factory_kwargs)
        _init_dt_proj(self.dt_proj, self.d_inner, self.dt_rank, dt_scale,
                      dt_init, dt_min, dt_max, dt_init_floor, factory_kwargs)

        self._dt_init_kwargs = dict(
            dt_scale=dt_scale, dt_init=dt_init, dt_min=dt_min,
            dt_max=dt_max, dt_init_floor=dt_init_floor,
        )

        # ============= KEY DIFFERENCE: NO A_log PARAMETER =============
        # Mamba has:
        #   A = repeat(arange(1, d_state+1), "n -> d n", d=d_inner)
        #   self.A_log = nn.Parameter(torch.log(A))   ← learnable (D, N)
        #
        # Longhorn REMOVES this entirely. The forget gate is:
        #   1 - T * K²  (fully data-dependent, no fixed A)
        #
        # This saves d_inner * d_state parameters per direction.
        # ==============================================================

        # D "skip" parameter (same as Mamba)
        self.D = nn.Parameter(torch.ones(self.d_inner, device=device))
        self.D._no_weight_decay = True

        # ========= NEW: Per-direction RMSNorm (not in Mamba) ==========
        # Mamba doesn't normalize each direction's output before combining.
        # Longhorn adds learnable RMSNorm weights to stabilize training.
        # ==============================================================
        if use_norm:
            self.norm_weight = nn.Parameter(torch.ones(self.d_inner, **factory_kwargs))
        else:
            self.register_parameter('norm_weight', None)

        # =============== BACKWARD-DIRECTION LAYERS (v2) ===============
        # Same structure as Mamba's bimamba_type=="v2" block,
        # but WITHOUT A_b_log.
        if bilonghorn_type == "v2":
            self.conv1d_b = nn.Conv1d(
                in_channels=self.d_inner,
                out_channels=self.d_inner,
                bias=conv_bias,
                kernel_size=d_conv,
                groups=self.d_inner,
                padding=d_conv - 1,
                **factory_kwargs,
            )
            self.x_proj_b = nn.Linear(
                self.d_inner, self.dt_rank + self.d_state * 2, bias=False,
                **factory_kwargs,
            )
            self.dt_proj_b = nn.Linear(self.dt_rank, self.d_inner, bias=True,
                                       **factory_kwargs)
            _init_dt_proj(self.dt_proj_b, self.d_inner, self.dt_rank, dt_scale,
                          dt_init, dt_min, dt_max, dt_init_floor, factory_kwargs)

            # Mamba also has D_b here — same
            self.D_b = nn.Parameter(torch.ones(self.d_inner, device=device))
            self.D_b._no_weight_decay = True

            # Mamba does NOT have norm_weight_b — this is new
            if use_norm:
                self.norm_weight_b = nn.Parameter(
                    torch.ones(self.d_inner, **factory_kwargs)
                )
            else:
                self.register_parameter('norm_weight_b', None)

        elif bilonghorn_type == "v1" and use_norm:
            # v1 shares all scan params but has separate norm weights
            self.norm_weight_b = nn.Parameter(
                torch.ones(self.d_inner, **factory_kwargs)
            )

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias,
                                  **factory_kwargs)

    def reinit_dt_proj(self):
        """Re-apply inverse-sigmoid initialization for dt_proj biases.

        Called after reset_layer_recursively() to restore the special
        Longhorn bias initialization that nn.Linear.reset_parameters() destroys.
        """
        fk = {"device": self.dt_proj.weight.device, "dtype": self.dt_proj.weight.dtype}
        _init_dt_proj(self.dt_proj, self.d_inner, self.dt_rank,
                      **self._dt_init_kwargs, factory_kwargs=fk)
        if self.bilonghorn_type == "v2":
            _init_dt_proj(self.dt_proj_b, self.d_inner, self.dt_rank,
                          **self._dt_init_kwargs, factory_kwargs=fk)

    # --------------------------------------------------------------------- #
    #  Core: run one direction of the Longhorn scan
    # --------------------------------------------------------------------- #
    #  Compare with Mamba's forward slow path (lines 272-315 in bimamba.py):
    #    x → conv1d+SiLU → x_proj → [dt,B,C] → dt_proj → delta
    #    → selective_scan_fn(x, delta, A, B, C, D, z, delta_bias, softplus)
    #
    #  Longhorn's _run_direction:
    #    x → conv1d+SiLU → x_proj → [dt,K,Q] → dt_proj → T
    #    → selective_scan_online7(x, Q, K, T, D, t_bias, z=None)
    #
    #  Key differences:
    #    1. No A parameter passed to scan
    #    2. z=None (z-gating happens after combining directions)
    #    3. No delta_softplus flag (sigmoid+norm handled in kernel)
    #    4. Forced FP32 for numerical stability
    # --------------------------------------------------------------------- #

    def _run_direction(self, x, conv1d_mod, x_proj_mod, dt_proj_mod, D_param, seqlen):
        """Run one direction of the Longhorn scan.

        Returns raw SSM output (B, D, L) — no z-gating, no norm.
        """
        # 1) Depthwise causal conv1d + SiLU (identical to Mamba)
        if causal_conv1d_fn is not None:
            x = causal_conv1d_fn(
                x=x,
                weight=rearrange(conv1d_mod.weight, "d 1 w -> d w"),
                bias=conv1d_mod.bias,
                activation=self.activation,
            ).contiguous()
        else:
            x = self.act(conv1d_mod(x)[..., :seqlen]).contiguous()

        # 2) Project to [dt_rank_feats, K, Q]
        # Mamba: x_dbl → [dt_rank, B, C]  with B=input matrix, C=output matrix
        # Longhorn: x_dbl → [dt_rank, K, Q] with K=key (dual role), Q=query
        x_dbl = x_proj_mod(rearrange(x, "b d l -> (b l) d"))
        dt_rank_feats, K, Q = torch.split(
            x_dbl, [self.dt_rank, self.d_state, self.d_state], dim=-1
        )

        # 3) Low-rank projection for time gate T
        # Mamba: dt = dt_proj.weight @ dt_rank.t() → delta (raw, before softplus)
        # Longhorn: T = dt_proj.weight @ dt_rank.t() → T (raw, before sigmoid+norm)
        T = dt_proj_mod.weight @ dt_rank_feats.t()
        T = rearrange(T, "d (b l) -> b d l", l=seqlen).contiguous()

        # 4) Reshape K, Q for the scan kernel
        # Mamba: B = rearrange(B, "(b l) dstate -> b dstate l", l=seqlen)
        #        C = rearrange(C, "(b l) dstate -> b dstate l", l=seqlen)
        K = rearrange(K, "(b l) n -> b n l", l=seqlen).contiguous()
        Q = rearrange(Q, "(b l) n -> b n l", l=seqlen).contiguous()

        # 5) Longhorn online selective scan
        # ─── CRITICAL DIFFERENCE FROM MAMBA ───
        # Mamba:    selective_scan_fn(x, delta, A, B, C, D, z=z,
        #                            delta_bias=..., delta_softplus=True)
        # Longhorn: selective_scan_online7_fn(x, Q, K, T, D=D, t_bias=..., z=None)
        #
        # Notable: z=None here — z-gating is deferred to after combining
        # directions (in forward()). Mamba fuses z-gating inside the kernel.
        #
        # Forced FP32: The sigmoid + normalization + recurrence is less
        # numerically stable than Mamba's softplus + exp(delta*A), so we
        # disable autocast and run in FP32.
        backend = os.environ.get("LONGHORN_SCAN_BACKEND", "auto").lower()
        if backend not in ("auto", "cuda", "reference"):
            raise ValueError("LONGHORN_SCAN_BACKEND must be auto, cuda or reference")
        cuda_available = (
            x.is_cuda and online_selective_scan_cuda is not None
            and selective_scan_online7_fn is not None
        )
        if backend == "cuda" and not cuda_available:
            raise RuntimeError(
                "Longhorn CUDA scan requested but online_selective_scan_cuda "
                "is missing or the input is not on CUDA. Build/install the "
                "matching extension or choose LONGHORN_SCAN_BACKEND=reference."
            )
        if backend != "reference" and cuda_available:
            dev_type = x.device.type
            with torch.amp.autocast(device_type=dev_type, enabled=False):
                y = selective_scan_online7_fn(
                    x.float().contiguous(),
                    Q.float().contiguous(),
                    K.float().contiguous(),
                    T.float().contiguous(),
                    D=D_param.float(),
                    t_bias=dt_proj_mod.bias.float(),
                    z=None,
                    return_last_state=False,
                )
            y = y.to(dtype=x.dtype)
        else:
            if selective_scan_online7_ref is None:
                raise RuntimeError("Longhorn reference scan is unavailable")
            if x.is_cuda and backend == "auto" and not getattr(self, "_warned_slow_scan", False):
                warnings.warn(
                    "Longhorn CUDA extension not found; using sequential PyTorch "
                    "reference scan on GPU (very slow and memory intensive). "
                    "Set LONGHORN_SCAN_BACKEND=cuda to require the fast kernel.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                self._warned_slow_scan = True
            y = selective_scan_online7_ref(
                x,
                Q.to(dtype=x.dtype),
                K.to(dtype=x.dtype),
                T.to(dtype=x.dtype),
                D=D_param.float(),
                t_bias=dt_proj_mod.bias.float(),
                z=None,
                return_last_state=False,
            )
        return y

    # --------------------------------------------------------------------- #
    #  Forward: bidirectional combining
    # --------------------------------------------------------------------- #
    #  Compare with Mamba.forward() in bimamba.py:
    #
    #  MAMBA (v2 fast path):
    #    out_f = mamba_inner_fn_no_out_proj(xz, conv, x_proj, dt_proj, A, D, ...)
    #    out_b = mamba_inner_fn_no_out_proj(xz.flip, conv_b, x_proj_b, dt_proj_b, A_b, D_b, ...)
    #    out = F.linear(out_f + out_b.flip, out_proj.weight, out_proj.bias)
    #    ↑ Note: out_f and out_b are ALREADY z-gated inside the fused kernel
    #
    #  LONGHORN (v2):
    #    y_f = _run_direction(x, conv, x_proj, dt_proj, D)       ← NOT z-gated
    #    y_b = _run_direction(x.flip, conv_b, x_proj_b, dt_proj_b, D_b)  ← NOT z-gated
    #    y_f = RMSNorm(y_f, norm_weight)          ← NEW: per-direction norm
    #    y_b = RMSNorm(y_b, norm_weight_b)        ← NEW: per-direction norm
    #    combined = y_f + y_b
    #    out = out_proj(combined * SiLU(z))        ← z-gating AFTER combining
    # --------------------------------------------------------------------- #

    def _combine_directions(self, y_f, y_b):
        """LDF: one learnable global alpha, complementary backward weight."""
        if self.use_scalar_gate:
            g_f = torch.sigmoid(self.fusion_gate_f)
            g_b = 1.0 - g_f
            return g_f * y_f + g_b * y_b
        return 0.5 * (y_f + y_b) if self.if_divide_out else y_f + y_b

    def forward(self, hidden_states, inference_params=None):
        """
        Args:
            hidden_states: (B, L, D)
        Returns:
            output: (B, L, D)
        """
        batch, seqlen, dim = hidden_states.shape

        # Input projection: (B,L,D) → xz (B, 2*d_inner, L) → x, z
        # (Identical to Mamba)
        xz = rearrange(
            self.in_proj.weight @ rearrange(hidden_states, "b l d -> d (b l)"),
            "d (b l) -> b d l",
            l=seqlen,
        )
        if self.in_proj.bias is not None:
            xz = xz + rearrange(self.in_proj.bias.to(dtype=xz.dtype), "d -> d 1")

        x, z = xz.chunk(2, dim=1)

        # ── MAMBA comparison: at this point Mamba computes A = -exp(A_log) ──
        # ── Longhorn skips this entirely (no A)                             ──

        # ── Bidirectional v2: separate params per direction ──
        if self.bilonghorn_type == "v2":
            y_f = self._run_direction(
                x, self.conv1d, self.x_proj, self.dt_proj, self.D, seqlen
            )
            y_b = self._run_direction(
                x.flip([-1]).contiguous(),
                self.conv1d_b, self.x_proj_b, self.dt_proj_b, self.D_b, seqlen
            )
            y_b = y_b.flip([-1])

            y_f = rearrange(y_f, "b d l -> b l d")
            y_b = rearrange(y_b, "b d l -> b l d")

            # Per-direction RMSNorm (NEW — Mamba doesn't have this)
            if self.use_norm:
                y_f = rms_norm_ref(y_f, self.norm_weight)
                y_b = rms_norm_ref(y_b, self.norm_weight_b)

            # Combine directions
            # Mamba: out = F.linear(out_z_f + out_z_b.flip, out_proj.weight, out_proj.bias)
            #        (where out_z already includes z-gating)
            # Longhorn: combine raw outputs, THEN z-gate, THEN out_proj
            combined = self._combine_directions(y_f, y_b)
            out = combined * F.silu(rearrange(z, "b d l -> b l d"))
            out = self.out_proj(out)

        # ── Bidirectional v1: shared params, flip sequence ──
        elif self.bilonghorn_type == "v1":
            y_f = self._run_direction(
                x, self.conv1d, self.x_proj, self.dt_proj, self.D, seqlen
            )
            y_b = self._run_direction(
                x.flip([-1]).contiguous(),
                self.conv1d, self.x_proj, self.dt_proj, self.D, seqlen
            )
            y_b = y_b.flip([-1])

            y_f = rearrange(y_f, "b d l -> b l d")
            y_b = rearrange(y_b, "b d l -> b l d")

            if self.use_norm:
                y_f = rms_norm_ref(y_f, self.norm_weight)
                y_b = rms_norm_ref(y_b, self.norm_weight_b)

            combined = self._combine_directions(y_f, y_b)
            out = combined * F.silu(rearrange(z, "b d l -> b l d"))
            out = self.out_proj(out)

        # ── Unidirectional ──
        else:
            y = self._run_direction(
                x, self.conv1d, self.x_proj, self.dt_proj, self.D, seqlen
            )
            y = rearrange(y, "b d l -> b l d")

            if self.use_norm:
                y = rms_norm_ref(y, self.norm_weight)

            out = y * F.silu(rearrange(z, "b d l -> b l d"))
            out = self.out_proj(out)

        if self.init_layer_scale is not None:
            out = out * self.gamma
        return out

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_conv,
            device=device, dtype=conv_dtype,
        )
        ssm_dtype = self.dt_proj.weight.dtype if dtype is None else dtype
        ssm_state = torch.zeros(
            batch_size, self.d_model * self.expand, self.d_state,
            device=device, dtype=ssm_dtype,
        )
        return conv_state, ssm_state


# ---------------------------------------------------------------------------
#  Block: Pre-norm wrapper (identical to Mamba's Block in bimamba.py)
# ---------------------------------------------------------------------------
#  The Block structure is identical between Mamba and Longhorn.
#  Only the mixer (Longhorn vs Mamba) changes.

class Block(nn.Module):
    """Pre-norm block: Add → LN/RMSNorm → Mixer (Longhorn) → residual.

    Identical to Mamba's Block in bimamba.py. The standard prenorm
    transformer block is LN → Mixer → Add, but here we use
    Add → LN → Mixer for fused_add_norm performance.
    """

    def __init__(
        self, dim, mixer_cls, norm_cls=nn.LayerNorm,
        fused_add_norm=False, residual_in_fp32=False,
    ):
        super().__init__()
        self.residual_in_fp32 = residual_in_fp32
        self.fused_add_norm = fused_add_norm
        self.mixer = mixer_cls(dim)
        self.norm = norm_cls(dim)
        if self.fused_add_norm:
            assert RMSNorm is not None, "RMSNorm import fails"
            assert isinstance(
                self.norm, (nn.LayerNorm, RMSNorm)
            ), "Only LayerNorm and RMSNorm are supported for fused_add_norm"

    def forward(
        self, hidden_states: Tensor, residual: Optional[Tensor] = None,
        inference_params=None,
    ):
        if not self.fused_add_norm:
            residual = (hidden_states + residual) if residual is not None \
                else hidden_states
            hidden_states = self.norm(residual.to(dtype=self.norm.weight.dtype))
            if self.residual_in_fp32:
                residual = residual.to(torch.float32)
        else:
            fused_add_norm_fn = rms_norm_fn if isinstance(self.norm, RMSNorm) \
                else layer_norm_fn
            hidden_states, residual = fused_add_norm_fn(
                hidden_states,
                self.norm.weight,
                self.norm.bias,
                residual=residual,
                prenorm=True,
                residual_in_fp32=self.residual_in_fp32,
                eps=self.norm.eps,
            )
        hidden_states = self.mixer(hidden_states, inference_params=inference_params)
        return hidden_states, residual

    def allocate_inference_cache(self, batch_size, max_seqlen, dtype=None, **kwargs):
        return self.mixer.allocate_inference_cache(
            batch_size, max_seqlen, dtype=dtype, **kwargs
        )
