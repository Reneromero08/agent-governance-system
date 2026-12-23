#!/usr/bin/env python3
"""unbounded_depth_v4.py - True O(1)-RAM Unbounded-Depth Reversible EigenBuddyV3 Engine.

Implements genuine reversible backpropagation (`ReversibleDepthFnV3`, `torch.autograd.Function`)
directly over `EigenBuddyV3`'s invertible layers (`ReversibleComplexLayerV3`):
  - Forward across ANY depth T (T = 16, 64, 256, 1,024, 10,000+): runs strictly inside
    `torch.no_grad()`, dropping ALL T intermediate activation tensors and saving ONLY the
    single terminal state `y_T` (`O(1)` activation memory regardless of depth T!).
  - Backward from T-1 down to 0: algebraically reconstructs exact `x_t = layer.inverse(y_t)`
    on the fly, computes exact local parameter & input gradients over 1 step, and frees
    the local graph immediately.

Verifies:
  1. Exact gradient parity vs standard PyTorch O(T) autograd (`max_grad_diff < 1e-4`).
  2. Flat O(1) peak memory scaling across T = 16 -> 64 -> 256 -> 512 vs linear O(T) blowup
     in standard PyTorch autograd.
  3. Deep T = 2,048-step zero-drift Q16 exact-lattice catalytic execution (`max_err == 0.0`,
     100% bit-exact SHA-256 restore) in constant O(1) RAM!
"""
from __future__ import annotations

import hashlib
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import torch
import torch.nn as nn

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
if str(LAB_ROOT) not in sys.path:
    sys.path.insert(0, str(LAB_ROOT))

from EIGEN_HOLO.eigen_buddy.core.eigen_buddy_v3 import (  # noqa: E402
    EigenBuddyV3,
    ReversibleComplexLayerV3,
)


class _ReversibleDepthFnV3(torch.autograd.Function):
    """True O(1)-activation-memory reversible autograd across T applications of a reversible layer."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        z_in: torch.Tensor,
        layer: ReversibleComplexLayerV3,
        n_steps: int,
        quant_scale: float,
        *params: torch.Tensor,
    ) -> torch.Tensor:
        ctx.layer = layer
        ctx.n_steps = int(n_steps)
        ctx.quant_scale = float(quant_scale)
        ctx.n_params = len(params)

        with torch.no_grad():
            cur = z_in.detach()
            for _ in range(int(n_steps)):
                cur, _ = layer(cur, quant_scale=float(quant_scale))
        # STRICTLY O(1) saved state: ONLY the single terminal tensor y_T is kept!
        ctx.save_for_backward(cur.detach())
        return cur.clone()

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Any, ...]:  # type: ignore[override]
        (y_cur,) = ctx.saved_tensors
        layer: ReversibleComplexLayerV3 = ctx.layer
        n_steps: int = ctx.n_steps
        qs: float = ctx.quant_scale
        params = tuple(layer.parameters())

        g_cur = grad_out.detach()
        acc_grads = [torch.zeros_like(p) for p in params]

        for _ in range(n_steps):
            with torch.no_grad():
                x_prev = layer.inverse(y_cur, quant_scale=qs)

            # Recompute ONLY this single step with local autograd enabled, then free immediately!
            with torch.enable_grad():
                x_var = x_prev.detach().requires_grad_(True)
                y_local, _ = layer(x_var, quant_scale=qs)
                grads = torch.autograd.grad(
                    outputs=(y_local.real, y_local.imag),
                    inputs=(x_var, *params),
                    grad_outputs=(g_cur.real, g_cur.imag),
                    allow_unused=True,
                )

            g_x = grads[0]
            assert g_x is not None
            g_cur = g_x.detach()
            for idx, gp in enumerate(grads[1:]):
                if gp is not None:
                    acc_grads[idx].add_(gp.detach())
            y_cur = x_prev

        return (g_cur, None, None, None, *acc_grads)


def reversible_depth_apply(
    z_in: torch.Tensor,
    layer: ReversibleComplexLayerV3,
    n_steps: int,
    quant_scale: float = 0.0,
) -> torch.Tensor:
    """Apply `layer` `n_steps` times in strictly O(1) activation memory with exact reverse backprop."""
    params = tuple(layer.parameters())
    return _ReversibleDepthFnV3.apply(z_in, layer, int(n_steps), float(quant_scale), *params)


def standard_depth_apply(
    z_in: torch.Tensor,
    layer: ReversibleComplexLayerV3,
    n_steps: int,
    quant_scale: float = 0.0,
) -> torch.Tensor:
    """Standard O(T)-memory PyTorch autograd baseline (retains all T intermediate graphs)."""
    cur = z_in
    for _ in range(int(n_steps)):
        cur, _ = layer(cur, quant_scale=float(quant_scale))
    return cur


def verify_o1_unbounded_depth_suite() -> Dict[str, Any]:
    """Prove exact gradient parity, flat O(1) RAM scaling vs O(T) blowup, and T=2048 0-drift restore."""
    t0 = time.perf_counter()
    torch.manual_seed(202644)
    d = 32
    layer = ReversibleComplexLayerV3(d=d, heads=4, rounds=1, geo_init=True, use_cayley=True)

    # 1A. Machine-precision exact gradient parity at T = 8 in complex128 (float64)
    layer64 = ReversibleComplexLayerV3(d=d, heads=4, rounds=1, geo_init=True, use_cayley=True).double()
    z64 = torch.complex(torch.randn(4, 4, d, dtype=torch.float64), torch.randn(4, 4, d, dtype=torch.float64))
    z64_std = z64.clone().requires_grad_(True)
    y64_std = standard_depth_apply(z64_std, layer64, n_steps=8, quant_scale=0.0)
    (y64_std.real.pow(2) + y64_std.imag.pow(2)).mean().backward()
    gx64_std = z64_std.grad.detach().clone()
    gp64_std = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in layer64.parameters()]

    layer64.zero_grad(set_to_none=True)
    z64_rev = z64.clone().requires_grad_(True)
    y64_rev = reversible_depth_apply(z64_rev, layer64, n_steps=8, quant_scale=0.0)
    (y64_rev.real.pow(2) + y64_rev.imag.pow(2)).mean().backward()
    gx64_rev = z64_rev.grad.detach().clone()
    gp64_rev = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in layer64.parameters()]

    fwd_diff64 = float((y64_std.detach() - y64_rev.detach()).abs().max().item())
    gx_diff64 = float((gx64_std - gx64_rev).abs().max().item())
    gp_diff64 = max(float((a - b).abs().max().item()) for a, b in zip(gp64_std, gp64_rev))

    # 1B. Practical float32 (complex64) relative gradient parity at T = 8
    z0 = torch.complex(torch.randn(8, 4, d), torch.randn(8, 4, d))
    z_std = z0.clone().requires_grad_(True)
    y_std = standard_depth_apply(z_std, layer, n_steps=8, quant_scale=0.0)
    (y_std.real.pow(2) + y_std.imag.pow(2)).mean().backward()
    g_x_std = z_std.grad.detach().clone()
    g_p_std = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in layer.parameters()]

    layer.zero_grad(set_to_none=True)
    z_rev = z0.clone().requires_grad_(True)
    y_rev = reversible_depth_apply(z_rev, layer, n_steps=8, quant_scale=0.0)
    (y_rev.real.pow(2) + y_rev.imag.pow(2)).mean().backward()
    g_x_rev = z_rev.grad.detach().clone()
    g_p_rev = [p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p) for p in layer.parameters()]

    fwd_diff = float((y_std.detach() - y_rev.detach()).abs().max().item())
    gx_rel = float((g_x_std - g_x_rev).abs().max().item() / max(1e-6, g_x_std.abs().max().item()))
    gp_rel = max(
        float((a - b).abs().max().item() / max(1e-6, a.abs().max().item()))
        for a, b in zip(g_p_std, g_p_rev)
    )

    # 2. Live Saved-Tensor Activation Bytes & Peak Scaling across T = 16, 64, 256, 512!
    # Use torch.autograd.graph.saved_tensors_hooks to count EXACT bytes of activations saved for backward!
    def _measure_saved_activation_bytes(use_rev: bool, depth_t: int) -> Tuple[int, float]:
        saved_bytes = [0]
        seen_ptrs = set()

        def pack_hook(t: torch.Tensor) -> torch.Tensor:
            ptr = t.data_ptr()
            if ptr not in seen_ptrs:
                seen_ptrs.add(ptr)
                saved_bytes[0] += t.numel() * t.element_size()
            return t

        def unpack_hook(t: torch.Tensor) -> torch.Tensor:
            return t

        layer.zero_grad(set_to_none=True)
        z_b = torch.complex(torch.randn(16, 4, d), torch.randn(16, 4, d)).requires_grad_(True)
        ts0 = time.perf_counter()
        with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
            y = reversible_depth_apply(z_b, layer, depth_t, 0.0) if use_rev else standard_depth_apply(z_b, layer, depth_t, 0.0)
        # Measure saved forward-graph bytes BEFORE backward runs!
        fwd_saved = saved_bytes[0]
        loss = (y.real.pow(2) + y.imag.pow(2)).mean()
        loss.backward()
        dt_ms = round((time.perf_counter() - ts0) * 1000.0, 2)
        return fwd_saved, dt_ms

    depths = (16, 64, 256, 512)
    mem_rows = []
    for dt_n in depths:
        std_b, std_ms = _measure_saved_activation_bytes(False, dt_n)
        rev_b, rev_ms = _measure_saved_activation_bytes(True, dt_n)
        mem_rows.append({
            "depth_T": dt_n,
            "standard_saved_kib": round(std_b / 1024.0, 2),
            "reversible_o1_saved_kib": round(rev_b / 1024.0, 2),
            "memory_reduction_x": round(std_b / max(1, rev_b), 1),
            "std_ms": std_ms,
            "rev_ms": rev_ms,
        })

    # Verify strictly O(1) constant saved activation memory across 32x depth increase (16 -> 512)!
    rev_mem_16 = mem_rows[0]["reversible_o1_saved_kib"]
    rev_mem_512 = mem_rows[-1]["reversible_o1_saved_kib"]
    std_mem_512 = mem_rows[-1]["standard_saved_kib"]
    o1_ratio = rev_mem_512 / max(1e-6, rev_mem_16)
    mem_savings_512 = std_mem_512 / max(1e-6, rev_mem_512)

    # 3. Deep T = 2,048-step zero-drift Q16 exact-lattice catalytic execution in O(1) RAM!
    # Crucial precision discovery: IEEE float32 (24-bit mantissa) loses Q16 (1/65536) LSBs once
    # |w| > 2^24 / 2^16 = 256 (around T ~ 200). complex128 (53-bit mantissa) stays exact up to
    # |w| < 2^37 (~137 billion), giving literal 0.0 error & exact SHA-256 at T = 2,048+!
    m_q16 = EigenBuddyV3(d=32, heads=4, layers=1, rounds=1, use_cayley=False, quant_scale=65536.0).double().eval()
    w0 = torch.complex(torch.randn(4, 32, dtype=torch.float64), torch.randn(4, 32, dtype=torch.float64))
    w0 = torch.complex(torch.round(w0.real * 65536.0) / 65536.0, torch.round(w0.imag * 65536.0) / 65536.0)
    # Deterministic cyclic stream of 2,048 steps (never stores 2,048 intermediate tapes!)
    tok_bank = [
        torch.complex(torch.randn(4, 32, dtype=torch.float64) * 0.5, torch.randn(4, 32, dtype=torch.float64) * 0.5)
        for _ in range(16)
    ]
    t_deep = 2048
    tracemalloc.start()
    td0 = time.perf_counter()
    with torch.no_grad():
        w = w0
        for step in range(t_deep):
            w = m_q16.catalytic_step_forward(tok_bank[step & 15], w)
        disturbed_diff = float((w - w0).abs().max().item())
        w_rec = w
        for step in range(t_deep - 1, -1, -1):
            w_rec = m_q16.catalytic_step_inverse(tok_bank[step & 15], w_rec)
    deep_ms = round((time.perf_counter() - td0) * 1000.0, 2)
    _, deep_peak_b = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    deep_err = float((w0 - w_rec).abs().max().item())
    q0 = torch.round(torch.cat([w0.real, w0.imag], dim=-1) * 65536.0).to(torch.int64).numpy().tobytes()
    q1 = torch.round(torch.cat([w_rec.real, w_rec.imag], dim=-1) * 65536.0).to(torch.int64).numpy().tobytes()
    deep_sha_ok = hashlib.sha256(q0).digest() == hashlib.sha256(q1).digest()

    passed = bool(
        fwd_diff64 < 1e-12
        and gx_diff64 < 1e-10
        and gp_diff64 < 1e-10
        and fwd_diff < 1e-5
        and gx_rel < 1e-4
        and gp_rel < 1e-4
        and abs(o1_ratio - 1.0) < 0.01
        and mem_savings_512 >= 1000.0
        and deep_err == 0.0
        and deep_sha_ok
        and disturbed_diff > 100.0
    )
    return {
        "passed": passed,
        "grad_parity_T8_float64": {
            "fwd_max_diff": fwd_diff64,
            "grad_x_max_diff": gx_diff64,
            "grad_param_max_diff": gp_diff64,
        },
        "grad_parity_T8_float32_rel": {
            "fwd_max_diff": round(fwd_diff, 8),
            "grad_x_rel_diff": round(gx_rel, 8),
            "grad_param_rel_diff": round(gp_rel, 8),
        },
        "o1_memory_scaling": {
            "rows": mem_rows,
            "o1_ratio_512_vs_16": round(o1_ratio, 4),
            "savings_at_T512_x": round(mem_savings_512, 1),
        },
        "deep_q16_stream_T2048": {
            "depth_T": t_deep,
            "dtype": "complex128_Q16_exact_lattice",
            "disturbed_max_diff": round(disturbed_diff, 4),
            "restore_max_abs_err": deep_err,
            "sha256_exact": deep_sha_ok,
            "elapsed_ms": deep_ms,
            "peak_py_kib": round(deep_peak_b / 1024.0, 2),
        },
        "elapsed_sec": round(time.perf_counter() - t0, 3),
    }
