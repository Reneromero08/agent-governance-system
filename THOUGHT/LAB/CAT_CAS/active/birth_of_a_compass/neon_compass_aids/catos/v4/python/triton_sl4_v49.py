#!/usr/bin/env python3
"""triton_sl4_v49.py - CatOS v4.9 Fused Triton 3.6 GPU Kernel for EigenBuddyV4 SL(2d) Q16.

Wraps EIGEN_HOLO's `ContinuousShearSL4BlockV4` and `EigenBuddyV4` strictly read-only
(zero edits to `EIGEN_HOLO/` or `neo_catalytic_bridge/`) and accelerates T-step 4-shear
`SL(2d)` `Q16` forward rollouts, exact `0.0` reverse uncomputation, and exact algebraic
`O(1)`-tape-activation reverse-mode backprop into ONE single fused Triton CUDA kernel
launch per pass (eliminating Python `for t in range(T)` launch storms and per-step
`torch.autograd.grad` calls).

Executes desktop-safely under CatOS `FairShareGovernorV4` (`--gear auto` 1/N peer
VRAM splitting, >= 1,536 MiB display reserve, `fcntl.flock` GPU turn lock) with
automatic CPU fallback when CUDA/Triton is unavailable.
"""
from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

V4_DIR = Path(__file__).resolve().parents[1]
LAB_ROOT = V4_DIR.parents[5]
for _p in (str(V4_DIR / "python"), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice as tl_libdevice

    HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    tl_libdevice = None  # type: ignore[assignment]
    HAS_TRITON = False

Q16_SCALE = 65536.0


def _triton_supported_for(w0: torch.Tensor, d_half: int) -> bool:
    return bool(
        HAS_TRITON
        and w0.is_cuda
        and w0.dtype in (torch.float64, torch.float32)
        and 1 <= int(d_half) <= 64
    )


if HAS_TRITON:

    @triton.jit
    def _sl4_rollout_fwd_kernel(
        w0_ptr,
        shears_ptr,
        trans_ptr,
        wout_ptr,
        B,
        T,
        DH,
        stride_wb,
        stride_sb,
        stride_st,
        stride_sk,
        stride_sr,
        stride_sc,
        stride_tb,
        stride_tt,
        quant_scale,
        HAS_TRANS: tl.constexpr,
        SHARED_SHEAR: tl.constexpr,
        IS_INVERSE: tl.constexpr,
        USE_QUANT: tl.constexpr,
        DH_PAD: tl.constexpr,
    ):
        """Single-launch fused T-step 4-shear SL(2*DH) Q16 forward or inverse kernel.

        Keeps the live dirty tape halves (a, b) on-chip in registers across all T steps
        with ZERO intermediate HBM tape writes (O(1) activation traffic!).
        """
        pid = tl.program_id(0)
        if pid >= B:
            return

        offs = tl.arange(0, DH_PAD)
        mask = offs < DH
        mat_mask = mask[:, None] & mask[None, :]
        row_idx = offs[:, None]
        col_idx = offs[None, :]

        w_base = pid * stride_wb
        a = tl.load(w0_ptr + w_base + offs, mask=mask, other=0.0)
        b = tl.load(w0_ptr + w_base + DH + offs, mask=mask, other=0.0)

        inv_q = 1.0 / quant_scale if USE_QUANT else 0.0

        # Preload shared shears once into registers when SHARED_SHEAR=True!
        if SHARED_SHEAR:
            m1_s = tl.load(shears_ptr + 0 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
            m2_s = tl.load(shears_ptr + 1 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
            m3_s = tl.load(shears_ptr + 2 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
            m4_s = tl.load(shears_ptr + 3 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)

        for step in range(T):
            t = (T - 1 - step) if IS_INVERSE else step

            if SHARED_SHEAR:
                m1 = m1_s
                m2 = m2_s
                m3 = m3_s
                m4 = m4_s
            else:
                s_base = pid * stride_sb + t * stride_st
                m1 = tl.load(shears_ptr + s_base + 0 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
                m2 = tl.load(shears_ptr + s_base + 1 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
                m3 = tl.load(shears_ptr + s_base + 2 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
                m4 = tl.load(shears_ptr + s_base + 3 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)

            if not IS_INVERSE:
                if HAS_TRANS:
                    t_base = pid * stride_tb + t * stride_tt
                    a = a + tl.load(trans_ptr + t_base + offs, mask=mask, other=0.0)
                    b = b + tl.load(trans_ptr + t_base + DH + offs, mask=mask, other=0.0)

                d1 = tl.sum(a[:, None] * m1, axis=0)
                if USE_QUANT:
                    d1 = tl_libdevice.rint(d1 * quant_scale) * inv_q
                b = b + d1

                d2 = tl.sum(b[:, None] * m2, axis=0)
                if USE_QUANT:
                    d2 = tl_libdevice.rint(d2 * quant_scale) * inv_q
                a = a + d2

                d3 = tl.sum(a[:, None] * m3, axis=0)
                if USE_QUANT:
                    d3 = tl_libdevice.rint(d3 * quant_scale) * inv_q
                b = b + d3

                d4 = tl.sum(b[:, None] * m4, axis=0)
                if USE_QUANT:
                    d4 = tl_libdevice.rint(d4 * quant_scale) * inv_q
                a = a + d4
            else:
                d4 = tl.sum(b[:, None] * m4, axis=0)
                if USE_QUANT:
                    d4 = tl_libdevice.rint(d4 * quant_scale) * inv_q
                a = a - d4

                d3 = tl.sum(a[:, None] * m3, axis=0)
                if USE_QUANT:
                    d3 = tl_libdevice.rint(d3 * quant_scale) * inv_q
                b = b - d3

                d2 = tl.sum(b[:, None] * m2, axis=0)
                if USE_QUANT:
                    d2 = tl_libdevice.rint(d2 * quant_scale) * inv_q
                a = a - d2

                d1 = tl.sum(a[:, None] * m1, axis=0)
                if USE_QUANT:
                    d1 = tl_libdevice.rint(d1 * quant_scale) * inv_q
                b = b - d1

                if HAS_TRANS:
                    t_base = pid * stride_tb + t * stride_tt
                    a = a - tl.load(trans_ptr + t_base + offs, mask=mask, other=0.0)
                    b = b - tl.load(trans_ptr + t_base + DH + offs, mask=mask, other=0.0)

        tl.store(wout_ptr + w_base + offs, a, mask=mask)
        tl.store(wout_ptr + w_base + DH + offs, b, mask=mask)

    @triton.jit
    def _sl4_rollout_bwd_kernel(
        w_end_ptr,
        grad_out_ptr,
        shears_ptr,
        trans_ptr,
        grad_w0_ptr,
        grad_shears_ptr,
        grad_trans_ptr,
        B,
        T,
        DH,
        stride_wb,
        stride_sb,
        stride_st,
        stride_sk,
        stride_sr,
        stride_sc,
        stride_gsb,
        stride_gst,
        stride_gsk,
        stride_gsr,
        stride_gsc,
        stride_tb,
        stride_tt,
        quant_scale,
        HAS_TRANS: tl.constexpr,
        SHARED_SHEAR: tl.constexpr,
        USE_QUANT: tl.constexpr,
        DH_PAD: tl.constexpr,
    ):
        """Single-launch fused O(1)-tape-activation exact algebraic reverse-mode backward.

        Reconstructs every exact intermediate tape state (a_t, b_t) on the fly inside
        registers via exact inverse shears while simultaneously backpropagating exact
        STE adjoints (grad_w0, grad_shears, grad_trans) with ZERO atomic adds!
        """
        pid = tl.program_id(0)
        if pid >= B:
            return

        offs = tl.arange(0, DH_PAD)
        mask = offs < DH
        mat_mask = mask[:, None] & mask[None, :]
        row_idx = offs[:, None]
        col_idx = offs[None, :]

        w_base = pid * stride_wb
        a2 = tl.load(w_end_ptr + w_base + offs, mask=mask, other=0.0)
        b2 = tl.load(w_end_ptr + w_base + DH + offs, mask=mask, other=0.0)
        ga = tl.load(grad_out_ptr + w_base + offs, mask=mask, other=0.0)
        gb = tl.load(grad_out_ptr + w_base + DH + offs, mask=mask, other=0.0)

        inv_q = 1.0 / quant_scale if USE_QUANT else 0.0

        if SHARED_SHEAR:
            m1_s = tl.load(shears_ptr + 0 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
            m2_s = tl.load(shears_ptr + 1 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
            m3_s = tl.load(shears_ptr + 2 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
            m4_s = tl.load(shears_ptr + 3 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
            acc_dm1 = tl.zeros((DH_PAD, DH_PAD), dtype=a2.dtype)
            acc_dm2 = tl.zeros((DH_PAD, DH_PAD), dtype=a2.dtype)
            acc_dm3 = tl.zeros((DH_PAD, DH_PAD), dtype=a2.dtype)
            acc_dm4 = tl.zeros((DH_PAD, DH_PAD), dtype=a2.dtype)

        for step in range(T):
            t = T - 1 - step
            if SHARED_SHEAR:
                m1 = m1_s
                m2 = m2_s
                m3 = m3_s
                m4 = m4_s
            else:
                s_base = pid * stride_sb + t * stride_st
                m1 = tl.load(shears_ptr + s_base + 0 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
                m2 = tl.load(shears_ptr + s_base + 1 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
                m3 = tl.load(shears_ptr + s_base + 2 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)
                m4 = tl.load(shears_ptr + s_base + 3 * stride_sk + row_idx * stride_sr + col_idx * stride_sc, mask=mat_mask, other=0.0)

            # 1. Undo shear 4: a1 = a2 - Q(b2 @ m4); dM4 = outer(b2, ga); gb += ga @ m4^T
            d4 = tl.sum(b2[:, None] * m4, axis=0)
            if USE_QUANT:
                d4 = tl_libdevice.rint(d4 * quant_scale) * inv_q
            a1 = a2 - d4
            dm4 = b2[:, None] * ga[None, :]
            gb = gb + tl.sum(m4 * ga[None, :], axis=1)

            # 2. Undo shear 3: b1 = b2 - Q(a1 @ m3); dM3 = outer(a1, gb); ga += gb @ m3^T
            d3 = tl.sum(a1[:, None] * m3, axis=0)
            if USE_QUANT:
                d3 = tl_libdevice.rint(d3 * quant_scale) * inv_q
            b1 = b2 - d3
            dm3 = a1[:, None] * gb[None, :]
            ga = ga + tl.sum(m3 * gb[None, :], axis=1)

            # 3. Undo shear 2: a0 = a1 - Q(b1 @ m2); dM2 = outer(b1, ga); gb += ga @ m2^T
            d2 = tl.sum(b1[:, None] * m2, axis=0)
            if USE_QUANT:
                d2 = tl_libdevice.rint(d2 * quant_scale) * inv_q
            a0 = a1 - d2
            dm2 = b1[:, None] * ga[None, :]
            gb = gb + tl.sum(m2 * ga[None, :], axis=1)

            # 4. Undo shear 1: b0 = b1 - Q(a0 @ m1); dM1 = outer(a0, gb); ga += gb @ m1^T
            d1 = tl.sum(a0[:, None] * m1, axis=0)
            if USE_QUANT:
                d1 = tl_libdevice.rint(d1 * quant_scale) * inv_q
            b0 = b1 - d1
            dm1 = a0[:, None] * gb[None, :]
            ga = ga + tl.sum(m1 * gb[None, :], axis=1)

            if SHARED_SHEAR:
                acc_dm1 = acc_dm1 + dm1
                acc_dm2 = acc_dm2 + dm2
                acc_dm3 = acc_dm3 + dm3
                acc_dm4 = acc_dm4 + dm4
            else:
                gs_base = pid * stride_gsb + t * stride_gst
                tl.store(grad_shears_ptr + gs_base + 0 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, dm1, mask=mat_mask)
                tl.store(grad_shears_ptr + gs_base + 1 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, dm2, mask=mat_mask)
                tl.store(grad_shears_ptr + gs_base + 2 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, dm3, mask=mat_mask)
                tl.store(grad_shears_ptr + gs_base + 3 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, dm4, mask=mat_mask)

            if HAS_TRANS:
                t_base = pid * stride_tb + t * stride_tt
                tl.store(grad_trans_ptr + t_base + offs, ga, mask=mask)
                tl.store(grad_trans_ptr + t_base + DH + offs, gb, mask=mask)
                a2 = a0 - tl.load(trans_ptr + t_base + offs, mask=mask, other=0.0)
                b2 = b0 - tl.load(trans_ptr + t_base + DH + offs, mask=mask, other=0.0)
            else:
                a2 = a0
                b2 = b0

        tl.store(grad_w0_ptr + w_base + offs, ga, mask=mask)
        tl.store(grad_w0_ptr + w_base + DH + offs, gb, mask=mask)
        if SHARED_SHEAR:
            gs_base = pid * stride_gsb
            tl.store(grad_shears_ptr + gs_base + 0 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, acc_dm1, mask=mat_mask)
            tl.store(grad_shears_ptr + gs_base + 1 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, acc_dm2, mask=mat_mask)
            tl.store(grad_shears_ptr + gs_base + 2 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, acc_dm3, mask=mat_mask)
            tl.store(grad_shears_ptr + gs_base + 3 * stride_gsk + row_idx * stride_gsr + col_idx * stride_gsc, acc_dm4, mask=mat_mask)


def triton_sl4_rollout_raw(
    w0: torch.Tensor,
    shears: torch.Tensor,
    trans: Optional[torch.Tensor],
    t_steps: int,
    quant_scale: float,
    is_inverse: bool = False,
) -> torch.Tensor:
    """Execute fused T-step 4-shear SL(2d) forward or exact inverse in ONE Triton launch."""
    bsz, d_total = w0.shape
    dh = d_total // 2
    shared = bool(shears.shape[0] == 1 and shears.shape[1] == 1)
    has_trans = trans is not None
    use_quant = float(quant_scale) > 0.0

    w_in = w0.contiguous()
    sh_c = shears.contiguous()
    tr_c = trans.contiguous() if has_trans else w_in
    w_out = torch.empty_like(w_in)

    dh_pad = 1 << (dh - 1).bit_length()
    if dh_pad < 1:
        dh_pad = 1

    grid = (bsz,)
    _sl4_rollout_fwd_kernel[grid](
        w_in,
        sh_c,
        tr_c,
        w_out,
        bsz,
        int(t_steps),
        dh,
        w_in.stride(0),
        sh_c.stride(0),
        sh_c.stride(1),
        sh_c.stride(2),
        sh_c.stride(3),
        sh_c.stride(4),
        tr_c.stride(0) if has_trans else 0,
        tr_c.stride(1) if has_trans else 0,
        float(quant_scale) if use_quant else 1.0,
        HAS_TRANS=has_trans,
        SHARED_SHEAR=shared,
        IS_INVERSE=bool(is_inverse),
        USE_QUANT=use_quant,
        DH_PAD=dh_pad,
    )
    return w_out


class _TritonSL4RolloutFn(torch.autograd.Function):
    """Differentiable single-launch Triton forward + single-launch O(1)-VRAM algebraic backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        w0: torch.Tensor,
        shears: torch.Tensor,
        trans: Optional[torch.Tensor],
        t_steps: int,
        quant_scale: float,
    ) -> torch.Tensor:
        w_end = triton_sl4_rollout_raw(w0, shears, trans, t_steps=t_steps, quant_scale=quant_scale, is_inverse=False)
        ctx.t_steps = int(t_steps)
        ctx.quant_scale = float(quant_scale)
        ctx.has_trans = trans is not None
        ctx.shared = bool(shears.shape[0] == 1 and shears.shape[1] == 1)
        if trans is not None:
            ctx.save_for_backward(w_end.detach(), shears.detach(), trans.detach())
        else:
            ctx.save_for_backward(w_end.detach(), shears.detach())
        return w_end

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], None, None]:  # type: ignore[override]
        if ctx.has_trans:
            w_end, shears, trans = ctx.saved_tensors
        else:
            w_end, shears = ctx.saved_tensors
            trans = None

        bsz, d_total = w_end.shape
        dh = d_total // 2
        t_steps = ctx.t_steps
        use_quant = ctx.quant_scale > 0.0
        shared = ctx.shared
        has_trans = ctx.has_trans

        w_end_c = w_end.contiguous()
        go_c = grad_out.contiguous()
        sh_c = shears.contiguous()
        tr_c = trans.contiguous() if has_trans else w_end_c

        grad_w0 = torch.empty_like(w_end_c)
        if shared:
            grad_sh_buf = torch.empty((bsz, 4, dh, dh), dtype=w_end_c.dtype, device=w_end_c.device)
            gs_strides = (grad_sh_buf.stride(0), 0, grad_sh_buf.stride(1), grad_sh_buf.stride(2), grad_sh_buf.stride(3))
        else:
            grad_sh_buf = torch.empty((bsz, t_steps, 4, dh, dh), dtype=w_end_c.dtype, device=w_end_c.device)
            gs_strides = (
                grad_sh_buf.stride(0),
                grad_sh_buf.stride(1),
                grad_sh_buf.stride(2),
                grad_sh_buf.stride(3),
                grad_sh_buf.stride(4),
            )
        grad_tr = torch.empty_like(tr_c) if has_trans else w_end_c

        dh_pad = 1 << (dh - 1).bit_length()
        if dh_pad < 1:
            dh_pad = 1

        _sl4_rollout_bwd_kernel[(bsz,)](
            w_end_c,
            go_c,
            sh_c,
            tr_c,
            grad_w0,
            grad_sh_buf,
            grad_tr,
            bsz,
            t_steps,
            dh,
            w_end_c.stride(0),
            sh_c.stride(0),
            sh_c.stride(1),
            sh_c.stride(2),
            sh_c.stride(3),
            sh_c.stride(4),
            gs_strides[0],
            gs_strides[1],
            gs_strides[2],
            gs_strides[3],
            gs_strides[4],
            tr_c.stride(0) if has_trans else 0,
            tr_c.stride(1) if has_trans else 0,
            ctx.quant_scale if use_quant else 1.0,
            HAS_TRANS=has_trans,
            SHARED_SHEAR=shared,
            USE_QUANT=use_quant,
            DH_PAD=dh_pad,
        )

        grad_shears = grad_sh_buf.sum(dim=0, keepdim=True).unsqueeze(1) if shared else grad_sh_buf
        return grad_w0, grad_shears, (grad_tr if has_trans else None), None, None


def fused_rollout_sl4(
    w0: torch.Tensor,
    u_seq: torch.Tensor,
    block: Any,
    apply_translation: bool = True,
) -> torch.Tensor:
    """Drop-in fused Triton forward + O(1)-VRAM algebraic backward for `ContinuousShearSL4BlockV4`."""
    shears, trans = block.precompute_sequence_ops(u_seq, apply_translation=apply_translation)
    t_steps = int(u_seq.shape[1])
    if _triton_supported_for(w0, int(block.d_half)):
        return _TritonSL4RolloutFn.apply(w0, shears, trans, t_steps, float(block.quant_scale))
    # Clean CPU fallback matching exact semantics
    shared = bool(block.shared_shear)
    cur = w0
    for t in range(t_steps):
        m_t = shears[0, 0] if shared else shears[:, t]
        tr_t = trans[:, t] if trans is not None else None
        cur = block.step_forward_precomputed(cur, m_t, tr_t)
    return cur


def fused_rollout_sl4_inverse(
    w_end: torch.Tensor,
    u_seq: torch.Tensor,
    block: Any,
    apply_translation: bool = True,
) -> torch.Tensor:
    """Drop-in fused Triton exact 0.0 reverse uncomputation for `ContinuousShearSL4BlockV4`."""
    shears, trans = block.precompute_sequence_ops(u_seq, apply_translation=apply_translation)
    t_steps = int(u_seq.shape[1])
    if _triton_supported_for(w_end, int(block.d_half)):
        return triton_sl4_rollout_raw(
            w_end, shears, trans, t_steps=t_steps, quant_scale=float(block.quant_scale), is_inverse=True
        )
    shared = bool(block.shared_shear)
    cur = w_end
    for t in range(t_steps - 1, -1, -1):
        m_t = shears[0, 0] if shared else shears[:, t]
        tr_t = trans[:, t] if trans is not None else None
        cur = block.step_inverse_precomputed(cur, m_t, tr_t)
    return cur


def fused_catalytic_2pass(
    model: Any,
    w0: torch.Tensor,
    x_seq: torch.Tensor,
    run_uncompute: bool = True,
    inject_e_init: bool = True,
) -> Dict[str, torch.Tensor]:
    """Drop-in fused Triton 2-pass exact Q16 shadow cancellation wrapping any `EigenBuddyV4`."""
    u_seq, c_final = model.build_conditioning_seq(x_seq)
    e_q = model.block._quant(model.e_init) if inject_e_init else torch.zeros_like(model.e_init)

    w1_in = w0 + e_q
    w1_end = fused_rollout_sl4(w1_in, u_seq, model.block, apply_translation=True)
    w_rec1 = w0
    if run_uncompute:
        with torch.no_grad():
            w_rec1 = fused_rollout_sl4_inverse(w1_end.detach(), u_seq.detach(), model.block, apply_translation=True) - e_q.detach()

    w2_end = fused_rollout_sl4(w_rec1, u_seq, model.block, apply_translation=False)
    w_rec2 = w_rec1
    if run_uncompute:
        with torch.no_grad():
            w_rec2 = fused_rollout_sl4_inverse(w2_end.detach(), u_seq.detach(), model.block, apply_translation=False)

    delta = w1_end - w2_end
    out: Dict[str, torch.Tensor] = {
        "delta": delta,
        "logits": model.head(delta),
        "w1_dirty": w1_end,
        "w_rec1": w_rec1,
        "w_rec2": w_rec2,
        "u_seq": u_seq,
    }
    if c_final is not None:
        out["c_final"] = c_final
    return out


def benchmark_triton_vs_eager_ebv4(device: torch.device) -> Dict[str, Any]:
    """Verify bit/machine-precision parity, O(1) VRAM scaling, and Triton vs eager speedup on EBv4."""
    from EIGEN_HOLO.eigen_buddy.core import ContinuousShearSL4BlockV4, reversible_rollout_sl4  # noqa: PLC0415

    t0 = time.perf_counter()
    torch.manual_seed(4901)

    def _sync() -> None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    # 1. Parity checks: BOTH per-step hypernetwork (shared=False) AND Paeth shared_shear=True
    parity_rows: Dict[str, Any] = {}
    for mode_name, shared_flag, use_trans in (
        ("continuous_hypernet_trans", False, True),
        ("paeth_shared_trans", True, True),
    ):
        blk = ContinuousShearSL4BlockV4(
            cond_dim=8, d_half=16, hid_dim=64, quant_scale=0.0, use_translation=use_trans, shared_shear=shared_flag
        ).to(device)
        w0 = torch.randn(32, 32, dtype=torch.float64, device=device)
        u = torch.randn(32, 16, 8, dtype=torch.float64, device=device)

        ws = w0.clone().requires_grad_(True)
        us = u.clone().requires_grad_(True)
        cur = ws
        for t in range(16):
            cur = blk.step_forward(cur, us[:, t, :], apply_translation=use_trans)
        cur.pow(2).mean().backward()
        gws, gus = ws.grad.detach().clone(), us.grad.detach().clone()
        gps = [p.grad.detach().clone() for p in blk.parameters() if p.grad is not None]

        blk.zero_grad(set_to_none=True)
        wt = w0.clone().requires_grad_(True)
        ut = u.clone().requires_grad_(True)
        yt = fused_rollout_sl4(wt, ut, blk, apply_translation=use_trans)
        yt.pow(2).mean().backward()
        gpt = [p.grad.detach().clone() for p in blk.parameters() if p.grad is not None]

        # Q16 exact 0.0 forward+inverse check
        blk_q = ContinuousShearSL4BlockV4(
            cond_dim=8, d_half=16, hid_dim=64, quant_scale=Q16_SCALE, use_translation=use_trans, shared_shear=shared_flag
        ).to(device)
        blk_q.load_state_dict(blk.state_dict())
        wq = torch.round(w0 * Q16_SCALE) / Q16_SCALE
        with torch.no_grad():
            yq = fused_rollout_sl4(wq, u, blk_q, apply_translation=use_trans)
            rq = fused_rollout_sl4_inverse(yq, u, blk_q, apply_translation=use_trans)
        q16_err = float((wq - rq).abs().max().item())

        parity_rows[mode_name] = {
            "fwd_max_diff": float((cur.detach() - yt.detach()).abs().max().item()),
            "grad_w_max_diff": float((gws - wt.grad.detach()).abs().max().item()),
            "grad_u_max_diff": float((gus - ut.grad.detach()).abs().max().item()),
            "grad_param_max_diff": max(float((a - b).abs().max().item()) for a, b in zip(gps, gpt)),
            "q16_restore_max_err": q16_err,
        }

    # 2. Speedup benchmarks on RTX 3060:
    # (a) Batched 512 x T=16 Q16 fwd+inv (exact Wave 68 Pillar 1 config!)
    # (b) Training fwd+bwd O(1)-RAM reversible rollout at T=64 (Paeth shared_shear & hypernet!)
    speed_rows: Dict[str, Any] = {}
    if device.type == "cuda":
        # (a) Wave 68 Pillar 1 exact config: B=512, d_half=16, T=16 Q16 fwd+inv
        blk_q16 = ContinuousShearSL4BlockV4(cond_dim=8, d_half=16, hid_dim=64, quant_scale=Q16_SCALE).to(device)
        wg = torch.round(torch.randn(512, 32, dtype=torch.float64, device=device) * Q16_SCALE) / Q16_SCALE
        ug = torch.randn(512, 16, 8, dtype=torch.float64, device=device)
        # Warmup both paths
        with torch.no_grad():
            _ = fused_rollout_sl4_inverse(fused_rollout_sl4(wg, ug, blk_q16), ug, blk_q16)
            sh_w, tr_w = blk_q16.precompute_sequence_ops(ug)
            _ = blk_q16.step_forward_precomputed(wg, sh_w[:, 0], tr_w[:, 0] if tr_w is not None else None)
        _sync()

        # Eager Wave 68 Pillar 1 loop (step_forward/step_inverse)
        te0 = time.perf_counter()
        with torch.no_grad():
            c_e = wg
            for t in range(16):
                c_e = blk_q16.step_forward(c_e, ug[:, t, :])
            for t in range(15, -1, -1):
                c_e = blk_q16.step_inverse(c_e, ug[:, t, :])
        _sync()
        eager_step_ms = (time.perf_counter() - te0) * 1000.0

        # Eager precomputed Python loop (rollout-only vs end-to-end)
        with torch.no_grad():
            sh_p, tr_p = blk_q16.precompute_sequence_ops(ug)
        _sync()
        tp0 = time.perf_counter()
        with torch.no_grad():
            c_p = wg
            for t in range(16):
                c_p = blk_q16.step_forward_precomputed(c_p, sh_p[:, t], tr_p[:, t] if tr_p is not None else None)
            for t in range(15, -1, -1):
                c_p = blk_q16.step_inverse_precomputed(c_p, sh_p[:, t], tr_p[:, t] if tr_p is not None else None)
        _sync()
        eager_rollout_ms = (time.perf_counter() - tp0) * 1000.0

        # Fused Triton rollout-only fwd + inv
        tf0 = time.perf_counter()
        with torch.no_grad():
            y_f = triton_sl4_rollout_raw(wg, sh_p, tr_p, t_steps=16, quant_scale=Q16_SCALE, is_inverse=False)
            r_f = triton_sl4_rollout_raw(y_f, sh_p, tr_p, t_steps=16, quant_scale=Q16_SCALE, is_inverse=True)
        _sync()
        triton_rollout_ms = (time.perf_counter() - tf0) * 1000.0
        triton_err = float((wg - r_f).abs().max().item())

        # End-to-end including precompute_sequence_ops once
        te2e0 = time.perf_counter()
        with torch.no_grad():
            sh_e, tr_e = blk_q16.precompute_sequence_ops(ug)
            y_e = triton_sl4_rollout_raw(wg, sh_e, tr_e, t_steps=16, quant_scale=Q16_SCALE, is_inverse=False)
            _ = triton_sl4_rollout_raw(y_e, sh_e, tr_e, t_steps=16, quant_scale=Q16_SCALE, is_inverse=True)
        _sync()
        triton_e2e_ms = (time.perf_counter() - te2e0) * 1000.0

        speed_rows["q16_512x16_fwd_inv"] = {
            "eager_step_ms": round(eager_step_ms, 3),
            "eager_rollout_ms": round(eager_rollout_ms, 3),
            "triton_rollout_ms": round(triton_rollout_ms, 3),
            "triton_e2e_ms": round(triton_e2e_ms, 3),
            "rollout_speedup_x": round(eager_rollout_ms / max(1e-6, triton_rollout_ms), 2),
            "e2e_speedup_vs_eager_step_x": round(eager_step_ms / max(1e-6, triton_e2e_ms), 2),
            "triton_restore_err": triton_err,
        }
        del blk_q16, wg, ug, sh_w, tr_w, c_e, sh_p, tr_p, c_p, y_f, r_f, sh_e, tr_e, y_e
        torch.cuda.empty_cache()

        # (b) Training fwd+bwd O(1)-VRAM: EBv4 reversible_rollout_sl4 vs Triton fused at T=64 (Paeth AND Hypernet!)
        for tr_label, shared_flag, bsz_t, t_t in (
            ("train_o1_fwd_bwd_B256_T64_paeth", True, 256, 64),
            ("train_o1_fwd_bwd_B64_T64_hypernet", False, 64, 64),
        ):
            blk_tr = ContinuousShearSL4BlockV4(
                cond_dim=16, d_half=16, hid_dim=64, quant_scale=Q16_SCALE, use_translation=True, shared_shear=shared_flag
            ).to(device)
            w_tr = torch.round(torch.randn(bsz_t, 32, dtype=torch.float64, device=device) * Q16_SCALE) / Q16_SCALE
            u_tr = torch.randn(bsz_t, t_t, 16, dtype=torch.float64, device=device)

            yw = fused_rollout_sl4(w_tr.clone().requires_grad_(True), u_tr, blk_tr, apply_translation=True)
            yw.pow(2).mean().backward()
            blk_tr.zero_grad(set_to_none=True)
            ye = reversible_rollout_sl4(w_tr.clone().requires_grad_(True), u_tr, blk_tr, apply_translation=True)
            ye.pow(2).mean().backward()
            blk_tr.zero_grad(set_to_none=True)
            del yw, ye
            _sync()

            n_iters = 5
            t_eb0 = time.perf_counter()
            for _ in range(n_iters):
                blk_tr.zero_grad(set_to_none=True)
                y1 = reversible_rollout_sl4(w_tr.clone().requires_grad_(True), u_tr, blk_tr, apply_translation=True)
                y1.pow(2).mean().backward()
            _sync()
            eb_rev_ms = ((time.perf_counter() - t_eb0) * 1000.0) / n_iters

            t_tf0 = time.perf_counter()
            for _ in range(n_iters):
                blk_tr.zero_grad(set_to_none=True)
                y2 = fused_rollout_sl4(w_tr.clone().requires_grad_(True), u_tr, blk_tr, apply_translation=True)
                y2.pow(2).mean().backward()
            _sync()
            triton_rev_ms = ((time.perf_counter() - t_tf0) * 1000.0) / n_iters

            speed_rows[tr_label] = {
                "ebv4_eager_rev_ms": round(eb_rev_ms, 3),
                "triton_fused_rev_ms": round(triton_rev_ms, 3),
                "speedup_x": round(eb_rev_ms / max(1e-6, triton_rev_ms), 2),
            }
            del blk_tr, w_tr, u_tr, y1, y2
            torch.cuda.empty_cache()

        # (c) Clean Peak VRAM scaling across T = 16, 64, 256, 512 (Paeth shared_shear -> flat O(1) tape VRAM!)
        vram_rows = []
        for depth_t in (16, 64, 256, 512):
            blk_v = ContinuousShearSL4BlockV4(
                cond_dim=4, d_half=16, hid_dim=32, quant_scale=Q16_SCALE, use_translation=False, shared_shear=True
            ).to(device)
            wv = torch.round(torch.randn(256, 32, dtype=torch.float64, device=device) * Q16_SCALE) / Q16_SCALE
            uv = torch.zeros(256, depth_t, 4, dtype=torch.float64, device=device)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            yt_v = fused_rollout_sl4(wv.clone().requires_grad_(True), uv, blk_v, apply_translation=False)
            yt_v.pow(2).mean().backward()
            _sync()
            triton_peak_mib = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 3)
            del yt_v
            blk_v.zero_grad(set_to_none=True)

            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            ys_v = wv.clone().requires_grad_(True)
            sh_s, _ = blk_v.precompute_sequence_ops(uv, apply_translation=False)
            for t in range(depth_t):
                ys_v = blk_v.step_forward_precomputed(ys_v, sh_s[0, 0], None)
            ys_v.pow(2).mean().backward()
            _sync()
            std_peak_mib = round(float(torch.cuda.max_memory_allocated(device)) / (1024.0 * 1024.0), 3)

            vram_rows.append({
                "depth_T": depth_t,
                "triton_o1_peak_mib": triton_peak_mib,
                "std_eager_peak_mib": std_peak_mib,
                "input_u_mib": round((256 * depth_t * 4 * 8) / (1024.0 * 1024.0), 3),
                "vram_savings_x": round(std_peak_mib / max(1e-6, triton_peak_mib), 2),
            })
            del blk_v, wv, uv, ys_v, sh_s
            torch.cuda.empty_cache()
        speed_rows["vram_scaling_T16_to_T512"] = vram_rows
        tape_growth_mib = round(
            (vram_rows[-1]["triton_o1_peak_mib"] - vram_rows[0]["triton_o1_peak_mib"])
            - (vram_rows[-1]["input_u_mib"] - vram_rows[0]["input_u_mib"]),
            3,
        )
        speed_rows["triton_tape_activation_growth_T16_to_T512_mib"] = tape_growth_mib

    passed = bool(
        all(
            r["fwd_max_diff"] < 1e-12
            and r["grad_w_max_diff"] < 1e-11
            and r["grad_u_max_diff"] < 1e-11
            and r["grad_param_max_diff"] < 1e-11
            and r["q16_restore_max_err"] == 0.0
            for r in parity_rows.values()
        )
        and (
            device.type != "cuda"
            or (
                speed_rows["q16_512x16_fwd_inv"]["triton_restore_err"] == 0.0
                and speed_rows["q16_512x16_fwd_inv"]["rollout_speedup_x"] >= 3.0
                and speed_rows["train_o1_fwd_bwd_B256_T64_paeth"]["speedup_x"] >= 5.0
                and speed_rows["train_o1_fwd_bwd_B64_T64_hypernet"]["speedup_x"] >= 3.0
                and speed_rows["vram_scaling_T16_to_T512"][-1]["vram_savings_x"] >= 3.5
                and abs(speed_rows["triton_tape_activation_growth_T16_to_T512_mib"]) <= 0.25
            )
        )
    )
    return {
        "passed": passed,
        "has_triton": HAS_TRITON,
        "device": str(device),
        "parity": parity_rows,
        "benchmarks": speed_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


if __name__ == "__main__":
    import json
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            res = benchmark_triton_vs_eager_ebv4(dev)
        print(json.dumps({"meta": meta, "result": res}, indent=2))
    finally:
        gov.release()
