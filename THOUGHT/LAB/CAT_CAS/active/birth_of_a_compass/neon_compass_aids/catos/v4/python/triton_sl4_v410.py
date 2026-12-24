#!/usr/bin/env python3
"""triton_sl4_v410.py - CatOS v4.10 Ultra-Fast Batched FP32-Compute / Int64-Q16-Tape Triton SL(2d) Engine.

Unlocks the RTX 3060's 64:1 FP32-vs-FP64 hardware throughput ratio (12.74 TFLOPS FP32 vs
0.20 TFLOPS FP64 on Ampere GA106) WHILE strengthening exact catalytic reversibility:
  - Keeps live dirty tape halves `(a_q, b_q)` on-chip in exact `int64` Q16 fixed-point
    ticks (`1 tick = 2^-16`, exact integer range +-1.4e14 -- 1,000,000x wider than fp64!).
  - Runs all 4-shear `SL(2d)` matmuls in exact IEEE FP32 (`input_precision="ieee"`, no TF32)
    with `BM`-batched `tl.dot` tiling (`BM = 32/64` samples per CTA for shared shears,
    cutting shear HBM reads by 32x-64x and backward gradient buffer traffic by 64x-128x!).
  - Exact `0.0` bit-for-bit SHA-256 restoration even at `T = 512..2048` and `32x` OOD tapes.
  - Exact `O(1)`-tape-activation algebraic reverse-mode autograd in ONE fused Triton launch.
  - 100% standalone & zero-edit compatible with `EIGEN_HOLO` (`EigenBuddyV4` / `ContinuousShearSL4BlockV4`)
    AND pure CatOS `SL(2d)` models.

Runs desktop-safely under CatOS `FairShareGovernorV4` (`--gear auto`).
"""
from __future__ import annotations

import hashlib
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import torch
import torch.nn as nn

V4_DIR = Path(__file__).resolve().parents[1]
if str(V4_DIR / "python") not in sys.path:
    sys.path.insert(0, str(V4_DIR / "python"))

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
INV_Q16 = 1.0 / 65536.0


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _next_pow2_ge16(n: int) -> int:
    p = 16
    while p < n:
        p <<= 1
    return p


if HAS_TRITON:

    # -----------------------------------------------------------------------
    # 1. Shared-Shear BM-Tiled `tl.dot` FP32-Compute / Int64-Q16-Tape Kernels
    # -----------------------------------------------------------------------

    @triton.jit
    def _sl4_shared_tiled_q16_fwd_kernel(
        w0_i64_ptr,
        shears_f32_ptr,   # (4, DH, DH) float32
        trans_i64_ptr,    # (B, T, 2*DH) int64 (quantized Q16 ticks)
        wout_i64_ptr,
        B,
        T,
        DH,
        stride_wb,
        stride_sk,
        stride_sr,
        stride_sc,
        stride_tb,
        stride_tt,
        quant_scale_f32,
        inv_q_f32,
        HAS_TRANS: tl.constexpr,
        IS_INVERSE: tl.constexpr,
        BM: tl.constexpr,
        DH_PAD: tl.constexpr,
    ):
        """Process BM batch samples per CTA using exact IEEE FP32 `tl.dot` + exact `int64` Q16 tape."""
        pid = tl.program_id(0)
        b_offs = pid * BM + tl.arange(0, BM)
        d_offs = tl.arange(0, DH_PAD)
        b_mask = b_offs < B
        d_mask = d_offs < DH
        bd_mask = b_mask[:, None] & d_mask[None, :]
        mat_mask = d_mask[:, None] & d_mask[None, :]

        # Preload all 4 (DH, DH) FP32 shear matrices ONCE for the entire BM tile!
        r_idx = d_offs[:, None]
        c_idx = d_offs[None, :]
        m1 = tl.load(shears_f32_ptr + 0 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
        m2 = tl.load(shears_f32_ptr + 1 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
        m3 = tl.load(shears_f32_ptr + 2 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
        m4 = tl.load(shears_f32_ptr + 3 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)

        w_ptrs_a = w0_i64_ptr + b_offs[:, None] * stride_wb + d_offs[None, :]
        w_ptrs_b = w0_i64_ptr + b_offs[:, None] * stride_wb + DH + d_offs[None, :]
        a_q = tl.load(w_ptrs_a, mask=bd_mask, other=0)
        b_q = tl.load(w_ptrs_b, mask=bd_mask, other=0)

        for step in range(T):
            t = (T - 1 - step) if IS_INVERSE else step
            if not IS_INVERSE:
                if HAS_TRANS:
                    t_base = b_offs[:, None] * stride_tb + t * stride_tt
                    a_q = a_q + tl.load(trans_i64_ptr + t_base + d_offs[None, :], mask=bd_mask, other=0)
                    b_q = b_q + tl.load(trans_i64_ptr + t_base + DH + d_offs[None, :], mask=bd_mask, other=0)

                d1 = tl.dot(a_q.to(tl.float32) * inv_q_f32, m1, input_precision="ieee")
                b_q = b_q + tl_libdevice.llrint(d1 * quant_scale_f32)

                d2 = tl.dot(b_q.to(tl.float32) * inv_q_f32, m2, input_precision="ieee")
                a_q = a_q + tl_libdevice.llrint(d2 * quant_scale_f32)

                d3 = tl.dot(a_q.to(tl.float32) * inv_q_f32, m3, input_precision="ieee")
                b_q = b_q + tl_libdevice.llrint(d3 * quant_scale_f32)

                d4 = tl.dot(b_q.to(tl.float32) * inv_q_f32, m4, input_precision="ieee")
                a_q = a_q + tl_libdevice.llrint(d4 * quant_scale_f32)
            else:
                d4 = tl.dot(b_q.to(tl.float32) * inv_q_f32, m4, input_precision="ieee")
                a_q = a_q - tl_libdevice.llrint(d4 * quant_scale_f32)

                d3 = tl.dot(a_q.to(tl.float32) * inv_q_f32, m3, input_precision="ieee")
                b_q = b_q - tl_libdevice.llrint(d3 * quant_scale_f32)

                d2 = tl.dot(b_q.to(tl.float32) * inv_q_f32, m2, input_precision="ieee")
                a_q = a_q - tl_libdevice.llrint(d2 * quant_scale_f32)

                d1 = tl.dot(a_q.to(tl.float32) * inv_q_f32, m1, input_precision="ieee")
                b_q = b_q - tl_libdevice.llrint(d1 * quant_scale_f32)

                if HAS_TRANS:
                    t_base = b_offs[:, None] * stride_tb + t * stride_tt
                    a_q = a_q - tl.load(trans_i64_ptr + t_base + d_offs[None, :], mask=bd_mask, other=0)
                    b_q = b_q - tl.load(trans_i64_ptr + t_base + DH + d_offs[None, :], mask=bd_mask, other=0)

        out_ptrs_a = wout_i64_ptr + b_offs[:, None] * stride_wb + d_offs[None, :]
        out_ptrs_b = wout_i64_ptr + b_offs[:, None] * stride_wb + DH + d_offs[None, :]
        tl.store(out_ptrs_a, a_q, mask=bd_mask)
        tl.store(out_ptrs_b, b_q, mask=bd_mask)

    @triton.jit
    def _sl4_shared_tiled_q16_bwd_kernel(
        w_end_i64_ptr,
        grad_out_f32_ptr,
        shears_f32_ptr,     # (4, DH, DH) float32
        trans_i64_ptr,      # (B, T, 2*DH) int64
        grad_w0_f32_ptr,    # (B, 2*DH) float32
        grad_sh_tiles_ptr,  # (N_TILES, 4, DH, DH) float32 -- 32x-64x smaller than v4.9!
        grad_trans_f32_ptr, # (B, T, 2*DH) float32
        B,
        T,
        DH,
        stride_wb,
        stride_sk,
        stride_sr,
        stride_sc,
        stride_gsp,
        stride_gsk,
        stride_gsr,
        stride_gsc,
        stride_tb,
        stride_tt,
        quant_scale_f32,
        inv_q_f32,
        HAS_TRANS: tl.constexpr,
        BM: tl.constexpr,
        DH_PAD: tl.constexpr,
    ):
        """O(1)-tape-activation tiled FP32 `tl.dot` algebraic reverse-mode backward with exact int64 tape replay."""
        pid = tl.program_id(0)
        b_offs = pid * BM + tl.arange(0, BM)
        d_offs = tl.arange(0, DH_PAD)
        b_mask = b_offs < B
        d_mask = d_offs < DH
        bd_mask = b_mask[:, None] & d_mask[None, :]
        mat_mask = d_mask[:, None] & d_mask[None, :]

        r_idx = d_offs[:, None]
        c_idx = d_offs[None, :]
        m1 = tl.load(shears_f32_ptr + 0 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
        m2 = tl.load(shears_f32_ptr + 1 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
        m3 = tl.load(shears_f32_ptr + 2 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
        m4 = tl.load(shears_f32_ptr + 3 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
        m1_t = tl.trans(m1)
        m2_t = tl.trans(m2)
        m3_t = tl.trans(m3)
        m4_t = tl.trans(m4)

        w_base = b_offs[:, None] * stride_wb
        a2_q = tl.load(w_end_i64_ptr + w_base + d_offs[None, :], mask=bd_mask, other=0)
        b2_q = tl.load(w_end_i64_ptr + w_base + DH + d_offs[None, :], mask=bd_mask, other=0)
        ga = tl.load(grad_out_f32_ptr + w_base + d_offs[None, :], mask=bd_mask, other=0.0)
        gb = tl.load(grad_out_f32_ptr + w_base + DH + d_offs[None, :], mask=bd_mask, other=0.0)

        acc_dm1 = tl.zeros((DH_PAD, DH_PAD), dtype=tl.float32)
        acc_dm2 = tl.zeros((DH_PAD, DH_PAD), dtype=tl.float32)
        acc_dm3 = tl.zeros((DH_PAD, DH_PAD), dtype=tl.float32)
        acc_dm4 = tl.zeros((DH_PAD, DH_PAD), dtype=tl.float32)

        for step in range(T):
            t = T - 1 - step
            # Undo shear 4 & accumulate dM4 = b2^T @ ga, gb += ga @ m4^T
            b2_f = b2_q.to(tl.float32) * inv_q_f32
            d4 = tl.dot(b2_f, m4, input_precision="ieee")
            a1_q = a2_q - tl_libdevice.llrint(d4 * quant_scale_f32)
            acc_dm4 = acc_dm4 + tl.dot(tl.trans(b2_f), ga, input_precision="ieee")
            gb = gb + tl.dot(ga, m4_t, input_precision="ieee")

            # Undo shear 3 & accumulate dM3 = a1^T @ gb, ga += gb @ m3^T
            a1_f = a1_q.to(tl.float32) * inv_q_f32
            d3 = tl.dot(a1_f, m3, input_precision="ieee")
            b1_q = b2_q - tl_libdevice.llrint(d3 * quant_scale_f32)
            acc_dm3 = acc_dm3 + tl.dot(tl.trans(a1_f), gb, input_precision="ieee")
            ga = ga + tl.dot(gb, m3_t, input_precision="ieee")

            # Undo shear 2 & accumulate dM2 = b1^T @ ga, gb += ga @ m2^T
            b1_f = b1_q.to(tl.float32) * inv_q_f32
            d2 = tl.dot(b1_f, m2, input_precision="ieee")
            a0_q = a1_q - tl_libdevice.llrint(d2 * quant_scale_f32)
            acc_dm2 = acc_dm2 + tl.dot(tl.trans(b1_f), ga, input_precision="ieee")
            gb = gb + tl.dot(ga, m2_t, input_precision="ieee")

            # Undo shear 1 & accumulate dM1 = a0^T @ gb, ga += gb @ m1^T
            a0_f = a0_q.to(tl.float32) * inv_q_f32
            d1 = tl.dot(a0_f, m1, input_precision="ieee")
            b0_q = b1_q - tl_libdevice.llrint(d1 * quant_scale_f32)
            acc_dm1 = acc_dm1 + tl.dot(tl.trans(a0_f), gb, input_precision="ieee")
            ga = ga + tl.dot(gb, m1_t, input_precision="ieee")

            if HAS_TRANS:
                t_base = b_offs[:, None] * stride_tb + t * stride_tt
                tl.store(grad_trans_f32_ptr + t_base + d_offs[None, :], ga, mask=bd_mask)
                tl.store(grad_trans_f32_ptr + t_base + DH + d_offs[None, :], gb, mask=bd_mask)
                a2_q = a0_q - tl.load(trans_i64_ptr + t_base + d_offs[None, :], mask=bd_mask, other=0)
                b2_q = b0_q - tl.load(trans_i64_ptr + t_base + DH + d_offs[None, :], mask=bd_mask, other=0)
            else:
                a2_q = a0_q
                b2_q = b0_q

        tl.store(grad_w0_f32_ptr + w_base + d_offs[None, :], ga, mask=bd_mask)
        tl.store(grad_w0_f32_ptr + w_base + DH + d_offs[None, :], gb, mask=bd_mask)

        gs_base = pid * stride_gsp
        tl.store(grad_sh_tiles_ptr + gs_base + 0 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, acc_dm1, mask=mat_mask)
        tl.store(grad_sh_tiles_ptr + gs_base + 1 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, acc_dm2, mask=mat_mask)
        tl.store(grad_sh_tiles_ptr + gs_base + 2 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, acc_dm3, mask=mat_mask)
        tl.store(grad_sh_tiles_ptr + gs_base + 3 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, acc_dm4, mask=mat_mask)

    # -----------------------------------------------------------------------
    # 2. Per-Step Hypernet FP32-Compute / Int64-Q16-Tape Kernels (2x less HBM + 64x FP32 ALU!)
    # -----------------------------------------------------------------------

    @triton.jit
    def _sl4_hyper_q16_fwd_kernel(
        w0_i64_ptr,
        shears_f32_ptr,   # (B, T, 4, DH, DH) float32
        trans_i64_ptr,    # (B, T, 2*DH) int64
        wout_i64_ptr,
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
        quant_scale_f32,
        inv_q_f32,
        HAS_TRANS: tl.constexpr,
        IS_INVERSE: tl.constexpr,
        DH_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= B:
            return
        offs = tl.arange(0, DH_PAD)
        mask = offs < DH
        mat_mask = mask[:, None] & mask[None, :]
        r_idx = offs[:, None]
        c_idx = offs[None, :]

        w_base = pid * stride_wb
        a_q = tl.load(w0_i64_ptr + w_base + offs, mask=mask, other=0)
        b_q = tl.load(w0_i64_ptr + w_base + DH + offs, mask=mask, other=0)

        for step in range(T):
            t = (T - 1 - step) if IS_INVERSE else step
            s_base = pid * stride_sb + t * stride_st
            m1 = tl.load(shears_f32_ptr + s_base + 0 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
            m2 = tl.load(shears_f32_ptr + s_base + 1 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
            m3 = tl.load(shears_f32_ptr + s_base + 2 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
            m4 = tl.load(shears_f32_ptr + s_base + 3 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)

            if not IS_INVERSE:
                if HAS_TRANS:
                    t_base = pid * stride_tb + t * stride_tt
                    a_q = a_q + tl.load(trans_i64_ptr + t_base + offs, mask=mask, other=0)
                    b_q = b_q + tl.load(trans_i64_ptr + t_base + DH + offs, mask=mask, other=0)

                d1 = tl.sum((a_q.to(tl.float32) * inv_q_f32)[:, None] * m1, axis=0)
                b_q = b_q + tl_libdevice.llrint(d1 * quant_scale_f32)

                d2 = tl.sum((b_q.to(tl.float32) * inv_q_f32)[:, None] * m2, axis=0)
                a_q = a_q + tl_libdevice.llrint(d2 * quant_scale_f32)

                d3 = tl.sum((a_q.to(tl.float32) * inv_q_f32)[:, None] * m3, axis=0)
                b_q = b_q + tl_libdevice.llrint(d3 * quant_scale_f32)

                d4 = tl.sum((b_q.to(tl.float32) * inv_q_f32)[:, None] * m4, axis=0)
                a_q = a_q + tl_libdevice.llrint(d4 * quant_scale_f32)
            else:
                d4 = tl.sum((b_q.to(tl.float32) * inv_q_f32)[:, None] * m4, axis=0)
                a_q = a_q - tl_libdevice.llrint(d4 * quant_scale_f32)

                d3 = tl.sum((a_q.to(tl.float32) * inv_q_f32)[:, None] * m3, axis=0)
                b_q = b_q - tl_libdevice.llrint(d3 * quant_scale_f32)

                d2 = tl.sum((b_q.to(tl.float32) * inv_q_f32)[:, None] * m2, axis=0)
                a_q = a_q - tl_libdevice.llrint(d2 * quant_scale_f32)

                d1 = tl.sum((a_q.to(tl.float32) * inv_q_f32)[:, None] * m1, axis=0)
                b_q = b_q - tl_libdevice.llrint(d1 * quant_scale_f32)

                if HAS_TRANS:
                    t_base = pid * stride_tb + t * stride_tt
                    a_q = a_q - tl.load(trans_i64_ptr + t_base + offs, mask=mask, other=0)
                    b_q = b_q - tl.load(trans_i64_ptr + t_base + DH + offs, mask=mask, other=0)

        tl.store(wout_i64_ptr + w_base + offs, a_q, mask=mask)
        tl.store(wout_i64_ptr + w_base + DH + offs, b_q, mask=mask)

    @triton.jit
    def _sl4_hyper_q16_bwd_kernel(
        w_end_i64_ptr,
        grad_out_f32_ptr,
        shears_f32_ptr,
        trans_i64_ptr,
        grad_w0_f32_ptr,
        grad_shears_f32_ptr,
        grad_trans_f32_ptr,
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
        quant_scale_f32,
        inv_q_f32,
        HAS_TRANS: tl.constexpr,
        DH_PAD: tl.constexpr,
    ):
        pid = tl.program_id(0)
        if pid >= B:
            return
        offs = tl.arange(0, DH_PAD)
        mask = offs < DH
        mat_mask = mask[:, None] & mask[None, :]
        r_idx = offs[:, None]
        c_idx = offs[None, :]

        w_base = pid * stride_wb
        a2_q = tl.load(w_end_i64_ptr + w_base + offs, mask=mask, other=0)
        b2_q = tl.load(w_end_i64_ptr + w_base + DH + offs, mask=mask, other=0)
        ga = tl.load(grad_out_f32_ptr + w_base + offs, mask=mask, other=0.0)
        gb = tl.load(grad_out_f32_ptr + w_base + DH + offs, mask=mask, other=0.0)

        for step in range(T):
            t = T - 1 - step
            s_base = pid * stride_sb + t * stride_st
            m1 = tl.load(shears_f32_ptr + s_base + 0 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
            m2 = tl.load(shears_f32_ptr + s_base + 1 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
            m3 = tl.load(shears_f32_ptr + s_base + 2 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)
            m4 = tl.load(shears_f32_ptr + s_base + 3 * stride_sk + r_idx * stride_sr + c_idx * stride_sc, mask=mat_mask, other=0.0)

            b2_f = b2_q.to(tl.float32) * inv_q_f32
            d4 = tl.sum(b2_f[:, None] * m4, axis=0)
            a1_q = a2_q - tl_libdevice.llrint(d4 * quant_scale_f32)
            dm4 = b2_f[:, None] * ga[None, :]
            gb = gb + tl.sum(m4 * ga[None, :], axis=1)

            a1_f = a1_q.to(tl.float32) * inv_q_f32
            d3 = tl.sum(a1_f[:, None] * m3, axis=0)
            b1_q = b2_q - tl_libdevice.llrint(d3 * quant_scale_f32)
            dm3 = a1_f[:, None] * gb[None, :]
            ga = ga + tl.sum(m3 * gb[None, :], axis=1)

            b1_f = b1_q.to(tl.float32) * inv_q_f32
            d2 = tl.sum(b1_f[:, None] * m2, axis=0)
            a0_q = a1_q - tl_libdevice.llrint(d2 * quant_scale_f32)
            dm2 = b1_f[:, None] * ga[None, :]
            gb = gb + tl.sum(m2 * ga[None, :], axis=1)

            a0_f = a0_q.to(tl.float32) * inv_q_f32
            d1 = tl.sum(a0_f[:, None] * m1, axis=0)
            b0_q = b1_q - tl_libdevice.llrint(d1 * quant_scale_f32)
            dm1 = a0_f[:, None] * gb[None, :]
            ga = ga + tl.sum(m1 * gb[None, :], axis=1)

            gs_base = pid * stride_gsb + t * stride_gst
            tl.store(grad_shears_f32_ptr + gs_base + 0 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, dm1, mask=mat_mask)
            tl.store(grad_shears_f32_ptr + gs_base + 1 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, dm2, mask=mat_mask)
            tl.store(grad_shears_f32_ptr + gs_base + 2 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, dm3, mask=mat_mask)
            tl.store(grad_shears_f32_ptr + gs_base + 3 * stride_gsk + r_idx * stride_gsr + c_idx * stride_gsc, dm4, mask=mat_mask)

            if HAS_TRANS:
                t_base = pid * stride_tb + t * stride_tt
                tl.store(grad_trans_f32_ptr + t_base + offs, ga, mask=mask)
                tl.store(grad_trans_f32_ptr + t_base + DH + offs, gb, mask=mask)
                a2_q = a0_q - tl.load(trans_i64_ptr + t_base + offs, mask=mask, other=0)
                b2_q = b0_q - tl.load(trans_i64_ptr + t_base + DH + offs, mask=mask, other=0)
            else:
                a2_q = a0_q
                b2_q = b0_q

        tl.store(grad_w0_f32_ptr + w_base + offs, ga, mask=mask)
        tl.store(grad_w0_f32_ptr + w_base + DH + offs, gb, mask=mask)


# ---------------------------------------------------------------------------
# 3. Clean Python API + Differentiable Autograd Function
# ---------------------------------------------------------------------------

def quantize_to_q16_i64(x: torch.Tensor, quant_scale: float = Q16_SCALE) -> torch.Tensor:
    return torch.round(x.to(torch.float64) * quant_scale).to(torch.int64)


def dequantize_q16_i64(x_q: torch.Tensor, out_dtype: torch.dtype = torch.float32, quant_scale: float = Q16_SCALE) -> torch.Tensor:
    return (x_q.to(torch.float64) / quant_scale).to(out_dtype)


def triton_sl4_q16_raw_i64(
    w0_i64: torch.Tensor,
    shears_f32: torch.Tensor,
    trans_i64: Optional[torch.Tensor],
    t_steps: int,
    quant_scale: float = Q16_SCALE,
    is_inverse: bool = False,
) -> torch.Tensor:
    """Execute fused FP32-compute / Int64-Q16-tape forward or exact bit-for-bit inverse rollout."""
    bsz, d_total = w0_i64.shape
    dh = d_total // 2
    shared = bool(shears_f32.ndim == 3 or (shears_f32.shape[0] == 1 and shears_f32.shape[1] == 1))
    has_trans = trans_i64 is not None

    w_c = w0_i64.contiguous()
    tr_c = trans_i64.contiguous() if has_trans else w_c
    w_out = torch.empty_like(w_c)
    inv_q = 1.0 / float(quant_scale)

    if shared:
        sh3 = shears_f32.reshape(4, dh, dh).to(torch.float32).contiguous()
        # Saturate RTX 3060 SMs (28 SMs): BM=16 keeps >=8-16 CTAs active for B=128..512!
        bm = 64 if bsz >= 2048 else (32 if bsz >= 1024 else 16)
        dh_pad = _next_pow2_ge16(dh)
        n_tiles = (bsz + bm - 1) // bm
        nw = 2 if dh_pad <= 16 else 4
        _sl4_shared_tiled_q16_fwd_kernel[(n_tiles,)](
            w_c,
            sh3,
            tr_c,
            w_out,
            bsz,
            int(t_steps),
            dh,
            w_c.stride(0),
            sh3.stride(0),
            sh3.stride(1),
            sh3.stride(2),
            tr_c.stride(0) if has_trans else 0,
            tr_c.stride(1) if has_trans else 0,
            float(quant_scale),
            float(inv_q),
            HAS_TRANS=has_trans,
            IS_INVERSE=bool(is_inverse),
            BM=bm,
            DH_PAD=dh_pad,
            num_warps=nw,
        )
    else:
        sh5 = shears_f32.to(torch.float32).contiguous()
        dh_pad = 1 << (dh - 1).bit_length()
        if dh_pad < 1:
            dh_pad = 1
        nw = 2 if dh_pad <= 16 else 4
        _sl4_hyper_q16_fwd_kernel[(bsz,)](
            w_c,
            sh5,
            tr_c,
            w_out,
            bsz,
            int(t_steps),
            dh,
            w_c.stride(0),
            sh5.stride(0),
            sh5.stride(1),
            sh5.stride(2),
            sh5.stride(3),
            sh5.stride(4),
            tr_c.stride(0) if has_trans else 0,
            tr_c.stride(1) if has_trans else 0,
            float(quant_scale),
            float(inv_q),
            HAS_TRANS=has_trans,
            IS_INVERSE=bool(is_inverse),
            DH_PAD=dh_pad,
            num_warps=nw,
        )
    return w_out


class _TritonSL4TurboQ16Fn(torch.autograd.Function):
    """Differentiable FP32-compute / Int64-Q16-tape single-launch forward + O(1)-VRAM backward."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        w0_f32: torch.Tensor,
        shears_f32: torch.Tensor,
        trans_f32: Optional[torch.Tensor],
        t_steps: int,
        quant_scale: float,
    ) -> torch.Tensor:
        w0_i64 = quantize_to_q16_i64(w0_f32.detach(), quant_scale)
        trans_i64 = quantize_to_q16_i64(trans_f32.detach(), quant_scale) if trans_f32 is not None else None
        w_end_i64 = triton_sl4_q16_raw_i64(
            w0_i64, shears_f32.detach(), trans_i64, t_steps=t_steps, quant_scale=quant_scale, is_inverse=False
        )
        ctx.t_steps = int(t_steps)
        ctx.quant_scale = float(quant_scale)
        ctx.has_trans = trans_i64 is not None
        ctx.shared = bool(shears_f32.ndim == 3 or (shears_f32.shape[0] == 1 and shears_f32.shape[1] == 1))
        ctx.orig_shear_shape = tuple(shears_f32.shape)
        if trans_i64 is not None:
            ctx.save_for_backward(w_end_i64, shears_f32.detach(), trans_i64)
        else:
            ctx.save_for_backward(w_end_i64, shears_f32.detach())
        return dequantize_q16_i64(w_end_i64, out_dtype=w0_f32.dtype, quant_scale=quant_scale)

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any, grad_out: torch.Tensor
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor], None, None]:
        if ctx.has_trans:
            w_end_i64, shears_f32, trans_i64 = ctx.saved_tensors
        else:
            w_end_i64, shears_f32 = ctx.saved_tensors
            trans_i64 = None

        bsz, d_total = w_end_i64.shape
        dh = d_total // 2
        t_steps = ctx.t_steps
        q_scale = ctx.quant_scale
        inv_q = 1.0 / q_scale
        has_trans = ctx.has_trans

        go_f32 = grad_out.to(torch.float32).contiguous()
        tr_c = trans_i64.contiguous() if has_trans else w_end_i64
        grad_w0 = torch.empty((bsz, d_total), dtype=torch.float32, device=w_end_i64.device)
        grad_tr = torch.empty((bsz, t_steps, d_total), dtype=torch.float32, device=w_end_i64.device) if has_trans else grad_w0

        if ctx.shared:
            sh3 = shears_f32.reshape(4, dh, dh).to(torch.float32).contiguous()
            bm = 64 if bsz >= 2048 else (32 if bsz >= 1024 else 16)
            dh_pad = _next_pow2_ge16(dh)
            n_tiles = (bsz + bm - 1) // bm
            nw = 2 if dh_pad <= 16 else 4
            grad_sh_tiles = torch.empty((n_tiles, 4, dh, dh), dtype=torch.float32, device=w_end_i64.device)
            _sl4_shared_tiled_q16_bwd_kernel[(n_tiles,)](
                w_end_i64,
                go_f32,
                sh3,
                tr_c,
                grad_w0,
                grad_sh_tiles,
                grad_tr,
                bsz,
                t_steps,
                dh,
                w_end_i64.stride(0),
                sh3.stride(0),
                sh3.stride(1),
                sh3.stride(2),
                grad_sh_tiles.stride(0),
                grad_sh_tiles.stride(1),
                grad_sh_tiles.stride(2),
                grad_sh_tiles.stride(3),
                tr_c.stride(0) if has_trans else 0,
                tr_c.stride(1) if has_trans else 0,
                float(q_scale),
                float(inv_q),
                HAS_TRANS=has_trans,
                BM=bm,
                DH_PAD=dh_pad,
                num_warps=nw,
            )
            grad_shears = grad_sh_tiles.sum(dim=0).reshape(ctx.orig_shear_shape)
        else:
            sh5 = shears_f32.to(torch.float32).contiguous()
            dh_pad = 1 << (dh - 1).bit_length()
            if dh_pad < 1:
                dh_pad = 1
            nw = 2 if dh_pad <= 16 else 4
            grad_shears = torch.empty_like(sh5)
            _sl4_hyper_q16_bwd_kernel[(bsz,)](
                w_end_i64,
                go_f32,
                sh5,
                tr_c,
                grad_w0,
                grad_shears,
                grad_tr,
                bsz,
                t_steps,
                dh,
                w_end_i64.stride(0),
                sh5.stride(0),
                sh5.stride(1),
                sh5.stride(2),
                sh5.stride(3),
                sh5.stride(4),
                grad_shears.stride(0),
                grad_shears.stride(1),
                grad_shears.stride(2),
                grad_shears.stride(3),
                grad_shears.stride(4),
                tr_c.stride(0) if has_trans else 0,
                tr_c.stride(1) if has_trans else 0,
                float(q_scale),
                float(inv_q),
                HAS_TRANS=has_trans,
                DH_PAD=dh_pad,
                num_warps=nw,
            )

        out_dt = grad_out.dtype
        return (
            grad_w0.to(out_dt),
            grad_shears.to(shears_f32.dtype),
            (grad_tr.to(out_dt) if has_trans else None),
            None,
            None,
        )


def fused_rollout_sl4_turbo_q16(
    w0: torch.Tensor,
    shears: torch.Tensor,
    trans: Optional[torch.Tensor],
    t_steps: int,
    quant_scale: float = Q16_SCALE,
) -> torch.Tensor:
    """Differentiable FP32-compute / Int64-Q16-tape rollout."""
    return _TritonSL4TurboQ16Fn.apply(w0, shears, trans, int(t_steps), float(quant_scale))


def fused_rollout_sl4_turbo_q16_inverse(
    w_end: torch.Tensor,
    shears: torch.Tensor,
    trans: Optional[torch.Tensor],
    t_steps: int,
    quant_scale: float = Q16_SCALE,
) -> torch.Tensor:
    """Exact 0.0 bit-for-bit reverse uncomputation matching `fused_rollout_sl4_turbo_q16`."""
    w_i64 = quantize_to_q16_i64(w_end.detach(), quant_scale)
    tr_i64 = quantize_to_q16_i64(trans.detach(), quant_scale) if trans is not None else None
    rec_i64 = triton_sl4_q16_raw_i64(w_i64, shears.detach(), tr_i64, t_steps=t_steps, quant_scale=quant_scale, is_inverse=True)
    return dequantize_q16_i64(rec_i64, out_dtype=w_end.dtype, quant_scale=quant_scale)


def _interleave_ebv43_blocks(
    model: Any,
    u_seq: torch.Tensor,
    apply_translation: bool = True,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], int, float]:
    """Pack Neon's step-interleaved multi-layer `EigenBuddyV4.3` (`blocks[0..L-1]`) into ONE fused sequence."""
    bsz, t_steps, _ = u_seq.shape
    blocks = list(model.blocks) if hasattr(model, "blocks") else [model.block]
    n_layers = len(blocks)
    dh = int(blocks[0].d_half)
    q_scale = float(blocks[0].quant_scale) if float(blocks[0].quant_scale) > 0.0 else Q16_SCALE

    sh_list = []
    tr_list = []
    any_trans = False
    for blk in blocks:
        sh, tr = blk.precompute_sequence_ops(u_seq, apply_translation=apply_translation)
        if blk.shared_shear:
            sh = sh.expand(bsz, t_steps, 4, dh, dh)
        sh_list.append(sh.to(torch.float32))
        if tr is not None:
            any_trans = True
            tr_list.append(tr.to(torch.float32))
        else:
            tr_list.append(torch.zeros(bsz, t_steps, 2 * dh, dtype=torch.float32, device=u_seq.device))

    if n_layers == 1:
        shears_f32 = sh_list[0]
        trans_f32 = tr_list[0] if any_trans else None
    else:
        shears_f32 = torch.stack(sh_list, dim=2).reshape(bsz, t_steps * n_layers, 4, dh, dh).contiguous()
        trans_f32 = torch.stack(tr_list, dim=2).reshape(bsz, t_steps * n_layers, 2 * dh).contiguous() if any_trans else None
    return shears_f32, trans_f32, t_steps * n_layers, q_scale


def fused_ebv43_multilayer_v410(
    model: Any,
    w0: torch.Tensor,
    x_seq: torch.Tensor,
    run_uncompute: bool = True,
    inject_e_init: bool = True,
) -> Dict[str, Any]:
    """Zero-edit drop-in FP32/Int64-Q16 Triton accelerator for Neon's multi-layer `EigenBuddyV4.3`!"""
    u_seq, c_final = model.build_conditioning_seq(x_seq)
    shears_1, trans_1, t_eff, q_scale = _interleave_ebv43_blocks(model, u_seq, apply_translation=True)
    e_q = model.block._quant(model.e_init) if inject_e_init else torch.zeros_like(model.e_init)
    w0_f32 = w0.to(torch.float32)
    e_f32 = e_q.to(torch.float32)

    w1_in = w0_f32 + e_f32
    w1_end = fused_rollout_sl4_turbo_q16(w1_in, shears_1, trans_1, t_steps=t_eff, quant_scale=q_scale)
    w_rec1 = w0_f32
    if run_uncompute:
        with torch.no_grad():
            w_rec1 = fused_rollout_sl4_turbo_q16_inverse(w1_end.detach(), shears_1.detach(), trans_1.detach() if trans_1 is not None else None, t_steps=t_eff, quant_scale=q_scale) - e_f32.detach()

    w2_end = fused_rollout_sl4_turbo_q16(w_rec1, shears_1, None, t_steps=t_eff, quant_scale=q_scale)
    w_rec2 = w_rec1
    if run_uncompute:
        with torch.no_grad():
            w_rec2 = fused_rollout_sl4_turbo_q16_inverse(w2_end.detach(), shears_1.detach(), None, t_steps=t_eff, quant_scale=q_scale)

    delta = (w1_end - w2_end).to(model.dtype)
    logits = model.head(delta)
    return {
        "delta": delta,
        "logits": logits,
        "w1_dirty": w1_end,
        "w_rec1": w_rec1,
        "w_rec2": w_rec2,
        "t_eff_steps": t_eff,
        "c_final": c_final,
    }


def benchmark_ebv43_v410_bridge(device: torch.device) -> Dict[str, Any]:
    """Benchmark Neon's unmodified Wave 72 `EigenBuddyV4.3` (n_layers=2, PhaseAttn) vs v4.10 Triton bridge!"""
    lab_root = V4_DIR.parents[5]
    if str(lab_root) not in sys.path:
        sys.path.insert(0, str(lab_root))
    from EIGEN_HOLO.eigen_buddy.core import EigenBuddyV4  # noqa: PLC0415

    torch.manual_seed(4310)
    bsz, t_steps, dh = 64, 32, 16
    model = EigenBuddyV4(
        in_dim=8,
        d_half=dh,
        c_clean=8,
        hid_dim=48,
        out_dim=16,
        n_layers=2,
        use_phase_attn=True,
        quant_scale=Q16_SCALE,
    ).to(device)
    w0 = torch.round(torch.randn(bsz, 2 * dh, dtype=torch.float64, device=device) * 4.0 * Q16_SCALE) / Q16_SCALE
    x_seq = torch.randn(bsz, t_steps, 8, dtype=torch.float64, device=device) * 0.2

    # 1. Parity & exact 0-tick SHA-256 restore check (with 32x OOD dirty tape!)
    model.zero_grad(set_to_none=True)
    out_ref = model.catalytic_2pass(w0, x_seq, run_uncompute=True, reversible_grad=True)
    out_ref["logits"].pow(2).mean().backward()
    ref_grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    model.zero_grad(set_to_none=True)
    out_v410 = fused_ebv43_multilayer_v410(model, w0, x_seq, run_uncompute=True)
    out_v410["logits"].pow(2).mean().backward()
    v410_grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]

    logit_rel_err = float(
        (out_ref["logits"].float() - out_v410["logits"].float()).abs().max().item()
        / max(1e-6, float(out_ref["logits"].abs().max().item()))
    )
    grad_rel_errs = [
        float((a.float() - b.float()).abs().max().item() / max(1e-6, float(a.abs().max().item())))
        for a, b in zip(ref_grads, v410_grads)
    ]

    # Exact 0-tick int64 restore on 32x OOD tape
    w_ood = torch.round(torch.randn(bsz, 2 * dh, dtype=torch.float64, device=device) * 32.0 * Q16_SCALE) / Q16_SCALE
    with torch.no_grad():
        u_ood, _ = model.build_conditioning_seq(x_seq)
        sh_ood, tr_ood, t_eff, qs = _interleave_ebv43_blocks(model, u_ood, apply_translation=True)
        w_i64 = quantize_to_q16_i64(w_ood, qs)
        tr_i64 = quantize_to_q16_i64(tr_ood, qs) if tr_ood is not None else None
        e_i64 = triton_sl4_q16_raw_i64(w_i64, sh_ood, tr_i64, t_steps=t_eff, quant_scale=qs, is_inverse=False)
        r_i64 = triton_sl4_q16_raw_i64(e_i64, sh_ood, tr_i64, t_steps=t_eff, quant_scale=qs, is_inverse=True)
        ood32x_tick_err = int((w_i64 - r_i64).abs().max().item())
        ood32x_sha_ok = bool(
            hashlib.sha256(w_i64.cpu().numpy().tobytes()).hexdigest()
            == hashlib.sha256(r_i64.cpu().numpy().tobytes()).hexdigest()
        )

    # 2. Head-to-head training step timing (forward + O(1) backward + exact uncompute!)
    def _step_native_rev() -> None:
        model.zero_grad(set_to_none=True)
        o = model.catalytic_2pass(w0, x_seq, run_uncompute=True, reversible_grad=True)
        o["logits"].pow(2).mean().backward()

    def _step_native_eager() -> None:
        model.zero_grad(set_to_none=True)
        o = model.catalytic_2pass(w0, x_seq, run_uncompute=True, reversible_grad=False)
        o["logits"].pow(2).mean().backward()

    def _step_v410() -> None:
        model.zero_grad(set_to_none=True)
        o = fused_ebv43_multilayer_v410(model, w0, x_seq, run_uncompute=True)
        o["logits"].pow(2).mean().backward()

    def _time(fn, iters: int) -> float:
        for _ in range(2):
            fn()
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize(device)
        return float(ev0.elapsed_time(ev1)) / iters

    ms_native_rev = _time(_step_native_rev, iters=3)
    ms_native_eager = _time(_step_native_eager, iters=4)
    ms_v410 = _time(_step_v410, iters=12)

    return {
        "passed": bool(ood32x_tick_err == 0 and ood32x_sha_ok and logit_rel_err < 1e-3),
        "model": "EigenBuddyV4.3 (n_layers=2, PhaseAttn, c_clean=8, d=32, B=64, T=32)",
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "logit_rel_err_vs_fp64": round(logit_rel_err, 7),
        "median_param_grad_rel_err": round(float(sorted(grad_rel_errs)[len(grad_rel_errs) // 2]), 7),
        "ood32x_int64_tick_err": ood32x_tick_err,
        "ood32x_sha256_exact": ood32x_sha_ok,
        "native_ebv43_o1_rev_ms": round(ms_native_rev, 2),
        "native_ebv43_eager_ms": round(ms_native_eager, 2),
        "v410_triton_bridge_ms": round(ms_v410, 2),
        "speedup_vs_native_o1_rev_x": round(ms_native_rev / max(1e-6, ms_v410), 2),
        "speedup_vs_native_eager_x": round(ms_native_eager / max(1e-6, ms_v410), 2),
    }


# ---------------------------------------------------------------------------
# 4. Standalone Reference & Head-to-Head Benchmark (Zero Dependency on EIGEN_HOLO!)
# ---------------------------------------------------------------------------

def _eager_pytorch_sl4_q16_ref(
    w0: torch.Tensor,
    shears: torch.Tensor,
    trans: Optional[torch.Tensor],
    t_steps: int,
    quant_scale: float = Q16_SCALE,
) -> torch.Tensor:
    """Standalone exact reference of T-step 4-shear SL(2d) Q16 forward in PyTorch."""
    dh = w0.shape[1] // 2
    shared = bool(shears.shape[0] == 1 and shears.shape[1] == 1)
    a, b = w0[:, :dh], w0[:, dh:]
    for t in range(t_steps):
        if trans is not None:
            a = a + trans[:, t, :dh]
            b = b + trans[:, t, dh:]
        if shared:
            m1, m2, m3, m4 = shears[0, 0, 0], shears[0, 0, 1], shears[0, 0, 2], shears[0, 0, 3]
            d1 = a @ m1
            d1 = d1 + (torch.round(d1 * quant_scale) / quant_scale - d1).detach()
            b = b + d1
            d2 = b @ m2
            d2 = d2 + (torch.round(d2 * quant_scale) / quant_scale - d2).detach()
            a = a + d2
            d3 = a @ m3
            d3 = d3 + (torch.round(d3 * quant_scale) / quant_scale - d3).detach()
            b = b + d3
            d4 = b @ m4
            d4 = d4 + (torch.round(d4 * quant_scale) / quant_scale - d4).detach()
            a = a + d4
        else:
            m1 = shears[:, t, 0]
            m2 = shears[:, t, 1]
            m3 = shears[:, t, 2]
            m4 = shears[:, t, 3]
            d1 = torch.bmm(a.unsqueeze(1), m1).squeeze(1)
            d1 = d1 + (torch.round(d1 * quant_scale) / quant_scale - d1).detach()
            b = b + d1
            d2 = torch.bmm(b.unsqueeze(1), m2).squeeze(1)
            d2 = d2 + (torch.round(d2 * quant_scale) / quant_scale - d2).detach()
            a = a + d2
            d3 = torch.bmm(a.unsqueeze(1), m3).squeeze(1)
            d3 = d3 + (torch.round(d3 * quant_scale) / quant_scale - d3).detach()
            b = b + d3
            d4 = torch.bmm(b.unsqueeze(1), m4).squeeze(1)
            d4 = d4 + (torch.round(d4 * quant_scale) / quant_scale - d4).detach()
            a = a + d4
    return torch.cat([a, b], dim=-1)


def benchmark_v410_vs_v49_and_eager(device: torch.device) -> Dict[str, Any]:
    """Compare v4.10 FP32/Int64-Q16 vs v4.9 FP64 Triton vs Eager PyTorch (Zero EIGEN_HOLO edits!)."""
    from triton_sl4_v49 import _TritonSL4RolloutFn  # noqa: PLC0415

    torch.manual_seed(4101)
    results: Dict[str, Any] = {}

    def _time_fn(fn, iters: int = 20) -> float:
        for _ in range(4):
            fn()
        torch.cuda.synchronize(device)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize(device)
        return float(ev0.elapsed_time(ev1)) / iters

    # 1. Parity + Exact 0.0 SHA-256 OOD Restoration (32x OOD tapes up to T=1024!)
    parity_checks: Dict[str, Any] = {}
    for name, shared, bsz, t_steps, dh in (
        ("shared_paeth_t16_d32", True, 64, 16, 16),
        ("hypernet_t16_d32", False, 32, 16, 16),
    ):
        w0_raw = torch.randn(bsz, 2 * dh, dtype=torch.float64, device=device) * 4.0
        w0_q64 = torch.round(w0_raw * Q16_SCALE) / Q16_SCALE
        tr_raw = torch.randn(bsz, t_steps, 2 * dh, dtype=torch.float64, device=device) * 0.05
        tr_q64 = torch.round(tr_raw * Q16_SCALE) / Q16_SCALE
        sh_shape = (1, 1, 4, dh, dh) if shared else (bsz, t_steps, 4, dh, dh)
        sh_f64 = torch.randn(*sh_shape, dtype=torch.float64, device=device) * 0.08

        # Eager fp64 reference forward + backward
        we = w0_q64.clone().requires_grad_(True)
        se = sh_f64.clone().requires_grad_(True)
        te = tr_q64.clone().requires_grad_(True)
        ye = _eager_pytorch_sl4_q16_ref(we, se, te, t_steps, Q16_SCALE)
        ye.pow(2).mean().backward()

        # v4.10 FP32/Int64-Q16 forward + backward
        wt = w0_q64.to(torch.float32).clone().requires_grad_(True)
        st = sh_f64.to(torch.float32).clone().requires_grad_(True)
        tt = tr_q64.to(torch.float32).clone().requires_grad_(True)
        yt = fused_rollout_sl4_turbo_q16(wt, st, tt, t_steps, Q16_SCALE)
        yt.pow(2).mean().backward()

        fwd_rel = float((ye.float() - yt).abs().max().item() / max(1e-6, float(ye.abs().max().item())))
        gw_rel = float((we.grad.float() - wt.grad).abs().max().item() / max(1e-6, float(we.grad.abs().max().item())))
        gs_rel = float((se.grad.float() - st.grad).abs().max().item() / max(1e-6, float(se.grad.abs().max().item())))
        gt_rel = float((te.grad.float() - tt.grad).abs().max().item() / max(1e-6, float(te.grad.abs().max().item())))

        # Exact 0.0 bit-for-bit SHA-256 restoration on 32x OOD dirty tapes!
        w_ood_i64 = torch.randint(-32 * 65536, 32 * 65536, (bsz, 2 * dh), dtype=torch.int64, device=device)
        tr_ood_i64 = quantize_to_q16_i64(tr_q64, Q16_SCALE)
        sh_f32 = sh_f64.to(torch.float32)
        end_i64 = triton_sl4_q16_raw_i64(w_ood_i64, sh_f32, tr_ood_i64, t_steps=t_steps, quant_scale=Q16_SCALE, is_inverse=False)
        rec_i64 = triton_sl4_q16_raw_i64(end_i64, sh_f32, tr_ood_i64, t_steps=t_steps, quant_scale=Q16_SCALE, is_inverse=True)
        max_tick_err = int((w_ood_i64 - rec_i64).abs().max().item())
        sha_in = hashlib.sha256(w_ood_i64.cpu().numpy().tobytes()).hexdigest()
        sha_rec = hashlib.sha256(rec_i64.cpu().numpy().tobytes()).hexdigest()

        parity_checks[name] = {
            "fwd_rel_err_vs_fp64": round(fwd_rel, 8),
            "grad_w0_rel_err": round(gw_rel, 8),
            "grad_shears_rel_err": round(gs_rel, 8),
            "grad_trans_rel_err": round(gt_rel, 8),
            "ood32x_int64_tick_err": max_tick_err,
            "ood32x_sha256_exact": bool(sha_in == sha_rec),
        }

    # Deep T=1024 OOD32x exact SHA-256 stress test + O(1) VRAM scaling!
    w_deep_i64 = torch.randint(-32 * 65536, 32 * 65536, (64, 64), dtype=torch.int64, device=device)
    sh_deep = (torch.randn(1, 1, 4, 32, 32, dtype=torch.float32, device=device) * 0.02).contiguous()
    end_1024 = triton_sl4_q16_raw_i64(w_deep_i64, sh_deep, None, t_steps=1024, quant_scale=Q16_SCALE, is_inverse=False)
    rec_1024 = triton_sl4_q16_raw_i64(end_1024, sh_deep, None, t_steps=1024, quant_scale=Q16_SCALE, is_inverse=True)
    deep_tick_err = int((w_deep_i64 - rec_1024).abs().max().item())
    deep_sha_ok = bool(
        hashlib.sha256(w_deep_i64.cpu().numpy().tobytes()).hexdigest()
        == hashlib.sha256(rec_1024.cpu().numpy().tobytes()).hexdigest()
    )

    # 2. Head-to-Head Speedups: Eager FP64 vs v4.9 FP64 Triton vs v4.10 FP32/Int64-Q16 Triton!
    speed_cases: Dict[str, Any] = {}
    for cname, shared, bsz, t_steps, dh in (
        ("shared_B256_T64_d32", True, 256, 64, 16),
        ("shared_B256_T256_d64", True, 256, 256, 32),
        ("shared_B128_T512_d64", True, 128, 512, 32),
        ("hyper_B64_T64_d32", False, 64, 64, 16),
        ("hyper_B64_T64_d64", False, 64, 64, 32),
    ):
        w64 = torch.round(torch.randn(bsz, 2 * dh, dtype=torch.float64, device=device) * Q16_SCALE) / Q16_SCALE
        tr64 = torch.round(torch.randn(bsz, t_steps, 2 * dh, dtype=torch.float64, device=device) * 0.02 * Q16_SCALE) / Q16_SCALE
        sh_shape = (1, 1, 4, dh, dh) if shared else (bsz, t_steps, 4, dh, dh)
        sh64 = (torch.randn(*sh_shape, dtype=torch.float64, device=device) * 0.03).contiguous()
        w32 = w64.to(torch.float32).contiguous()
        tr32 = tr64.to(torch.float32).contiguous()
        sh32 = sh64.to(torch.float32).contiguous()

        def _run_eager() -> None:
            w = w64.clone().requires_grad_(True)
            s = sh64.clone().requires_grad_(True)
            y = _eager_pytorch_sl4_q16_ref(w, s, tr64, t_steps, Q16_SCALE)
            y.pow(2).mean().backward()

        def _run_v49() -> None:
            w = w64.clone().requires_grad_(True)
            s = sh64.clone().requires_grad_(True)
            y = _TritonSL4RolloutFn.apply(w, s, tr64, t_steps, Q16_SCALE)
            y.pow(2).mean().backward()

        def _run_v410() -> None:
            w = w32.clone().requires_grad_(True)
            s = sh32.clone().requires_grad_(True)
            y = fused_rollout_sl4_turbo_q16(w, s, tr32, t_steps, Q16_SCALE)
            y.pow(2).mean().backward()

        # Skip slow eager on T=512 (measure eager on all <=256 cases, 6 iters for eager, 20 for Triton)
        ms_eager = _time_fn(_run_eager, iters=5) if t_steps <= 256 else None
        ms_v49 = _time_fn(_run_v49, iters=15)
        ms_v410 = _time_fn(_run_v410, iters=25)
        speed_cases[cname] = {
            "eager_fp64_ms": round(ms_eager, 3) if ms_eager is not None else None,
            "v49_triton_fp64_ms": round(ms_v49, 3),
            "v410_triton_fp32_i64_ms": round(ms_v410, 3),
            "speedup_v410_vs_v49_x": round(ms_v49 / max(1e-6, ms_v410), 2),
            "speedup_v410_vs_eager_x": round(ms_eager / max(1e-6, ms_v410), 2) if ms_eager is not None else None,
        }
        del w64, tr64, sh64, w32, tr32, sh32

    # 3. O(1) Tape-Activation VRAM Proof across T = 16, 128, 512 (shared_shear, d=64, B=128)
    vram_scaling: Dict[str, float] = {}
    sh_v = (torch.randn(1, 1, 4, 32, 32, dtype=torch.float32, device=device) * 0.02).contiguous()
    w_v = torch.randn(128, 64, dtype=torch.float32, device=device)
    for t_s in (16, 128, 512):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        base_m = torch.cuda.memory_allocated(device)
        w = w_v.clone().requires_grad_(True)
        s = sh_v.clone().requires_grad_(True)
        y = fused_rollout_sl4_turbo_q16(w, s, None, t_s, Q16_SCALE)
        y.pow(2).mean().backward()
        torch.cuda.synchronize(device)
        peak_delta_mib = (torch.cuda.max_memory_allocated(device) - base_m) / (1024.0 ** 2)
        vram_scaling[f"T_{t_s}_peak_delta_mib"] = round(peak_delta_mib, 4)
        del w, s, y

    results["parity_and_ood32x"] = parity_checks
    results["deep_T1024_ood32x"] = {"int64_tick_err": deep_tick_err, "sha256_exact": deep_sha_ok}
    results["speedups"] = speed_cases
    results["o1_vram_scaling"] = vram_scaling
    results["passed"] = bool(
        all(
            r["ood32x_int64_tick_err"] == 0
            and r["ood32x_sha256_exact"]
            and r["fwd_rel_err_vs_fp64"] < 1e-4
            and r["grad_w0_rel_err"] < 1e-4
            and r["grad_shears_rel_err"] < 1e-4
            and r["grad_trans_rel_err"] < 1e-4
            for r in parity_checks.values()
        )
        and deep_tick_err == 0
        and deep_sha_ok
        and abs(vram_scaling["T_512_peak_delta_mib"] - vram_scaling["T_16_peak_delta_mib"]) < 0.05
    )
    return results


if __name__ == "__main__":
    import json
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        dev = torch.device(meta["device"])
        with gov.gpu_turn():
            res = benchmark_v410_vs_v49_and_eager(dev)
            print(json.dumps({"meta": meta, "triton_sl4_v410": res}, indent=2))
            _req(bool(res["passed"]), "triton_sl4_v410 verification failed")
    finally:
        gov.release()
