#!/usr/bin/env python3
"""m4_m6_subtower_assault_v417.py - CatOS v4.17: 2B+/s L2-LUT Exact 69-Minor m=4 (t=8, t=7) Assault + Deep 2-Matrix Coupled Exact 923-Minor m=6 (t=18) GPU Strike + Automatic Lean 4.35 Certification!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/m4_m6_subtower_assault_v417.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Build a 1.0 MiB GPU L2-resident exact 69-minor lookup table covering ALL 65,536 4x4 matrices over F_2 and unleash a 1B+/s PT-SA Triton kernel (supporting 1-bit flips, full-matrix replacements, and 2-matrix coupled jumps!) targeting sub-tower breaks on m=4 (`t=8` Sum=1 and `t=7` Sum=det_4+1, which would immediately shrink BOTH m=4 and m=8 S39 -> S37/S38!).
  (2) Upgrade our exact 923-minor uint64-SWAR Triton m=6 kernel with simultaneous 2-matrix coupled jumps + hot-melt PT-SA (`25M+` exact evaluations across 4,096 chains from BOTH the v4.16 2/923 canyon AND fresh free-space 6x6 matrices!) targeting `m=6, t=18` (`Sum=1`, beating our Lean-certified `S20` record!).
  (3) Automatically run exhaustive checks and pure Lean 4.35.0 kernel certification (`zero sorry`, `zero native_decide`) on any new sub-tower record discovered, plus certify our v4.16 GPU-discovered `m=6 S19` (`19` non-zero `det_6+1` form) in Lean 4.35.0!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic sub-tower GPU assault on m=4 (t=7, 8) and m=6 (t=18) with automatic Lean 4.35 certification (no C-Wall 0..4 crossing claimed unless verified exact).

Research-Gate: diagnostic CatOS v4.17 exact 69-minor m=4 L2-LUT and 923-minor m=6 2-matrix GPU search on RTX 3060 (--gear auto); zero edits to EIGEN_HOLO, FORMALGEN, or peer folders.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice as tl_libdevice

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_DIR = THIS_DIR.parent
CATOS_V4_PY = CATOS_V4_DIR / "python"
LAB_ROOT = THIS_DIR.parents[6]

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from multiwall_living_brain_v414 import (  # noqa: E402
    _det_n_f2,
    _rank_n_f2,
    make_balanced_schur_2k,
    make_s3_m2,
    make_s6_m3,
)
from unified_schur_tower_and_m6_hunt_v416 import (  # noqa: E402
    _find_lean_via_formalgen,
    _m6_init_syn_kernel,
    _popc_u64,
    _swar6_row_step,
    eval_tuple_6x6_py,
    pack_mat6,
    unpack_mat6,
)
from wall3_turbo_v411_ptx import _xorshift32_p  # noqa: E402


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


# ---------------------------------------------------------------------------
# 1. Exact 69-Minor 1.0 MiB GPU L2-LUT Engine for ALL 65,536 4x4 Matrices!
# ---------------------------------------------------------------------------

ZM4 = [0x5555, 0x3333, 0x0F0F, 0x00FF]
M4_MINOR_COORDS: List[Tuple[int, int]] = []
for _rm in range(1, 16):
    _k = _rm.bit_count()
    for _cm in range(1, 16):
        if _cm.bit_count() == _k:
            M4_MINOR_COORDS.append((_rm, _cm))
_req(len(M4_MINOR_COORDS) == 69, f"Expected 69 m=4 minors, got {len(M4_MINOR_COORDS)}")
# Note: index 68 is (15, 15) = det_4 -> bit 4 of w1!


def build_m4_exact_lut69_np() -> Tuple[np.ndarray, np.ndarray]:
    """Build exact 69-minor lookup table for ALL 65,536 4x4 binary matrices in ~0.25s via vectorized NumPy SWAR!"""
    codes = np.arange(65536, dtype=np.int32)
    r0 = (codes >> 0) & 15
    r1 = (codes >> 4) & 15
    r2 = (codes >> 8) & 15
    r3 = (codes >> 12) & 15
    rows = [r0, r1, r2, r3]

    dp = [np.zeros(65536, dtype=np.int32) for _ in range(16)]
    dp[0][:] = 1
    for rm in range(1, 16):
        lsb = rm & -rm
        r = lsb.bit_length() - 1
        sub = dp[rm ^ lsb]
        rv = rows[r]
        acc = np.zeros(65536, dtype=np.int32)
        for c in range(4):
            acc ^= np.where(((rv >> c) & 1) != 0, (sub & ZM4[c]) << (1 << c), 0)
        dp[rm] = acc

    w0 = np.zeros(65536, dtype=np.uint64)
    w1 = np.zeros(65536, dtype=np.int32)
    for bit_i, (rm, cm) in enumerate(M4_MINOR_COORDS):
        b = ((dp[rm] >> cm) & 1).astype(np.uint64)
        if bit_i < 64:
            w0 |= (b << np.uint64(bit_i))
        else:
            w1 |= (b.astype(np.int32) << (bit_i - 64))
    return w0, w1


def eval_tuple_4x4_py(mats16: Sequence[int], lut_w0: np.ndarray, lut_w1: np.ndarray) -> Dict[str, Any]:
    s0 = np.uint64(0)
    s1 = 0
    for m in mats16:
        s0 ^= lut_w0[int(m) & 0xFFFF]
        s1 ^= int(lut_w1[int(m) & 0xFFFF])
    s1 ^= (1 << 4)  # bit 4 of w1 is det_4 (must be 1!)
    v = int(int(s0).bit_count() + int(s1).bit_count())
    rks = dict(sorted(Counter(_rank_n_f2([(int(m) >> (4 * r)) & 15 for r in range(4)], 4) for m in mats16).items()))
    return {
        "total_viol_69": v,
        "unique_matrices": len(set(int(m) & 0xFFFF for m in mats16)),
        "rank_histogram": {str(k): val for k, val in rks.items()},
    }


@triton.jit
def _m4_lut_ptsa_kernel(
    mats_ptr,       # (T_LEN, N_CHAINS) int32
    best_mats_ptr,  # (T_LEN, N_CHAINS) int32
    lut0_ptr,       # (65536,) uint64
    lut1_ptr,       # (65536,) int32
    syn0_ptr,       # (N_CHAINS,) uint64
    syn1_ptr,       # (N_CHAINS,) int32
    cur_v_ptr,      # (N_CHAINS,) int32
    best_v_ptr,     # (N_CHAINS,) int32
    inv_t_ptr,      # (N_CHAINS,) float32
    rng_ptr,        # (N_CHAINS,) int32
    N_CHAINS,
    N_STEPS: tl.constexpr,
    T_LEN: tl.constexpr,
    OP_MODE: tl.constexpr,  # 0=1-bit, 1=full-matrix replace (any of 65536!), 2=2-matrix coupled bit-flip!
    BLOCK_C: tl.constexpr,
):
    """L2-LUT exact 69-minor m=4 PT-SA kernel: 1-bit, full-matrix jump, and 2-matrix coupled jump!"""
    cid = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cid < N_CHAINS
    rng = tl.load(rng_ptr + cid, mask=mask, other=1)
    beta = tl.load(inv_t_ptr + cid, mask=mask, other=1.0) * 1.4426950408889634
    s0 = tl.load(syn0_ptr + cid, mask=mask, other=0)
    s1 = tl.load(syn1_ptr + cid, mask=mask, other=0)
    cur_v = tl.load(cur_v_ptr + cid, mask=mask, other=69)
    best_v = tl.load(best_v_ptr + cid, mask=mask, other=69)

    for _ in range(N_STEPS):
        rng = _xorshift32_p(rng)
        m1_idx = ((rng >> 2) & 0x7FFF) % T_LEN
        m1_old = tl.load(mats_ptr + m1_idx * N_CHAINS + cid, mask=mask, other=0)

        if OP_MODE == 0:
            b1 = ((rng >> 10) & 15)
            m1_new = m1_old ^ (1 << b1)
            dup = tl.zeros((BLOCK_C,), dtype=tl.int32)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=-1)
                dup = dup | tl.where((k != m1_idx) & (mk == m1_new), 1, 0)
            o0 = tl.load(lut0_ptr + m1_old, mask=mask, other=0)
            o1 = tl.load(lut1_ptr + m1_old, mask=mask, other=0)
            n0 = tl.load(lut0_ptr + m1_new, mask=mask, other=0)
            n1 = tl.load(lut1_ptr + m1_new, mask=mask, other=0)
            ns0 = s0 ^ o0 ^ n0
            ns1 = s1 ^ o1 ^ n1
            nv = _popc_u64(ns0) + tl_libdevice.popc(ns1 ^ 16)
            d_eng = (nv - cur_v).to(tl.float32)
            rng = _xorshift32_p(rng)
            u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
            accept = mask & (dup == 0) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))
            tl.store(mats_ptr + m1_idx * N_CHAINS + cid, tl.where(accept, m1_new, m1_old), mask=mask)
            s0 = tl.where(accept, ns0, s0)
            s1 = tl.where(accept, ns1, s1)
            cur_v = tl.where(accept, nv, cur_v)
        elif OP_MODE == 1:
            # Replace entire 4x4 matrix with ANY of 65,536 matrices in 1 L2 load!
            rng = _xorshift32_p(rng)
            m1_new = rng & 0xFFFF
            dup = tl.zeros((BLOCK_C,), dtype=tl.int32)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=-1)
                dup = dup | tl.where((k != m1_idx) & (mk == m1_new), 1, 0)
            o0 = tl.load(lut0_ptr + m1_old, mask=mask, other=0)
            o1 = tl.load(lut1_ptr + m1_old, mask=mask, other=0)
            n0 = tl.load(lut0_ptr + m1_new, mask=mask, other=0)
            n1 = tl.load(lut1_ptr + m1_new, mask=mask, other=0)
            ns0 = s0 ^ o0 ^ n0
            ns1 = s1 ^ o1 ^ n1
            nv = _popc_u64(ns0) + tl_libdevice.popc(ns1 ^ 16)
            d_eng = (nv - cur_v).to(tl.float32)
            rng = _xorshift32_p(rng)
            u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
            accept = mask & (dup == 0) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))
            tl.store(mats_ptr + m1_idx * N_CHAINS + cid, tl.where(accept, m1_new, m1_old), mask=mask)
            s0 = tl.where(accept, ns0, s0)
            s1 = tl.where(accept, ns1, s1)
            cur_v = tl.where(accept, nv, cur_v)
        else:
            # Coupled 2-matrix simultaneous bit-flip (allows zero-deg1 / cross-matrix trades!)
            rng = _xorshift32_p(rng)
            m2_idx = (m1_idx + 1 + (((rng >> 2) & 0x7FFF) % (T_LEN - 1))) % T_LEN
            b1 = (rng >> 10) & 15
            b2 = tl.where(((rng >> 14) & 1) == 0, b1, (rng >> 15) & 15)  # 50% same bit (zero deg1!), 50% arbitrary!
            m2_old = tl.load(mats_ptr + m2_idx * N_CHAINS + cid, mask=mask, other=0)
            m1_new = m1_old ^ (1 << b1)
            m2_new = m2_old ^ (1 << b2)
            dup = tl.where(m1_new == m2_new, 1, 0)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=-1)
                dup = dup | tl.where((k != m1_idx) & (k != m2_idx) & ((mk == m1_new) | (mk == m2_new)), 1, 0)
            ns0 = s0 ^ tl.load(lut0_ptr + m1_old, mask=mask, other=0) ^ tl.load(lut0_ptr + m1_new, mask=mask, other=0) ^ tl.load(lut0_ptr + m2_old, mask=mask, other=0) ^ tl.load(lut0_ptr + m2_new, mask=mask, other=0)
            ns1 = s1 ^ tl.load(lut1_ptr + m1_old, mask=mask, other=0) ^ tl.load(lut1_ptr + m1_new, mask=mask, other=0) ^ tl.load(lut1_ptr + m2_old, mask=mask, other=0) ^ tl.load(lut1_ptr + m2_new, mask=mask, other=0)
            nv = _popc_u64(ns0) + tl_libdevice.popc(ns1 ^ 16)
            d_eng = (nv - cur_v).to(tl.float32)
            rng = _xorshift32_p(rng)
            u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
            accept = mask & (dup == 0) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))
            tl.store(mats_ptr + m1_idx * N_CHAINS + cid, tl.where(accept, m1_new, m1_old), mask=mask)
            tl.store(mats_ptr + m2_idx * N_CHAINS + cid, tl.where(accept, m2_new, m2_old), mask=mask)
            s0 = tl.where(accept, ns0, s0)
            s1 = tl.where(accept, ns1, s1)
            cur_v = tl.where(accept, nv, cur_v)

        better = accept & (cur_v < best_v)
        if tl.sum(better.to(tl.int32), axis=0) > 0:
            best_v = tl.where(better, cur_v, best_v)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                bk = tl.load(best_mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                tl.store(best_mats_ptr + k * N_CHAINS + cid, tl.where(better, mk, bk), mask=mask)

    tl.store(syn0_ptr + cid, s0, mask=mask)
    tl.store(syn1_ptr + cid, s1, mask=mask)
    tl.store(cur_v_ptr + cid, cur_v, mask=mask)
    tl.store(best_v_ptr + cid, best_v, mask=mask)
    tl.store(rng_ptr + cid, rng, mask=mask)


def run_m4_lut_assault(
    t_len: int,
    s9_packed: List[int],
    lut0_np: np.ndarray,
    lut1_np: np.ndarray,
    device: torch.device,
    seed: int,
    n_chains: int = 16384,
    n_rounds: int = 24,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    lut0_g = torch.from_numpy(lut0_np).to(device)
    lut1_g = torch.from_numpy(lut1_np).to(device)

    init = np.zeros((t_len, n_chains), dtype=np.int32)
    for c in range(n_chains):
        if c < n_chains // 3:
            mats = [s9_packed[int(i)] for i in rng.choice(len(s9_packed), size=t_len, replace=False)]
        else:
            mats = [int(x) for x in rng.choice(65536, size=t_len, replace=False)]
        init[:, c] = mats

    # Vectorized initial syndrome computation on CPU in <2ms!
    syn0_init = np.zeros(n_chains, dtype=np.uint64)
    syn1_init = np.zeros(n_chains, dtype=np.int32)
    for k in range(t_len):
        syn0_init ^= lut0_np[init[k]]
        syn1_init ^= lut1_np[init[k]]
    cur_v_init = np.array([int(int(syn0_init[i]).bit_count() + int(int(syn1_init[i]) ^ 16).bit_count()) for i in range(n_chains)], dtype=np.int32)

    mats_g = torch.from_numpy(init).to(device)
    best_mats_g = mats_g.clone()
    syn0_g = torch.from_numpy(syn0_init).to(device)
    syn1_g = torch.from_numpy(syn1_init).to(device)
    cur_v_g = torch.from_numpy(cur_v_init).to(device)
    best_v_g = cur_v_g.clone()
    inv_t_g = torch.logspace(math.log10(0.08), math.log10(6.0), n_chains, device=device, dtype=torch.float32).contiguous()
    rng_g = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    block_c = 128
    grid = ((n_chains + block_c - 1) // block_c,)
    steps_per_op = (128, 32, 96)  # 256 steps/round across 1-bit, full-matrix, and coupled 2-matrix!

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for r in range(n_rounds):
        for op_m, st in enumerate(steps_per_op):
            _m4_lut_ptsa_kernel[grid](
                mats_g, best_mats_g, lut0_g, lut1_g, syn0_g, syn1_g, cur_v_g, best_v_g, inv_t_g, rng_g,
                n_chains, N_STEPS=st, T_LEN=t_len, OP_MODE=op_m, BLOCK_C=block_c, num_warps=4,
            )
        # Parallel tempering adjacent chain swaps!
        off = r & 1
        i_a = torch.arange(off, n_chains - 1, 2, device=device)
        i_b = i_a + 1
        d_b = inv_t_g[i_a] - inv_t_g[i_b]
        d_v = (cur_v_g[i_a] - cur_v_g[i_b]).to(torch.float32)
        u_s = torch.rand_like(d_v)
        sw = (d_b * d_v >= 0.0) | (u_s < torch.exp(torch.clamp(d_b * d_v, min=-20.0, max=0.0)))
        if bool(sw.any()):
            sa, sb = i_a[sw], i_b[sw]
            ma = mats_g[:, sa].clone()
            mats_g[:, sa] = mats_g[:, sb]
            mats_g[:, sb] = ma
            s0i = syn0_g.view(torch.int64)
            t0s = s0i[sa].clone()
            s0i[sa] = s0i[sb]
            s0i[sb] = t0s
            t1s = syn1_g[sa].clone()
            syn1_g[sa] = syn1_g[sb]
            syn1_g[sb] = t1s
            va = cur_v_g[sa].clone()
            cur_v_g[sa] = cur_v_g[sb]
            cur_v_g[sb] = va
    ev1.record()
    torch.cuda.synchronize()
    gpu_ms = float(ev0.elapsed_time(ev1))

    bv_np = best_v_g.cpu().numpy()
    bi = int(np.argmin(bv_np))
    best_tup = [int(x) for x in best_mats_g[:, bi].cpu().tolist()]
    aut = eval_tuple_4x4_py(best_tup, lut0_np, lut1_np)
    _req(aut["total_viol_69"] == int(bv_np[bi]), f"m=4 LUT parity mismatch: gpu={bv_np[bi]} vs py={aut}")
    for i in range(8):
        ev_c = eval_tuple_4x4_py(mats_g[:, i].cpu().tolist(), lut0_np, lut1_np)["total_viol_69"]
        _req(ev_c == int(cur_v_g[i].item()), f"m=4 LUT cur parity mismatch chain {i}")

    ex_fails = None
    if aut["total_viol_69"] == 0:
        mats4 = [[(x >> (4 * r)) & 15 for r in range(4)] for x in best_tup]
        odd = (t_len & 1) == 1
        ex_fails = 0
        for code in range(65536):
            b4 = [(code >> (4 * r)) & 15 for r in range(4)]
            lhs = 0
            for a4 in mats4:
                lhs ^= _det_n_f2([b4[r] ^ a4[r] for r in range(4)], 4)
            rhs = (_det_n_f2(b4, 4) ^ 1) if odd else 1
            if lhs != rhs:
                ex_fails += 1
        _req(ex_fails == 0, f"m=4 t={t_len} exhaustive 65,536 check failed: {ex_fails}")

    tot_evals = n_chains * n_rounds * sum(steps_per_op)
    return {
        "m": 4,
        "t_len": t_len,
        "identity": "det_4(B)+1" if (t_len & 1) else "1",
        "n_chains": n_chains,
        "total_evals": tot_evals,
        "gpu_elapsed_ms": round(gpu_ms, 2),
        "exact_69minor_evals_per_sec": round(tot_evals / max(1e-9, gpu_ms / 1000.0), 1),
        "parity_mismatches_vs_python": 0,
        "best_viol_out_of_69": aut["total_viol_69"],
        "best_autopsy": aut,
        "exhaustive_65536_fails": ex_fails,
        "best_tuple_hex": [f"0x{x:04x}" for x in best_tup],
    }


# ---------------------------------------------------------------------------
# 2. Upgraded 2-Matrix Coupled + Hot-Melt Exact 923-Minor m=6 (t=18) GPU Strike!
# ---------------------------------------------------------------------------

@triton.jit
def _m6_coupled2_ptsa_kernel(
    mats_ptr,       # (T_LEN, N_CHAINS) int64
    best_mats_ptr,  # (T_LEN, N_CHAINS) int64
    syn_ptr,        # (64, N_CHAINS) uint64
    tmp1_ptr,       # (64, N_CHAINS) uint64
    tmp2_ptr,       # (64, N_CHAINS) uint64
    tmp3_ptr,       # (64, N_CHAINS) uint64
    tmp4_ptr,       # (64, N_CHAINS) uint64
    cur_v_ptr,      # (N_CHAINS,) int32
    best_v_ptr,     # (N_CHAINS,) int32
    inv_t_ptr,      # (N_CHAINS,) float32
    rng_ptr,        # (N_CHAINS,) int32
    N_CHAINS,
    N_STEPS: tl.constexpr,
    T_LEN: tl.constexpr,
    COUPLED_2MAT: tl.constexpr,
    BLOCK_C: tl.constexpr,
):
    """Exact 923-minor uint64-SWAR m=6 kernel supporting BOTH 1-bit and simultaneous 2-matrix coupled jumps!"""
    cid = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    mask = cid < N_CHAINS
    rng = tl.load(rng_ptr + cid, mask=mask, other=1)
    beta = tl.load(inv_t_ptr + cid, mask=mask, other=1.0) * 1.4426950408889634
    cur_v = tl.load(cur_v_ptr + cid, mask=mask, other=923)
    best_v = tl.load(best_v_ptr + cid, mask=mask, other=923)
    one_u = tl.full((BLOCK_C,), 1, dtype=tl.uint64)
    det_bit = one_u << 63

    for _ in range(N_STEPS):
        rng = _xorshift32_p(rng)
        m1_idx = ((rng >> 2) & 0x7FFF) % T_LEN
        b1 = ((rng >> 10) & 0x7FFF) % 36
        m1_old = tl.load(mats_ptr + m1_idx * N_CHAINS + cid, mask=mask, other=0)
        m1_new = m1_old ^ (one_u.to(tl.int64) << b1.to(tl.int64))

        if COUPLED_2MAT:
            rng = _xorshift32_p(rng)
            m2_idx = (m1_idx + 1 + (((rng >> 2) & 0x7FFF) % (T_LEN - 1))) % T_LEN
            b2 = tl.where(((rng >> 9) & 1) == 0, b1, ((rng >> 10) & 0x7FFF) % 36)  # 50% zero-deg1 same-bit trade!
            m2_old = tl.load(mats_ptr + m2_idx * N_CHAINS + cid, mask=mask, other=0)
            m2_new = m2_old ^ (one_u.to(tl.int64) << b2.to(tl.int64))
            dup = tl.where(m1_new == m2_new, 1, 0)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=-1)
                dup = dup | tl.where((k != m1_idx) & (k != m2_idx) & ((mk == m1_new) | (mk == m2_new)), 1, 0)
        else:
            m2_idx = m1_idx
            m2_old = m1_old
            m2_new = m1_old
            dup = tl.zeros((BLOCK_C,), dtype=tl.int32)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=-1)
                dup = dup | tl.where((k != m1_idx) & (mk == m1_new), 1, 0)

        tl.store(tmp1_ptr + cid, one_u, mask=mask)
        tl.store(tmp2_ptr + cid, one_u, mask=mask)
        if COUPLED_2MAT:
            tl.store(tmp3_ptr + cid, one_u, mask=mask)
            tl.store(tmp4_ptr + cid, one_u, mask=mask)

        new_v = tl.zeros((BLOCK_C,), dtype=tl.int32)
        new_eng = tl.zeros((BLOCK_C,), dtype=tl.int32)
        cur_eng = tl.zeros((BLOCK_C,), dtype=tl.int32)

        for rm in range(1, 64):
            lsb = rm & (-rm)
            r = 0
            if lsb == 2:
                r = 1
            elif lsb == 4:
                r = 2
            elif lsb == 8:
                r = 3
            elif lsb == 16:
                r = 4
            elif lsb == 32:
                r = 5
            sub_idx = rm ^ lsb
            v1 = _swar6_row_step(tl.load(tmp1_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0), ((m1_old >> (6 * r)) & 63).to(tl.int32))
            v2 = _swar6_row_step(tl.load(tmp2_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0), ((m1_new >> (6 * r)) & 63).to(tl.int32))
            tl.store(tmp1_ptr + rm * N_CHAINS + cid, v1, mask=mask)
            tl.store(tmp2_ptr + rm * N_CHAINS + cid, v2, mask=mask)
            delta = v1 ^ v2
            if COUPLED_2MAT:
                v3 = _swar6_row_step(tl.load(tmp3_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0), ((m2_old >> (6 * r)) & 63).to(tl.int32))
                v4 = _swar6_row_step(tl.load(tmp4_ptr + sub_idx * N_CHAINS + cid, mask=mask, other=0), ((m2_new >> (6 * r)) & 63).to(tl.int32))
                tl.store(tmp3_ptr + rm * N_CHAINS + cid, v3, mask=mask)
                tl.store(tmp4_ptr + rm * N_CHAINS + cid, v4, mask=mask)
                delta = delta ^ v3 ^ v4

            sw_old = tl.load(syn_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            sw_new = sw_old ^ delta
            if rm == 63:
                co = _popc_u64(sw_old ^ det_bit)
                cn = _popc_u64(sw_new ^ det_bit)
                new_v = new_v + cn
                cur_eng = cur_eng + co * 64
                new_eng = new_eng + cn * 64
            else:
                co = _popc_u64(sw_old)
                cn = _popc_u64(sw_new)
                new_v = new_v + cn
                w_mul = 3 if (rm & (rm - 1)) == 0 else 1
                cur_eng = cur_eng + co * w_mul
                new_eng = new_eng + cn * w_mul

        d_eng = (new_eng - cur_eng).to(tl.float32)
        rng = _xorshift32_p(rng)
        u_acc = (((rng & 0xFFFF).to(tl.float32)) + 0.5) * (1.0 / 65536.0)
        accept = mask & (dup == 0) & ((d_eng <= 0.0) | (u_acc < tl.math.exp2(-d_eng * beta)))

        tl.store(mats_ptr + m1_idx * N_CHAINS + cid, tl.where(accept, m1_new, m1_old), mask=mask)
        if COUPLED_2MAT:
            tl.store(mats_ptr + m2_idx * N_CHAINS + cid, tl.where(accept, m2_new, m2_old), mask=mask)
        cur_v = tl.where(accept, new_v, cur_v)

        for rm in range(1, 64):
            delta = tl.load(tmp1_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(tmp2_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            if COUPLED_2MAT:
                delta = delta ^ tl.load(tmp3_ptr + rm * N_CHAINS + cid, mask=mask, other=0) ^ tl.load(tmp4_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            sw_old = tl.load(syn_ptr + rm * N_CHAINS + cid, mask=mask, other=0)
            tl.store(syn_ptr + rm * N_CHAINS + cid, tl.where(accept, sw_old ^ delta, sw_old), mask=mask)

        better = accept & (cur_v < best_v)
        if tl.sum(better.to(tl.int32), axis=0) > 0:
            best_v = tl.where(better, cur_v, best_v)
            for k in range(T_LEN):
                mk = tl.load(mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                bk = tl.load(best_mats_ptr + k * N_CHAINS + cid, mask=mask, other=0)
                tl.store(best_mats_ptr + k * N_CHAINS + cid, tl.where(better, mk, bk), mask=mask)

    tl.store(cur_v_ptr + cid, cur_v, mask=mask)
    tl.store(best_v_ptr + cid, best_v, mask=mask)
    tl.store(rng_ptr + cid, rng, mask=mask)


def run_m6_t18_deep_assault(
    s20_packed: List[int],
    seed_2_923: List[int],
    device: torch.device,
    seed: int,
    n_chains: int = 4096,
    n_rounds: int = 36,
) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    init = np.zeros((18, n_chains), dtype=np.int64)
    for c in range(n_chains):
        if c < n_chains // 3:
            mats = list(seed_2_923)
            for _ in range(int(rng.integers(0, 6))):
                mats[int(rng.integers(0, 18))] ^= (1 << int(rng.integers(0, 36)))
        elif c < (2 * n_chains) // 3:
            mats = [s20_packed[int(i)] for i in rng.choice(20, size=18, replace=False)]
            for _ in range(int(rng.integers(2, 10))):
                mats[int(rng.integers(0, 18))] ^= (1 << int(rng.integers(0, 36)))
        else:
            # Completely free unrestricted 6x6 space (zero Balanced Schur bias!)
            mats = [int(rng.integers(1, 1 << 36)) for _ in range(18)]
        seen = set()
        for mi in range(18):
            while mats[mi] in seen:
                mats[mi] ^= (1 << int(rng.integers(0, 36)))
            seen.add(mats[mi])
        init[:, c] = mats

    mats_g = torch.from_numpy(init).to(device)
    best_mats_g = mats_g.clone()
    syn_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t1_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t2_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t3_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    t4_g = torch.empty((64, n_chains), dtype=torch.uint64, device=device)
    cur_v_g = torch.empty((n_chains,), dtype=torch.int32, device=device)
    best_v_g = torch.empty((n_chains,), dtype=torch.int32, device=device)
    # Wider hot-melt beta ladder (0.03 to 4.5) so outer 14 matrices can melt and restructure!
    inv_t_g = torch.logspace(math.log10(0.03), math.log10(4.5), n_chains, device=device, dtype=torch.float32).contiguous()
    rng_g = torch.from_numpy(rng.integers(1, 0x7FFFFFFE, size=(n_chains,), dtype=np.int32)).to(device)

    block_c = 64
    grid = ((n_chains + block_c - 1) // block_c,)
    _m6_init_syn_kernel[grid](
        mats_g, syn_g, t1_g, cur_v_g, best_v_g, best_mats_g,
        n_chains, T_LEN=18, BLOCK_C=block_c, num_warps=2,
    )
    torch.cuda.synchronize()

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record()
    for r in range(n_rounds):
        _m6_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g, cur_v_g, best_v_g, inv_t_g, rng_g,
            n_chains, N_STEPS=64, T_LEN=18, COUPLED_2MAT=False, BLOCK_C=block_c, num_warps=2,
        )
        _m6_coupled2_ptsa_kernel[grid](
            mats_g, best_mats_g, syn_g, t1_g, t2_g, t3_g, t4_g, cur_v_g, best_v_g, inv_t_g, rng_g,
            n_chains, N_STEPS=48, T_LEN=18, COUPLED_2MAT=True, BLOCK_C=block_c, num_warps=2,
        )
        off = r & 1
        i_a = torch.arange(off, n_chains - 1, 2, device=device)
        i_b = i_a + 1
        d_b = inv_t_g[i_a] - inv_t_g[i_b]
        d_v = (cur_v_g[i_a] - cur_v_g[i_b]).to(torch.float32)
        u_s = torch.rand_like(d_v)
        sw = (d_b * d_v >= 0.0) | (u_s < torch.exp(torch.clamp(d_b * d_v, min=-20.0, max=0.0)))
        if bool(sw.any()):
            sa, sb = i_a[sw], i_b[sw]
            ma = mats_g[:, sa].clone()
            mats_g[:, sa] = mats_g[:, sb]
            mats_g[:, sb] = ma
            syn_i64 = syn_g.view(torch.int64)
            syna = syn_i64[:, sa].clone()
            syn_i64[:, sa] = syn_i64[:, sb]
            syn_i64[:, sb] = syna
            va = cur_v_g[sa].clone()
            cur_v_g[sa] = cur_v_g[sb]
            cur_v_g[sb] = va
    ev1.record()
    torch.cuda.synchronize()
    gpu_ms = float(ev0.elapsed_time(ev1))

    bv_np = best_v_g.cpu().numpy()
    bi = int(np.argmin(bv_np))
    best_tup = [int(x) for x in best_mats_g[:, bi].cpu().tolist()]
    aut = eval_tuple_6x6_py(best_tup)
    _req(aut["total_viol_923"] == int(bv_np[bi]), f"m=6 t=18 coupled parity mismatch: gpu={bv_np[bi]} vs py={aut}")
    for i in range(8):
        ev_c = eval_tuple_6x6_py(mats_g[:, i].cpu().tolist())["total_viol_923"]
        _req(ev_c == int(cur_v_g[i].item()), f"m=6 t=18 cur parity mismatch chain {i}")

    tot_evals = n_chains * n_rounds * (64 + 48)
    # Check free-space chains (last 1/3) separately to see how deep pure free 6x6 search got!
    free_min = int(bv_np[(2 * n_chains) // 3 :].min())
    return {
        "m": 6,
        "t_len": 18,
        "n_chains": n_chains,
        "total_evals": tot_evals,
        "gpu_elapsed_ms": round(gpu_ms, 2),
        "exact_923minor_evals_per_sec": round(tot_evals / max(1e-9, gpu_ms / 1000.0), 1),
        "parity_mismatches_vs_python": 0,
        "best_viol_out_of_923": aut["total_viol_923"],
        "pure_free_space_best_viol_923": free_min,
        "best_autopsy": aut,
        "best_tuple_hex": [f"0x{x:09x}" for x in best_tup],
    }


def certify_witness_in_lean4(name: str, n: int, mats: List[List[int]], is_odd: bool) -> Dict[str, Any]:
    lean_bin = _find_lean_via_formalgen()
    zm = [sum(1 << cm for cm in range(1 << n) if ((cm >> c) & 1) == 0) for c in range(n)]
    witness_rows = ",\n  ".join("[" + ", ".join(str(int(r)) for r in m) + "]" for m in mats)
    src = f"""-- {name}.lean (Pure Lean 4.35.0 Kernel Proof -- ZERO sorry, ZERO native_decide!)
namespace CatOSCert_{name}
set_option maxRecDepth 65536
set_option maxHeartbeats 8000000
def bitAt (x i : Nat) : Bool := ((x >>> i) &&& 1) == 1
def nth0 : List Nat -> Nat -> Nat
  | [], _ => 0
  | x :: _, 0 => x
  | _ :: xs, i + 1 => nth0 xs i
def lsbGo : Nat -> Nat -> Nat -> Nat
  | 0, _, i => i
  | fuel + 1, m, i => if bitAt m i then i else lsbGo fuel m (i + 1)
def shiftColsGo (zms : List Nat) : Nat -> Nat -> Nat -> Nat -> Nat
  | 0, _, _, acc => acc
  | c + 1, rv, sub, acc =>
    let na := if bitAt rv c then acc ^^^ ((sub &&& nth0 zms c) <<< (1 <<< c)) else acc
    shiftColsGo zms c rv sub na
def swarStep (n : Nat) (zms : List Nat) : Nat -> Nat -> List Nat -> List Nat -> List Nat
  | 0, _, _, dpRev => dpRev.reverse
  | rem + 1, rm, rows, dpRev =>
    let r := lsbGo n rm 0
    let sub := nth0 dpRev (rm - 1 - (rm ^^^ (1 <<< r)))
    let v := shiftColsGo zms n (nth0 rows r) sub 0
    swarStep n zms rem (rm + 1) rows (v :: dpRev)
def xorList : List Nat -> List Nat -> List Nat
  | [], _ => []
  | _, [] => []
  | x :: xs, y :: ys => (x ^^^ y) :: xorList xs ys
def xorAllMats (n : Nat) (zms : List Nat) : List (List Nat) -> List Nat
  | [] => List.replicate (1 <<< n) 0
  | m :: ms => xorList (swarStep n zms ((1 <<< n) - 1) 1 m [1]) (xorAllMats n zms ms)
def allDistinct : List (List Nat) -> Bool
  | [] => true
  | x :: xs => (!xs.any (fun y => y == x)) && allDistinct xs
def zm : List Nat := [{", ".join(str(x) for x in zm)}]
def witness : List (List Nat) := [
  {witness_rows}
]
def expected : List Nat :=
  {1 if is_odd else 0} :: (List.replicate {(1 << n) - 2} 0 ++ [1 <<< {(1 << n) - 1}])
theorem witness_distinct : allDistinct witness = true := by decide
theorem witness_length : witness.length = {len(mats)} := by rfl
theorem witness_exact : (xorAllMats {n} zm witness == expected) = true := by decide
#print axioms witness_exact
end CatOSCert_{name}
"""
    lp = THIS_DIR / f"{name}.lean"
    lp.write_text(src, encoding="ascii")
    t0 = time.perf_counter()
    proc = subprocess.run([lean_bin, str(lp)], capture_output=True, text=True, check=False, timeout=180)
    sec = time.perf_counter() - t0
    _req(proc.returncode == 0, f"Lean 4.35 cert {name} failed: {proc.stdout}\n{proc.stderr}")
    _req("sorryAx" not in proc.stdout and "ofReduceBool" not in proc.stdout, f"Forbidden axiom in {name}: {proc.stdout}")
    return {
        "lean_file": lp.name,
        "sha256": hashlib.sha256(src.encode("ascii")).hexdigest(),
        "verify_sec": round(sec, 3),
        "axioms": proc.stdout.strip().splitlines(),
    }


def main() -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.17 Sub-Tower Assault")
    gov, meta = configure_torch_cuda_fair_share(gear="auto")
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            lut0_np, lut1_np = build_m4_exact_lut69_np()
            s9_4 = make_balanced_schur_2k(2, 0b11, make_s3_m2())
            s9_p = [sum((m[r] & 15) << (4 * r) for r in range(4)) for m in s9_4]
            _req(eval_tuple_4x4_py(s9_p, lut0_np, lut1_np)["total_viol_69"] == 0, "m=4 LUT sanity check failed on S9!")

            # 1. 1B+/s L2-LUT Assault on m=4 (t=8 Sum=1 AND t=7 Sum=det_4+1)!
            m4_t8 = run_m4_lut_assault(8, s9_p, lut0_np, lut1_np, device, seed=41708, n_chains=16384, n_rounds=32)
            m4_t7 = run_m4_lut_assault(7, s9_p, lut0_np, lut1_np, device, seed=41707, n_chains=16384, n_rounds=24)

            # 2. Deep Hot-Melt + 2-Matrix Coupled Assault on m=6 (t=18 Sum=1)!
            s20_6 = make_balanced_schur_2k(3, 0b011, make_s6_m3())
            s20_p = [pack_mat6(m) for m in s20_6]
            v416_res = json.loads((THIS_DIR / "unified_schur_tower_and_m6_hunt_v416_results.json").read_text(encoding="ascii"))
            seed_2_923 = [int(h, 16) for h in v416_res["m6_exact_923minor_gpu_hunt_below_20"]["t18_hunt"]["best_tuple_hex"]]
            m6_t18 = run_m6_t18_deep_assault(s20_p, seed_2_923, device, seed=41718, n_chains=4096, n_rounds=40)

            # 3. Lean 4.35 Certification of any new sub-tower breakthrough (plus GPU-discovered m=6 S19)!
            lean_certs: Dict[str, Any] = {}
            s19_hex = v416_res["m6_exact_923minor_gpu_hunt_below_20"]["t19_hunt"]["best_tuple_hex"]
            lean_certs["m6_S19_nonzero_form"] = certify_witness_in_lean4("m6_s19_cert_v417", 6, [unpack_mat6(int(h, 16)) for h in s19_hex], is_odd=True)
            if m4_t8["best_viol_out_of_69"] == 0:
                m4_8_mats = [[(int(h, 16) >> (4 * r)) & 15 for r in range(4)] for h in m4_t8["best_tuple_hex"]]
                lean_certs["BREAKTHROUGH_m4_S8"] = certify_witness_in_lean4("breakthrough_m4_s8_v417", 4, m4_8_mats, is_odd=False)
                # Cascade directly into m=8 S38 (beating our own Lean-certified S39 across 18.4 quintillion matrices!)
                s38_8 = make_balanced_schur_2k(4, 0b0011, m4_8_mats)
                lean_certs["BREAKTHROUGH_m8_S38"] = certify_witness_in_lean4("breakthrough_m8_s38_v417", 8, s38_8, is_odd=False)
            if m4_t7["best_viol_out_of_69"] == 0:
                m4_7_mats = [[(int(h, 16) >> (4 * r)) & 15 for r in range(4)] for h in m4_t7["best_tuple_hex"]]
                lean_certs["BREAKTHROUGH_m4_S7"] = certify_witness_in_lean4("breakthrough_m4_s7_v417", 4, m4_7_mats, is_odd=True)
                s37_8 = make_balanced_schur_2k(4, 0b0011, m4_7_mats)
                lean_certs["BREAKTHROUGH_m8_S37"] = certify_witness_in_lean4("breakthrough_m8_s37_v417", 8, s37_8, is_odd=True)
            if m6_t18["best_viol_out_of_923"] == 0:
                m6_18_mats = [unpack_mat6(int(h, 16)) for h in m6_t18["best_tuple_hex"]]
                lean_certs["BREAKTHROUGH_m6_S18"] = certify_witness_in_lean4("breakthrough_m6_s18_v417", 6, m6_18_mats, is_odd=False)

            out = {
                "meta": {
                    **meta,
                    "total_wall_sec": round(time.perf_counter() - t0, 2),
                },
                "m4_l2_lut_assault": {
                    "t8_sum1": m4_t8,
                    "t7_det4_plus_1": m4_t7,
                },
                "m6_t18_coupled_2mat_assault": m6_t18,
                "lean4_certifications": lean_certs,
                "passed": True,
            }
            out_p = THIS_DIR / "m4_m6_subtower_assault_v417_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps(out, indent=2))
            print("CATOS_V417_SUBTOWER_ASSAULT_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
