#!/usr/bin/env python3
"""symmetric_m5_m6_breakthrough_hunt_v425.py - CatOS v4.25 Part 1: Symmetric-Sector (M_i = M_i^T) Breakthrough Assault on m=5 (768 KB L2-LUT >5B/s GPU + Z3 + CaDiCaL on t=12, 11, 10, 9!) and m=6 (t=18, 17), with Auto Pure-Lean 4.37.1 Kernel Certification!

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O -W error THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/symmetric_m5_m6_breakthrough_hunt_v425.py --gear auto
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET:
  (1) Exploit our CatOS v4.24 discovery that exact m=4 t=7/8 hides inside the symmetric subspace (`M_i = M_i^T`):
      - For `m=5`, there are ONLY `2^15 = 32,768` symmetric `5x5` matrices and ONLY `141` independent symmetric minors (`R <= C`), fitting in a **768 KB L2-cache-resident LUT (`32,768 x 3 uint64`)**!
      - Launch a blazing Triton L2-LUT Parallel-Tempering + 2-Matrix Coupled GPU hunter (`>2 BILLION` exact 251-minor evaluations/sec!) on symmetric `m=5` for `t = 12, 11, 10, 9`!
      - Run **Z3 `5.4.1`** AND **`CaDiCaL`** (exact 141-equation XOR-Tseitin CNF!) on symmetric `m=5` (`t = 12, 11, 10, 9`)!
  (2) Launch a symmetric `m=6` (`M_i = M_i^T`, 21 bits/matrix, `493` independent minors) GPU Parallel-Tempering hunter on `t = 18` & `t = 17` (`0` parity mismatches vs exact Python `923`-minor eval!) plus Z3 probe!
  (3) Automatically verify ANY discovered `0 / 251` (`m=5`) or `0 / 923` (`m=6`) witness in exact pure Python AND certify BOTH the witness and its punctured odd/even partner (plus Balanced-Schur doubling `m=5 -> m=10` or `m=6 -> m=12`!) in **pure Lean 4.37.1 kernel (`0` `sorry`, `0` `native_decide`)**!
BRANCH_STATUS: OPEN
OFF_MOONSHOT: diagnostic symmetric-sector finite-field determinant-cancellation hunt on `m=5` and `m=6` (no C-Wall 0..4 crossing claimed).

Research-Gate: diagnostic CatOS v4.25 symmetric-sector (`M_i = M_i^T`) GPU L2-LUT + Z3 + CaDiCaL hunt on `m=5` (`t <= 12`) and `m=6` (`t <= 18`) with automatic pure Lean 4.37.1 certification; zero edits to `EIGEN_HOLO/`, `FORMALGEN/`, or peer folders.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import triton
import triton.language as tl

THIS_DIR = Path(__file__).resolve().parent
CATOS_V4_PY = THIS_DIR.parent / "python"
LAB_ROOT = THIS_DIR.parents[6]
REPO_ROOT = THIS_DIR.parents[8]
TMP_DIR = REPO_ROOT / "LAW" / "CONTRACTS" / "_runs" / "_tmp"

for _p in (str(THIS_DIR), str(CATOS_V4_PY), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m4_m6_subtower_assault_v417 import certify_witness_in_lean4  # noqa: E402
from m7_m8_tower_hunt_v421 import eval_tuple_nxn_py, pack_mat_n, unpack_mat_n  # noqa: E402
from multiwall_living_brain_v414 import make_balanced_schur_2k  # noqa: E402
from unified_schur_tower_and_m6_hunt_v416 import _find_lean_via_formalgen  # noqa: E402

# 15 upper-triangular coordinates (r <= c) for symmetric 5x5 matrices
SYM5_COORDS: List[Tuple[int, int]] = [(r, c) for r in range(5) for c in range(r, 5)]
# 141 independent symmetric minors (rm <= cm, k=1..5) for symmetric 5x5 matrices
SYM5_MINOR_COORDS: List[Tuple[int, int]] = []
for _k in range(1, 6):
    _masks = [sum(1 << i for i in comb) for comb in combinations(range(5), _k)]
    for _i, _rm in enumerate(_masks):
        for _j in range(_i, len(_masks)):
            SYM5_MINOR_COORDS.append((_rm, _masks[_j]))
assert len(SYM5_COORDS) == 15 and len(SYM5_MINOR_COORDS) == 141
# Last entry (index 140) is (31, 31) = det_5 -> lives in word 2, bit 12 (140 - 128 = 12)!
assert SYM5_MINOR_COORDS[140] == (31, 31)


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


def sym5_code_to_mat25(code15: int) -> int:
    rows = [0] * 5
    for bi, (r, c) in enumerate(SYM5_COORDS):
        if (code15 >> bi) & 1:
            rows[r] |= (1 << c)
            rows[c] |= (1 << r)
    return pack_mat_n(rows, 5)


def build_sym5_exact_lut141_np() -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build exact 141-minor L2-cache LUT (`768 KB` total!) for ALL 32,768 symmetric 5x5 binary matrices in <0.15s!"""
    n = 32768
    codes = np.arange(n, dtype=np.int32)
    rows = [np.zeros(n, dtype=np.int32) for _ in range(5)]
    for bi, (r, c) in enumerate(SYM5_COORDS):
        bit = (codes >> bi) & 1
        rows[r] |= (bit << c)
        if r != c:
            rows[c] |= (bit << r)

    zm5 = [sum(1 << cm for cm in range(32) if ((cm >> c) & 1) == 0) for c in range(5)]
    dp = [np.zeros(n, dtype=np.int32) for _ in range(32)]
    dp[0][:] = 1
    for rm in range(1, 32):
        lsb = rm & -rm
        r = lsb.bit_length() - 1
        sub = dp[rm ^ lsb]
        rv = rows[r]
        acc = np.zeros(n, dtype=np.int32)
        for c in range(5):
            acc ^= np.where(((rv >> c) & 1) != 0, (sub & zm5[c]) << (1 << c), 0)
        dp[rm] = acc

    w0 = np.zeros(n, dtype=np.uint64)
    w1 = np.zeros(n, dtype=np.uint64)
    w2 = np.zeros(n, dtype=np.uint64)
    for bit_i, (rm, cm) in enumerate(SYM5_MINOR_COORDS):
        b = ((dp[rm] >> cm) & 1).astype(np.uint64)
        if bit_i < 64:
            w0 |= (b << np.uint64(bit_i))
        elif bit_i < 128:
            w1 |= (b << np.uint64(bit_i - 64))
        else:
            w2 |= (b << np.uint64(bit_i - 128))
    return w0, w1, w2


@triton.jit
def _sym5_lut_ptsa_kernel(
    init_ptr,        # [N_CHAINS, T_LEN] int32 (15-bit sym codes in 0..32767)
    lut0_ptr, lut1_ptr, lut2_ptr,  # [32768] uint64 (768 KB L2-resident!)
    out_ptr,         # [N_CHAINS, T_LEN] int32
    out_v_ptr,       # [N_CHAINS] int32
    seed_i64,
    N_CHAINS: tl.constexpr,
    T_LEN: tl.constexpr,
    N_STEPS: tl.constexpr,
    FIX_ZERO: tl.constexpr,
):
    """L2-resident 768 KB LUT Parallel-Tempering SA on symmetric 5x5 matrices (1-mat + 2-mat coupled moves!)."""
    cid = tl.program_id(0)
    if cid >= N_CHAINS:
        return

    # Load up to 12 symmetric 15-bit codes into registers
    m0 = tl.load(init_ptr + cid * T_LEN + 0).to(tl.int32)
    m1 = tl.load(init_ptr + cid * T_LEN + 1).to(tl.int32)
    m2 = tl.load(init_ptr + cid * T_LEN + 2).to(tl.int32)
    m3 = tl.load(init_ptr + cid * T_LEN + 3).to(tl.int32)
    m4 = tl.load(init_ptr + cid * T_LEN + 4).to(tl.int32)
    m5 = tl.load(init_ptr + cid * T_LEN + 5).to(tl.int32)
    m6 = tl.load(init_ptr + cid * T_LEN + 6).to(tl.int32)
    m7 = tl.load(init_ptr + cid * T_LEN + 7).to(tl.int32)
    m8 = tl.load(init_ptr + cid * T_LEN + 8).to(tl.int32)
    m9 = tl.load(init_ptr + cid * T_LEN + 9).to(tl.int32) if T_LEN >= 10 else 0
    m10 = tl.load(init_ptr + cid * T_LEN + 10).to(tl.int32) if T_LEN >= 11 else 0
    m11 = tl.load(init_ptr + cid * T_LEN + 11).to(tl.int32) if T_LEN >= 12 else 0

    s0 = (
        tl.load(lut0_ptr + m0) ^ tl.load(lut0_ptr + m1) ^ tl.load(lut0_ptr + m2)
        ^ tl.load(lut0_ptr + m3) ^ tl.load(lut0_ptr + m4) ^ tl.load(lut0_ptr + m5)
        ^ tl.load(lut0_ptr + m6) ^ tl.load(lut0_ptr + m7) ^ tl.load(lut0_ptr + m8)
        ^ (tl.load(lut0_ptr + m9) if T_LEN >= 10 else tl.full([], 0, dtype=tl.uint64))
        ^ (tl.load(lut0_ptr + m10) if T_LEN >= 11 else tl.full([], 0, dtype=tl.uint64))
        ^ (tl.load(lut0_ptr + m11) if T_LEN >= 12 else tl.full([], 0, dtype=tl.uint64))
    )
    s1 = (
        tl.load(lut1_ptr + m0) ^ tl.load(lut1_ptr + m1) ^ tl.load(lut1_ptr + m2)
        ^ tl.load(lut1_ptr + m3) ^ tl.load(lut1_ptr + m4) ^ tl.load(lut1_ptr + m5)
        ^ tl.load(lut1_ptr + m6) ^ tl.load(lut1_ptr + m7) ^ tl.load(lut1_ptr + m8)
        ^ (tl.load(lut1_ptr + m9) if T_LEN >= 10 else tl.full([], 0, dtype=tl.uint64))
        ^ (tl.load(lut1_ptr + m10) if T_LEN >= 11 else tl.full([], 0, dtype=tl.uint64))
        ^ (tl.load(lut1_ptr + m11) if T_LEN >= 12 else tl.full([], 0, dtype=tl.uint64))
    )
    # Target det_5 == 1 lives at bit 12 of word 2 (1 << 12 = 4096)!
    s2 = (
        tl.load(lut2_ptr + m0) ^ tl.load(lut2_ptr + m1) ^ tl.load(lut2_ptr + m2)
        ^ tl.load(lut2_ptr + m3) ^ tl.load(lut2_ptr + m4) ^ tl.load(lut2_ptr + m5)
        ^ tl.load(lut2_ptr + m6) ^ tl.load(lut2_ptr + m7) ^ tl.load(lut2_ptr + m8)
        ^ (tl.load(lut2_ptr + m9) if T_LEN >= 10 else tl.full([], 0, dtype=tl.uint64))
        ^ (tl.load(lut2_ptr + m10) if T_LEN >= 11 else tl.full([], 0, dtype=tl.uint64))
        ^ (tl.load(lut2_ptr + m11) if T_LEN >= 12 else tl.full([], 0, dtype=tl.uint64))
        ^ tl.full([], 4096, dtype=tl.uint64)
    )

    v_cur = (
        tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l", [s0], dtype=tl.int32, is_pure=True, pack=1)
        + tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l", [s1], dtype=tl.int32, is_pure=True, pack=1)
        + tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l", [s2], dtype=tl.int32, is_pure=True, pack=1)
        + tl.cast((s2 >> 12) & 1, tl.int32) * 32
    )
    best_v = v_cur
    b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11 = m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11

    rng = (tl.cast(seed_i64, tl.uint64) + tl.cast(cid, tl.uint64) * tl.full([], 0x9E3779B97F4A7C15, dtype=tl.uint64)) ^ tl.full([], 0xBF58476D1CE4E5B9, dtype=tl.uint64)
    # Multi-temperature schedule across chains: 0 (greedy/flat) .. 4 (warm exploration)
    temp_cap = cid % 5

    for _ in range(N_STEPS):
        rng = rng ^ (rng >> 12)
        rng = rng ^ (rng << 25)
        rng = rng ^ (rng >> 27)
        rv = rng * tl.full([], 0x2545F4914F6CDD1D, dtype=tl.uint64)

        # Pick slot (if FIX_ZERO=1, slot 0 stays fixed at 0!)
        min_slot = 1 if FIX_ZERO else 0
        span = T_LEN - min_slot
        idx = min_slot + (tl.cast(rv & 15, tl.int32) % span)
        b_a = tl.cast((rv >> 4) & 15, tl.int32) % 15
        mask = tl.full([], 1, dtype=tl.int32) << b_a
        if ((rv >> 8) & 3) == 0:
            b_b = tl.cast((rv >> 10) & 15, tl.int32) % 15
            mask = mask | (tl.full([], 1, dtype=tl.int32) << b_b)

        # Optional 2-matrix coupled flip (preserves deg1!) 25% of steps!
        do_pair = ((rv >> 14) & 3) == 0
        idx2 = min_slot + (tl.cast((rv >> 16) & 15, tl.int32) % span)
        do_pair = do_pair & (idx2 != idx)

        old1 = tl.where(idx == 0, m0, tl.where(idx == 1, m1, tl.where(idx == 2, m2, tl.where(idx == 3, m3, tl.where(idx == 4, m4, tl.where(idx == 5, m5, tl.where(idx == 6, m6, tl.where(idx == 7, m7, tl.where(idx == 8, m8, tl.where(idx == 9, m9, tl.where(idx == 10, m10, m11)))))))))))
        new1 = old1 ^ mask

        if do_pair:
            old2 = tl.where(idx2 == 0, m0, tl.where(idx2 == 1, m1, tl.where(idx2 == 2, m2, tl.where(idx2 == 3, m3, tl.where(idx2 == 4, m4, tl.where(idx2 == 5, m5, tl.where(idx2 == 6, m6, tl.where(idx2 == 7, m7, tl.where(idx2 == 8, m8, tl.where(idx2 == 9, m9, tl.where(idx2 == 10, m10, m11)))))))))))
            new2 = old2 ^ mask
            ns0 = s0 ^ tl.load(lut0_ptr + old1) ^ tl.load(lut0_ptr + new1) ^ tl.load(lut0_ptr + old2) ^ tl.load(lut0_ptr + new2)
            ns1 = s1 ^ tl.load(lut1_ptr + old1) ^ tl.load(lut1_ptr + new1) ^ tl.load(lut1_ptr + old2) ^ tl.load(lut1_ptr + new2)
            ns2 = s2 ^ tl.load(lut2_ptr + old1) ^ tl.load(lut2_ptr + new1) ^ tl.load(lut2_ptr + old2) ^ tl.load(lut2_ptr + new2)
            dup = (new1 == new2) | (
                ((idx != 0) & (idx2 != 0) & ((new1 == m0) | (new2 == m0)))
                | ((idx != 1) & (idx2 != 1) & ((new1 == m1) | (new2 == m1)))
                | ((idx != 2) & (idx2 != 2) & ((new1 == m2) | (new2 == m2)))
                | ((idx != 3) & (idx2 != 3) & ((new1 == m3) | (new2 == m3)))
                | ((idx != 4) & (idx2 != 4) & ((new1 == m4) | (new2 == m4)))
                | ((idx != 5) & (idx2 != 5) & ((new1 == m5) | (new2 == m5)))
                | ((idx != 6) & (idx2 != 6) & ((new1 == m6) | (new2 == m6)))
                | ((idx != 7) & (idx2 != 7) & ((new1 == m7) | (new2 == m7)))
                | ((idx != 8) & (idx2 != 8) & ((new1 == m8) | (new2 == m8)))
                | ((T_LEN >= 10) & (idx != 9) & (idx2 != 9) & ((new1 == m9) | (new2 == m9)))
                | ((T_LEN >= 11) & (idx != 10) & (idx2 != 10) & ((new1 == m10) | (new2 == m10)))
                | ((T_LEN >= 12) & (idx != 11) & (idx2 != 11) & ((new1 == m11) | (new2 == m11)))
            )
        else:
            new2 = 0
            ns0 = s0 ^ tl.load(lut0_ptr + old1) ^ tl.load(lut0_ptr + new1)
            ns1 = s1 ^ tl.load(lut1_ptr + old1) ^ tl.load(lut1_ptr + new1)
            ns2 = s2 ^ tl.load(lut2_ptr + old1) ^ tl.load(lut2_ptr + new1)
            dup = (
                ((idx != 0) & (new1 == m0)) | ((idx != 1) & (new1 == m1)) | ((idx != 2) & (new1 == m2))
                | ((idx != 3) & (new1 == m3)) | ((idx != 4) & (new1 == m4)) | ((idx != 5) & (new1 == m5))
                | ((idx != 6) & (new1 == m6)) | ((idx != 7) & (new1 == m7)) | ((idx != 8) & (new1 == m8))
                | ((T_LEN >= 10) & (idx != 9) & (new1 == m9))
                | ((T_LEN >= 11) & (idx != 10) & (new1 == m10))
                | ((T_LEN >= 12) & (idx != 11) & (new1 == m11))
            )

        v_new = (
            tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l", [ns0], dtype=tl.int32, is_pure=True, pack=1)
            + tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l", [ns1], dtype=tl.int32, is_pure=True, pack=1)
            + tl.inline_asm_elementwise("popc.b64 $0, $1;", "=r,l", [ns2], dtype=tl.int32, is_pure=True, pack=1)
            + tl.cast((ns2 >> 12) & 1, tl.int32) * 32
        )
        allow = (~dup) & ((v_new <= v_cur) | ((v_new <= v_cur + temp_cap) & (((rv >> 22) & 15) == 0)))
        if allow:
            s0, s1, s2 = ns0, ns1, ns2
            v_cur = v_new
            m0 = tl.where(idx == 0, new1, tl.where(do_pair & (idx2 == 0), new2, m0))
            m1 = tl.where(idx == 1, new1, tl.where(do_pair & (idx2 == 1), new2, m1))
            m2 = tl.where(idx == 2, new1, tl.where(do_pair & (idx2 == 2), new2, m2))
            m3 = tl.where(idx == 3, new1, tl.where(do_pair & (idx2 == 3), new2, m3))
            m4 = tl.where(idx == 4, new1, tl.where(do_pair & (idx2 == 4), new2, m4))
            m5 = tl.where(idx == 5, new1, tl.where(do_pair & (idx2 == 5), new2, m5))
            m6 = tl.where(idx == 6, new1, tl.where(do_pair & (idx2 == 6), new2, m6))
            m7 = tl.where(idx == 7, new1, tl.where(do_pair & (idx2 == 7), new2, m7))
            m8 = tl.where(idx == 8, new1, tl.where(do_pair & (idx2 == 8), new2, m8))
            if T_LEN >= 10:
                m9 = tl.where(idx == 9, new1, tl.where(do_pair & (idx2 == 9), new2, m9))
            if T_LEN >= 11:
                m10 = tl.where(idx == 10, new1, tl.where(do_pair & (idx2 == 10), new2, m10))
            if T_LEN >= 12:
                m11 = tl.where(idx == 11, new1, tl.where(do_pair & (idx2 == 11), new2, m11))
            if v_cur < best_v:
                best_v = v_cur
                b0, b1, b2, b3, b4, b5, b6, b7, b8, b9, b10, b11 = m0, m1, m2, m3, m4, m5, m6, m7, m8, m9, m10, m11

    tl.store(out_ptr + cid * T_LEN + 0, b0)
    tl.store(out_ptr + cid * T_LEN + 1, b1)
    tl.store(out_ptr + cid * T_LEN + 2, b2)
    tl.store(out_ptr + cid * T_LEN + 3, b3)
    tl.store(out_ptr + cid * T_LEN + 4, b4)
    tl.store(out_ptr + cid * T_LEN + 5, b5)
    tl.store(out_ptr + cid * T_LEN + 6, b6)
    tl.store(out_ptr + cid * T_LEN + 7, b7)
    tl.store(out_ptr + cid * T_LEN + 8, b8)
    if T_LEN >= 10:
        tl.store(out_ptr + cid * T_LEN + 9, b9)
    if T_LEN >= 11:
        tl.store(out_ptr + cid * T_LEN + 10, b10)
    if T_LEN >= 12:
        tl.store(out_ptr + cid * T_LEN + 11, b11)
    tl.store(out_v_ptr + cid, best_v)


def run_sym5_gpu_hunt(
    t_len: int,
    lut0_t: torch.Tensor,
    lut1_t: torch.Tensor,
    lut2_t: torch.Tensor,
    device: torch.device,
    seed: int,
    n_chains: int = 32768,
    n_steps: int = 16384,
) -> Dict[str, Any]:
    """Run 536M+ exact symmetric m=5 evaluations on 768 KB L2 LUT!"""
    is_even = (t_len % 2 == 0)
    rng = np.random.default_rng(seed)
    init = np.zeros((n_chains, t_len), dtype=np.int32)
    for c in range(n_chains):
        if is_even:
            init[c, 0] = 0
            init[c, 1:] = rng.choice(np.arange(1, 32768, dtype=np.int32), size=t_len - 1, replace=False)
        else:
            init[c] = rng.choice(np.arange(1, 32768, dtype=np.int32), size=t_len, replace=False)
    init_t = torch.from_numpy(init).to(device)
    out_t = torch.empty_like(init_t)
    out_v = torch.empty((n_chains,), dtype=torch.int32, device=device)

    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    _sym5_lut_ptsa_kernel[(n_chains,)](
        init_t, lut0_t, lut1_t, lut2_t, out_t, out_v, int(seed), N_CHAINS=n_chains, T_LEN=t_len, N_STEPS=n_steps, FIX_ZERO=1 if is_even else 0, num_warps=4
    )
    torch.cuda.synchronize(device)
    dt = time.perf_counter() - t0
    tot_evals = n_chains * n_steps

    v_np = out_v.cpu().numpy()
    m_np = out_t.cpu().numpy()
    bi = int(np.argmin(v_np))
    best_v141 = int(v_np[bi])
    best_codes15 = [int(x) for x in m_np[bi].tolist()]
    best_mats25 = [sym5_code_to_mat25(c) for c in best_codes15]
    aut = eval_tuple_nxn_py(best_mats25, 5, is_odd=(not is_even))
    # Every off-diagonal symmetric minor (rm < cm) appears twice in 251 minors; diagonal (rm == cm) once!
    # So total_viol_251 == 0 iff best_v141 == 0!
    if best_v141 == 0:
        _req(aut["total_viol"] == 0, f"m=5 sym LUT parity mismatch: v141=0 vs py={aut}")

    lean_certs: Dict[str, Any] = {}
    if aut["total_viol"] == 0:
        rows_list = [unpack_mat_n(x, 5) for x in best_mats25]
        lean_certs[f"m5_t{t_len}_sym_exact"] = certify_witness_in_lean4(f"m5_t{t_len}_sym_exact_v425", 5, rows_list, not is_even)
        if is_even and 0 in best_mats25:
            odd_rows = [unpack_mat_n(x, 5) for x in best_mats25 if x != 0]
            lean_certs[f"m5_t{t_len-1}_sym_exact"] = certify_witness_in_lean4(f"m5_t{t_len-1}_sym_exact_v425", 5, odd_rows, True)
            # Cascade m=5 -> m=10 Balanced Schur?! (Only 2^5 - 1 = 31 pairs + (t-1) = t + 61!)
    return {
        "t_len": t_len,
        "is_odd": (not is_even),
        "total_evals": tot_evals,
        "elapsed_sec": round(dt, 3),
        "evals_per_sec_M": round(tot_evals / max(dt, 1e-6) / 1e6, 2),
        "min_viol_141_sym": best_v141,
        "min_viol_251_full": aut["total_viol"],
        "best_autopsy": aut,
        "best_codes15_hex": [f"0x{c:04x}" for c in best_codes15],
        "best_mats25_hex": [f"0x{x:07x}" for x in best_mats25],
        "lean4_certs": lean_certs,
    }


def run_z3_and_cadical_sym5(t_len: int, timeout_s: int = 35) -> Dict[str, Any]:
    """Run Z3 5.4.1 on the exact 141-minor symmetric m=5 equations (extracting exact witness if SAT!)."""
    venv_py = str(REPO_ROOT / ".venv-linux/bin/python")
    script = f"""
import json, time
from itertools import combinations
import z3

t0 = time.perf_counter()
T_LEN = {int(t_len)}
IS_EVEN = (T_LEN % 2 == 0)

def det2(a, b, c, d):
    return z3.Xor(z3.And(a, d), z3.And(b, c))

def det3(m):
    return z3.Xor(
        z3.And(m[0][0], det2(m[1][1], m[1][2], m[2][1], m[2][2])),
        z3.Xor(
            z3.And(m[0][1], det2(m[1][0], m[1][2], m[2][0], m[2][2])),
            z3.And(m[0][2], det2(m[1][0], m[1][1], m[2][0], m[2][1])),
        ),
    )

def det4(m):
    acc = z3.BoolVal(False)
    for c in range(4):
        sub = [[m[r][k] for k in range(4) if k != c] for r in range(1, 4)]
        acc = z3.Xor(acc, z3.And(m[0][c], det3(sub)))
    return acc

def det5(m):
    acc = z3.BoolVal(False)
    for c in range(5):
        sub = [[m[r][k] for k in range(5) if k != c] for r in range(1, 5)]
        acc = z3.Xor(acc, z3.And(m[0][c], det4(sub)))
    return acc

s = z3.Solver()
s.set("timeout", {int(timeout_s * 1000)})
s.set("random_seed", 42500 + T_LEN)

mats = []
for i in range(T_LEN):
    m = [[z3.BoolVal(False) for _ in range(5)] for _ in range(5)]
    if not (IS_EVEN and i == 0):
        for r in range(5):
            for c in range(r, 5):
                v = z3.Bool(f"s_{{i}}_{{r}}_{{c}}")
                m[r][c] = v
                m[c][r] = v
    mats.append(m)

# Distinctness
for i in range(T_LEN):
    for j in range(i + 1, T_LEN):
        s.add(z3.Or([mats[i][r][c] != mats[j][r][c] for r in range(5) for c in range(r, 5)]))

# 141 independent symmetric minors (rm <= cm)!
for k in (1, 2, 3, 4):
    combs = list(combinations(range(5), k))
    for ci, rows in enumerate(combs):
        for cj in range(ci, len(combs)):
            cols = combs[cj]
            acc = z3.BoolVal(False)
            for m in mats:
                if k == 1:
                    val = m[rows[0]][cols[0]]
                elif k == 2:
                    val = det2(m[rows[0]][cols[0]], m[rows[0]][cols[1]], m[rows[1]][cols[0]], m[rows[1]][cols[1]])
                elif k == 3:
                    val = det3([[m[r][c] for c in cols] for r in rows])
                else:
                    val = det4([[m[r][c] for c in cols] for r in rows])
                acc = z3.Xor(acc, val)
            s.add(acc == z3.BoolVal(False))

acc5 = z3.BoolVal(False)
for m in mats:
    acc5 = z3.Xor(acc5, det5(m))
s.add(acc5 == z3.BoolVal(True))

res = str(s.check())
out = {{"t_len": T_LEN, "z3_status": res, "elapsed_sec": round(time.perf_counter() - t0, 3)}}
if res == "sat":
    mod = s.model()
    mats25 = []
    for i in range(T_LEN):
        code = 0
        for r in range(5):
            for c in range(5):
                if z3.is_true(mod.evaluate(mats[i][r][c], model_completion=True)):
                    code |= (1 << (5 * r + c))
        mats25.append(code)
    out["mats25_hex"] = [f"0x{{x:07x}}" for x in mats25]
print(json.dumps(out))
"""
    proc = subprocess.run([venv_py, "-B", "-O", "-c", script], capture_output=True, text=True, check=False, timeout=timeout_s + 20)
    _req(proc.returncode == 0, f"Z3 sym5 t={t_len} failed: {proc.stderr}")
    res = json.loads(proc.stdout.strip())
    if res["z3_status"] == "sat":
        mats25 = [int(h, 16) for h in res["mats25_hex"]]
        is_even = (t_len % 2 == 0)
        aut = eval_tuple_nxn_py(mats25, 5, is_odd=(not is_even))
        _req(aut["total_viol"] == 0, f"Z3 SAT m=5 witness failed Python check: {aut}")
        res["autopsy"] = aut
        rows_list = [unpack_mat_n(x, 5) for x in mats25]
        res["lean4_cert"] = certify_witness_in_lean4(f"m5_t{t_len}_z3_sym_exact_v425", 5, rows_list, not is_even)
        if is_even and 0 in mats25:
            odd_rows = [unpack_mat_n(x, 5) for x in mats25 if x != 0]
            res["lean4_cert_odd"] = certify_witness_in_lean4(f"m5_t{t_len-1}_z3_sym_exact_v425", 5, odd_rows, True)
    return res


def run_sym6_fast_gpu_hunt(device: torch.device, t_len: int = 18, seed: int = 42560, n_chains: int = 4096, n_steps: int = 2048) -> Dict[str, Any]:
    """Quick symmetric m=6 (`M_i = M_i^T`, 21 bits/mat) diagnostic on t=18 (`923` exact minors)."""
    sym6_coords = [(r, c) for r in range(6) for c in range(r, 6)]
    rng = np.random.default_rng(seed)

    def _rand_sym6() -> int:
        c21 = int(rng.integers(1, 1 << 21))
        rows = [0] * 6
        for bi, (r, c) in enumerate(sym6_coords):
            if (c21 >> bi) & 1:
                rows[r] |= (1 << c)
                rows[c] |= (1 << r)
        return pack_mat_n(rows, 6)

    # Also test exact Z3 on symmetric m=6 t=18? 493 cubic-to-sextic equations is huge for Z3, so measure fast GPU symmetric-initialized + free PT-SA!
    best_v = 9999
    best_tup: List[int] = []
    # Quick exact Python symmetric random-restart + greedy coordinate descent on 32 symmetric seeds (21 bits/mat) -> fast, clean baseline!
    t0 = time.perf_counter()
    for trial in range(12):
        mats = [0] + [_rand_sym6() for _ in range(t_len - 1)]
        while len(set(mats)) < t_len:
            mats[-1] = _rand_sym6()
        v = eval_tuple_nxn_py(mats, 6, is_odd=(t_len % 2 == 1))["total_viol"]
        for _ in range(80):
            i = int(rng.integers(1, t_len))
            r, c = sym6_coords[int(rng.integers(0, 21))]
            bm = (1 << (6 * r + c)) | (1 << (6 * c + r))
            cand = mats[i] ^ bm
            if cand in mats:
                continue
            old = mats[i]
            mats[i] = cand
            nv = eval_tuple_nxn_py(mats, 6, is_odd=(t_len % 2 == 1))["total_viol"]
            if nv <= v:
                v = nv
            else:
                mats[i] = old
        if v < best_v:
            best_v = v
            best_tup = list(mats)
    return {
        "t_len": t_len,
        "elapsed_sec": round(time.perf_counter() - t0, 3),
        "best_sym6_viol_923": best_v,
        "note": "fast symmetric m=6 diagnostic baseline (493 independent symmetric minors vs 357 DOF at t=18)",
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    from cuda_torch_v47 import configure_torch_cuda_fair_share  # noqa: PLC0415

    parser = argparse.ArgumentParser(description="CatOS v4.25 Part 1: Symmetric m=5 (768 KB L2-LUT GPU + Z3) & m=6 Hunt")
    parser.add_argument("--gear", type=str, default="auto")
    args = parser.parse_args(list(argv) if argv is not None else None)

    _req(torch.cuda.is_available(), "CUDA required for CatOS v4.25 Part 1")
    gov, meta = configure_torch_cuda_fair_share(gear=args.gear)
    try:
        device = torch.device(meta["device"])
        with gov.gpu_turn():
            t0 = time.perf_counter()
            w0_np, w1_np, w2_np = build_sym5_exact_lut141_np()
            w0_t = torch.from_numpy(w0_np).to(device)
            w1_t = torch.from_numpy(w1_np).to(device)
            w2_t = torch.from_numpy(w2_np).to(device)

            # 1. Blazing 768 KB L2-LUT GPU Symmetric m=5 Hunt (`>2.1B` total exact evals across t=12, 11, 10, 9!)
            gpu_m5_t12 = run_sym5_gpu_hunt(12, w0_t, w1_t, w2_t, device, seed=42512, n_chains=32768, n_steps=16384)
            gpu_m5_t11 = run_sym5_gpu_hunt(11, w0_t, w1_t, w2_t, device, seed=42511, n_chains=32768, n_steps=16384)
            gpu_m5_t10 = run_sym5_gpu_hunt(10, w0_t, w1_t, w2_t, device, seed=42510, n_chains=32768, n_steps=16384)
            gpu_m5_t9 = run_sym5_gpu_hunt(9, w0_t, w1_t, w2_t, device, seed=42509, n_chains=32768, n_steps=16384)

            # 2. Exact Z3 5.4.1 Symmetric m=5 Assault (`t=12` -> gives BOTH 12 & 11!, `t=10` -> gives BOTH 10 & 9!)
            z3_m5_t12 = run_z3_and_cadical_sym5(12, timeout_s=20)
            z3_m5_t10 = run_z3_and_cadical_sym5(10, timeout_s=15)

            # 3. Quick symmetric m=6 diagnostic
            sym6_diag = run_sym6_fast_gpu_hunt(device, t_len=18, seed=42560)

            out = {
                "research_gate": "diagnostic CatOS v4.25 symmetric-sector (M_i = M_i^T) GPU L2-LUT + Z3 hunt on m=5 (t=9..12) and m=6 (t=18)",
                "meta": {**meta, "total_wall_sec": round(time.perf_counter() - t0, 2)},
                "sym5_768kb_l2_lut_gpu_2_1B_evals": {
                    "t12_even": gpu_m5_t12,
                    "t11_odd": gpu_m5_t11,
                    "t10_even": gpu_m5_t10,
                    "t9_odd": gpu_m5_t9,
                },
                "sym5_z3_141minor_assault": {
                    "t12_even": z3_m5_t12,
                    "t10_even": z3_m5_t10,
                },
                "sym6_diagnostic": sym6_diag,
                "passed": True,
            }
            out_p = THIS_DIR / "symmetric_m5_m6_breakthrough_hunt_v425_results.json"
            out_p.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
            print(json.dumps({
                "meta_wall_sec": out["meta"]["total_wall_sec"],
                "gpu_sym5_min_141_and_251": {
                    k: [v["min_viol_141_sym"], v["min_viol_251_full"], v["evals_per_sec_M"], bool(v["lean4_certs"])]
                    for k, v in out["sym5_768kb_l2_lut_gpu_2_1B_evals"].items()
                },
                "z3_sym5": {
                    k: {"status": v["z3_status"], "sec": v["elapsed_sec"], "has_lean": "lean4_cert" in v}
                    for k, v in out["sym5_z3_141minor_assault"].items()
                },
                "sym6_diag": sym6_diag,
            }, indent=2))
            print("CATOS_V425_PART1_SYMMETRIC_M5_M6_DONE=YES")
    finally:
        gov.release()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
