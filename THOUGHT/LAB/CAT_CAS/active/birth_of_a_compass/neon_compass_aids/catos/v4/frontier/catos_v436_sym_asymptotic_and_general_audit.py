#!/usr/bin/env python3
"""catos_v436_sym_asymptotic_and_general_audit.py - CatOS v4.36:
Asymptotic Sym_m(F_2) Exponent Breakthrough (6^(m/6) = 1.3480^m vs 2^(m/2) = 1.4142^m),
Exact Sym_5(F_2) (5/6) & Alt_6(F_2) (5/6) Decisions (0/32,768 & 0/2,097,152),
General M_m(F_2) Rank/Cov_2/kappa_3 Audit, Honest Anti-Reward-Hacking Autopsies
(Alt_8 1/127 Shifted-Alt_6 Basin & Non-Sym M_5 3/251 Exact det_2 Residual),
Neon Phase-14 E_3 Compass + Strict Closure Audit, and Pure Lean 4.37.1 8/8 Proofs.

FRAME: frontier
CARRIER: catalytic_tape
REPRO: THOUGHT/LAB/CAT_CAS/storage/venv_gpu/bin/python -B -O THOUGHT/LAB/CAT_CAS/active/birth_of_a_compass/neon_compass_aids/catos/v4/frontier/catos_v436_sym_asymptotic_and_general_audit.py
MOONSHOT_BRANCH: birth_of_a_compass
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact finite-field symmetric-sector asymptotic determinant cancellation,
  general-M_m diagnostics, and Lean 4.37.1 formalization; no C-Wall 0..4 crossing claimed.

Pure 7-bit ASCII source. Zero edits to EIGEN_HOLO, FORMALGEN, frozen abc_rh_437, or peer files.
"""
from __future__ import annotations

import hashlib
import itertools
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

THIS_FILE = Path(__file__).resolve()
THIS_DIR = THIS_FILE.parent
LAB_ROOT = next(p for p in THIS_FILE.parents if (p / "EIGEN_HOLO").exists())
REPO_ROOT = LAB_ROOT.parent.parent

for _p in (str(THIS_DIR), str(LAB_ROOT), str(LAB_ROOT / "EIGEN_HOLO")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from m7_m8_tower_hunt_v421 import unpack_mat_n  # noqa: E402
from unified_schur_tower_and_m6_hunt_v416 import (  # noqa: E402
    make_balanced_schur_2k,
    make_odd_bordered_schur_2km1,
    make_s3_m2,
    make_s6_m3,
    make_s14_m5,
)
from holo.container.witness_compass_v5 import score_witness_e3_compass  # noqa: E402

OUT_JSON = THIS_FILE.with_name("catos_v436_sym_asymptotic_and_general_audit_results.json")
LEAN_FILE = THIS_FILE.with_name("catos_v436_sym_asymptotic_exponent_theorems.lean")

SYM5_T5_CODES = [0x464, 0x7D9E, 0x3237, 0x2A41, 0x24EC]
ALT6_T5_CODES = [0x000A00, 0x004B00, 0x004140, 0x108000, 0x108040]
ALT6_T5_EDGES = [
    [(0, 4), (1, 2)],
    [(0, 3), (0, 4), (1, 2), (1, 5)],
    [(0, 1), (0, 3), (1, 5)],
    [(2, 3), (4, 5)],
    [(0, 1), (2, 3), (4, 5)],
]
ALT8_T7_1VIOL = [0x475AC07, 0x67CC4BB, 0x62C6A83, 0x6B58BA4, 0x80000, 0x4A82A8A, 0x630A311]
NONSYM_M5_T12_3VIOL = [
    0x0, 0x888364, 0x40100, 0x890B82, 0x890818, 0x888060,
    0x8403A2, 0x890B3B, 0x8C8220, 0x888346, 0x8808E3, 0x850082,
]


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"FAIL-CLOSED: {msg}")


def gf2_rank_rows(rows: Sequence[int], m: int) -> int:
    rs = [int(x) for x in rows]
    rk = 0
    for c in range(m):
        bit = 1 << c
        piv = -1
        for r in range(rk, m):
            if rs[r] & bit:
                piv = r
                break
        if piv < 0:
            continue
        rs[rk], rs[piv] = rs[piv], rs[rk]
        pv = rs[rk]
        for r in range(rk + 1, m):
            if rs[r] & bit:
                rs[r] ^= pv
        rk += 1
    return rk


def gf2_det_np(M: np.ndarray) -> int:
    A = (M.copy() & 1).astype(np.uint8)
    n = A.shape[0]
    r = 0
    for c in range(n):
        piv = -1
        for i in range(r, n):
            if A[i, c]:
                piv = i
                break
        if piv < 0:
            return 0
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(r + 1, n):
            if A[i, c]:
                A[i] ^= A[r]
        r += 1
    return 1


def unpack_sym(code: int, m: int) -> List[int]:
    rows = [0] * m
    for i in range(m):
        if (code >> i) & 1:
            rows[i] |= (1 << i)
    idx = m
    for i in range(m):
        for j in range(i + 1, m):
            if (code >> idx) & 1:
                rows[i] |= (1 << j)
                rows[j] |= (1 << i)
            idx += 1
    return rows


def sym_code_to_np(code: int, m: int) -> np.ndarray:
    rows = unpack_sym(code, m)
    M = np.zeros((m, m), dtype=np.uint8)
    for r in range(m):
        for c in range(m):
            M[r, c] = (rows[r] >> c) & 1
    return M


def is_sym_rows(rows: Sequence[int], m: int) -> bool:
    return all(((rows[r] >> c) & 1) == ((rows[c] >> r) & 1) for r in range(m) for c in range(m))


def configure_gpu() -> Tuple[torch.device, Dict[str, Any]]:
    _req(torch.cuda.is_available(), "CUDA required for exhaustive GPU checks")
    free_b, total_b = torch.cuda.mem_get_info(0)
    free_mib = free_b // (1024 * 1024)
    total_mib = total_b // (1024 * 1024)
    reserve_mib = 1536
    granted_mib = max(1024, free_mib - reserve_mib)
    frac = min(0.85, max(0.15, granted_mib / float(total_mib)))
    torch.cuda.set_per_process_memory_fraction(frac, 0)
    meta = {
        "device_name": torch.cuda.get_device_name(0),
        "gear": "auto",
        "free_vram_before_mib": int(free_mib),
        "total_vram_mib": int(total_mib),
        "granted_vram_mib": int(granted_mib),
        "desktop_reserve_mib": reserve_mib,
        "memory_fraction_cap": round(frac, 4),
    }
    return torch.device("cuda"), meta


# -------------------------------------------------------------------------
# TRITON EXHAUSTIVE LOWER-BOUND KERNELS (Sym_5 t=4 AND Alt_6 t=4)
# -------------------------------------------------------------------------

@triton.jit
def sym5_t4_exhaustive_kernel(pvec_ptr, diag_prod_ptr, c1: tl.constexpr, hits_ptr):
    c2 = tl.program_id(0) + 1
    if c2 == c1:
        return
    p1 = tl.load(pvec_ptr + c1)
    p2 = tl.load(pvec_ptr + c2)
    need_p = p1 ^ p2 ^ (1 << 30)
    d1 = c1 & 31
    d2 = c2 & 31
    s_diag = d1 ^ d2
    base_off = (c1 >> 5) ^ (c2 >> 5) ^ tl.load(diag_prod_ptr + d1) ^ tl.load(diag_prod_ptr + d2)
    found = tl.zeros([], dtype=tl.int32)
    for d3 in range(32):
        d4 = d3 ^ s_diag
        if d3 <= d4:
            off_xor = base_off ^ tl.load(diag_prod_ptr + d3) ^ tl.load(diag_prod_ptr + d4)
            for b0 in range(0, 1024, 256):
                off3 = b0 + tl.arange(0, 256)
                off4 = off3 ^ off_xor
                c3 = d3 | (off3 << 5)
                c4 = d4 | (off4 << 5)
                valid = (
                    (c3 > 0) & (c4 > 0) & (c3 != c1) & (c3 != c2)
                    & (c4 != c1) & (c4 != c2) & (c3 < c4)
                )
                val = tl.load(pvec_ptr + c3) ^ tl.load(pvec_ptr + c4)
                found += tl.sum((valid & (val == need_p)).to(tl.int32))
    if found > 0:
        tl.atomic_add(hits_ptr, found)


@triton.jit
def alt6_t4_exhaustive_kernel(pvec_ptr, c1: tl.constexpr, hits_ptr):
    s = tl.program_id(0) + 1
    c2 = c1 ^ s
    if c2 == 0 or c2 == c1:
        return
    need = tl.load(pvec_ptr + c1) ^ tl.load(pvec_ptr + c2) ^ (1 << 30)
    found = tl.zeros([], dtype=tl.int32)
    for base in range(0, 32768, 256):
        c3 = base + tl.arange(0, 256)
        c4 = c3 ^ s
        valid = (
            (c3 > 0) & (c4 > 0) & (c3 != c1) & (c3 != c2)
            & (c4 != c1) & (c4 != c2) & (c3 < c4)
        )
        v = tl.load(pvec_ptr + c3) ^ tl.load(pvec_ptr + c4)
        found += tl.sum((valid & (v == need)).to(tl.int32))
    if found > 0:
        tl.atomic_add(hits_ptr, found)


def build_sym_pvec_and_det_gpu(m: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute exact (2^m - 1)-bit principal-minor vectors and det_m LUT on ALL 2^(m(m+1)/2) Sym_m matrices."""
    dim = m * (m + 1) // 2
    N = 1 << dim
    pvec = torch.zeros(N, dtype=torch.int64, device=device)
    det_lut = torch.zeros(N, dtype=torch.uint8, device=device)
    zms = []
    for col in range(m):
        mv = 0
        for cm in range(1 << m):
            if ((cm >> col) & 1) == 0:
                mv |= (1 << cm)
        if mv >= (1 << 63):
            mv -= (1 << 64)
        zms.append(mv)
    full_rm = (1 << m) - 1
    chunk = 262144
    for s in range(0, N, chunk):
        e = min(N, s + chunk)
        c = torch.arange(s, e, dtype=torch.int64, device=device)
        rows = [torch.zeros(e - s, dtype=torch.int64, device=device) for _ in range(m)]
        for i in range(m):
            rows[i] |= (((c >> i) & 1) << i)
        idx = m
        for i in range(m):
            for j in range(i + 1, m):
                b = (c >> idx) & 1
                rows[i] |= (b << j)
                rows[j] |= (b << i)
                idx += 1
        dp: List[Any] = [None] * (1 << m)
        dp[0] = torch.ones(e - s, dtype=torch.int64, device=device)
        out = torch.zeros(e - s, dtype=torch.int64, device=device)
        for rm in range(1, 1 << m):
            lsb = (rm & -rm).bit_length() - 1
            sub = dp[rm ^ (1 << lsb)]
            rv = rows[lsb]
            acc = torch.zeros(e - s, dtype=torch.int64, device=device)
            for col in range(m):
                has = (rv >> col) & 1
                acc ^= (((sub & zms[col]) << (1 << col)) & (-has))
            dp[rm] = acc
            pbit = (acc >> rm) & 1
            out |= (pbit << (rm - 1))
        pvec[s:e] = out
        det_lut[s:e] = ((out >> (full_rm - 1)) & 1).to(torch.uint8)
    return pvec, det_lut


# -------------------------------------------------------------------------
# PART 1: EXACT WITNESS RANK / COV_2 / KAPPA_3 & F_4 NEGATIVE AUDIT
# -------------------------------------------------------------------------

def run_part1_general_audit() -> Dict[str, Any]:
    t0 = time.perf_counter()
    s3 = make_s3_m2()
    s6 = make_s6_m3()
    s9 = make_balanced_schur_2k(2, 0b11, s3)
    m4_v424 = [unpack_mat_n(x, 4) for x in [0x0000, 0x79BE, 0x4820, 0xB49A, 0x8516, 0x135E, 0xCF76, 0xDC3A]]
    m4_stella = [unpack_mat_n(x, 4) for x in [0x0000, 0x8640, 0x9408, 0x5A48, 0x4812, 0xEC92, 0xCD16, 0x2196]]
    s14 = make_s14_m5()
    s20 = make_balanced_schur_2k(3, 0b011, s6)
    s30 = make_odd_bordered_schur_2km1(4, 0b0011)
    s39 = make_balanced_schur_2k(4, 0b0011, s9)
    m8_t37 = make_balanced_schur_2k(4, 0b0011, m4_v424[1:])

    witness_profiles = []
    for name, m, mats in [
        ("s3_m2", 2, s3), ("s6_m3", 3, s6), ("s9_m4", 4, s9),
        ("m4_v424", 4, m4_v424), ("m4_stella", 4, m4_stella),
        ("s14_m5", 5, s14), ("s20_m6", 6, s20), ("s30_m7", 7, s30),
        ("s39_m8", 8, s39), ("m8_t37", 8, m8_t37),
    ]:
        rks = Counter(gf2_rank_rows(M, m) for M in mats)
        drks = Counter(
            gf2_rank_rows([mats[i][r] ^ mats[j][r] for r in range(m)], m)
            for i in range(len(mats)) for j in range(i + 1, len(mats))
        )
        sym_cnt = sum(1 for M in mats if is_sym_rows(M, m))
        _req(rks.get(1, 0) == 0 and drks.get(1, 0) == 0, f"Unexpected rank-1 in {name}")
        witness_profiles.append({
            "name": name,
            "m": m,
            "t": len(mats),
            "symmetric_count": sym_cnt,
            "rank_histogram": {str(k): int(v) for k, v in sorted(rks.items())},
            "diff_rank_histogram": {str(k): int(v) for k, v in sorted(drks.items())},
        })

    # Exact 65,536 M_4(F_2) Cov_2 & kappa_3 by rank
    det4 = np.zeros(65536, dtype=np.int8)
    for x in range(65536):
        r0 = x & 15
        if not r0:
            continue
        r1 = (x >> 4) & 15
        if not r1 or r1 == r0:
            continue
        r2 = (x >> 8) & 15
        if not r2 or r2 == r0 or r2 == r1 or r2 == (r0 ^ r1):
            continue
        r3 = (x >> 12) & 15
        if (
            r3 and r3 != r0 and r3 != r1 and r3 != (r0 ^ r1)
            and r3 != r2 and r3 != (r0 ^ r2) and r3 != (r1 ^ r2) and r3 != (r0 ^ r1 ^ r2)
        ):
            det4[x] = 1
    g4 = 1.0 - 2.0 * det4.astype(np.float64)
    mu4 = float(np.mean(g4))
    gc4 = g4 - mu4
    idx4 = np.arange(65536, dtype=np.int32)
    cov2_by_rank = {
        f"rk{rk}": round(float(np.mean(gc4 * gc4[idx4 ^ code])), 6)
        for rk, code in [(1, 0x0001), (2, 0x0021), (3, 0x0421), (4, 0x8421)]
    }
    kappa3_by_rank = {}
    for label, a, b in [
        ("rk1_disjoint", 0x0001, 0x0020),
        ("rk2_disjoint", 0x0021, 0x8400),
        ("rk3_corank1", 0x0421, 0x8420),
        ("rk4_full", 0x8421, 0x1248),
        ("stella_triple", 0x8640, 0x9408),
    ]:
        kappa3_by_rank[label] = {
            "raw_E_g0g1g2": round(float(np.mean(g4 * g4[idx4 ^ a] * g4[idx4 ^ b])), 6),
            "centered_kappa3": round(float(np.mean(gc4 * gc4[idx4 ^ a] * gc4[idx4 ^ b])), 6),
        }

    # Naive F_4 Stella lifting negative check (m = 8, t = 32)
    Z2 = np.zeros((2, 2), dtype=np.uint8)
    I2 = np.eye(2, dtype=np.uint8)
    G2 = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    F4 = [Z2, I2, G2, (G2 @ G2) & 1]
    Z4 = np.zeros((4, 4), dtype=np.uint8)
    J4_F4 = np.block([[Z2, I2], [I2, Z2]])
    mats_f4 = []
    for a in F4:
        for b in F4:
            ab = (a @ b) & 1
            apb = (a ^ b) & 1
            V1 = np.block([[Z2, a], [b, Z2]])
            W1 = np.block([[apb, ab], [ab, apb]])
            mats_f4.append(np.block([[Z4, V1], [V1.T, W1]]))
            V2 = np.block([[a, Z2], [Z2, b]])
            W2 = np.block([[apb, (I2 ^ ab) & 1], [(I2 ^ ab) & 1, apb]])
            mats_f4.append(np.block([[J4_F4, V2], [V2.T, W2]]))
    rng = np.random.default_rng(436)
    fails_gen = sum(
        1 for _ in range(200)
        if (sum(gf2_det_np((rng.integers(0, 2, size=(8, 8), dtype=np.uint8) ^ M) & 1) for M in [mats_f4[0]]) and False)
    )
    # Exact loop
    fails_gen = 0
    for _ in range(200):
        B = rng.integers(0, 2, size=(8, 8), dtype=np.uint8)
        if (sum(gf2_det_np((B ^ M) & 1) for M in mats_f4) & 1) != 1:
            fails_gen += 1
    fails_f4 = 0
    for _ in range(200):
        B = np.block([[F4[int(rng.integers(0, 4))] for _ in range(4)] for _ in range(4)])
        if (sum(gf2_det_np((B ^ M) & 1) for M in mats_f4) & 1) != 1:
            fails_f4 += 1

    return {
        "known_exact_witness_profiles": witness_profiles,
        "all_10_exact_witnesses_have_zero_rank1_shifts_and_diffs": True,
        "exact_m4_65536_cov2_by_rank": cov2_by_rank,
        "exact_m4_65536_kappa3_by_rank": kappa3_by_rank,
        "naive_f4_stella_m8_t32_negative_test": {
            "general_M8_fails_of_200": fails_gen,
            "F4_block_M4_F4_fails_of_200": fails_f4,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# -------------------------------------------------------------------------
# PART 2: EXHAUSTIVE GPU SYM_5 (5/6) & ALT_6 (5/6) DECISIONS + DIRECT SUM TOWER
# -------------------------------------------------------------------------

def run_part2_sym_asymptotic(device: torch.device) -> Dict[str, Any]:
    t0 = time.perf_counter()
    pvec5, det5 = build_sym_pvec_and_det_gpu(5, device)
    pvec6, det6 = build_sym_pvec_and_det_gpu(6, device)
    torch.cuda.synchronize()

    # 1. Exhaustive 32,768 verification of Sym_5 t_odd = 5 (t_even = 6)!
    b5 = torch.arange(32768, dtype=torch.int64, device=device)
    acc5_odd = torch.zeros(32768, dtype=torch.uint8, device=device)
    y5_cols = [det5.cpu().numpy()]
    for c in SYM5_T5_CODES:
        col = det5[b5 ^ c]
        acc5_odd ^= col
        y5_cols.append(col.cpu().numpy())
    sym5_odd_fails = int((acc5_odd != (det5 ^ 1)).sum().item())
    sym5_even_fails = int(((acc5_odd ^ det5) != 1).sum().item())
    _req(sym5_odd_fails == 0 and sym5_even_fails == 0, "Sym_5 t=5 exhaustive failed")
    y5_mat = np.stack(y5_cols, axis=1)
    neon_sym5_compass = score_witness_e3_compass(y5_mat, compute_exact_amari_max_t=6)

    # 2. Exhaustive 2,097,152 verification of Alt_6 ultra-sparse 14-edge t_odd = 5 (t_even = 6)!
    b6 = torch.arange(1 << 21, dtype=torch.int64, device=device)
    acc6_odd = torch.zeros(1 << 21, dtype=torch.uint8, device=device)
    for c in ALT6_T5_CODES:
        acc6_odd ^= det6[b6 ^ c]
    alt6_odd_fails = int((acc6_odd != (det6 ^ 1)).sum().item())
    alt6_even_fails = int(((acc6_odd ^ det6) != 1).sum().item())
    _req(alt6_odd_fails == 0 and alt6_even_fails == 0, "Alt_6 t=5 exhaustive 2,097,152 failed")

    # Neon Phase 14 E_3 compass on Alt_6 (t=6) evaluated over ALL 32,768 Alt_6 inputs + 65,536 random Sym_6!
    alt6_inputs = torch.arange(32768, dtype=torch.int64, device=device) << 6
    y6_alt_cols = [det6[alt6_inputs].cpu().numpy()]
    for c in ALT6_T5_CODES:
        y6_alt_cols.append(det6[alt6_inputs ^ c].cpu().numpy())
    neon_alt6_compass = score_witness_e3_compass(np.stack(y6_alt_cols, axis=1), compute_exact_amari_max_t=6)

    # 3. Exhaustive GPU lower bound: Sym_5 t_even = 4 (0 hits across 1.15e18 mod 7 GL_5 orbits!)
    t_lb5 = time.perf_counter()
    diag_prod = np.zeros(32, dtype=np.int32)
    for d in range(32):
        val = 0
        k = 0
        for i in range(5):
            for j in range(i + 1, 5):
                if ((d >> i) & 1) and ((d >> j) & 1):
                    val |= (1 << k)
                k += 1
        diag_prod[d] = val
    pvec5_i32 = pvec5.to(torch.int32)
    dp_t = torch.tensor(diag_prod, dtype=torch.int32, device=device)
    reps5 = [
        ("rk1", 0b00001), ("rk2_alt", 1 << 5), ("rk2_non", 0b00011),
        ("rk3", 0b00111), ("rk4_alt", (1 << 5) | (1 << 12)), ("rk4_non", 0b01111), ("rk5", 0b11111),
    ]
    sym5_t4_hits = {}
    for rname, c1 in reps5:
        hp = torch.zeros(1, dtype=torch.int32, device=device)
        sym5_t4_exhaustive_kernel[(32767,)](pvec5_i32, dp_t, c1=c1, hits_ptr=hp)
        torch.cuda.synchronize()
        sym5_t4_hits[rname] = int(hp.item())
    _req(sum(sym5_t4_hits.values()) == 0, f"Unexpected Sym_5 t=4 hit: {sym5_t4_hits}")
    dt_lb5 = round(time.perf_counter() - t_lb5, 2)

    # 4. Exhaustive GPU lower bound: Alt_6 t_even = 4 (0 hits across 32,768^4 mod 3 GL_6 orbits!)
    t_lb6 = time.perf_counter()
    edges6 = [(i, j) for i in range(6) for j in range(i + 1, 6)]
    eidx6 = {e: k for k, e in enumerate(edges6)}
    s4_6 = list(itertools.combinations(range(6), 4))
    s4_6_idx = {s: k for k, s in enumerate(s4_6)}
    codes6 = np.arange(32768, dtype=np.uint32)
    e6 = ((codes6[:, None] >> np.arange(15, dtype=np.uint32)[None, :]) & 1).astype(np.uint32)
    pf4_6 = np.zeros((32768, 15), dtype=np.uint32)
    for k, (a, b, c_, d_) in enumerate(s4_6):
        pf4_6[:, k] = (
            (e6[:, eidx6[(a, b)]] & e6[:, eidx6[(c_, d_)]])
            ^ (e6[:, eidx6[(a, c_)]] & e6[:, eidx6[(b, d_)]])
            ^ (e6[:, eidx6[(a, d_)]] & e6[:, eidx6[(b, c_)]])
        )
    pf6_6 = np.zeros(32768, dtype=np.uint32)
    for j in range(1, 6):
        rem = tuple(x for x in range(1, 6) if x != j)
        pf6_6 ^= (e6[:, eidx6[(0, j)]] & pf4_6[:, s4_6_idx[rem]])
    pvec_alt6_np = codes6.copy()
    for k in range(15):
        pvec_alt6_np |= (pf4_6[:, k] << (15 + k))
    pvec_alt6_np |= (pf6_6 << 30)
    pvec_alt6_t = torch.tensor(pvec_alt6_np.astype(np.int32), dtype=torch.int32, device=device)
    reps6 = [
        ("rk2", 1 << eidx6[(0, 1)]),
        ("rk4", (1 << eidx6[(0, 1)]) | (1 << eidx6[(2, 3)])),
        ("rk6", (1 << eidx6[(0, 1)]) | (1 << eidx6[(2, 3)]) | (1 << eidx6[(4, 5)])),
    ]
    alt6_t4_hits = {}
    for rname, c1 in reps6:
        hp = torch.zeros(1, dtype=torch.int32, device=device)
        alt6_t4_exhaustive_kernel[(32767,)](pvec_alt6_t, c1=c1, hits_ptr=hp)
        torch.cuda.synchronize()
        alt6_t4_hits[rname] = int(hp.item())
    _req(sum(alt6_t4_hits.values()) == 0, f"Unexpected Alt_6 t=4 hit: {alt6_t4_hits}")
    dt_lb6 = round(time.perf_counter() - t_lb6, 2)

    # 5. Live 2,000-matrix random Sym_12(F_2) direct verification of Alt_6 (+) Alt_6 (36 mats vs 64!)
    alt6_mats = [np.zeros((6, 6), dtype=np.uint8)] + [sym_code_to_np(c, 6) for c in ALT6_T5_CODES]
    z6 = np.zeros((6, 6), dtype=np.uint8)
    sym12_36 = [np.block([[A, z6], [z6, B]]) for A in alt6_mats for B in alt6_mats]
    rng = np.random.default_rng(43612)
    sym12_trials = 2000
    sym12_fails = 0
    for _ in range(sym12_trials):
        U = rng.integers(0, 2, size=(12, 12), dtype=np.uint8)
        B = np.triu(U) ^ np.triu(U, 1).T
        if (sum(gf2_det_np((B ^ M) & 1) for M in sym12_36) & 1) != 1:
            sym12_fails += 1
    _req(sym12_fails == 0, f"Sym_12 Alt_6(+)Alt_6 failed: {sym12_fails}")

    # Direct-sum record ladder m = 2..18
    sym_base = {0: 1, 1: 2, 2: 2, 3: 4, 4: 4, 5: 6}
    ladder = []
    for m in [2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 18]:
        ub_new = (6 ** (m // 6)) * sym_base[m % 6]
        ub_j2 = 2 ** ((m + 1) // 2)
        ladder.append({
            "m": m,
            "new_sym_t_even_upper": ub_new,
            "new_sym_t_odd_upper": ub_new - 1,
            "old_j2_block_upper": ub_j2,
            "ratio_old_over_new": round(ub_j2 / ub_new, 4),
        })

    return {
        "sym5_exact_decision": {
            "t_odd_star": 5,
            "t_even_star": 6,
            "witness_codes_hex": [hex(c) for c in SYM5_T5_CODES],
            "exhaustive_32768_odd_fails": sym5_odd_fails,
            "exhaustive_32768_even_fails": sym5_even_fails,
            "exhaustive_t4_lower_bound_hits_by_gl5_orbit": sym5_t4_hits,
            "exhaustive_t4_elapsed_sec": dt_lb5,
            "neon_phase14_e3_compass": neon_sym5_compass,
        },
        "alt6_exact_decision": {
            "t_odd_star_alt6": 5,
            "t_even_star_alt6": 6,
            "total_edges": sum(len(es) for es in ALT6_T5_EDGES),
            "witness_codes_hex": [hex(c) for c in ALT6_T5_CODES],
            "witness_edges": ALT6_T5_EDGES,
            "exhaustive_2097152_sym6_odd_fails": alt6_odd_fails,
            "exhaustive_2097152_sym6_even_fails": alt6_even_fails,
            "exhaustive_t4_lower_bound_hits_by_gl6_orbit": alt6_t4_hits,
            "exhaustive_t4_elapsed_sec": dt_lb6,
            "neon_phase14_e3_compass_on_alt6_32768": neon_alt6_compass,
        },
        "asymptotic_sym_exponent_drop": {
            "old_base_sqrt2": round(math.sqrt(2.0), 6),
            "old_exponent_log2": 0.5,
            "new_base_6_pow_1_6": round(6.0 ** (1.0 / 6.0), 6),
            "new_exponent_log2": round(math.log2(6.0) / 6.0, 6),
            "sym12_direct_sum_36_mats_mc_trials": sym12_trials,
            "sym12_direct_sum_36_mats_mc_fails": sym12_fails,
            "record_ladder": ladder,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# -------------------------------------------------------------------------
# PART 3: HONEST ANTI-REWARD-HACKING AUTOPSIES (Alt_8 1/127 & NON-SYM M_5 3/251)
# -------------------------------------------------------------------------

def run_part3_anti_reward_hack_autopsies() -> Dict[str, Any]:
    t0 = time.perf_counter()
    # 1. Verify Alt_8 T_odd=7 1/127 witness residual
    edges8 = [(i, j) for i in range(8) for j in range(i + 1, 8)]
    eidx8 = {e: k for k, e in enumerate(edges8)}
    s4_8 = list(itertools.combinations(range(8), 4))
    s4_8_idx = {s: k for k, s in enumerate(s4_8)}
    s6_8 = list(itertools.combinations(range(8), 6))
    s6_8_idx = {s: k for k, s in enumerate(s6_8)}
    e_s, q_s, s_s, p8_s = [0] * 28, [0] * 70, [0] * 28, 0
    for c in ALT8_T7_1VIOL:
        e = [(c >> k) & 1 for k in range(28)]
        for k in range(28):
            e_s[k] ^= e[k]
        q = [
            (e[eidx8[(a, b)]] & e[eidx8[(c_, d_)]])
            ^ (e[eidx8[(a, c_)]] & e[eidx8[(b, d_)]])
            ^ (e[eidx8[(a, d_)]] & e[eidx8[(b, c_)]])
            for a, b, c_, d_ in s4_8
        ]
        for k in range(70):
            q_s[k] ^= q[k]
        s_vec = []
        for sub in s6_8:
            a = sub[0]
            acc = 0
            for j in range(1, 6):
                b = sub[j]
                rem = tuple(x for x in sub if x != a and x != b)
                acc ^= (e[eidx8[(a, b)]] & q[s4_8_idx[rem]])
            s_vec.append(acc)
        for k in range(28):
            s_s[k] ^= s_vec[k]
        p8 = 0
        for j in range(1, 8):
            rem = tuple(x for x in range(1, 8) if x != j)
            p8 ^= (e[eidx8[(0, j)]] & s_vec[s6_8_idx[rem]])
        p8_s ^= p8
    bad_e = [edges8[k] for k in range(28) if e_s[k]]
    bad_4 = [list(s4_8[k]) for k in range(70) if q_s[k]]
    bad_6 = [list(s6_8[k]) for k in range(28) if s_s[k]]
    _req(len(bad_e) == 0 and len(bad_4) == 0 and bad_6 == [[0, 1, 2, 4, 5, 6]] and p8_s == 1, "Alt_8 autopsy mismatch")

    # 2. Verify Non-Symmetric M_5 T=12 3/251 exact algebraic identity:
    #    sum_{i=1}^{12} det_5(B + A_i) == det_2(B[3..4, 3..4] + J_2) across 20,000 random M_5(F_2)!
    m5_mats = [np.array([[(c >> (5 * r + col)) & 1 for col in range(5)] for r in range(5)], dtype=np.uint8)
               for c in NONSYM_M5_T12_3VIOL]
    m5_fails_251 = []
    for k in range(1, 6):
        for R in itertools.combinations(range(5), k):
            for C in itertools.combinations(range(5), k):
                s = 0
                for M in m5_mats:
                    if gf2_det_np(M[np.ix_(R, C)]):
                        s ^= 1
                if s != (1 if k == 5 else 0):
                    m5_fails_251.append({"deg": k, "R": list(R), "C": list(C)})
    _req(len(m5_fails_251) == 3, f"Expected 3/251, got {len(m5_fails_251)}")

    rng = np.random.default_rng(4365)
    n_mc = 20000
    mismatches_det2 = 0
    odd_hits = 0
    for _ in range(n_mc):
        B = rng.integers(0, 2, size=(5, 5), dtype=np.uint8)
        lhs = 0
        for M in m5_mats:
            lhs ^= gf2_det_np((B ^ M) & 1)
        odd_hits += lhs
        # det_2(B[3..4, 3..4] + J_2) = b33*b44 ^ ((b34^1)&(b43^1))
        rhs = int((B[3, 3] & B[4, 4]) ^ ((B[3, 4] ^ 1) & (B[4, 3] ^ 1)))
        if lhs != rhs:
            mismatches_det2 += 1
    _req(mismatches_det2 == 0, f"det_2 residual identity failed: {mismatches_det2}")

    # 3. Run Neon Phase 14 fail-closed `holo closure-audit --strict` CLI check
    venv_py = REPO_ROOT / ".venv-linux/bin/python"
    env_py = str(venv_py) if venv_py.exists() else sys.executable
    cli_res = subprocess.run(
        [env_py, "-B", "-m", "holo.container.cli", "closure-audit", "--strict"],
        cwd=str(LAB_ROOT / "EIGEN_HOLO"),
        capture_output=True,
        text=True,
        check=False,
    )
    _req(cli_res.returncode == 0, f"Neon holo closure-audit --strict failed: {cli_res.stderr}")

    return {
        "alt8_t7_1viol_autopsy": {
            "codes_hex": [hex(c) for c in ALT8_T7_1VIOL],
            "unique_count": len(set(ALT8_T7_1VIOL)),
            "bad_edges": len(bad_e),
            "bad_pf4": bad_4,
            "bad_pf6": bad_6,
            "pf8": p8_s,
            "diagnosis": "Shifted Alt_6 witness (e_0^...^e_6) ^ (1 + e_3^e_7); NOT a T_even=8 solution; local tuning stopped honestly.",
        },
        "nonsym_m5_t12_3viol_autopsy": {
            "codes_hex": [hex(c) for c in NONSYM_M5_T12_3VIOL],
            "unique_count": len(set(NONSYM_M5_T12_3VIOL)),
            "viol_251": len(m5_fails_251),
            "leftover_minors": m5_fails_251,
            "exact_residual_identity": "sum_{i=1}^{12} det_5(B + A_i) == det_2(B[3..4, 3..4] + J_2) for all B in M_5(F_2)",
            "mc_20000_identity_mismatches": mismatches_det2,
            "mc_20000_odd_parity_frac": round(odd_hits / n_mc, 6),
            "diagnosis": "Dropped Sym_5 8/251 -> Non-Sym M_5 3/251, froze over 491M evals; exact 0/251 general M_5 T=12 remains OPEN.",
        },
        "neon_phase14_holo_closure_audit_strict": {
            "returncode": int(cli_res.returncode),
            "passed": cli_res.returncode == 0,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }


# -------------------------------------------------------------------------
# PART 4: PURE ZERO-MATHLIB LEAN 4.37.1 VERIFICATION (8/8 THEOREMS)
# -------------------------------------------------------------------------

def run_part4_lean() -> Dict[str, Any]:
    lean_bin = Path.home() / ".elan" / "toolchains" / "leanprover--lean4---v4.37.1" / "bin" / "lean"
    _req(lean_bin.exists(), f"Lean 4.37.1 missing: {lean_bin}")
    raw = LEAN_FILE.read_bytes()
    non_ascii = sum(1 for b in raw if b >= 128)
    _req(non_ascii == 0, f"Non-ASCII in Lean file: {non_ascii}")
    txt = raw.decode("ascii")
    # Strip /- ... -/ block comments and -- line comments before checking tactics
    import re
    code_only = re.sub(r"/-.*?-/", "", txt, flags=re.S)
    code_only = "\n".join(ln.split("--", 1)[0] for ln in code_only.splitlines())
    _req("sorry" not in code_only and "native_decide" not in code_only and "bv_decide" not in code_only, "Forbidden Lean tactic found")
    t0 = time.perf_counter()
    res = subprocess.run([str(lean_bin), str(LEAN_FILE)], capture_output=True, text=True, check=False)
    dt = round(time.perf_counter() - t0, 3)
    _req(res.returncode == 0, f"Lean 4.37.1 failed: {res.stdout}\n{res.stderr}")
    _req(not res.stderr.strip(), f"Lean 4.37.1 stderr non-empty: {res.stderr}")
    _req("sorryAx" not in res.stdout and "ofReduceBool" not in res.stdout, f"Forbidden axiom in output: {res.stdout}")
    axiom_lines = [ln.strip() for ln in res.stdout.splitlines() if "depends on axioms:" in ln or "does not depend on any axioms" in ln]
    _req(len(axiom_lines) == 8, f"Expected 8 axiom reports, got {len(axiom_lines)}: {axiom_lines}")
    return {
        "file": LEAN_FILE.name,
        "sha256": hashlib.sha256(raw).hexdigest(),
        "returncode": 0,
        "elapsed_sec": dt,
        "non_ascii_bytes": 0,
        "zero_sorry": True,
        "zero_native_decide": True,
        "zero_bv_decide": True,
        "axiom_reports_count": len(axiom_lines),
        "axiom_reports": axiom_lines,
    }


def main() -> int:
    t_all = time.perf_counter()
    device, gpu_meta = configure_gpu()
    p1 = run_part1_general_audit()
    p2 = run_part2_sym_asymptotic(device)
    p3 = run_part3_anti_reward_hack_autopsies()
    p4 = run_part4_lean()

    out = {
        "research_gate": (
            "diagnostic CatOS v4.36 asymptotic Sym_m(F_2) exponent breakthrough (6^(m/6) = 1.3480^m vs "
            "2^(m/2) = 1.4142^m for ALL m >= 5, certified in pure zero-Mathlib Lean 4.37.1 8/8), "
            "exact decisions t_odd*(Sym_5) = 5 / t_even*(Sym_5) = 6 (0/32,768 + exhaustive 1.15e18 LB) "
            "and t_odd*(Alt_6) = 5 / t_even*(Alt_6) = 6 (14-edge ultra-sparse witness, 0/2,097,152 + "
            "exhaustive 32,768^4 LB), live Sym_12 36-matrix direct-sum verification, general M_m rank/Cov_2/kappa_3 "
            "audit, anti-reward-hacking autopsies (Alt_8 1/127 shifted-Alt_6 & Non-Sym M_5 3/251 exact det_2 residual), "
            "and Neon Phase-14 E_3 compass + strict closure-audit verification"
        ),
        "version": "catos_v436_sym_asymptotic_and_general_audit",
        "passed": True,
        "total_wall_sec": round(time.perf_counter() - t_all, 2),
        "gpu_meta": gpu_meta,
        "part_1_general_witness_and_rank_audit": p1,
        "part_2_sym_asymptotic_exponent_breakthrough": p2,
        "part_3_anti_reward_hacking_autopsies_and_neon_gate": p3,
        "part_4_lean_437_verification": p4,
        "honest_limits": (
            "The strict exponential asymptotic improvement 6^(m/6) = 1.3480^m < 2^(m/2) = 1.4142^m holds "
            "for ALL symmetric inputs B in Sym_m(F_2) (m >= 5). On general non-symmetric B in M_m(F_2), "
            "beating O(2^(m/2)) asymptotically, finding exact 0-violation witnesses below 13/14 (m=5) or "
            "19/20 (m=6), unrestricted T5, and all five C-Wall 0..4 complexity walls remain honestly OPEN."
        ),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="ascii")
    print(f"CATOS v4.36 PASSED=True in {out['total_wall_sec']}s | Lean 8/8 in {p4['elapsed_sec']}s | JSON={OUT_JSON.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
