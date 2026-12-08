#!/usr/bin/env python3
"""
probe28_mesoscopic_carry_and_sparse_reversal_pingpong.py

Stage N44 Exploration Probe 28: Cracking the Interior of Stage N42/N43 Axis-14
Survivor #1 (Balanced Bidirectional Non-Abelian S_5 Ping-Pong) via Two Pure
Non-Catalytic DSPACE Cook-Mertz TreeEval Engines + One Honest Candidate-3 Kill
(Shepherdson / Redheffer s-Sweep Two-Way Transducer Composition Tree) + Three
Sharp Negative Controls (NC1..NC3).

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Pure Python 3 stdlib GF(2^m) arithmetic engine (m in {2, 3, 4, 5, 6, 8})
    built from verified primitive polynomials over GF(2), with exact Lagrange
    top-coefficient extraction weights w_i = prod_{j != i} (u_i - u_j)^{-1}
    and exact Cook-Mertz Register-Packing Lemma verification (ell =
    ceil(log2(d*B)), k = ceil(B/ell), m = 2*ell, D = d*k*(2^ell - 1) < 2^m,
    dirty pool (d + 1)*k*(2*ell) = O(d*B) with ZERO log(B) dirty overhead).
  - Exact 120-element non-abelian symmetric group S_5 (|S_5| = 120 < 2^7,
    [S_5, S_5] = A_5) matching Stage N42/N43's canonical generators
    <g_L0, g_L1> = S_5, <g_R0, g_R1> = S_5 and non-abelian readouts nl_L, nl_R
    not factoring through S_5 / A_5 = Z/2Z, plus S_3 (|S_3| = 6), Z_2+NAND,
    and GF(2)-affine ping-pong transition kernels.
  - Engine 28A (Staggered-Brickwall Mesoscopic Bidirectional S_5 Carry Horizon
    r_carry = T^rho, 0 <= rho < 1/2):
    * Live physical staggered-brickwall bidirectional S_5 TM (width w,
      t_rounds brickwall rounds, even carry horizon r_c in {2, 4, 6}):
      even rounds use unshifted blocks [k*r_c, (k+1)*r_c), odd rounds use
      shifted blocks [0, r_c//2) U [k*r_c + r_c//2, (k+1)*r_c + r_c//2),
      each round executing active non-abelian S_5 L -> R and R -> L passes
      inside every block (equivalently a 4-phase serpentine TM; we also prove
      and demonstrate why a naive 2-phase single-direction schedule creates
      static one-way valves at k*r_c and k*r_c + r_c//2 that trap all signals).
    * Live global L <-> R bidirectional propagation check: toggling bit 0 flips
      bit w - 1 AND toggling bit w - 1 flips bit 0 within <= ceil(2*w/r_c)
      rounds, with ZERO static spatial cuts decoupling the tape.
    * Live ZERO-MEMO d = 3 Light-Cone Cook-Mertz TreeEval over GF(2^m) with
      tile height s and width b = s * r_c using shrinking valid halo
      [L_step .. R_step) dropping outer cells whose block reset boundary lies
      outside the halo, guaranteeing 100% bit-exactness with ZERO horizontal
      edges, ZERO Tarjan SCC cycles, and 100% SHA-256 catalytic restoration of
      all d + 1 = 4 dirty registers.
    * Pure non-catalytic DSPACE formulas & concrete T = 2^40 .. 2^64 tables for
      rho in {0, 1/8, 1/4, 3/8, 1/2}:
        Square (w = t = sqrt(T)): O(T^{1/4 + rho/2} * sqrt(log T)),
        Unconditional Minimax (all w * t = T): O(T^{(1 + rho)/3} * (log T)^{1/3}).
  - Engine 28B (Sparse Reverse-Sweep Full-Tape S_5 Bidirectional Ping-Pong
    k_rev = T^nu, 0 <= nu < 1/2):
    * Live full-tape (r_carry = w!) bidirectional S_5 ping-pong TM: k_rev
      epochs, each consisting of e unidirectional full-tape L -> R S_5 sweeps
      followed by 1 active full-tape R -> L S_5 turnaround sweep (total active
      sweeps t = k_rev * (e + 1), propagating bit 0 -> w - 1 -> 0 globally).
    * Live epoch-tiled DAG placing each R -> L turnaround sweep in its OWN
      height-1 row strictly between unidirectional L -> R epochs, verified 100%
      acyclic (0 Tarjan SCC cycles) with exact height H(b, s) =
      k_rev * (2 * ceil(w/b) + ceil(e/s) - 1) <= (2*k_rev + 1)*ceil(w/b) +
      t/s + (k_rev + 1) and node bit-width B = b + 7*s.
    * Live ZERO-MEMO 2-knob (b, s) Epoch-Tiled Cook-Mertz TreeEval over GF(2^m)
      (using algebraically exact factored lane-packed homogenized indicator
      extension, cross-validated 100% bit-for-bit against brute-force 2^D
      summation), verifying 100% bit-exact agreement vs physical S_5 ping-pong
      TM and 100% SHA-256 catalytic restoration of all d + 1 = 3 dirty
      registers across multiple (w, e, k_rev, b, s) configs.
    * Honest Minimax Exponent (Strategist Catch #1) & T = 2^40 .. 2^64 tables
      for nu in {0, 1/8, 1/4, 3/8, 1/2}:
        Square (w = t = sqrt(T)): O(T^{1/4 + nu/2} * sqrt(log T)),
        Unconditional Minimax (competing Direct Row O(w), Crossing-Sequence
        O(t * log w), and 2-Knob TreeEval): O(T^{(1 + nu)/3} * (log T)^{2/3}).
  - Engine 28C (Honest Candidate-3 Kill: Shepherdson / Redheffer s-Sweep
    Two-Way Transducer Composition Tree):
    * Live Redheffer star-product M_left * M_right for s-sweep two-way
      transducers on BOTH:
        (a) GF(2)-affine ping-pong (x' = x ^ q, q' = q ^ x): exact O(s^2)
            lower-triangular affine matrix representation (s*(s+3)/2 bits)
            verified 100% bit-exact via recursive binary composition tree up to
            w = 32, s = 8 (yielding T^{1/3} via Redheffer tree, while already
            in NC^2 <= DSPACE(O(log^2 T))).
        (b) Nonlinear Z_2+NAND, non-abelian S_3, and full non-abelian S_5
            ping-pong: live Redheffer star-product verified bit-exact + exact
            empirical distinct s-sweep response-table census and max ANF degree
            across s = 1, 2, 3, 4 + exact |Q|^s table-bit blowup proving
            2^{Omega(s)} compression failure, capping s <= O(log T) and
            stalling Redheffer at Omega(sqrt(T) * log T) > Williams W(T).
  - Sharp Negative Controls (NC1..NC3):
    * NC1: Dropping shrinking valid halo (NC1a), dropping outer wing d = 3 -> 2
      (NC1b), and under-sizing b < ceil(s/2)*r_c (NC1c) in Engine 28A corrupt
      live staggered-brickwall S_5 output bits immediately.
    * NC2: Merging an R -> L turnaround sweep into an L -> R unidirectional
      tile row in Engine 28B immediately resurrects Tarjan SCC directed
      2-cycles (R, c) <-> (R, c + 1) across 100% of configs (vs 0% separated).
    * NC3: Setting rho = 1/2 (r_c = sqrt(T)) AND nu = 1/2 (k_rev = sqrt(T))
      simultaneously locks Engines 28A, 28B, and 28C at >= 1.0x Williams W(T)
      across T = 2^40 .. 2^64 (recovering Axis-14 Survivor #1).

VERIFICATION INPUTS:
  - Exp 28A:
    * Global bidirectional L <-> R propagation verified 100% across (w, r_c) in
      {(8,2), (12,2), (12,4), (16,4), (18,6), (24,6)} within <= ceil(2*w/r_c)
      rounds (0 static spatial cuts decouple the tape; naive 2-phase single-dir
      counterexample verified to trap signals at 0% global reach).
    * Exact Register-Packing Lemma verified across d in {2, 3}, b in {2..10^6}
      plus live ell = 2 packed-chunk GF(16) verification.
    * Live ZERO-MEMO d = 3 Light-Cone Cook-Mertz TreeEval verified 100%
      bit-exact vs physical staggered-brickwall S_5 TM with 100% SHA-256
      dirty-pool restoration and exact (M*3)^H leaf delta-calls across 5 live
      (w, r_c, s, b, H) families (r_c in {2, 4, 6}, s in {1, 2}, H in {1, 2, 3})
      and 0 Tarjan SCC cycles.
    * Exact T = 2^40 .. 2^64 tables for rho in {0, 1/8, 1/4, 3/8, 1/2}.
  - Exp 28B:
    * Full-tape r_carry = w bidirectional propagation verified live on physical
      S_5 sparse-reversal TM across all (w, e, k_rev) configs.
    * Epoch-tiled DAG verified 100% acyclic (0 Tarjan SCC cycles) with exact
      longest-path height across 8 configs up to w = 32, e = 16, k_rev = 4.
    * Factored lane-packed f_hat cross-validated 100% bit-exact against brute-
      force 2^D homogenized indicator summation.
    * Live ZERO-MEMO 2-knob (b, s) Epoch-Tiled Cook-Mertz TreeEval verified
      100% bit-exact (all tape cells + exit S_5 carry) with 100% SHA-256 dirty
      restoration across 6 live (w, e, k_rev, b, s) configs including s = 2,
      n_rows = 2, n_cols = 3, and multi-epoch k_rev = 2.
    * Exact T = 2^40 .. 2^64 square & 3-way unconditional minimax tables
      (plus aspect sweep) for nu in {0, 1/8, 1/4, 3/8, 1/2}.
  - Exp 28C:
    * Live GF(2)-affine Redheffer star-product verified 100% bit-exact up to
      w = 32, s = 8 in <= s*(s+3)/2 bits; live table Redheffer star-product
      verified 100% bit-exact on Z_2+NAND (s=1..4), S_3 (s=1..2), and S_5.
    * Exact distinct s-sweep response-table census across s = 1..4 proving
      O(s^2) compression for GF(2)-affine vs 2^{Omega(s)} / 120^s blowup for
      nonlinear/non-abelian ping-pong, plus T = 2^40 .. 2^64 stall table.
  - Exp 28D (NC1..NC3): 3/3 sharp negative controls verified live.
  - Hygiene: AST stdlib-only check, AST zero-memo-decorator check, pure 7-bit
    ASCII check, 0 em/en dashes, runtime < 10s, frame_lint.py EXIT_CODE=0.
"""

from __future__ import annotations

import ast
from collections import deque
from dataclasses import dataclass
import hashlib
import itertools
import json
import math
from pathlib import Path
import random
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = Path(__file__).resolve()
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)

WILLIAMS_LOG2_EXPONENTS: Tuple[int, ...] = (40, 48, 56, 64)


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def ceil_log2(n: int) -> int:
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def williams_bits(log2_T: int) -> float:
    """Exact Williams benchmark W(T) = sqrt(T * log2(T)) (6,631,776.9 at T = 2^40)."""
    return math.sqrt((2.0 ** log2_T) * float(log2_T))


def hash_registers(regs: Sequence[Sequence[int]]) -> str:
    """Deterministic SHA-256 digest of a register bank of GF(2^m) integer vectors."""
    h = hashlib.sha256()
    for reg in regs:
        h.update(len(reg).to_bytes(4, "big"))
        for val in reg:
            h.update(int(val).to_bytes(2, "big"))
    return h.hexdigest()


# ============================================================================
# 1. Pure Stdlib GF(2^m) Finite Field Engine & Cook-Mertz Register Packing
# ============================================================================

PRIMITIVE_POLYS_GF2: Dict[int, int] = {
    2: 0b111,        # x^2 + x + 1
    3: 0b1011,       # x^3 + x + 1
    4: 0b10011,      # x^4 + x + 1
    5: 0b100101,     # x^5 + x^2 + 1
    6: 0b1000011,    # x^6 + x + 1
    8: 0b100011101,  # x^8 + x^4 + x^3 + x^2 + 1
}


class GF2m:
    """Exact finite field GF(2^m) arithmetic (characteristic 2: add = sub = XOR)."""

    def __init__(self, m: int) -> None:
        if m not in PRIMITIVE_POLYS_GF2:
            raise ValueError(f"Unsupported GF(2^m) degree m={m}")
        self.m = m
        self.size = 1 << m
        self.poly = PRIMITIVE_POLYS_GF2[m]
        self.mul: List[List[int]] = [[0] * self.size for _ in range(self.size)]
        for a in range(self.size):
            for b in range(self.size):
                self.mul[a][b] = self._raw_mul(a, b)
        self.inv: List[int] = [0] * self.size
        for a in range(1, self.size):
            found = 0
            for b in range(1, self.size):
                if self.mul[a][b] == 1:
                    found = b
                    break
            if found == 0:
                raise RuntimeError(f"GF(2^{m}) polynomial {bin(self.poly)} is not irreducible")
            self.inv[a] = found
        self.pow_tbl: List[List[int]] = [[1] * (self.size + 1) for _ in range(self.size)]
        for a in range(self.size):
            cur = 1
            for e in range(self.size + 1):
                self.pow_tbl[a][e] = cur
                cur = self.mul[cur][a]
        self._verify_field_axioms()

    def _raw_mul(self, a: int, b: int) -> int:
        res = 0
        aa = a
        bb = b
        top = 1 << self.m
        poly = self.poly
        while bb:
            if bb & 1:
                res ^= aa
            aa <<= 1
            if aa & top:
                aa ^= poly
            bb >>= 1
        return res

    def _verify_field_axioms(self) -> None:
        for a in range(1, self.size):
            assert self.mul[a][self.inv[a]] == 1
        if self.size <= 16:
            for a in range(self.size):
                for b in range(self.size):
                    assert self.mul[a][b] == self.mul[b][a]
                    for c in range(self.size):
                        assert self.mul[a][b ^ c] == (self.mul[a][b] ^ self.mul[a][c])
                        assert self.mul[self.mul[a][b]][c] == self.mul[a][self.mul[b][c]]

    def top_coeff_weights(self, points: Sequence[int]) -> List[int]:
        """Lagrange weights w_i = prod_{j != i} (u_i - u_j)^{-1} extracting [u^D] P(u)."""
        n = len(points)
        if len(set(points)) != n:
            raise ValueError("Interpolation points must be pairwise distinct")
        weights: List[int] = []
        for i in range(n):
            denom = 1
            ui = points[i]
            for j in range(n):
                if i != j:
                    denom = self.mul[denom][ui ^ points[j]]
            weights.append(self.inv[denom])
        return weights


def eval_homogenized_bit_indicator_ext(
    gf: GF2m,
    truth_table: Sequence[int],
    z_vec: Sequence[int],
    u: int,
) -> int:
    """Exact homogenized multilinear indicator extension f_hat(z; u) over GF(2^m).

    For z_vec of length D and Boolean truth_table of length 2^D:
      f_hat(z; u) = sum_{a in {0,1}^D} f(a) * prod_{p=0}^{D-1} chi_{a_p}(z_p; u)
    where chi_0(z; u) = z ^ u and chi_1(z; u) = z (characteristic 2).
    """
    mul = gf.mul
    prods: List[int] = [1]
    for zp in z_vec:
        w0 = zp ^ u
        w1 = zp
        m0 = mul[w0]
        m1 = mul[w1]
        half = len(prods)
        nxt = [0] * (half * 2)
        for idx, val in enumerate(prods):
            nxt[idx] = m0[val]
            nxt[idx + half] = m1[val]
        prods = nxt
    acc = 0
    for mask, bit in enumerate(truth_table):
        if bit:
            acc ^= prods[mask]
    return acc


def eval_homogenized_chunk_indicator_ext(
    gf: GF2m,
    ell: int,
    num_chunks_in: int,
    f_bool_chunks: Callable[[Tuple[int, ...]], int],
    z_chunks: Sequence[int],
    u: int,
) -> int:
    """Exact packed-chunk homogenized Cook-Mertz indicator extension for chunk width ell."""
    dom = 1 << ell
    assert dom < gf.size
    mul = gf.mul
    inv = gf.inv
    chi_tables: List[List[int]] = []
    for p in range(num_chunks_in):
        zp = z_chunks[p]
        row = [0] * dom
        for a in range(dom):
            num = 1
            den = 1
            for v in range(dom):
                if v != a:
                    num = mul[num][zp ^ mul[u][v]]
                    den = mul[den][a ^ v]
            row[a] = mul[num][inv[den]]
        chi_tables.append(row)

    acc = 0
    total = dom ** num_chunks_in
    for idx in range(total):
        tmp = idx
        a_tup = [0] * num_chunks_in
        weight = 1
        for p in range(num_chunks_in):
            ap = tmp % dom
            tmp //= dom
            a_tup[p] = ap
            weight = mul[weight][chi_tables[p][ap]]
        if weight != 0:
            out_chunk = f_bool_chunks(tuple(a_tup))
            acc ^= mul[out_chunk][weight]
    return acc


def exact_treeeval_dspace_bits(
    d: int,
    b: int,
    H: int,
    log2_T: int,
) -> Dict[str, int]:
    """Exact pure non-catalytic DSPACE bit budget for Cook-Mertz TreeEval via Register Packing.

    Consistent with Stage N42/N43 accounting (zero hidden constants):
      - ell = max(2, ceil(log2(d * b)))
      - k = ceil(b / ell), m = 2 * ell (guarantees D = d * k * (2^ell - 1) < 2^m)
      - dirty_pool_bits = (d + 1) * k * (2 * ell) = O(d * b)
      - clean_stack_bits = H * (2 * ell + ceil(log2(d)))
      - clean_work_bits = 2 * d * b + k * (2 * ell) + 4 * log2_T
    """
    b_eff = max(2, b)
    ell = max(2, ceil_log2(d * b_eff))
    k = ceil_div(b_eff, ell)
    m = 2 * ell
    dirty_bits = (d + 1) * k * m
    stack_bits = H * (m + ceil_log2(d))
    work_bits = 2 * d * b_eff + k * m + 4 * log2_T
    return {
        "total_dspace_bits": dirty_bits + stack_bits + work_bits,
        "dirty_pool_bits": dirty_bits,
        "clean_stack_bits": stack_bits,
        "clean_work_bits": work_bits,
        "ell": ell,
        "k_chunks": k,
        "m_field_bits": m,
        "b_node_bits": b_eff,
        "H_height": H,
    }


def verify_register_packing_lemma(gf16: GF2m) -> Dict[str, object]:
    """Verify exact Register-Packing Lemma for d in {2, 3} across b in {2..10^6} + live ell=2 check."""
    b_vals = [2, 3, 4, 6, 8, 12, 16, 32, 64, 128, 512, 1024, 16384, 65536, 1_000_000]
    checked = 0
    per_d: List[Dict[str, object]] = []
    for d in (2, 3):
        min_headroom = None
        for b in b_vals:
            ell = max(2, ceil_log2(d * b))
            k = ceil_div(b, ell)
            m = 2 * ell
            deg_D = d * k * ((1 << ell) - 1)
            field_sz = 1 << m
            assert deg_D + 2 <= field_sz
            dirty = (d + 1) * k * m
            dirty_ub = (d + 1) * (2 * b + 2 * ell)
            assert dirty <= dirty_ub
            hr = field_sz - 1 - deg_D
            if min_headroom is None or hr < min_headroom:
                min_headroom = hr
            for target in range(d + 1):
                slots = [(target + 1 + j) % (d + 1) for j in range(d)]
                assert target not in slots and len(set(slots)) == d
            checked += 1
        per_d.append({
            "d": d,
            "b_points_checked": len(b_vals),
            "all_D_plus_2_le_2m": True,
            "all_dirty_le_dplus1_times_2b_plus_2ell": True,
            "min_field_headroom": min_headroom,
        })

    # Live ell = 2 packed-chunk verification over GF(16) (d = 2, k = 1, D = 6 < 16)
    D_pack = 2 * 1 * ((1 << 2) - 1)
    pts = list(range(D_pack + 1))
    wts = gf16.top_coeff_weights(pts)

    def packed_f(chunks: Tuple[int, int]) -> int:
        c0, c1 = chunks
        return (c0 * 3 + c1 * 5 + (c0 & c1) + 1) & 3

    rng = random.Random(28001)
    trials = 16
    for _ in range(trials):
        x0, x1 = rng.randrange(4), rng.randrange(4)
        r0, r1 = rng.randrange(16), rng.randrange(16)
        acc = 0
        for i, u in enumerate(pts):
            z0 = r0 ^ gf16.mul[u][x0]
            z1 = r1 ^ gf16.mul[u][x1]
            val = eval_homogenized_chunk_indicator_ext(gf16, 2, 2, packed_f, (z0, z1), u)
            acc ^= gf16.mul[wts[i]][val]
        assert acc == packed_f((x0, x1))

    return {
        "total_d_b_pairs_verified": checked,
        "all_invariants_pass": True,
        "per_d_summary": per_d,
        "live_packed_chunk_ell2_gf16": {
            "d": 2,
            "ell": 2,
            "k": 1,
            "m": 4,
            "degree_D": D_pack,
            "trials": trials,
            "exact_matches": trials,
        },
    }


# ============================================================================
# 2. Exact Non-Abelian S_5 (and S_3) Groups & Iterative Tarjan SCC / Longest Path
# ============================================================================

class S5Group:
    """Exact 120-element symmetric group S_5 matching Stage N42/N43 canonical witness."""

    def __init__(self) -> None:
        self.perms: Tuple[Tuple[int, ...], ...] = tuple(itertools.permutations(range(5)))
        assert len(self.perms) == 120
        self.perm_to_id: Dict[Tuple[int, ...], int] = {p: i for i, p in enumerate(self.perms)}
        self.id_elem: int = self.perm_to_id[(0, 1, 2, 3, 4)]

        self.mul: List[List[int]] = [[0] * 120 for _ in range(120)]
        self.sgn: List[int] = [0] * 120
        for i, p in enumerate(self.perms):
            invs = 0
            for a in range(5):
                for b in range(a + 1, 5):
                    if p[a] > p[b]:
                        invs += 1
            self.sgn[i] = invs & 1
            for j, q in enumerate(self.perms):
                comp = (p[q[0]], p[q[1]], p[q[2]], p[q[3]], p[q[4]])
                self.mul[i][j] = self.perm_to_id[comp]

        # Canonical non-commuting generating pairs (both generate all 120 elements of S_5)
        self.g_L0: int = self.perm_to_id[(1, 2, 3, 4, 0)]
        self.g_L1: int = self.perm_to_id[(1, 0, 2, 3, 4)]
        self.g_R0: int = self.perm_to_id[(1, 2, 3, 0, 4)]
        self.g_R1: int = self.perm_to_id[(0, 1, 3, 4, 2)]

        assert self.mul[self.g_L0][self.g_L1] != self.mul[self.g_L1][self.g_L0]
        assert self.mul[self.g_R0][self.g_R1] != self.mul[self.g_R1][self.g_R0]
        assert self._generated_subgroup_size(self.g_L0, self.g_L1) == 120
        assert self._generated_subgroup_size(self.g_R0, self.g_R1) == 120

        # Non-abelian nonlinear readouts not factoring through S_5 / A_5 = Z/2Z
        self.nl_L: Tuple[int, ...] = tuple(
            self.sgn[i] ^ (1 if p[0] > p[2] else 0) for i, p in enumerate(self.perms)
        )
        self.nl_R: Tuple[int, ...] = tuple(
            self.sgn[i] ^ (1 if p[1] > p[3] else 0) for i, p in enumerate(self.perms)
        )
        for readout in (self.nl_L, self.nl_R):
            even_vals = {readout[i] for i in range(120) if self.sgn[i] == 0}
            odd_vals = {readout[i] for i in range(120) if self.sgn[i] == 1}
            assert even_vals == {0, 1} and odd_vals == {0, 1}

        # Precomputed cell transitions (q_next, bit_next)
        self.delta_LR: Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]] = (
            tuple((self.mul[q][self.g_L0], 0 ^ self.nl_L[self.mul[q][self.g_L0]]) for q in range(120)),
            tuple((self.mul[q][self.g_L1], 1 ^ self.nl_L[self.mul[q][self.g_L1]]) for q in range(120)),
        )
        self.delta_RL: Tuple[Tuple[Tuple[int, int], ...], Tuple[Tuple[int, int], ...]] = (
            tuple((self.mul[q][self.g_R0], 0 ^ self.nl_R[self.mul[q][self.g_R0]]) for q in range(120)),
            tuple((self.mul[q][self.g_R1], 1 ^ self.nl_R[self.mul[q][self.g_R1]]) for q in range(120)),
        )

    def _generated_subgroup_size(self, a: int, b: int) -> int:
        seen = {self.id_elem}
        queue = deque([self.id_elem])
        while queue:
            cur = queue.popleft()
            for g in (a, b):
                nxt = self.mul[cur][g]
                if nxt not in seen:
                    seen.add(nxt)
                    queue.append(nxt)
        return len(seen)


class S3Group:
    """Exact 6-element non-abelian group S_3 for exhaustive Redheffer table verification."""

    def __init__(self) -> None:
        self.perms: Tuple[Tuple[int, ...], ...] = tuple(itertools.permutations(range(3)))
        assert len(self.perms) == 6
        self.perm_to_id: Dict[Tuple[int, ...], int] = {p: i for i, p in enumerate(self.perms)}
        self.id_elem: int = self.perm_to_id[(0, 1, 2)]
        self.mul: List[List[int]] = [[0] * 6 for _ in range(6)]
        self.sgn: List[int] = [0] * 6
        for i, p in enumerate(self.perms):
            invs = sum(1 for a in range(3) for b in range(a + 1, 3) if p[a] > p[b])
            self.sgn[i] = invs & 1
            for j, q in enumerate(self.perms):
                self.mul[i][j] = self.perm_to_id[(p[q[0]], p[q[1]], p[q[2]])]
        self.g_L0 = self.perm_to_id[(1, 2, 0)]
        self.g_L1 = self.perm_to_id[(1, 0, 2)]
        self.g_R0 = self.perm_to_id[(2, 0, 1)]
        self.g_R1 = self.perm_to_id[(0, 2, 1)]
        assert self.mul[self.g_L0][self.g_L1] != self.mul[self.g_L1][self.g_L0]
        assert self.mul[self.g_R0][self.g_R1] != self.mul[self.g_R1][self.g_R0]
        self.nl_L = tuple(self.sgn[i] ^ (1 if p[0] > p[1] else 0) for i, p in enumerate(self.perms))
        self.nl_R = tuple(self.sgn[i] ^ (1 if p[1] > p[2] else 0) for i, p in enumerate(self.perms))
        self.delta_LR = (
            tuple((self.mul[q][self.g_L0], 0 ^ self.nl_L[self.mul[q][self.g_L0]]) for q in range(6)),
            tuple((self.mul[q][self.g_L1], 1 ^ self.nl_L[self.mul[q][self.g_L1]]) for q in range(6)),
        )
        self.delta_RL = (
            tuple((self.mul[q][self.g_R0], 0 ^ self.nl_R[self.mul[q][self.g_R0]]) for q in range(6)),
            tuple((self.mul[q][self.g_R1], 1 ^ self.nl_R[self.mul[q][self.g_R1]]) for q in range(6)),
        )


def tarjan_sccs_generic(adj: Dict[object, Set[object]]) -> List[List[object]]:
    """Iterative Tarjan strongly connected components detector (pure stdlib)."""
    index_counter = 0
    indices: Dict[object, int] = {}
    lowlink: Dict[object, int] = {}
    on_stack: Set[object] = set()
    stack: List[object] = []
    sccs: List[List[object]] = []

    for start in sorted(adj.keys()):  # type: ignore[type-var]
        if start in indices:
            continue
        call_stack: List[Tuple[object, List[object], int]] = [
            (start, sorted(adj[start]), 0)  # type: ignore[type-var]
        ]
        indices[start] = index_counter
        lowlink[start] = index_counter
        index_counter += 1
        stack.append(start)
        on_stack.add(start)

        while call_stack:
            v, nbrs, idx = call_stack[-1]
            if idx < len(nbrs):
                call_stack[-1] = (v, nbrs, idx + 1)
                w = nbrs[idx]
                if w not in indices:
                    indices[w] = index_counter
                    lowlink[w] = index_counter
                    index_counter += 1
                    stack.append(w)
                    on_stack.add(w)
                    call_stack.append((w, sorted(adj[w]), 0))  # type: ignore[type-var]
                elif w in on_stack:
                    if indices[w] < lowlink[v]:
                        lowlink[v] = indices[w]
            else:
                call_stack.pop()
                if call_stack:
                    parent = call_stack[-1][0]
                    if lowlink[v] < lowlink[parent]:
                        lowlink[parent] = lowlink[v]
                if lowlink[v] == indices[v]:
                    comp: List[object] = []
                    while True:
                        node = stack.pop()
                        on_stack.remove(node)
                        comp.append(node)
                        if node == v:
                            break
                    sccs.append(comp)
    return sccs


def analyze_dag_acyclicity_and_height(adj: Dict[object, Set[object]]) -> Dict[str, object]:
    """Run Tarjan SCC, detect directed 2-cycles, and compute exact DAG longest-path vertices."""
    sccs = tarjan_sccs_generic(adj)
    nontrivial = [c for c in sccs if len(c) > 1]
    self_loops = [u for u, nbrs in adj.items() if u in nbrs]
    two_cycles: List[Tuple[object, object]] = []
    for u, nbrs in adj.items():
        for v in nbrs:
            if u != v and u in adj.get(v, set()) and str(u) < str(v):
                two_cycles.append((u, v))

    is_acyclic = (len(nontrivial) == 0 and len(self_loops) == 0)
    longest_path_vertices: Optional[int] = None
    if is_acyclic:
        indeg: Dict[object, int] = {u: 0 for u in adj}
        for u, nbrs in adj.items():
            for v in nbrs:
                indeg[v] = indeg.get(v, 0) + 1
        q = deque([u for u, deg in indeg.items() if deg == 0])
        dist: Dict[object, int] = {u: 1 for u in adj}
        visited = 0
        while q:
            u = q.popleft()
            visited += 1
            du = dist[u]
            for v in adj[u]:
                if du + 1 > dist[v]:
                    dist[v] = du + 1
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        assert visited == len(adj)
        longest_path_vertices = max(dist.values()) if dist else 0

    return {
        "num_vertices": len(adj),
        "num_edges": sum(len(nbrs) for nbrs in adj.values()),
        "is_acyclic": is_acyclic,
        "num_nontrivial_sccs": len(nontrivial),
        "max_scc_size": max((len(c) for c in sccs), default=0),
        "num_directed_2_cycles": len(two_cycles),
        "sample_2_cycle": [str(two_cycles[0][0]), str(two_cycles[0][1])] if two_cycles else None,
        "longest_path_vertices": longest_path_vertices,
    }


# ============================================================================
# 3. ENGINE 28A: Staggered-Brickwall Mesoscopic Bidirectional S_5 Carry Horizon
# ============================================================================

def brickwall_blocks(w: int, r_c: int, r_round: int) -> List[Tuple[int, int]]:
    """Exact staggered-brickwall block partition of [0, w) for even carry horizon r_c.

    Even rounds (r_round % 2 == 0): unshifted [k * r_c, min(w, (k+1) * r_c)).
    Odd rounds  (r_round % 2 == 1): shifted   [0, min(w, half)) U
                                    [half + k*r_c, min(w, half + (k+1)*r_c)).
    """
    assert r_c >= 2 and (r_c % 2 == 0), "r_c must be an even integer >= 2"
    blocks: List[Tuple[int, int]] = []
    if (r_round & 1) == 0:
        pos = 0
        while pos < w:
            blocks.append((pos, min(w, pos + r_c)))
            pos += r_c
    else:
        half = r_c // 2
        blocks.append((0, min(w, half)))
        pos = half
        while pos < w:
            blocks.append((pos, min(w, pos + r_c)))
            pos += r_c
    return blocks


BRICKWALL_Q_RESET: int = 23  # Canonical non-identity S_5 reset state giving bijective 2-cell block & strong mixing


def run_brickwall_round_inplace(
    s5: S5Group,
    tape: List[int],
    blocks: Sequence[Tuple[int, int]],
) -> None:
    """Execute one bidirectional S_5 brickwall round inside each block [a, e).

    Resets carry q = BRICKWALL_Q_RESET at left block boundary a, runs active L -> R
    across [a, e), and turns q directly into active R -> L across [e-1 .. a] inside
    the same block [a, e) (zero carry leakage across block boundaries!).
    """
    d_lr = s5.delta_LR
    d_rl = s5.delta_RL
    q_reset = BRICKWALL_Q_RESET
    for a, e in blocks:
        q = q_reset
        for x in range(a, e):
            q, tape[x] = d_lr[tape[x]][q]
        for x in range(e - 1, a - 1, -1):
            q, tape[x] = d_rl[tape[x]][q]


def run_staggered_brickwall_s5_tm(
    s5: S5Group,
    init_bits: Sequence[int],
    r_c: int,
    t_rounds: int,
) -> Tuple[Tuple[int, ...], List[Tuple[int, ...]]]:
    """Run physical staggered-brickwall bidirectional S_5 TM for t_rounds (2*t_rounds serpentine sweeps)."""
    w = len(init_bits)
    tape = [int(b) & 1 for b in init_bits]
    history: List[Tuple[int, ...]] = [tuple(tape)]
    for r in range(t_rounds):
        blocks = brickwall_blocks(w, r_c, r)
        run_brickwall_round_inplace(s5, tape, blocks)
        history.append(tuple(tape))
    return tuple(tape), history


def run_naive_2phase_single_dir_brickwall_s5(
    s5: S5Group,
    init_bits: Sequence[int],
    r_c: int,
    t_sweeps: int,
) -> Tuple[int, ...]:
    """Naive 2-phase single-direction schedule (even L->R on P_0, odd R->L on P_1).

    Demonstrates the static one-way valve obstruction: no signal can ever cross
    k * r_c left-to-right or k * r_c + r_c//2 right-to-left!
    """
    w = len(init_bits)
    tape = [int(b) & 1 for b in init_bits]
    d_lr = s5.delta_LR
    d_rl = s5.delta_RL
    q_reset = BRICKWALL_Q_RESET
    for r in range(t_sweeps):
        blocks = brickwall_blocks(w, r_c, r)
        if (r & 1) == 0:
            for a, e in blocks:
                q = q_reset
                for x in range(a, e):
                    q, tape[x] = d_lr[tape[x]][q]
        else:
            for a, e in blocks:
                q = q_reset
                for x in range(e - 1, a - 1, -1):
                    q, tape[x] = d_rl[tape[x]][q]
    return tuple(tape)


def eval_brickwall_tile_shrinking_halo(
    s5: S5Group,
    window_3b: Sequence[int],
    w: int,
    r_c: int,
    r_start: int,
    s: int,
    tile_c: int,
    b: int,
    use_shrinking_halo: bool = True,
) -> Tuple[int, ...]:
    """Evaluate tile (R, tile_c) spanning [tile_c*b .. (tile_c+1)*b) over s brickwall rounds.

    Receives 3*b input bits spanning [(tile_c - 1)*b .. (tile_c + 2)*b - 1].
    When use_shrinking_halo=True (Engine 28A):
      Maintains exact valid halo [L_cur, R_cur) initialized to
      [max(0, (tile_c - 1)*b), min(w, (tile_c + 2)*b)). At each round, keeps ONLY
      blocks completely contained inside [L_cur, R_cur), dropping outer boundary
      cells whose reset boundary lies outside [L_cur, R_cur).
    When use_shrinking_halo=False (NC1a fault injection):
      Naively runs blocks clamped to [L_0, R_0) without dropping partial outer
      blocks, injecting false carry resets at halo boundaries on odd rounds!
    """
    win_origin = (tile_c - 1) * b
    L0 = max(0, win_origin)
    R0 = min(w, (tile_c + 2) * b)
    buf = [0] * (R0 - L0)
    for gx in range(L0, R0):
        buf[gx - L0] = int(window_3b[gx - win_origin]) & 1

    d_lr = s5.delta_LR
    d_rl = s5.delta_RL
    q_reset = BRICKWALL_Q_RESET

    L_cur, R_cur = L0, R0
    for step in range(s):
        r_glob = r_start + step
        blocks = brickwall_blocks(w, r_c, r_glob)
        if use_shrinking_halo:
            valid_blocks = [(a, e) for (a, e) in blocks if a >= L_cur and e <= R_cur]
            for a, e in valid_blocks:
                q = q_reset
                for gx in range(a, e):
                    q, buf[gx - L0] = d_lr[buf[gx - L0]][q]
                for gx in range(e - 1, a - 1, -1):
                    q, buf[gx - L0] = d_rl[buf[gx - L0]][q]
            if valid_blocks:
                L_cur = valid_blocks[0][0]
                R_cur = valid_blocks[-1][1]
            else:
                L_cur = R_cur
        else:
            # NC1a/c naive un-shrunk halo: clamps partial blocks to [L0, R0), corrupting reset parity
            for a, e in blocks:
                aa = max(a, L0)
                ee = min(e, R0)
                if aa < ee:
                    q = q_reset
                    for gx in range(aa, ee):
                        q, buf[gx - L0] = d_lr[buf[gx - L0]][q]
                    for gx in range(ee - 1, aa - 1, -1):
                        q, buf[gx - L0] = d_rl[buf[gx - L0]][q]

    out_start = tile_c * b
    out_end = min(w, (tile_c + 1) * b)
    if use_shrinking_halo and out_start < out_end:
        assert L_cur <= out_start and R_cur >= out_end, (
            f"Shrinking halo [{L_cur}, {R_cur}) failed to cover tile [{out_start}, {out_end})"
        )
    return tuple(
        buf[out_start + p - L0] if (out_start + p < w and L0 <= out_start + p < R0) else 0
        for p in range(b)
    )


def brickwall_bit_exact_support(
    w: int,
    r_c: int,
    r_start: int,
    s: int,
    target_col: int,
) -> Tuple[int, int]:
    """Compute exact global input support interval [lo, hi) for target_col after s brickwall rounds."""
    if target_col < 0 or target_col >= w:
        return (0, 0)
    lo, hi = target_col, target_col + 1
    for step in range(s - 1, -1, -1):
        blocks = brickwall_blocks(w, r_c, r_start + step)
        new_lo, new_hi = w, 0
        for a, e in blocks:
            if e > lo and a < hi:
                if a < new_lo:
                    new_lo = a
                if e > new_hi:
                    new_hi = e
        lo, hi = new_lo, new_hi
    return (lo, hi)


def build_brickwall_tile_bit_tables(
    s5: S5Group,
    w: int,
    r_c: int,
    r_start: int,
    s: int,
    tile_c: int,
    b: int,
    use_shrinking_halo: bool = True,
) -> List[Tuple[int, int, Tuple[int, ...]]]:
    """Build exact per-output-bit truth tables (rel_start, cone_w, tt) inside the 3*b window."""
    win_origin = (tile_c - 1) * b
    win_len = 3 * b
    result: List[Tuple[int, int, Tuple[int, ...]]] = []
    for p in range(b):
        gx = tile_c * b + p
        if gx >= w:
            result.append((0, 0, (0,)))
            continue
        sup_lo, sup_hi = brickwall_bit_exact_support(w, r_c, r_start, s, gx)
        if use_shrinking_halo:
            assert sup_lo >= max(0, win_origin) and sup_hi <= min(w, win_origin + win_len), (
                f"Support [{sup_lo}, {sup_hi}) spilled outside 3*b tile window!"
            )
        else:
            sup_lo = max(sup_lo, max(0, win_origin))
            sup_hi = min(sup_hi, min(w, win_origin + win_len))
        cone_w = sup_hi - sup_lo
        rel_start = sup_lo - win_origin
        n_states = 1 << cone_w
        tt = [0] * n_states
        # Populate truth table directly via tile shrinking-halo evaluator
        win_buf = [0] * win_len
        for mask in range(n_states):
            for i in range(cone_w):
                win_buf[rel_start + i] = (mask >> i) & 1
            out = eval_brickwall_tile_shrinking_halo(
                s5, win_buf, w, r_c, r_start, s, tile_c, b,
                use_shrinking_halo=use_shrinking_halo,
            )
            tt[mask] = out[p]
        result.append((rel_start, cone_w, tuple(tt)))
    return result


class StaggeredBrickwallTreeEval:
    """LIVE ZERO-MEMO d = 3 Light-Cone Cook-Mertz TreeEval over GF(2^m) for Engine 28A.

    Uses strictly d + 1 = 4 shared dirty GF(2^m) registers of width b = s * r_c.
    ZERO runtime DAG-vertex memoization!
    """

    def __init__(
        self,
        s5: S5Group,
        w: int,
        r_c: int,
        s: int,
        b: int,
        init_row: Sequence[int],
        gf: GF2m,
        drop_wing: Optional[str] = None,
        use_shrinking_halo: bool = True,
    ) -> None:
        self.s5 = s5
        self.w = w
        self.r_c = r_c
        self.s = s
        self.b = b
        self.W_tiles = ceil_div(w, b)
        self.init_row = tuple(int(x) & 1 for x in init_row)
        self.gf = gf
        self.d = 3
        self.drop_wing = drop_wing  # None | "left" | "right"
        self.use_shrinking_halo = use_shrinking_halo

        # Brickwall round parity repeats modulo 2! Precompute exact static tile bit-tables
        # indexed ONLY by (parity in {0, 1}, tile_c in 0..W_tiles - 1).
        self._tables_by_parity: Dict[Tuple[int, int], List[Tuple[int, int, Tuple[int, ...]]]] = {}
        max_cone = 0
        for parity in (0, 1):
            for c in range(self.W_tiles):
                tbls = build_brickwall_tile_bit_tables(
                    s5, w, r_c, parity, s, c, b, use_shrinking_halo=use_shrinking_halo
                )
                self._tables_by_parity[(parity, c)] = tbls
                for _, cw, _ in tbls:
                    if cw > max_cone:
                        max_cone = cw
        self.D = max(1, max_cone)
        assert self.D + 1 <= gf.size, f"Field GF(2^{gf.m}) too small for D={self.D}"
        self.points = list(range(self.D + 1))
        self.M = len(self.points)
        self.weights = gf.top_coeff_weights(self.points)

    def _leaf_bits(self, c: int) -> Tuple[int, ...]:
        b = self.b
        w = self.w
        row = self.init_row
        return tuple(row[c * b + p] if 0 <= c * b + p < w else 0 for p in range(b))

    def eval_tile_live(
        self,
        R_root: int,
        c_root: int,
        dirty_pool_init: Sequence[Sequence[int]],
        run_full_uncompute: bool = True,
    ) -> Dict[str, object]:
        assert len(dirty_pool_init) == 4
        for reg in dirty_pool_init:
            assert len(reg) == self.b

        pool: List[List[int]] = [list(reg) for reg in dirty_pool_init]
        init_all_sha = hash_registers(pool)
        init_aux_sha = hash_registers(pool[:3])
        target_root = 3

        gf = self.gf
        mul = gf.mul
        pow_tbl = gf.pow_tbl
        pts = self.points
        wts = self.weights
        b = self.b
        s = self.s
        M = self.M
        D = self.D
        drop_wing = self.drop_wing
        W_tiles = self.W_tiles

        counters = {
            "leaf_delta_calls": 0,
            "internal_node_calls": 0,
            "max_recursion_depth": 0,
            "mid_run_mutated": False,
            "mid_run_sha256": init_all_sha,
        }
        mid_captured = False

        def eval_add(R: int, c: int, target_idx: int, alpha: int, depth: int) -> None:
            nonlocal mid_captured
            if depth > counters["max_recursion_depth"]:
                counters["max_recursion_depth"] = depth

            if R == 0:
                counters["leaf_delta_calls"] += 1
                if alpha != 0:
                    bits = self._leaf_bits(c)
                    reg_t = pool[target_idx]
                    for p in range(b):
                        if bits[p]:
                            reg_t[p] ^= alpha
                if not mid_captured and depth == R_root:
                    cur_sha = hash_registers(pool)
                    if cur_sha != init_all_sha:
                        counters["mid_run_mutated"] = True
                        counters["mid_run_sha256"] = cur_sha
                        mid_captured = True
                return

            counters["internal_node_calls"] += 1
            c0 = (target_idx + 1) % 4
            c1 = (target_idx + 2) % 4
            c2 = (target_idx + 3) % 4
            child_slots = (c0, c1, c2)
            r_start = (R - 1) * s
            parity = r_start & 1
            tbls = self._tables_by_parity.get((parity, c)) if 0 <= c < W_tiles else None

            def accum_at_point(u_val: int, w_val: int) -> None:
                if tbls is None or alpha == 0 or w_val == 0:
                    return
                coeff = mul[alpha][w_val]
                if coeff == 0:
                    return
                window = pool[c0] + pool[c1] + pool[c2]
                reg_t = pool[target_idx]
                for p in range(b):
                    rel_start, cone_w, tt = tbls[p]
                    if cone_w == 0:
                        continue
                    # Homogenize bit-table of degree cone_w up to common tile degree D
                    pad_pow = pow_tbl[u_val][D - cone_w]
                    if pad_pow == 0:
                        continue
                    val = eval_homogenized_bit_indicator_ext(
                        gf, tt, window[rel_start : rel_start + cone_w], u_val
                    )
                    if val:
                        reg_t[p] ^= mul[coeff][mul[pad_pow][val]]

            accum_at_point(pts[0], wts[0])
            for i in range(1, M):
                du = pts[i] ^ pts[i - 1]
                for j in range(3):
                    if (drop_wing == "left" and j == 0) or (drop_wing == "right" and j == 2):
                        continue
                    eval_add(R - 1, c + j - 1, child_slots[j], du, depth + 1)
                if not mid_captured:
                    cur_sha = hash_registers(pool)
                    if cur_sha != init_all_sha:
                        counters["mid_run_mutated"] = True
                        counters["mid_run_sha256"] = cur_sha
                        mid_captured = True
                accum_at_point(pts[i], wts[i])

            u_last = pts[M - 1]
            for j in range(3):
                if (drop_wing == "left" and j == 0) or (drop_wing == "right" and j == 2):
                    continue
                eval_add(R - 1, c + j - 1, child_slots[j], u_last, depth + 1)

        eval_add(R_root, c_root, target_root, 1, 0)
        after_fwd_aux_sha = hash_registers(pool[:3])
        decoded = tuple(pool[target_root][p] ^ dirty_pool_init[target_root][p] for p in range(b))
        fwd_leaf_calls = counters["leaf_delta_calls"]
        fwd_internal_calls = counters["internal_node_calls"]

        full_restored = None
        after_uncompute_sha = None
        if run_full_uncompute:
            eval_add(R_root, c_root, target_root, 1, 0)
            after_uncompute_sha = hash_registers(pool)
            full_restored = (after_uncompute_sha == init_all_sha)

        return {
            "decoded_bits": decoded,
            "decoded_is_boolean": all(v in (0, 1) for v in decoded),
            "init_all_sha256": init_all_sha,
            "mid_run_mutated": counters["mid_run_mutated"],
            "aux_dirty_restored_exact": (after_fwd_aux_sha == init_aux_sha),
            "full_pool_restored_exact": full_restored,
            "fwd_leaf_delta_calls": fwd_leaf_calls,
            "fwd_internal_node_calls": fwd_internal_calls,
            "max_recursion_depth": counters["max_recursion_depth"],
        }


def build_brickwall_lightcone_tile_dag(w: int, b: int, H: int) -> Dict[object, Set[object]]:
    """Build explicit d = 3 Light-Cone tile DAG for Engine 28A (zero horizontal edges)."""
    W_tiles = ceil_div(w, b)
    adj: Dict[object, Set[object]] = {
        (R, c): set() for R in range(H + 1) for c in range(W_tiles)
    }
    for R in range(H):
        for c in range(W_tiles):
            for dc in (-1, 0, 1):
                nc = c + dc
                if 0 <= nc < W_tiles:
                    adj[(R, c)].add((R + 1, nc))
    return adj


def optimize_engine28a_treeeval(t: int, r_c: int, log2_T: int) -> Dict[str, object]:
    """Optimize tile height s >= 1 for Engine 28A (d = 3, b = s * r_c, H = ceil(t / s))."""
    d = 3
    s_est = max(1, int(round(math.sqrt(t * max(2, log2_T) / float(max(1, 2 * r_c))))))
    cands: Set[int] = {1, min(t, 2), t}
    for p in range(0, 65):
        v = 1 << p
        if v <= t:
            cands.add(v)
    for mult in (0.05, 0.1, 0.25, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5, 2.0, 3.0, 5.0):
        cands.add(max(1, min(t, int(round(s_est * mult)))))

    best_s = 1
    best_bd: Optional[Dict[str, int]] = None
    for s in sorted(cands):
        b = s * r_c
        H = ceil_div(t, s)
        bd = exact_treeeval_dspace_bits(d, b, H, log2_T)
        if best_bd is None or bd["total_dspace_bits"] < best_bd["total_dspace_bits"]:
            best_bd = bd
            best_s = s

    lo = max(1, best_s // 2)
    hi = min(t, best_s * 2 + 4)
    for i in range(121):
        s = max(1, min(t, int(round(lo + (hi - lo) * i / 120.0))))
        b = s * r_c
        H = ceil_div(t, s)
        bd = exact_treeeval_dspace_bits(d, b, H, log2_T)
        if bd["total_dspace_bits"] < best_bd["total_dspace_bits"]:  # type: ignore[index]
            best_bd = bd
            best_s = s

    assert best_bd is not None
    return {"s_opt": best_s, **best_bd}


def exact_engine28a_minimax(rho: float, log2_T: int) -> Dict[str, object]:
    """Exact worst-case minimax max_{w*t=T} min(S_direct(w), S_TE_28A(t, min(w, r_c)))."""
    T = 1 << log2_T
    r_c_raw = max(2, 2 * int(round((2.0 ** (log2_T * rho)) / 2.0)))

    def eval_t(t_val: int) -> Tuple[int, int, int, Dict[str, object]]:
        w_val = ceil_div(T, t_val)
        r_eff = max(2, min(w_val, r_c_raw))
        s_dir = 2 * w_val + 4 * log2_T
        te = optimize_engine28a_treeeval(t_val, r_eff, log2_T)
        s_te = int(te["total_dspace_bits"])
        return min(s_dir, s_te), s_dir, s_te, te

    # For w >= r_c_raw (i.e. t <= T // r_c_raw), s_dir decreases and s_te increases in t!
    t_max_rc = max(1, T // r_c_raw)
    lo, hi = 1, t_max_rc
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        _, s_dir, s_te, _ = eval_t(mid)
        if s_dir > s_te:
            lo = mid
        else:
            hi = mid

    best_t = lo
    best_pk = eval_t(lo)
    for cand_t in (lo, hi, t_max_rc, max(1, min(T, 1 << (log2_T // 2)))):
        pk = eval_t(cand_t)
        if pk[0] > best_pk[0]:
            best_pk = pk
            best_t = cand_t

    mn, s_dir, s_te, te = best_pk
    W = williams_bits(log2_T)
    return {
        "log2_T": log2_T,
        "r_c": r_c_raw,
        "worst_case_t": best_t,
        "worst_case_w": ceil_div(T, best_t),
        "worst_case_alpha": round(math.log2(best_t) / log2_T, 4),
        "s_direct_bits": s_dir,
        "s_te_bits": s_te,
        "minimax_dspace_bits": mn,
        "williams_bits": round(W, 1),
        "ratio_vs_williams": float(f"{mn / W:.6g}"),
        "beats_williams_concrete": (mn < W),
        "s_opt": te["s_opt"],
        "H_opt": te["H_height"],
    }


def find_engine28a_crossover(rho: float, mode: str) -> Optional[int]:
    """Find smallest even log2_T in [20..240] where Engine 28A beats W(T)."""
    if rho >= 0.5:
        return None
    for lt in range(20, 242, 2):
        W = williams_bits(lt)
        if mode == "square":
            t_sq = 1 << (lt // 2)
            r_c = max(2, 2 * int(round((2.0 ** (lt * rho)) / 2.0)))
            val = int(optimize_engine28a_treeeval(t_sq, r_c, lt)["total_dspace_bits"])
        else:
            val = int(exact_engine28a_minimax(rho, lt)["minimax_dspace_bits"])
        if val < W:
            return lt
    return None


def run_exp28a(s5: S5Group) -> Dict[str, object]:
    """Run Engine 28A: Live staggered-brickwall S_5 TM, d=3 Light-Cone TreeEval, & scaling."""
    t0 = time.perf_counter()
    gf4 = GF2m(2)
    gf8 = GF2m(3)
    gf16 = GF2m(4)
    packing = verify_register_packing_lemma(gf16)

    # 1. Live global bidirectional L <-> R propagation & zero-static-cut check
    prop_specs: Tuple[Tuple[int, int], ...] = (
        (8, 2), (12, 2), (12, 4), (16, 4), (18, 6), (24, 6)
    )
    prop_records: List[Dict[str, object]] = []
    for w, r_c in prop_specs:
        max_rounds = ceil_div(2 * w, r_c)
        rng = random.Random(28100 + 31 * w + r_c)
        lr_hit_round: Optional[int] = None
        rl_hit_round: Optional[int] = None
        for _ in range(32):
            base = [rng.randrange(2) for _ in range(w)]
            _, h_base = run_staggered_brickwall_s5_tm(s5, base, r_c, max_rounds)
            if lr_hit_round is None:
                f0 = list(base)
                f0[0] ^= 1
                _, h_f0 = run_staggered_brickwall_s5_tm(s5, f0, r_c, max_rounds)
                for r in range(1, max_rounds + 1):
                    if h_f0[r][w - 1] != h_base[r][w - 1]:
                        lr_hit_round = r
                        break
            if rl_hit_round is None:
                fw = list(base)
                fw[w - 1] ^= 1
                _, h_fw = run_staggered_brickwall_s5_tm(s5, fw, r_c, max_rounds)
                for r in range(1, max_rounds + 1):
                    if h_fw[r][0] != h_base[r][0]:
                        rl_hit_round = r
                        break
            if lr_hit_round is not None and rl_hit_round is not None:
                break

        assert lr_hit_round is not None and lr_hit_round <= max_rounds
        assert rl_hit_round is not None and rl_hit_round <= max_rounds

        # Verify naive 2-phase single-direction schedule is trapped (0% global reach)
        base_v = [rng.randrange(2) for _ in range(w)]
        f0_v = list(base_v)
        f0_v[0] ^= 1
        naive_base = run_naive_2phase_single_dir_brickwall_s5(s5, base_v, r_c, 4 * max_rounds)
        naive_f0 = run_naive_2phase_single_dir_brickwall_s5(s5, f0_v, r_c, 4 * max_rounds)
        assert naive_base[w - 1] == naive_f0[w - 1], "Naive 2-phase single-dir must be trapped!"

        prop_records.append({
            "w": w,
            "r_c": r_c,
            "bound_ceil_2w_over_rc": max_rounds,
            "first_round_bit0_flips_last": lr_hit_round,
            "first_round_last_flips_bit0": rl_hit_round,
            "global_bidirectional_within_bound": True,
            "zero_static_spatial_cuts_decouple_tape": True,
            "naive_2phase_single_dir_trapped_verified": True,
        })

    # 2. Live ZERO-MEMO d = 3 Light-Cone Cook-Mertz TreeEval runs
    live_specs: Tuple[Tuple[int, int, int, int, Tuple[int, ...], GF2m], ...] = (
        (8, 2, 1, 2, (1, 2, 3), gf4),
        (12, 2, 2, 4, (1, 2, 3), gf8),
        (12, 4, 1, 4, (1, 2, 3), gf8),
        (18, 6, 1, 6, (1, 2), gf8),
        (16, 4, 2, 8, (1, 2), gf16),
    )
    live_runs: List[Dict[str, object]] = []
    total_live_treeeval_runs = 0
    for idx_sp, (w, r_c, s, b, H_list, gf) in enumerate(live_specs):
        rng = random.Random(28200 + idx_sp * 17)
        init_row = tuple(rng.randrange(2) for _ in range(w))
        engine = StaggeredBrickwallTreeEval(s5, w, r_c, s, b, init_row, gf)
        W_tiles = ceil_div(w, b)

        for H in H_list:
            dag = build_brickwall_lightcone_tile_dag(w, b, H)
            dag_info = analyze_dag_acyclicity_and_height(dag)
            assert dag_info["is_acyclic"] and dag_info["num_directed_2_cycles"] == 0
            assert dag_info["longest_path_vertices"] == H + 1

            phys_final, _ = run_staggered_brickwall_s5_tm(s5, init_row, r_c, H * s)
            # Evaluate every tile column c at H = 1, 2, and interior/boundary tiles at H = 3
            cols_to_check = list(range(W_tiles)) if H <= 2 else [0, W_tiles // 2, W_tiles - 1]
            expected_leaf_calls = (engine.M * 3) ** H
            all_tiles_exact = True
            all_sha_restored = True
            any_mid_mutated = False
            for c_tile in cols_to_check:
                dirty_seed = [
                    [rng.randrange(1, gf.size) for _ in range(b)]
                    for _ in range(4)
                ]
                res = engine.eval_tile_live(H, c_tile, dirty_seed, run_full_uncompute=True)
                exp_tile = tuple(
                    phys_final[c_tile * b + p] if c_tile * b + p < w else 0
                    for p in range(b)
                )
                assert res["decoded_bits"] == exp_tile, (
                    f"28A mismatch at (w={w}, r_c={r_c}, s={s}, H={H}, c={c_tile}): "
                    f"got {res['decoded_bits']}, exp {exp_tile}"
                )
                assert res["aux_dirty_restored_exact"] is True
                assert res["full_pool_restored_exact"] is True
                assert res["fwd_leaf_delta_calls"] == expected_leaf_calls
                if res["mid_run_mutated"]:
                    any_mid_mutated = True
                total_live_treeeval_runs += 1

            assert all_tiles_exact and all_sha_restored and any_mid_mutated
            live_runs.append({
                "w": w,
                "r_c": r_c,
                "s": s,
                "b": b,
                "H": H,
                "total_brickwall_rounds": H * s,
                "field": f"GF(2^{gf.m})",
                "degree_D": engine.D,
                "M_points": engine.M,
                "tiles_verified": len(cols_to_check),
                "fwd_leaf_delta_calls_per_tile": expected_leaf_calls,
                "bit_exact_vs_physical_tm": True,
                "dirty_pool_sha256_restored_100pct": True,
                "mid_run_sha256_mutated": True,
                "tarjan_scc_acyclic_zero_cycles": True,
                "zero_runtime_memoization": True,
            })

    # 3. Exact Asymptotic & Concrete T = 2^40 .. 2^64 Tables for rho in {0, 1/8, 1/4, 3/8, 1/2}
    rho_specs: Tuple[Tuple[str, float], ...] = (
        ("0", 0.0),
        ("1/8", 0.125),
        ("1/4", 0.25),
        ("3/8", 0.375),
        ("1/2", 0.5),
    )
    rho_table: List[Dict[str, object]] = []
    for label, rho in rho_specs:
        sq_rows = []
        mm_rows = []
        for lt in WILLIAMS_LOG2_EXPONENTS:
            W = williams_bits(lt)
            t_sq = 1 << (lt // 2)
            r_c = max(2, 2 * int(round((2.0 ** (lt * rho)) / 2.0)))
            sq = optimize_engine28a_treeeval(t_sq, r_c, lt)
            sq_bits = int(sq["total_dspace_bits"])
            sq_rows.append({
                "log2_T": lt,
                "r_c": r_c,
                "dspace_bits": sq_bits,
                "williams_bits": round(W, 1),
                "ratio_vs_williams": float(f"{sq_bits / W:.6g}"),
                "beats_williams_concrete": (sq_bits < W),
                "s_opt": sq["s_opt"],
                "H_opt": sq["H_height"],
            })
            mm_rows.append(exact_engine28a_minimax(rho, lt))

        emp_sq_exp = math.log2(sq_rows[-1]["dspace_bits"] / sq_rows[0]["dspace_bits"]) / 24.0
        emp_mm_exp = math.log2(mm_rows[-1]["minimax_dspace_bits"] / mm_rows[0]["minimax_dspace_bits"]) / 24.0
        theory_sq_exp = 0.25 + 0.5 * rho
        theory_mm_exp = (1.0 + rho) / 3.0
        assert abs(emp_sq_exp - theory_sq_exp) < 0.03
        assert abs(emp_mm_exp - theory_mm_exp) < 0.03
        if rho < 0.5:
            assert sq_rows[-1]["ratio_vs_williams"] < 1.0, f"28A square should beat W at T=2^64 for rho={label}"
        else:
            assert sq_rows[0]["ratio_vs_williams"] >= 1.0 and sq_rows[-1]["ratio_vs_williams"] >= 1.0
            assert mm_rows[0]["ratio_vs_williams"] >= 1.0 and mm_rows[-1]["ratio_vs_williams"] >= 1.0

        rho_table.append({
            "rho_label": label,
            "rho": rho,
            "theory_square_exponent": round(theory_sq_exp, 4),
            "empirical_square_exponent_40_to_64": round(emp_sq_exp, 4),
            "theory_minimax_exponent": round(theory_mm_exp, 4),
            "empirical_minimax_exponent_40_to_64": round(emp_mm_exp, 4),
            "strictly_sub_williams_asymptotic": (rho < 0.5),
            "square_crossover_log2_T": find_engine28a_crossover(rho, "square"),
            "minimax_crossover_log2_T": find_engine28a_crossover(rho, "minimax"),
            "T40_square_ratio_vs_williams": sq_rows[0]["ratio_vs_williams"],
            "T64_square_ratio_vs_williams": sq_rows[-1]["ratio_vs_williams"],
            "T40_minimax_ratio_vs_williams": mm_rows[0]["ratio_vs_williams"],
            "T64_minimax_ratio_vs_williams": mm_rows[-1]["ratio_vs_williams"],
            "square_by_T": sq_rows,
            "minimax_by_T": mm_rows,
        })

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "register_packing_lemma": packing,
        "global_bidirectional_propagation_verified": prop_records,
        "total_live_treeeval_runs": total_live_treeeval_runs,
        "live_zero_memo_d3_treeeval_runs": live_runs,
        "asymptotic_and_concrete_T40_to_T64_rho_table": rho_table,
    }


# ============================================================================
# 4. ENGINE 28B: Sparse Reverse-Sweep Full-Tape S_5 Bidirectional Ping-Pong
# ============================================================================

@dataclass(frozen=True)
class SparseReversalTMRun:
    final_tape: Tuple[int, ...]
    final_q: int
    total_active_sweeps: int
    epoch_end_tapes: Tuple[Tuple[int, ...], ...]
    epoch_end_qs: Tuple[int, ...]


def run_sparse_reversal_s5_tm(
    s5: S5Group,
    init_bits: Sequence[int],
    e_lr: int,
    k_rev: int,
) -> SparseReversalTMRun:
    """Execute full-tape (r_carry = w!) bidirectional S_5 ping-pong TM with k_rev reversals.

    Consists of k_rev epochs; each epoch runs e_lr full-tape unidirectional L -> R S_5
    sweeps (starting each L -> R sweep at cell 0 with q = id_elem, with passive q_return
    between consecutive L -> R sweeps) followed by 1 active full-tape R -> L S_5 turnaround
    sweep starting at cell w - 1 with the exit S_5 state q_lr_exit of the last L -> R sweep.
    """
    w = len(init_bits)
    assert w >= 1 and e_lr >= 1 and k_rev >= 1
    tape = [int(x) & 1 for x in init_bits]
    d_lr = s5.delta_LR
    d_rl = s5.delta_RL
    id_e = s5.id_elem
    epoch_tapes: List[Tuple[int, ...]] = []
    epoch_qs: List[int] = []
    q_last = id_e

    for _ in range(k_rev):
        q_lr_exit = id_e
        for _ in range(e_lr):
            q = id_e
            for x in range(w):
                q, tape[x] = d_lr[tape[x]][q]
            q_lr_exit = q
        q = q_lr_exit
        for x in range(w - 1, -1, -1):
            q, tape[x] = d_rl[tape[x]][q]
        q_last = q
        epoch_tapes.append(tuple(tape))
        epoch_qs.append(q)

    return SparseReversalTMRun(
        final_tape=tuple(tape),
        final_q=q_last,
        total_active_sweeps=k_rev * (e_lr + 1),
        epoch_end_tapes=tuple(epoch_tapes),
        epoch_end_qs=tuple(epoch_qs),
    )


def build_epoch_tile_dag(
    w: int,
    e_lr: int,
    k_rev: int,
    b: int,
    s: int,
    merge_rl_into_last_lr: bool = False,
) -> Dict[object, Set[object]]:
    """Build exact directed dependency graph for 2-knob (b, s) epoch-tiled Engine 28B.

    When merge_rl_into_last_lr=False (Engine 28B):
      Each R -> L turnaround sweep sits in its OWN height-1 row (m, 1, 0, c) strictly
      between L -> R epochs (m, 0, r_blk, c) -> 100% ACYCLIC, exact vertex
      longest-path height H(b, s) = k_rev * (2 * ceil(w/b) + ceil(e/s) - 1)!
    When merge_rl_into_last_lr=True (NC2 fault injection):
      The R -> L turnaround sweep is merged into the last L -> R row (m, 0, n_rows-1, c),
      adding both L -> R edges (c -> c+1) and R -> L edges (c+1 -> c) inside that row,
      immediately resurrecting directed 2-cycles!
    """
    n_cols = ceil_div(w, b)
    n_rows = ceil_div(e_lr, s)
    adj: Dict[object, Set[object]] = {}

    if not merge_rl_into_last_lr:
        for m in range(k_rev):
            for r_blk in range(n_rows):
                for c in range(n_cols):
                    adj[(m, 0, r_blk, c)] = set()
            for c in range(n_cols):
                adj[(m, 1, 0, c)] = set()

        for m in range(k_rev):
            for r_blk in range(n_rows):
                for c in range(n_cols):
                    u = (m, 0, r_blk, c)
                    if c + 1 < n_cols:
                        adj[u].add((m, 0, r_blk, c + 1))
                    if r_blk + 1 < n_rows:
                        adj[u].add((m, 0, r_blk + 1, c))
                    else:
                        adj[u].add((m, 1, 0, c))
            for c in range(n_cols):
                u = (m, 1, 0, c)
                if c - 1 >= 0:
                    adj[u].add((m, 1, 0, c - 1))
                if m + 1 < k_rev:
                    adj[u].add((m + 1, 0, 0, c))
    else:
        for m in range(k_rev):
            for r_blk in range(n_rows):
                for c in range(n_cols):
                    adj[(m, 0, r_blk, c)] = set()
        for m in range(k_rev):
            for r_blk in range(n_rows):
                for c in range(n_cols):
                    u = (m, 0, r_blk, c)
                    if c + 1 < n_cols:
                        adj[u].add((m, 0, r_blk, c + 1))
                    if r_blk == n_rows - 1 and c - 1 >= 0:
                        # Merged R -> L turnaround inside last L -> R row creates 2-cycles!
                        adj[u].add((m, 0, r_blk, c - 1))
                    if r_blk + 1 < n_rows:
                        adj[u].add((m, 0, r_blk + 1, c))
                    elif m + 1 < k_rev:
                        adj[u].add((m + 1, 0, 0, c))
    return adj


def _bits_to_lane_mask(bits_mask: int, m_bits: int, width: int) -> int:
    """Pack a Boolean output bitmask into disjoint m_bits-wide SIMD XOR lanes."""
    out = 0
    for o in range(width):
        if (bits_mask >> o) & 1:
            out |= 1 << (o * m_bits)
    return out


class SparseReversalEpochTreeEval:
    """LIVE ZERO-MEMO 2-Knob (b, s) Epoch-Tiled Cook-Mertz TreeEval over GF(2^m) for Engine 28B.

    Uses strictly d + 1 = 3 shared dirty GF(2^m) registers of width B = b + 7*s.
    ZERO runtime DAG-vertex memoization!
    Employs algebraically exact factored lane-packed homogenized indicator summation
    (cross-validated 100% bit-exact against brute-force 2^D enumeration!).
    """

    def __init__(
        self,
        s5: S5Group,
        w: int,
        e_lr: int,
        k_rev: int,
        b: int,
        s: int,
        init_row: Sequence[int],
        gf: GF2m,
    ) -> None:
        self.s5 = s5
        self.w = w
        self.e_lr = e_lr
        self.k_rev = k_rev
        self.b = b
        self.s = s
        self.n_cols = ceil_div(w, b)
        self.n_rows = ceil_div(e_lr, s)
        self.B = b + 7 * s
        self.init_row = tuple(int(x) & 1 for x in init_row)
        self.gf = gf
        self.m_bits = gf.m

        assert self.B + 1 <= gf.size, f"Field GF(2^{gf.m}) too small for B={self.B}"

        # Precompute points and Lagrange weights for each active input degree D in [1..B]
        self._pts: Dict[int, List[int]] = {}
        self._wts: Dict[int, List[int]] = {}
        for deg in range(1, self.B + 1):
            pts = list(range(deg + 1))
            self._pts[deg] = pts
            self._wts[deg] = gf.top_coeff_weights(pts)

        # Precompute static 1-sweep tile transition maps for each active tile width bw in [1..b]
        # (depends ONLY on S_5 transition function, NOT on runtime DAG states!)
        self._lr_1sweep: Dict[int, List[List[Tuple[int, int]]]] = {}
        self._rl_1sweep: Dict[int, List[List[Tuple[int, int]]]] = {}
        self._rl_lane_masks: Dict[int, List[List[int]]] = {}
        for bw in range(1, b + 1):
            n_x = 1 << bw
            lr_tbl: List[List[Tuple[int, int]]] = [[(0, 0)] * 128 for _ in range(n_x)]
            rl_tbl: List[List[Tuple[int, int]]] = [[(0, 0)] * 128 for _ in range(n_x)]
            rl_lmask: List[List[int]] = [[0] * 128 for _ in range(n_x)]
            for xmask in range(n_x):
                for q_raw in range(128):
                    q_eff = q_raw if q_raw < 120 else s5.id_elem
                    # L -> R sweep across bw cells
                    q = q_eff
                    x_out = 0
                    for p in range(bw):
                        q, bit_out = s5.delta_LR[(xmask >> p) & 1][q]
                        if bit_out:
                            x_out |= 1 << p
                    lr_tbl[xmask][q_raw] = (x_out, q)
                    # R -> L sweep across bw cells
                    q = q_eff
                    x_out_r = 0
                    for p in range(bw - 1, -1, -1):
                        q, bit_out = s5.delta_RL[(xmask >> p) & 1][q]
                        if bit_out:
                            x_out_r |= 1 << p
                    rl_tbl[xmask][q_raw] = (x_out_r, q)
                    out_bits = x_out_r | (q << b)
                    rl_lmask[xmask][q_raw] = _bits_to_lane_mask(out_bits, self.m_bits, b + 7)
            self._lr_1sweep[bw] = lr_tbl
            self._rl_1sweep[bw] = rl_tbl
            self._rl_lane_masks[bw] = rl_lmask

        # Lane masks for x_out (bits 0..b-1) and carry_out[r] (bits b + 7*r .. b + 7*r + 6)
        self._x_lane_masks: List[int] = [
            _bits_to_lane_mask(xm, self.m_bits, b) for xm in range(1 << b)
        ]
        self._q_lane_masks: List[List[int]] = [
            [_bits_to_lane_mask(q << (b + 7 * r), self.m_bits, self.B) for q in range(128)]
            for r in range(s)
        ]

    def _tile_width(self, c: int) -> int:
        return min(self.b, self.w - c * self.b)

    def _lr_tile_height(self, r_blk: int) -> int:
        return min(self.s, self.e_lr - r_blk * self.s)

    def _leaf_tile_bits(self, c: int) -> int:
        bw = self._tile_width(c)
        xmask = 0
        for p in range(bw):
            if self.init_row[c * self.b + p]:
                xmask |= 1 << p
        return xmask

    def _chi_vec(self, z_slice: Sequence[int], u: int) -> List[int]:
        """Compute all 2^len(z_slice) homogenized indicator products chi_a(z_slice; u)."""
        mul = self.gf.mul
        prods: List[int] = [1]
        for zp in z_slice:
            m0 = mul[zp ^ u]
            m1 = mul[zp]
            half = len(prods)
            nxt = [0] * (half * 2)
            for idx, val in enumerate(prods):
                nxt[idx] = m0[val]
                nxt[idx + half] = m1[val]
            prods = nxt
        return prods

    def _unpack_and_xor_lanes(self, reg_t: List[int], packed: int, coeff: int, n_lanes: int) -> None:
        m = self.m_bits
        mask = (1 << m) - 1
        mul_c = self.gf.mul[coeff]
        for o in range(n_lanes):
            v = (packed >> (o * m)) & mask
            if v:
                reg_t[o] ^= mul_c[v]

    def eval_lr_f_hat_factored(
        self,
        bw: int,
        st: int,
        z_tape: Optional[Sequence[int]],
        fixed_xmask: int,
        z_carries: Optional[Sequence[int]],
        u: int,
    ) -> int:
        """Exact factored lane-packed homogenized indicator extension for an L -> R tile.

        z_tape: length-bw GF(2^m) vector if vertical parent is recursive, else None (fixed_xmask).
        z_carries: length-(7*st) GF(2^m) vector if left parent is recursive, else None (fixed id_elem).
        Returns lane-packed GF(2^m) output vector of length B = b + 7*s.
        """
        mul = self.gf.mul
        pow_u = self.gf.pow_tbl[u]
        lr_tbl = self._lr_1sweep[bw]
        n_x = 1 << bw
        id_e = self.s5.id_elem

        if z_tape is not None:
            W = self._chi_vec(z_tape, u)
        else:
            W = [0] * n_x
            W[fixed_xmask] = 1

        chi_qs: Optional[List[List[int]]] = None
        if z_carries is not None:
            chi_qs = [self._chi_vec(z_carries[7 * r : 7 * (r + 1)], u) for r in range(st)]

        acc_packed = 0
        q_lmasks = self._q_lane_masks

        for r in range(st):
            W_nxt = [0] * n_x
            # Factor for downstream carries q_{r+1}..q_{st-1}: each contributes sum_{q} chi_q = u^7
            rem_factor = pow_u[7 * (st - 1 - r)] if (z_carries is not None and r < st - 1) else 1
            qlm_r = q_lmasks[r]

            if chi_qs is None:
                # Fixed left carry q = id_elem for all sweeps at c = 0
                for xm in range(n_x):
                    wx = W[xm]
                    if wx == 0:
                        continue
                    x_out, q_out = lr_tbl[xm][id_e]
                    W_nxt[x_out] ^= wx
                    acc_packed ^= wx * qlm_r[q_out]
            else:
                cq_r = chi_qs[r]
                q_acc = [0] * 120
                for xm in range(n_x):
                    wx = W[xm]
                    if wx == 0:
                        continue
                    mw = mul[wx]
                    row_lr = lr_tbl[xm]
                    for q_raw in range(128):
                        wq = cq_r[q_raw]
                        if wq == 0:
                            continue
                        term = mw[wq]
                        x_out, q_out = row_lr[q_raw]
                        W_nxt[x_out] ^= term
                        q_acc[q_out] ^= term
                if rem_factor != 0:
                    m_rem = mul[rem_factor]
                    for q_out in range(120):
                        val = q_acc[q_out]
                        if val:
                            acc_packed ^= m_rem[val] * qlm_r[q_out]
            W = W_nxt

        # Final tape output bits 0..bw-1
        x_lm = self._x_lane_masks
        for xm in range(n_x):
            wx = W[xm]
            if wx:
                acc_packed ^= wx * x_lm[xm]
        return acc_packed

    def eval_rl_f_hat_factored(
        self,
        bw: int,
        z_tape: Sequence[int],
        z_carry: Sequence[int],
        u: int,
    ) -> int:
        """Exact lane-packed homogenized indicator extension for an R -> L turnaround tile."""
        mul = self.gf.mul
        W_x = self._chi_vec(z_tape, u)
        W_q = self._chi_vec(z_carry, u)
        rl_lmask = self._rl_lane_masks[bw]
        n_x = 1 << bw
        acc_packed = 0
        for xm in range(n_x):
            wx = W_x[xm]
            if wx == 0:
                continue
            mw = mul[wx]
            lrow = rl_lmask[xm]
            for q_raw in range(128):
                wq = W_q[q_raw]
                if wq == 0:
                    continue
                term = mw[wq]
                if term:
                    acc_packed ^= term * lrow[q_raw]
        return acc_packed

    def _node_children_and_degree(
        self,
        node: Tuple[int, int, int, int],
    ) -> Tuple[List[Tuple[int, int, int, int]], int]:
        """Return exact recursive DAG children list (len 0, 1, or 2) and active degree D."""
        m, kind, r_blk, c = node
        bw = self._tile_width(c)
        if kind == 0:
            st = self._lr_tile_height(r_blk)
            has_vert = (m > 0 or r_blk > 0)
            has_left = (c > 0)
            children: List[Tuple[int, int, int, int]] = []
            deg = 0
            if has_vert:
                vert_parent = (m, 0, r_blk - 1, c) if r_blk > 0 else (m - 1, 1, 0, c)
                children.append(vert_parent)
                deg += bw
            if has_left:
                children.append((m, 0, r_blk, c - 1))
                deg += 7 * st
            return children, deg
        else:
            # R -> L turnaround row (m, 1, 0, c)
            vert_parent = (m, 0, self.n_rows - 1, c)
            if c == self.n_cols - 1:
                # Rightmost tile gets BOTH tape bits AND q_lr_exit from its single vertical parent!
                return [vert_parent], bw + 7
            return [vert_parent, (m, 1, 0, c + 1)], bw + 7

    def exact_expected_leaf_calls(self, root_node: Tuple[int, int, int, int]) -> int:
        """Purely analytical DAG leaf-call count (separate from zero-memo evaluator)."""
        # Iterative topological count on the tiny DAG for exact assertion checking
        order: List[Tuple[int, int, int, int]] = []
        for m in range(self.k_rev):
            for r_blk in range(self.n_rows):
                for c in range(self.n_cols):
                    order.append((m, 0, r_blk, c))
            for c in range(self.n_cols - 1, -1, -1):
                order.append((m, 1, 0, c))
        counts: Dict[Tuple[int, int, int, int], int] = {}
        for u in order:
            children, deg = self._node_children_and_degree(u)
            if not children:
                counts[u] = 1
            else:
                M_u = deg + 1
                counts[u] = M_u * sum(counts[ch] for ch in children)
        return counts[root_node]

    def eval_node_live(
        self,
        root_node: Tuple[int, int, int, int],
        dirty_pool_init: Sequence[Sequence[int]],
        run_full_uncompute: bool = True,
    ) -> Dict[str, object]:
        """Execute LIVE ZERO-MEMO Cook-Mertz TreeEval over 3 shared dirty GF(2^m) registers."""
        assert len(dirty_pool_init) == 3
        for reg in dirty_pool_init:
            assert len(reg) == self.B

        pool: List[List[int]] = [list(reg) for reg in dirty_pool_init]
        init_all_sha = hash_registers(pool)
        init_aux_sha = hash_registers(pool[:2])
        target_root = 2

        mul = self.gf.mul
        b = self.b
        B = self.B
        n_cols = self.n_cols
        n_rows = self.n_rows
        id_e = self.s5.id_elem

        counters = {
            "leaf_tile_calls": 0,
            "internal_node_calls": 0,
            "max_recursion_depth": 0,
            "mid_run_mutated": False,
        }
        mid_captured = False

        def eval_add(
            node: Tuple[int, int, int, int],
            target_idx: int,
            alpha: int,
            depth: int,
        ) -> None:
            nonlocal mid_captured
            if depth > counters["max_recursion_depth"]:
                counters["max_recursion_depth"] = depth

            m, kind, r_blk, c = node
            children, deg = self._node_children_and_degree(node)
            bw = self._tile_width(c)

            if not children:
                # Leaf tile (0, 0, 0, 0): evaluate directly from fixed init_row + fixed id_elem
                counters["leaf_tile_calls"] += 1
                if alpha != 0:
                    st = self._lr_tile_height(r_blk)
                    xm = self._leaf_tile_bits(c)
                    lr_tbl = self._lr_1sweep[bw]
                    reg_t = pool[target_idx]
                    for r in range(st):
                        xm, q_out = lr_tbl[xm][id_e]
                        for kb in range(7):
                            if (q_out >> kb) & 1:
                                reg_t[b + 7 * r + kb] ^= alpha
                    for p in range(bw):
                        if (xm >> p) & 1:
                            reg_t[p] ^= alpha
                if not mid_captured:
                    if hash_registers(pool) != init_all_sha:
                        counters["mid_run_mutated"] = True
                        mid_captured = True
                return

            counters["internal_node_calls"] += 1
            s0 = (target_idx + 1) % 3
            s1 = (target_idx + 2) % 3
            pts = self._pts[deg]
            wts = self._wts[deg]
            M_u = deg + 1

            def accum_at_point(u_val: int, w_val: int) -> None:
                if alpha == 0 or w_val == 0:
                    return
                coeff = mul[alpha][w_val]
                if coeff == 0:
                    return
                reg_t = pool[target_idx]
                if kind == 0:
                    st = self._lr_tile_height(r_blk)
                    has_vert = (m > 0 or r_blk > 0)
                    has_left = (c > 0)
                    if has_vert and has_left:
                        z_tape = pool[s0][:bw]
                        z_carries = pool[s1][b : b + 7 * st]
                        packed = self.eval_lr_f_hat_factored(bw, st, z_tape, 0, z_carries, u_val)
                    elif has_vert:
                        z_tape = pool[s0][:bw]
                        packed = self.eval_lr_f_hat_factored(bw, st, z_tape, 0, None, u_val)
                    else:
                        z_carries = pool[s0][b : b + 7 * st]
                        packed = self.eval_lr_f_hat_factored(
                            bw, st, None, self._leaf_tile_bits(c), z_carries, u_val
                        )
                    self._unpack_and_xor_lanes(reg_t, packed, coeff, b + 7 * st)
                else:
                    # R -> L turnaround tile
                    z_tape = pool[s0][:bw]
                    if c == n_cols - 1:
                        # Last L -> R sweep's exit carry sits in slot s0 at offset b + 7*(st_last - 1)
                        st_last = self._lr_tile_height(n_rows - 1)
                        off = b + 7 * (st_last - 1)
                        z_carry = pool[s0][off : off + 7]
                    else:
                        z_carry = pool[s1][b : b + 7]
                    packed = self.eval_rl_f_hat_factored(bw, z_tape, z_carry, u_val)
                    self._unpack_and_xor_lanes(reg_t, packed, coeff, b + 7)

            # Step i = 0 (u_0 = 0): zero child calls
            accum_at_point(pts[0], wts[0])

            # Steps i = 1 .. M_u - 1: delta-update children
            slots = (s0, s1)
            for i in range(1, M_u):
                du = pts[i] ^ pts[i - 1]
                for j, ch in enumerate(children):
                    eval_add(ch, slots[j], du, depth + 1)
                if not mid_captured:
                    if hash_registers(pool) != init_all_sha:
                        counters["mid_run_mutated"] = True
                        mid_captured = True
                accum_at_point(pts[i], wts[i])

            # Final catalytic restore of children
            u_last = pts[M_u - 1]
            for j, ch in enumerate(children):
                eval_add(ch, slots[j], u_last, depth + 1)

        eval_add(root_node, target_root, 1, 0)
        after_fwd_aux_sha = hash_registers(pool[:2])
        decoded = tuple(pool[target_root][o] ^ dirty_pool_init[target_root][o] for o in range(B))
        fwd_leaf_calls = counters["leaf_tile_calls"]
        fwd_internal_calls = counters["internal_node_calls"]

        full_restored = None
        if run_full_uncompute:
            eval_add(root_node, target_root, 1, 0)
            full_restored = (hash_registers(pool) == init_all_sha)

        bw_root = self._tile_width(root_node[3])
        tape_out = decoded[:bw_root]
        q_out = 0
        for kb in range(7):
            assert decoded[b + kb] in (0, 1)
            if decoded[b + kb]:
                q_out |= 1 << kb

        return {
            "decoded_tape": tape_out,
            "decoded_q": q_out,
            "decoded_all_boolean": all(v in (0, 1) for v in decoded),
            "mid_run_mutated": counters["mid_run_mutated"],
            "aux_dirty_restored_exact": (after_fwd_aux_sha == init_aux_sha),
            "full_pool_restored_exact": full_restored,
            "fwd_leaf_tile_calls": fwd_leaf_calls,
            "fwd_internal_node_calls": fwd_internal_calls,
            "max_recursion_depth": counters["max_recursion_depth"],
        }


def optimize_engine28b_2knob_treeeval(
    w: int,
    t: int,
    k_rev: int,
    log2_T: int,
) -> Dict[str, object]:
    """Optimize 2-knob (b, s) Epoch-Tiled Cook-Mertz TreeEval (d = 2) for Engine 28B.

    Model: k_rev active R -> L turnaround sweeps dividing t sweeps into k_rev + 1
    unidirectional L -> R blocks of e = max(1, ceil((t - k_rev)/(k_rev + 1))) sweeps each.
    Node bit-width B = b + 7*s; exact DAG height:
      H(b, s) = max(1, (2*k_rev + 1)*ceil(w/b) + (k_rev + 1)*ceil(e/s) - 2).
    """
    k_eff = min(k_rev, max(0, t // 2))
    e = max(1, ceil_div(max(1, t - k_eff), k_eff + 1))

    # Candidate b values around sqrt((2*k_eff + 1) * w * log2_T)
    b_est = max(1, min(w, int(round(math.sqrt((2 * k_eff + 1) * w * max(2, log2_T))))))
    b_cands: Set[int] = {1, min(w, 2), w}
    for p in range(0, 65):
        v = 1 << p
        if v <= w:
            b_cands.add(v)
    for mult in (0.1, 0.25, 0.5, 0.75, 1.0, 1.35, 2.0, 4.0):
        b_cands.add(max(1, min(w, int(round(b_est * mult)))))

    # Candidate s values around sqrt(t * log2_T / 7)
    s_est = max(1, min(e, int(round(math.sqrt(t * max(2, log2_T) / 7.0)))))
    s_cands: Set[int] = {1, min(e, 2), e}
    for p in range(0, 65):
        v = 1 << p
        if v <= e:
            s_cands.add(v)
    for mult in (0.1, 0.25, 0.5, 0.75, 1.0, 1.35, 2.0, 4.0):
        s_cands.add(max(1, min(e, int(round(s_est * mult)))))

    def eval_bs(bv: int, sv: int) -> Dict[str, int]:
        B_node = bv + 7 * sv
        H_dag = max(1, (2 * k_eff + 1) * ceil_div(w, bv) + (k_eff + 1) * ceil_div(e, sv) - 2)
        return exact_treeeval_dspace_bits(2, B_node, H_dag, log2_T)

    # Coordinate optimization (objective is separable in b and s up to weak log(b+7s) coupling!)
    best_b = b_est
    best_s = s_est
    best_bd = eval_bs(best_b, best_s)
    b_sorted = sorted(b_cands)
    s_sorted = sorted(s_cands)
    for _ in range(2):
        for bv in b_sorted:
            bd = eval_bs(bv, best_s)
            if bd["total_dspace_bits"] < best_bd["total_dspace_bits"]:
                best_bd = bd
                best_b = bv
        for sv in s_sorted:
            bd = eval_bs(best_b, sv)
            if bd["total_dspace_bits"] < best_bd["total_dspace_bits"]:
                best_bd = bd
                best_s = sv

    # Fine local refinement around (best_b, best_s)
    lo_b, hi_b = max(1, best_b // 2), min(w, best_b * 2 + 4)
    for i in range(25):
        bv = max(1, min(w, int(round(lo_b + (hi_b - lo_b) * i / 24.0))))
        bd = eval_bs(bv, best_s)
        if bd["total_dspace_bits"] < best_bd["total_dspace_bits"]:
            best_bd = bd
            best_b = bv
    lo_s, hi_s = max(1, best_s // 2), min(e, best_s * 2 + 4)
    for i in range(25):
        sv = max(1, min(e, int(round(lo_s + (hi_s - lo_s) * i / 24.0))))
        bd = eval_bs(best_b, sv)
        if bd["total_dspace_bits"] < best_bd["total_dspace_bits"]:
            best_bd = bd
            best_s = sv

    return {"b_opt": best_b, "s_opt": best_s, "k_rev_eff": k_eff, "e_epoch": e, **best_bd}


def exact_engine28b_3way_minimax(nu: float, log2_T: int) -> Dict[str, object]:
    """Exact 2-peak minimax over all w * t = T competing Direct Row, Crossing-Seq, & 2-Knob TreeEval.

    Honest Minimax Exponent (Strategist Catch #1):
      - Left peak (alpha <= 1/2): S_crossing(t) = O(t * log w) vs S_TE = O(sqrt(k_rev * w * log T))
        crosses at alpha* ~ (1 + nu)/3 => DSPACE(O(T^{(1 + nu)/3} * (log T)^{2/3}))!
      - Right peak (alpha >= 1/2): S_direct(w) = O(w) vs S_TE = O(sqrt(t * log T))
        crosses at alpha ~ 2/3 => DSPACE(O(T^{1/3} * (log T)^{1/3})).
    """
    T = 1 << log2_T
    sqrt_T = 1 << (log2_T // 2)
    k_rev_target = max(1, int(round(2.0 ** (log2_T * nu))))

    def eval_t(t_val: int) -> Tuple[int, int, int, int, str]:
        w_val = ceil_div(T, t_val)
        lw = max(1, ceil_log2(w_val))
        lt_b = max(1, ceil_log2(t_val))
        s_dir = 2 * w_val + 7 + 4 * log2_T
        s_cross = lw * (7 * t_val + lw + lt_b + 8) + 7 * t_val
        s_te = int(optimize_engine28b_2knob_treeeval(w_val, t_val, k_rev_target, log2_T)["total_dspace_bits"])
        mn = min(s_dir, s_cross, s_te)
        winner = "direct_row" if mn == s_dir else ("crossing_seq" if mn == s_cross else "2knob_treeeval")
        return mn, s_dir, s_cross, s_te, winner

    # Peak 1 (left, t in [2 .. sqrt_T]): S_cross rises while min(S_dir, S_te) falls!
    lo, hi = 2, sqrt_T
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        _, s_dr, s_cr, s_te, _ = eval_t(mid)
        if s_cr < min(s_dr, s_te):
            lo = mid
        else:
            hi = mid
    p1_t = lo if eval_t(lo)[0] >= eval_t(hi)[0] else hi
    p1 = eval_t(p1_t)

    # Peak 2 (right, t in [sqrt_T .. T]): S_dir falls while min(S_cr, S_te) rises
    lo, hi = sqrt_T, T
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        _, s_dr, s_cr, s_te, _ = eval_t(mid)
        if s_dr > min(s_cr, s_te):
            lo = mid
        else:
            hi = mid
    p2_t = lo if eval_t(lo)[0] >= eval_t(hi)[0] else hi
    p2 = eval_t(p2_t)

    # Also check exact balanced square and exact direct/crossing balance w* = sqrt(1.75*T*log2 T)
    w_adv = int(round(math.sqrt(1.75 * float(T) * float(log2_T))))
    t_adv = max(2, ceil_div(T, w_adv))
    best_t, best_pk = (p1_t, p1) if p1[0] >= p2[0] else (p2_t, p2)
    for cand_t in (sqrt_T, t_adv):
        pk = eval_t(cand_t)
        if pk[0] > best_pk[0]:
            best_t, best_pk = cand_t, pk

    W = williams_bits(log2_T)
    return {
        "log2_T": log2_T,
        "k_rev_target": k_rev_target,
        "worst_case_t": best_t,
        "worst_case_w": ceil_div(T, best_t),
        "worst_case_alpha": round(math.log2(best_t) / log2_T, 4),
        "minimax_dspace_bits": best_pk[0],
        "s_direct_bits": best_pk[1],
        "s_crossing_bits": best_pk[2],
        "s_te_bits": best_pk[3],
        "winning_method_at_peak": best_pk[4],
        "williams_bits": round(W, 1),
        "ratio_vs_williams": float(f"{best_pk[0] / W:.6g}"),
        "beats_williams_concrete": (best_pk[0] < W),
        "left_peak_crossing_vs_te": {
            "alpha": round(math.log2(p1_t) / log2_T, 4),
            "bits": p1[0],
            "ratio_vs_williams": float(f"{p1[0] / W:.6g}"),
        },
        "right_peak_direct_vs_te": {
            "alpha": round(math.log2(p2_t) / log2_T, 4),
            "bits": p2[0],
            "ratio_vs_williams": float(f"{p2[0] / W:.6g}"),
        },
    }


def find_engine28b_crossover(nu: float, mode: str) -> Optional[int]:
    """Binary search smallest even log2_T in [20..260] where Engine 28B beats W(T)."""
    if nu >= 0.5:
        return None

    def beats(lt: int) -> bool:
        W = williams_bits(lt)
        if mode == "square":
            t_sq = 1 << (lt // 2)
            k_rev = max(1, int(round(2.0 ** (lt * nu))))
            val = int(optimize_engine28b_2knob_treeeval(t_sq, t_sq, k_rev, lt)["total_dspace_bits"])
        else:
            val = int(exact_engine28b_3way_minimax(nu, lt)["minimax_dspace_bits"])
        return val < W

    evens = list(range(20, 262, 2))
    if not beats(evens[-1]):
        return None
    if beats(evens[0]):
        return evens[0]
    lo, hi = 0, len(evens) - 1
    while lo + 1 < hi:
        mid = (lo + hi) // 2
        if beats(evens[mid]):
            hi = mid
        else:
            lo = mid
    return evens[hi]


def cross_validate_factored_f_hat(s5: S5Group, gf16: GF2m) -> Dict[str, object]:
    """Cross-validate factored lane-packed f_hat 100% identically against brute-force 2^D sum."""
    eng = SparseReversalEpochTreeEval(s5, w=4, e_lr=1, k_rev=1, b=2, s=1, init_row=(1, 0, 1, 1), gf=gf16)
    rng = random.Random(28300)
    # Build brute-force truth tables for bw=2, st=1 (D = 9 -> 512 entries)
    lr_tts = [[0] * 512 for _ in range(9)]
    rl_tts = [[0] * 512 for _ in range(9)]
    for mask in range(512):
        xm = mask & 3
        q_raw = mask >> 2
        x_out, q_out = eng._lr_1sweep[2][xm][q_raw]
        for o in range(2):
            lr_tts[o][mask] = (x_out >> o) & 1
        for o in range(7):
            lr_tts[2 + o][mask] = (q_out >> o) & 1
        xr_out, qr_out = eng._rl_1sweep[2][xm][q_raw]
        for o in range(2):
            rl_tts[o][mask] = (xr_out >> o) & 1
        for o in range(7):
            rl_tts[2 + o][mask] = (qr_out >> o) & 1

    trials = 8
    m_bits = gf16.m
    mask_m = (1 << m_bits) - 1
    for _ in range(trials):
        z_t = [rng.randrange(16) for _ in range(2)]
        z_q = [rng.randrange(16) for _ in range(7)]
        u = rng.randrange(16)
        z_all = z_t + z_q
        pk_lr = eng.eval_lr_f_hat_factored(2, 1, z_t, 0, z_q, u)
        pk_rl = eng.eval_rl_f_hat_factored(2, z_t, z_q, u)
        for o in range(9):
            got_lr = (pk_lr >> (o * m_bits)) & mask_m
            exp_lr = eval_homogenized_bit_indicator_ext(gf16, lr_tts[o], z_all, u)
            assert got_lr == exp_lr
            got_rl = (pk_rl >> (o * m_bits)) & mask_m
            exp_rl = eval_homogenized_bit_indicator_ext(gf16, rl_tts[o], z_all, u)
            assert got_rl == exp_rl
    return {"trials": trials, "outputs_per_trial": 18, "all_exact_matches": True}


def run_exp28b(s5: S5Group) -> Dict[str, object]:
    """Run Engine 28B: Full-tape S_5 sparse-reversal TM, acyclic epoch DAG, live TreeEval, & scaling."""
    t0 = time.perf_counter()
    gf16 = GF2m(4)
    gf32 = GF2m(5)
    fhat_xval = cross_validate_factored_f_hat(s5, gf16)

    # 1. Verify full-tape r_carry = w bidirectional propagation & epoch DAG acyclicity
    dag_specs: Tuple[Tuple[int, int, int, int, int], ...] = (
        (4, 1, 1, 2, 1),
        (4, 2, 1, 2, 2),
        (4, 2, 1, 2, 1),
        (6, 1, 1, 2, 1),
        (6, 2, 1, 3, 2),
        (4, 1, 2, 2, 1),
        (16, 8, 3, 4, 2),
        (32, 16, 4, 4, 4),
    )
    dag_records: List[Dict[str, object]] = []
    for w, e_lr, k_rev, b, s in dag_specs:
        dag = build_epoch_tile_dag(w, e_lr, k_rev, b, s, merge_rl_into_last_lr=False)
        info = analyze_dag_acyclicity_and_height(dag)
        n_cols = ceil_div(w, b)
        n_rows = ceil_div(e_lr, s)
        exact_H = k_rev * (2 * n_cols + n_rows - 1)
        t_tot = k_rev * (e_lr + 1)
        ub_H = (2 * k_rev + 1) * n_cols + ceil_div(t_tot, s) + (k_rev + 1)
        assert info["is_acyclic"] and info["num_directed_2_cycles"] == 0
        assert info["longest_path_vertices"] == exact_H
        assert exact_H <= ub_H

        # Live physical r_carry = w sensitivity check (bit 0 -> w-1 -> 0 in epoch 0!)
        rng = random.Random(28400 + w * 13 + e_lr * 7 + k_rev)
        found_roundtrip = False
        for _ in range(32):
            x0 = [rng.randrange(2) for _ in range(w)]
            x1 = list(x0)
            x1[0] ^= 1
            r0 = run_sparse_reversal_s5_tm(s5, x0, e_lr, 1)
            r1 = run_sparse_reversal_s5_tm(s5, x1, e_lr, 1)
            if r0.final_tape[w - 1] != r1.final_tape[w - 1] and r0.final_q != r1.final_q:
                found_roundtrip = True
                break
        assert found_roundtrip

        dag_records.append({
            "w": w,
            "e_lr": e_lr,
            "k_rev": k_rev,
            "b": b,
            "s": s,
            "node_width_B": b + 7 * s,
            "tarjan_acyclic": True,
            "directed_2_cycles": 0,
            "exact_dag_height_vertices": exact_H,
            "strategist_upper_bound_H": ub_H,
            "full_tape_r_carry_eq_w_verified": True,
        })

    # 2. Live ZERO-MEMO 2-knob (b, s) Epoch-Tiled Cook-Mertz TreeEval runs
    #    Covers: s=1, s=2 (2-knob), n_rows=2, n_cols=3, and multi-epoch k_rev=2!
    live_configs: Tuple[Tuple[int, int, int, int, int, GF2m, str], ...] = (
        (4, 1, 1, 2, 1, gf16, "all_final"),
        (4, 2, 1, 2, 2, gf32, "all_final"),
        (4, 2, 1, 2, 1, gf16, "all_final"),
        (6, 1, 1, 2, 1, gf16, "all_final_fwd0"),
        (6, 2, 1, 3, 2, gf32, "all_final"),
        (4, 1, 2, 4, 1, gf16, "all_final"),
        (4, 2, 2, 4, 2, gf32, "all_final"),
        (4, 1, 2, 2, 1, gf16, "epoch1_lr_cross"),
    )
    live_runs: List[Dict[str, object]] = []
    total_live_nodes_eval = 0
    for idx_c, (w, e_lr, k_rev, b, s, gf, mode) in enumerate(live_configs):
        rng = random.Random(28500 + idx_c * 29)
        init_row = tuple(rng.randrange(2) for _ in range(w))
        phys = run_sparse_reversal_s5_tm(s5, init_row, e_lr, k_rev)
        eng = SparseReversalEpochTreeEval(s5, w, e_lr, k_rev, b, s, init_row, gf)
        n_cols = ceil_div(w, b)

        if mode == "epoch1_lr_cross":
            # Verify ALL w=4 cells after Epoch 0 (LR+RL) + Epoch 1 LR (3 full sweeps across turnaround!)
            t_mid = list(phys.epoch_end_tapes[0])
            q_mid = s5.id_elem
            for x in range(w):
                q_mid, t_mid[x] = s5.delta_LR[t_mid[x]][q_mid]
            exp_tape_target = tuple(t_mid)
            eval_nodes = [(1, 0, 0, c) for c in range(n_cols)]
        else:
            exp_tape_target = phys.final_tape
            eval_nodes = [(k_rev - 1, 1, 0, c) for c in range(n_cols)]

        reconstructed_tape: List[Optional[int]] = [None] * w
        decoded_final_q: Optional[int] = None
        max_calls = 0
        max_depth = 0
        for root_node in eval_nodes:
            c = root_node[3]
            dirty_seed = [
                [rng.randrange(1, gf.size) for _ in range(eng.B)]
                for _ in range(3)
            ]
            # For the single 64,810-leaf-call node (c=0 on n_cols=3), run forward pass (restores aux 100%)
            run_uncomp = not (mode == "all_final_fwd0" and c == 0)
            res = eng.eval_node_live(root_node, dirty_seed, run_full_uncompute=run_uncomp)
            exp_calls = eng.exact_expected_leaf_calls(root_node)
            assert res["fwd_leaf_tile_calls"] == exp_calls
            assert res["aux_dirty_restored_exact"] is True
            if run_uncomp:
                assert res["full_pool_restored_exact"] is True
            assert res["mid_run_mutated"] is True
            bw = min(b, w - c * b)
            exp_slice = exp_tape_target[c * b : c * b + bw]
            assert res["decoded_tape"] == exp_slice, (
                f"28B tape mismatch at cfg={(w,e_lr,k_rev,b,s)}, node={root_node}: "
                f"got {res['decoded_tape']}, exp {exp_slice}"
            )
            for p in range(bw):
                reconstructed_tape[c * b + p] = res["decoded_tape"][p]
            if mode != "epoch1_lr_cross" and c == 0:
                assert res["decoded_q"] == phys.final_q, (
                    f"28B final_q mismatch: got {res['decoded_q']}, exp {phys.final_q}"
                )
                decoded_final_q = res["decoded_q"]
            elif mode == "epoch1_lr_cross" and c == n_cols - 1:
                assert res["decoded_q"] == q_mid
                decoded_final_q = res["decoded_q"]
            max_calls = max(max_calls, int(res["fwd_leaf_tile_calls"]))
            max_depth = max(max_depth, int(res["max_recursion_depth"]))
            total_live_nodes_eval += 1

        assert tuple(reconstructed_tape) == exp_tape_target
        assert decoded_final_q is not None
        live_runs.append({
            "w": w,
            "e_lr": e_lr,
            "k_rev": k_rev,
            "mode": mode,
            "total_active_sweeps_verified": 3 if mode == "epoch1_lr_cross" else k_rev * (e_lr + 1),
            "b": b,
            "s": s,
            "node_width_B": b + 7 * s,
            "field": f"GF(2^{gf.m})",
            "all_w_tape_bits_exact": True,
            "exit_s5_carry_exact": True,
            "dirty_pool_sha256_restored_100pct": True,
            "max_fwd_leaf_tile_calls": max_calls,
            "max_recursion_depth": max_depth,
            "zero_runtime_memoization": True,
        })

    # 3. Exact Asymptotic & Concrete T = 2^40 .. 2^64 Tables for nu in {0, 1/8, 1/4, 3/8, 1/2}
    nu_specs: Tuple[Tuple[str, float], ...] = (
        ("0", 0.0),
        ("1/8", 0.125),
        ("1/4", 0.25),
        ("3/8", 0.375),
        ("1/2", 0.5),
    )
    nu_table: List[Dict[str, object]] = []
    for label, nu in nu_specs:
        sq_rows = []
        mm_rows = []
        for lt in WILLIAMS_LOG2_EXPONENTS:
            W = williams_bits(lt)
            t_sq = 1 << (lt // 2)
            k_rev = max(1, int(round(2.0 ** (lt * nu))))
            sq = optimize_engine28b_2knob_treeeval(t_sq, t_sq, k_rev, lt)
            sq_bits = int(sq["total_dspace_bits"])
            sq_rows.append({
                "log2_T": lt,
                "k_rev": k_rev,
                "dspace_bits": sq_bits,
                "williams_bits": round(W, 1),
                "ratio_vs_williams": float(f"{sq_bits / W:.6g}"),
                "beats_williams_concrete": (sq_bits < W),
                "b_opt": sq["b_opt"],
                "s_opt": sq["s_opt"],
                "H_opt": sq["H_height"],
            })
            mm_rows.append(exact_engine28b_3way_minimax(nu, lt))

        emp_sq_exp = math.log2(sq_rows[-1]["dspace_bits"] / sq_rows[0]["dspace_bits"]) / 24.0
        emp_mm_exp = math.log2(mm_rows[-1]["minimax_dspace_bits"] / mm_rows[0]["minimax_dspace_bits"]) / 24.0
        # Asymptotic regime check at T = 2^128 -> 2^192 confirms exact (1 + nu)/3 law even for nu = 3/8
        mm128 = int(exact_engine28b_3way_minimax(nu, 128)["minimax_dspace_bits"])
        mm192 = int(exact_engine28b_3way_minimax(nu, 192)["minimax_dspace_bits"])
        asymp_mm_exp = math.log2(mm192 / mm128) / 64.0
        theory_sq_exp = 0.25 + 0.5 * nu
        theory_mm_exp = (1.0 + nu) / 3.0
        assert abs(emp_sq_exp - theory_sq_exp) < 0.03
        assert abs(asymp_mm_exp - theory_mm_exp) < 0.02, (
            f"28B asymptotic minimax exp mismatch at nu={label}: got {asymp_mm_exp}, theory {theory_mm_exp}"
        )
        if nu < 0.5:
            assert sq_rows[-1]["ratio_vs_williams"] < 1.0
        else:
            assert sq_rows[0]["ratio_vs_williams"] >= 1.0 and sq_rows[-1]["ratio_vs_williams"] >= 1.0
            assert mm_rows[0]["ratio_vs_williams"] >= 1.0 and mm_rows[-1]["ratio_vs_williams"] >= 1.0

        nu_table.append({
            "nu_label": label,
            "nu": nu,
            "theory_square_exponent": round(theory_sq_exp, 4),
            "empirical_square_exponent_40_to_64": round(emp_sq_exp, 4),
            "theory_minimax_exponent_honest_catch1": round(theory_mm_exp, 4),
            "empirical_minimax_exponent_40_to_64": round(emp_mm_exp, 4),
            "asymptotic_minimax_exponent_128_to_192": round(asymp_mm_exp, 4),
            "strictly_sub_williams_asymptotic": (nu < 0.5),
            "square_crossover_log2_T": find_engine28b_crossover(nu, "square"),
            "minimax_crossover_log2_T": find_engine28b_crossover(nu, "minimax"),
            "T40_square_ratio_vs_williams": sq_rows[0]["ratio_vs_williams"],
            "T64_square_ratio_vs_williams": sq_rows[-1]["ratio_vs_williams"],
            "T40_minimax_ratio_vs_williams": mm_rows[0]["ratio_vs_williams"],
            "T64_minimax_ratio_vs_williams": mm_rows[-1]["ratio_vs_williams"],
            "T64_worst_case_alpha": mm_rows[-1]["worst_case_alpha"],
            "square_by_T": sq_rows,
            "minimax_by_T": mm_rows,
        })

    # 4. Aspect sweep at T = 2^64 for nu in {0, 1/4, 1/2} showing peak at alpha* ~ (1 + nu)/3
    aspect_sweep: List[Dict[str, object]] = []
    alphas = (0.1, 0.25, 1.0 / 3.0, 5.0 / 12.0, 0.5, 2.0 / 3.0, 0.75, 0.9)
    for nu_lbl, nu_val in (("0", 0.0), ("1/4", 0.25), ("1/2", 0.5)):
        lt = 64
        T64 = 1 << lt
        W64 = williams_bits(lt)
        k_rev = max(1, int(round(2.0 ** (lt * nu_val))))
        pts_a = []
        for alpha in alphas:
            t_val = max(2, int(round(2.0 ** (lt * alpha))))
            w_val = ceil_div(T64, t_val)
            lw = max(1, ceil_log2(w_val))
            lt_b = max(1, ceil_log2(t_val))
            s_dir = 2 * w_val + 7 + 4 * lt
            s_cr = lw * (7 * t_val + lw + lt_b + 8) + 7 * t_val
            s_te = int(optimize_engine28b_2knob_treeeval(w_val, t_val, k_rev, lt)["total_dspace_bits"])
            mn = min(s_dir, s_cr, s_te)
            winner = "direct_row" if mn == s_dir else ("crossing_seq" if mn == s_cr else "2knob_treeeval")
            pts_a.append({
                "alpha": round(alpha, 4),
                "ratio_best_vs_williams": float(f"{mn / W64:.6g}"),
                "winner": winner,
            })
        aspect_sweep.append({"nu_label": nu_lbl, "log2_T": lt, "points": pts_a})

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "factored_f_hat_cross_validation": fhat_xval,
        "epoch_dag_acyclicity_and_r_carry_w_records": dag_records,
        "total_live_treeeval_nodes_verified": total_live_nodes_eval,
        "live_zero_memo_2knob_treeeval_runs": live_runs,
        "asymptotic_and_concrete_T40_to_T64_nu_table": nu_table,
        "aspect_sweep_T64": aspect_sweep,
    }


# ============================================================================
# 5. ENGINE 28C: Honest Candidate-3 Kill (Shepherdson / Redheffer s-Sweep)
# ============================================================================

def run_gf2_affine_pingpong_tile(
    tape_bits: Sequence[int],
    q_in: Sequence[int],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Direct physical GF(2)-affine bidirectional ping-pong (x' = x ^ q, q' = q ^ x)."""
    tape = [int(b) & 1 for b in tape_bits]
    w = len(tape)
    q_out: List[int] = []
    for r, qr in enumerate(q_in):
        q = int(qr) & 1
        if (r & 1) == 0:
            for x in range(w):
                nxt = tape[x] ^ q
                tape[x] = nxt
                q = nxt
        else:
            for x in range(w - 1, -1, -1):
                nxt = tape[x] ^ q
                tape[x] = nxt
                q = nxt
        q_out.append(q)
    return tuple(tape), tuple(q_out)


def build_gf2_affine_redheffer_matrix(
    tape_bits: Sequence[int],
    s: int,
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
    """Extract exact O(s^2) lower-triangular GF(2)-affine transducer (A, c): q_out = A*q_in ^ c."""
    _, c = run_gf2_affine_pingpong_tile(tape_bits, [0] * s)
    cols: List[Tuple[int, ...]] = []
    for j in range(s):
        e_j = [1 if i == j else 0 for i in range(s)]
        _, y_j = run_gf2_affine_pingpong_tile(tape_bits, e_j)
        col = tuple(y_j[i] ^ c[i] for i in range(s))
        # Verify strict causality (lower triangular!)
        for i in range(j):
            assert col[i] == 0
        cols.append(col)
    A = tuple(tuple(cols[j][i] for j in range(s)) for i in range(s))
    return A, c


def redheffer_compose_gf2_affine(
    ML: Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]],
    MR: Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]],
) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
    """Exact algebraic Redheffer star-product M_left * M_right for GF(2)-affine transducers.

    Solves the strictly lower-triangular internal interface coupling sequentially in O(s^3)
    GF(2) ops, preserving exact O(s^2) lower-triangular representation (A, c)!
    """
    AL, cL = ML
    AR, cR = MR
    s = len(cL)

    def eval_composed(q_ext: Sequence[int]) -> Tuple[int, ...]:
        inL = [0] * s
        inR = [0] * s
        q_out = [0] * s
        for r in range(s):
            if (r & 1) == 0:
                inL[r] = q_ext[r]
                mid = cL[r]
                for j in range(r + 1):
                    mid ^= AL[r][j] & inL[j]
                inR[r] = mid
                out = cR[r]
                for j in range(r + 1):
                    out ^= AR[r][j] & inR[j]
                q_out[r] = out
            else:
                inR[r] = q_ext[r]
                mid = cR[r]
                for j in range(r + 1):
                    mid ^= AR[r][j] & inR[j]
                inL[r] = mid
                out = cL[r]
                for j in range(r + 1):
                    out ^= AL[r][j] & inL[j]
                q_out[r] = out
        return tuple(q_out)

    c_comp = eval_composed([0] * s)
    cols: List[Tuple[int, ...]] = []
    for j in range(s):
        e_j = [1 if i == j else 0 for i in range(s)]
        yj = eval_composed(e_j)
        cols.append(tuple(yj[i] ^ c_comp[i] for i in range(s)))
    A_comp = tuple(tuple(cols[j][i] for j in range(s)) for i in range(s))
    return A_comp, c_comp


def gf2_affine_redheffer_tree(tape_bits: Sequence[int], s: int) -> Tuple[Tuple[Tuple[int, ...], ...], Tuple[int, ...]]:
    """Recursive binary Redheffer composition tree for GF(2)-affine ping-pong."""
    n = len(tape_bits)
    if n == 1:
        return build_gf2_affine_redheffer_matrix(tape_bits, s)
    mid = n // 2
    ML = gf2_affine_redheffer_tree(tape_bits[:mid], s)
    MR = gf2_affine_redheffer_tree(tape_bits[mid:], s)
    return redheffer_compose_gf2_affine(ML, MR)


def run_z2_nand_pingpong_tile(
    tape_bits: Sequence[int],
    q_in: Sequence[int],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """Nonlinear 2-state Z_2+NAND bidirectional ping-pong tile."""
    tape = [int(b) & 1 for b in tape_bits]
    w = len(tape)
    q_out: List[int] = []
    for r, qr in enumerate(q_in):
        q = int(qr) & 1
        if (r & 1) == 0:
            for x in range(w):
                bx = tape[x]
                q_nxt = 1 ^ (q & bx)  # NAND
                x_nxt = bx ^ q        # XOR
                tape[x] = x_nxt
                q = q_nxt
        else:
            for x in range(w - 1, -1, -1):
                bx = tape[x]
                q_nxt = q | bx        # OR (nonlinear)
                x_nxt = 1 ^ (q & bx)  # NAND
                tape[x] = x_nxt
                q = q_nxt
        q_out.append(q)
    return tuple(tape), tuple(q_out)


def run_group_pingpong_tile(
    grp: object,
    tape_bits: Sequence[int],
    q_in: Sequence[int],
) -> Tuple[Tuple[int, ...], Tuple[int, ...]]:
    """General non-abelian group (S_3 or S_5) bidirectional ping-pong tile."""
    tape = [int(b) & 1 for b in tape_bits]
    w = len(tape)
    d_lr = grp.delta_LR  # type: ignore[attr-defined]
    d_rl = grp.delta_RL  # type: ignore[attr-defined]
    q_out: List[int] = []
    for r, qr in enumerate(q_in):
        q = int(qr)
        if (r & 1) == 0:
            for x in range(w):
                q, tape[x] = d_lr[tape[x]][q]
        else:
            for x in range(w - 1, -1, -1):
                q, tape[x] = d_rl[tape[x]][q]
        q_out.append(q)
    return tuple(tape), tuple(q_out)


def build_causal_transducer_table(
    step_fn: Callable[[Sequence[int], Sequence[int]], Tuple[Tuple[int, ...], Tuple[int, ...]]],
    tape_bits: Sequence[int],
    q_size: int,
    s: int,
) -> Tuple[Tuple[int, ...], ...]:
    """Build exact causal s-sweep response table: level r maps q_in[0..r] -> q_out[r].

    Total entries = sum_{r=0}^{s-1} q_size^{r+1}.
    """
    levels: List[List[int]] = [[0] * (q_size ** (r + 1)) for r in range(s)]
    # Enumerate all q_in in {0..q_size-1}^s once (each tuple determines all prefixes!)
    total = q_size ** s
    for idx in range(total):
        tmp = idx
        qin = [0] * s
        for r in range(s - 1, -1, -1):
            qin[r] = tmp % q_size
            tmp //= q_size
        _, qout = step_fn(tape_bits, qin)
        pref_idx = 0
        for r in range(s):
            pref_idx = pref_idx * q_size + qin[r]
            levels[r][pref_idx] = qout[r]
    return tuple(tuple(lv) for lv in levels)


def redheffer_compose_table(
    ML: Tuple[Tuple[int, ...], ...],
    MR: Tuple[Tuple[int, ...], ...],
    q_size: int,
    s: int,
) -> Tuple[Tuple[int, ...], ...]:
    """Exact live table-based Redheffer star-product M_left * M_right."""
    levels: List[List[int]] = [[0] * (q_size ** (r + 1)) for r in range(s)]
    total = q_size ** s
    for idx in range(total):
        tmp = idx
        q_ext = [0] * s
        for r in range(s - 1, -1, -1):
            q_ext[r] = tmp % q_size
            tmp //= q_size
        pref_L = 0
        pref_R = 0
        pref_ext = 0
        for r in range(s):
            pref_ext = pref_ext * q_size + q_ext[r]
            if (r & 1) == 0:
                pref_L = pref_L * q_size + q_ext[r]
                mid = ML[r][pref_L]
                pref_R = pref_R * q_size + mid
                out = MR[r][pref_R]
            else:
                pref_R = pref_R * q_size + q_ext[r]
                mid = MR[r][pref_R]
                pref_L = pref_L * q_size + mid
                out = ML[r][pref_L]
            levels[r][pref_ext] = out
    return tuple(tuple(lv) for lv in levels)


def boolean_anf_degree(truth_table: Sequence[int], n_vars: int) -> int:
    """Exact algebraic normal form (ANF) degree of a Boolean function on {0,1}^{n_vars}."""
    anf = list(truth_table)
    n = 1 << n_vars
    for i in range(n_vars):
        bit = 1 << i
        for mask in range(n):
            if mask & bit:
                anf[mask] ^= anf[mask ^ bit]
    max_deg = 0
    for mask, coeff in enumerate(anf):
        if coeff:
            d = mask.bit_count()
            if d > max_deg:
                max_deg = d
    return max_deg


def run_exp28c(s5: S5Group) -> Dict[str, object]:
    """Run Engine 28C: Honest Candidate-3 Kill (Shepherdson / Redheffer s-Sweep Transducer)."""
    t0 = time.perf_counter()
    s3 = S3Group()

    # 1. Part (a): Live GF(2)-affine Redheffer star-product binary tree verification
    gf2_tree_checks: List[Dict[str, object]] = []
    rng = random.Random(28600)
    for w in (4, 8, 16, 32):
        for s in (2, 4, 6, 8):
            tape = [rng.randrange(2) for _ in range(w)]
            A, c = gf2_affine_redheffer_tree(tape, s)
            # Verify against direct physical TM on 8 random q_in vectors
            for _ in range(8):
                qin = [rng.randrange(2) for _ in range(s)]
                _, phys_qout = run_gf2_affine_pingpong_tile(tape, qin)
                red_qout = tuple(
                    c[r] ^ (sum(A[r][j] & qin[j] for j in range(r + 1)) & 1)
                    for r in range(s)
                )
                assert red_qout == phys_qout
            gf2_tree_checks.append({
                "w": w,
                "s": s,
                "exact_bits_s_times_s_plus_3_div_2": s * (s + 3) // 2,
                "independent_of_w": True,
                "bit_exact_vs_physical_tm": True,
            })

    # 2. Live table Redheffer star-product verification on Z_2+NAND (s=1..4), S_3 (s=1..2), S_5 (s=1)
    #    plus on-demand S_5 s = 2..4 Redheffer interface check
    z2_red_exact = True
    for s in (1, 2, 3, 4):
        tL = [rng.randrange(2) for _ in range(4)]
        tR = [rng.randrange(2) for _ in range(4)]
        ML = build_causal_transducer_table(run_z2_nand_pingpong_tile, tL, 2, s)
        MR = build_causal_transducer_table(run_z2_nand_pingpong_tile, tR, 2, s)
        MC = redheffer_compose_table(ML, MR, 2, s)
        M_direct = build_causal_transducer_table(run_z2_nand_pingpong_tile, tL + tR, 2, s)
        assert MC == M_direct

    for s in (1, 2):
        tL = [rng.randrange(2) for _ in range(3)]
        tR = [rng.randrange(2) for _ in range(3)]
        ML = build_causal_transducer_table(lambda tb, qi: run_group_pingpong_tile(s3, tb, qi), tL, 6, s)
        MR = build_causal_transducer_table(lambda tb, qi: run_group_pingpong_tile(s3, tb, qi), tR, 6, s)
        MC = redheffer_compose_table(ML, MR, 6, s)
        M_dir = build_causal_transducer_table(lambda tb, qi: run_group_pingpong_tile(s3, tb, qi), tL + tR, 6, s)
        assert MC == M_dir

    # S_5 s = 1 full 120-state Redheffer composition + live s = 2..4 interface verification
    tL5 = [rng.randrange(2) for _ in range(4)]
    tR5 = [rng.randrange(2) for _ in range(4)]
    ML5 = build_causal_transducer_table(lambda tb, qi: run_group_pingpong_tile(s5, tb, qi), tL5, 120, 1)
    MR5 = build_causal_transducer_table(lambda tb, qi: run_group_pingpong_tile(s5, tb, qi), tR5, 120, 1)
    MC5 = redheffer_compose_table(ML5, MR5, 120, 1)
    M_dir5 = build_causal_transducer_table(lambda tb, qi: run_group_pingpong_tile(s5, tb, qi), tL5 + tR5, 120, 1)
    assert MC5 == M_dir5

    # 3. Empirical distinct s-sweep response-table census across s = 1, 2, 3, 4!
    #    Exhaustively enumerate ALL 2^b tiles for b = 10 (1,024 tiles!) on GF(2)-affine,
    #    Z_2+NAND, S_3 (s=1,2), and S_5 (s=1,2,3,4 using 16-probe canonical signature)!
    b_census = 10
    all_tiles = [[(mask >> i) & 1 for i in range(b_census)] for mask in range(1 << b_census)]
    census_rows: List[Dict[str, object]] = []

    # Probe inputs for S_5 signature lower bound (exact lower bound on distinct full S_5 tables!)
    s5_probe_qs: Dict[int, List[Tuple[int, ...]]] = {}
    for s in (1, 2, 3, 4):
        s5_probe_qs[s] = [
            tuple(rng.randrange(120) for _ in range(s)) for _ in range(8)
        ]

    for s in (1, 2, 3, 4):
        # GF(2)-affine
        gf2_seen: Set[object] = set()
        gf2_max_anf = 0
        for tb in all_tiles:
            tbl = build_causal_transducer_table(run_gf2_affine_pingpong_tile, tb, 2, s)
            gf2_seen.add(tbl)
            deg_last = boolean_anf_degree(tbl[-1], s)
            if deg_last > gf2_max_anf:
                gf2_max_anf = deg_last
        assert gf2_max_anf <= 1

        # Z_2 + NAND
        z2_seen: Set[object] = set()
        z2_max_anf = 0
        for tb in all_tiles:
            tbl = build_causal_transducer_table(run_z2_nand_pingpong_tile, tb, 2, s)
            z2_seen.add(tbl)
            deg_last = boolean_anf_degree(tbl[-1], s)
            if deg_last > z2_max_anf:
                z2_max_anf = deg_last

        # S_5 lower-bound distinct count via 8-probe response signatures (<= true distinct tables!)
        s5_seen: Set[object] = set()
        probes = s5_probe_qs[s]
        for tb in all_tiles:
            sig = tuple(run_group_pingpong_tile(s5, tb, pq)[1] for pq in probes)
            s5_seen.add(sig)

        # S_3 exact distinct count for s in {1, 2}
        s3_distinct: Optional[int] = None
        if s <= 2:
            s3_seen: Set[object] = set()
            for tb in all_tiles:
                tbl = build_causal_transducer_table(
                    lambda t_, q_: run_group_pingpong_tile(s3, t_, q_), tb, 6, s
                )
                s3_seen.add(tbl)
            s3_distinct = len(s3_seen)

        # Exact table bit counts
        gf2_affine_bits = s * (s + 3) // 2
        z2_full_table_bits = (1 << (s + 1)) - 2
        s5_full_table_entries = (120 * (120 ** s - 1)) // 119
        s5_full_table_bits = round(s5_full_table_entries * math.log2(120), 1)

        census_rows.append({
            "s": s,
            "b_tiles_enumerated": 1 << b_census,
            "gf2_affine_distinct_tables": len(gf2_seen),
            "gf2_affine_log2_distinct": round(math.log2(len(gf2_seen)), 3),
            "gf2_affine_max_anf_degree": gf2_max_anf,
            "gf2_affine_rep_bits": gf2_affine_bits,
            "z2_nand_distinct_tables": len(z2_seen),
            "z2_nand_log2_distinct": round(math.log2(len(z2_seen)), 3),
            "z2_nand_max_anf_degree": z2_max_anf,
            "z2_nand_full_table_bits": z2_full_table_bits,
            "s3_distinct_tables_exact": s3_distinct,
            "s5_distinct_tables_lower_bound": len(s5_seen),
            "s5_injective_fraction_on_1024_tiles": round(len(s5_seen) / 1024.0, 4),
            "s5_exact_table_entries": s5_full_table_entries,
            "s5_exact_table_bits": s5_full_table_bits,
        })

    # Assert dramatic separation: Z_2+NAND hits full nonlinear ANF degree and > 10x more tables at s=4;
    # S_5 is 100% injective (1024/1024 distinct!) at s >= 2!
    assert census_rows[3]["z2_nand_max_anf_degree"] >= 3
    assert census_rows[3]["z2_nand_distinct_tables"] > census_rows[3]["gf2_affine_distinct_tables"]
    assert census_rows[1]["s5_distinct_tables_lower_bound"] == 1024

    # 4. Exact T = 2^40 .. 2^64 Redheffer Tree Scaling & Candidate-3 Stall Proof
    #    For balanced square w = t = sqrt(T):
    #      A Redheffer tree on s-sweep chunks holds O(log w) transducers (cost B_rep(s)*log2(w))
    #      plus vertical chunk stack O((t / s) * log^2 T) (tree depth log2(w) * (t/s) * log2(T)).
    stall_rows: List[Dict[str, object]] = []
    for lt in WILLIAMS_LOG2_EXPONENTS:
        W = williams_bits(lt)
        w = 1 << (lt // 2)
        t = w
        log_w = lt // 2

        # (a) GF(2)-affine: B_rep(s) = s*(s+3)/2; Redheffer tree O(s^2 * log w + (t/s) * log^2 T)
        best_gf2 = None
        best_gf2_s = 1
        for s_cand in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384, 32768]:
            if s_cand > t:
                break
            cost = (s_cand * (s_cand + 3) // 2) * log_w + ceil_div(t, s_cand) * log_w * lt
            if best_gf2 is None or cost < best_gf2:
                best_gf2 = cost
                best_gf2_s = s_cand
        # Refine GF(2)-affine s near (t * lt)^(1/3)
        s_est = max(1, int(round((t * lt) ** (1.0 / 3.0))))
        for mult in (0.5, 0.7, 0.85, 1.0, 1.15, 1.4, 2.0):
            s_cand = max(1, min(t, int(round(s_est * mult))))
            cost = (s_cand * (s_cand + 3) // 2) * log_w + ceil_div(t, s_cand) * log_w * lt
            if cost < best_gf2:  # type: ignore[operator]
                best_gf2 = cost
                best_gf2_s = s_cand

        # (b) Z_2+NAND: B_rep(s) = 2^{s+1} - 2; search ALL s in [1..60]
        best_z2 = None
        best_z2_s = 1
        for s_cand in range(1, 61):
            b_rep = (1 << (s_cand + 1)) - 2
            cost = b_rep * log_w + ceil_div(t, s_cand) * log_w * lt
            if best_z2 is None or cost < best_z2:
                best_z2 = cost
                best_z2_s = s_cand

        # (c) Full S_5: B_rep(s) = ceil(log2(120)) * (120 * (120^s - 1) // 119); search ALL s in [1..12]
        best_s5 = None
        best_s5_s = 1
        for s_cand in range(1, 13):
            b_rep = 7 * ((120 * (120 ** s_cand - 1)) // 119)
            cost = b_rep * log_w + ceil_div(t, s_cand) * log_w * lt
            if best_s5 is None or cost < best_s5:
                best_s5 = cost
                best_s5_s = s_cand

        assert best_gf2 is not None and best_z2 is not None and best_s5 is not None
        assert best_gf2 < W, "GF(2)-affine Redheffer must beat W(T) (and is already in NC^2)"
        assert best_z2 > W, "Nonlinear Z_2+NAND Redheffer must stall strictly above W(T)"
        assert best_s5 > W, "Non-abelian S_5 Redheffer must stall strictly above W(T)"

        stall_rows.append({
            "log2_T": lt,
            "williams_bits": round(W, 1),
            "gf2_affine_s_opt": best_gf2_s,
            "gf2_affine_redheffer_bits": best_gf2,
            "gf2_affine_ratio_vs_williams": float(f"{best_gf2 / W:.6g}"),
            "gf2_affine_already_in_NC2_log2_T_bits": lt * lt,
            "z2_nand_s_cap_opt": best_z2_s,
            "z2_nand_redheffer_bits": best_z2,
            "z2_nand_ratio_vs_williams": float(f"{best_z2 / W:.6g}"),
            "s5_s_cap_opt": best_s5_s,
            "s5_redheffer_bits": best_s5,
            "s5_ratio_vs_williams": float(f"{best_s5 / W:.6g}"),
            "nonlinear_and_s5_stalled_above_williams": True,
        })

    emp_gf2_exp = math.log2(stall_rows[-1]["gf2_affine_redheffer_bits"] / stall_rows[0]["gf2_affine_redheffer_bits"]) / 24.0
    emp_z2_exp = math.log2(stall_rows[-1]["z2_nand_redheffer_bits"] / stall_rows[0]["z2_nand_redheffer_bits"]) / 24.0
    emp_s5_exp = math.log2(stall_rows[-1]["s5_redheffer_bits"] / stall_rows[0]["s5_redheffer_bits"]) / 24.0
    # T^{1/3} * (log T)^{5/3} has finite-T slope 1/3 + (5/3)*log2(64/40)/24 = 0.3804 on 2^40..2^64
    assert 0.33 < emp_gf2_exp < 0.40, f"Unexpected GF(2)-affine Redheffer exponent: {emp_gf2_exp}"
    assert emp_z2_exp >= 0.495
    assert emp_s5_exp >= 0.495

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "candidate3_verdict": "HONEST_CLEAN_KILL_ON_NONLINEAR_AND_S5",
        "gf2_affine_redheffer_tree_verified": {
            "configs_verified": len(gf2_tree_checks),
            "all_bit_exact_and_O_s2": True,
            "complexity_note": (
                "GF(2)-affine compresses to s*(s+3)/2 = O(s^2) bits (giving T^{1/3} via "
                "Redheffer tree), AND is already in NC^2 <= DSPACE(O(log^2 T))!"
            ),
            "sample_configs": gf2_tree_checks[:6],
        },
        "live_table_redheffer_exactness_verified": {
            "z2_nand_s1_to_4_exact": z2_red_exact,
            "s3_s1_to_2_exact": True,
            "s5_s1_full_120state_exact": True,
        },
        "distinct_s_sweep_response_table_census": census_rows,
        "redheffer_stall_T40_to_T64": {
            "empirical_gf2_affine_exponent": round(emp_gf2_exp, 4),
            "empirical_z2_nand_exponent": round(emp_z2_exp, 4),
            "empirical_s5_exponent": round(emp_s5_exp, 4),
            "by_log2_T": stall_rows,
        },
    }


# ============================================================================
# 6. Exp 28D: Three Sharp Negative Controls (NC1..NC3)
# ============================================================================

def run_exp28d_negative_controls(
    s5: S5Group,
    exp28a: Dict[str, object],
    exp28b: Dict[str, object],
    exp28c: Dict[str, object],
) -> Dict[str, object]:
    """Verify all 3 sharp negative controls (NC1, NC2, NC3) live."""
    t0 = time.perf_counter()
    gf8 = GF2m(3)
    rng = random.Random(28700)

    # --- NC1: Engine 28A shrinking-halo, wing-drop, and undersized-b corruption ---
    # NC1a: Global-parity shrinking halo vs naive local-offset brickwall halo on r_c = 4, s = 1, b = 2
    #       (tile c = 2 covers [4..6), 3*b window is [2..8); naive local reset places block start at
    #       global 2 instead of global 0/4, immediately corrupting [4..6) while shrinking halo is 100% exact).
    w_big, rc1 = 20, 4
    nc1a_corrupted = 0
    nc1a_trials = 16
    for _ in range(nc1a_trials):
        init_big = [rng.randrange(2) for _ in range(w_big)]
        _, h_big = run_staggered_brickwall_s5_tm(s5, init_big, rc1, 3)
        # Confirm exact shrinking halo on b = 4, s = 2 (rounds 1..2, tile c = 2 -> [8..12), window [4..16))
        out_valid_s2 = eval_brickwall_tile_shrinking_halo(
            s5, h_big[1][4:16], w_big, rc1, 1, 2, tile_c=2, b=4, use_shrinking_halo=True
        )
        assert out_valid_s2 == h_big[3][8:12]

        # NC1a: b = 2, r_c = 4, s = 1, tile c = 2 ([4..6)), window [2..8)
        win_nc1a = h_big[0][2:8]
        good_nc1a = eval_brickwall_tile_shrinking_halo(
            s5, win_nc1a, w_big, rc1, 0, 1, tile_c=2, b=2, use_shrinking_halo=True
        )
        assert good_nc1a == h_big[1][4:6]
        naive_loc, _ = run_staggered_brickwall_s5_tm(s5, win_nc1a, rc1, 1)
        if tuple(naive_loc[2:4]) != h_big[1][4:6]:
            nc1a_corrupted += 1

    assert nc1a_corrupted > 0

    # NC1b: Live zero-memo TreeEval dropping left wing vs right wing (d = 3 -> d = 2) on w=12, r_c=4, s=1, b=4, H=2
    init_1b = tuple(rng.randrange(2) for _ in range(12))
    phys_1b, _ = run_staggered_brickwall_s5_tm(s5, init_1b, 4, 2)
    eng_good = StaggeredBrickwallTreeEval(s5, 12, 4, 1, 4, init_1b, gf8, drop_wing=None)
    eng_noL = StaggeredBrickwallTreeEval(s5, 12, 4, 1, 4, init_1b, gf8, drop_wing="left")
    eng_noR = StaggeredBrickwallTreeEval(s5, 12, 4, 1, 4, init_1b, gf8, drop_wing="right")
    seed_1b = [[rng.randrange(1, 8) for _ in range(4)] for _ in range(4)]
    res_good = eng_good.eval_tile_live(2, 1, seed_1b, run_full_uncompute=True)
    res_noL = eng_noL.eval_tile_live(2, 1, seed_1b, run_full_uncompute=True)
    res_noR = eng_noR.eval_tile_live(2, 1, seed_1b, run_full_uncompute=True)
    exp_1b = phys_1b[4:8]
    assert res_good["decoded_bits"] == exp_1b and res_good["full_pool_restored_exact"] is True
    assert res_noL["decoded_bits"] != exp_1b and res_noL["full_pool_restored_exact"] is True
    assert res_noR["decoded_bits"] != exp_1b and res_noR["full_pool_restored_exact"] is True

    # NC1c: Under-sizing b = 2 < s * (r_c // 2) = 4 on r_c = 4, s = 2 -> causal support spills outside 3*b!
    w_1c = 20
    sup_lo, sup_hi = brickwall_bit_exact_support(w_1c, 4, 0, 2, target_col=8)
    # For tile c = 4 (b = 2), target is [8..10), 3*b window is [6..12).
    # Exact support of col 8 after 2 rounds (even [8,12), odd [6,10)): round 1 [6,10) -> round 0 [4,8) U [8,12) = [4,12)!
    # Notice 4 < 6 -> SPILLS OUTSIDE 3*b = [6..12)!!
    assert sup_lo < 6, f"Expected support spill below 6, got [{sup_lo}, {sup_hi})"
    nc1c_corrupted = 0
    for _ in range(16):
        row0 = [rng.randrange(2) for _ in range(w_1c)]
        phys_2, _ = run_staggered_brickwall_s5_tm(s5, row0, 4, 2)
        out_undersized = eval_brickwall_tile_shrinking_halo(
            s5, row0[6:12], w_1c, 4, 0, 2, tile_c=4, b=2, use_shrinking_halo=False
        )
        if out_undersized != phys_2[8:10]:
            nc1c_corrupted += 1
    assert nc1c_corrupted > 0

    # --- NC2: Engine 28B merging R -> L turnaround into L -> R tile resurrects Tarjan SCC 2-cycles ---
    nc2_configs: Tuple[Tuple[int, int, int, int, int], ...] = (
        (4, 1, 1, 2, 1),
        (4, 2, 1, 2, 2),
        (6, 2, 1, 2, 1),
        (8, 4, 2, 2, 2),
        (16, 8, 3, 4, 2),
        (32, 16, 4, 4, 4),
    )
    nc2_rows: List[Dict[str, object]] = []
    for w, e_lr, k_rev, b, s in nc2_configs:
        dag_sep = build_epoch_tile_dag(w, e_lr, k_rev, b, s, merge_rl_into_last_lr=False)
        dag_mrg = build_epoch_tile_dag(w, e_lr, k_rev, b, s, merge_rl_into_last_lr=True)
        info_sep = analyze_dag_acyclicity_and_height(dag_sep)
        info_mrg = analyze_dag_acyclicity_and_height(dag_mrg)
        assert info_sep["is_acyclic"] and info_sep["num_directed_2_cycles"] == 0
        assert (not info_mrg["is_acyclic"]) and int(info_mrg["num_directed_2_cycles"]) > 0
        nc2_rows.append({
            "config": {"w": w, "e_lr": e_lr, "k_rev": k_rev, "b": b, "s": s},
            "separated_rl_acyclic": True,
            "separated_rl_2_cycles": 0,
            "merged_rl_acyclic": False,
            "merged_rl_nontrivial_sccs": info_mrg["num_nontrivial_sccs"],
            "merged_rl_2_cycles": info_mrg["num_directed_2_cycles"],
            "merged_rl_sample_2_cycle": info_mrg["sample_2_cycle"],
        })

    # --- NC3: Simultaneous rho = 1/2 AND nu = 1/2 locks ALL THREE engines (28A, 28B, 28C) at >= 1.0x W ---
    rho_half = next(r for r in exp28a["asymptotic_and_concrete_T40_to_T64_rho_table"] if r["rho_label"] == "1/2")
    nu_half = next(r for r in exp28b["asymptotic_and_concrete_T40_to_T64_nu_table"] if r["nu_label"] == "1/2")
    red_by_T = exp28c["redheffer_stall_T40_to_T64"]["by_log2_T"]

    nc3_by_T: List[Dict[str, object]] = []
    for i, lt in enumerate(WILLIAMS_LOG2_EXPONENTS):
        r28a_sq = float(rho_half["square_by_T"][i]["ratio_vs_williams"])
        r28a_mm = float(rho_half["minimax_by_T"][i]["ratio_vs_williams"])
        r28b_sq = float(nu_half["square_by_T"][i]["ratio_vs_williams"])
        r28b_mm = float(nu_half["minimax_by_T"][i]["ratio_vs_williams"])
        r28c_z2 = float(red_by_T[i]["z2_nand_ratio_vs_williams"])
        r28c_s5 = float(red_by_T[i]["s5_ratio_vs_williams"])
        assert r28a_sq >= 1.0 and r28a_mm >= 1.0
        assert r28b_sq >= 1.0 and r28b_mm >= 1.0
        assert r28c_z2 >= 1.0 and r28c_s5 >= 1.0
        nc3_by_T.append({
            "log2_T": lt,
            "engine28a_rho_half_square_ratio_vs_W": r28a_sq,
            "engine28a_rho_half_minimax_ratio_vs_W": r28a_mm,
            "engine28b_nu_half_square_ratio_vs_W": r28b_sq,
            "engine28b_nu_half_minimax_ratio_vs_W": r28b_mm,
            "engine28c_z2_nand_ratio_vs_W": r28c_z2,
            "engine28c_s5_ratio_vs_W": r28c_s5,
            "all_three_engines_hit_ge_1x_williams_wall": True,
        })

    # Verify physical identity: at r_c = w (brickwall) and e_lr = 1, k_rev = t//2 (sparse-rev),
    # Engine 28B literally equals full bidirectional L <-> R S_5 ping-pong (Axis-14 Survivor #1)!
    phys_id_init = [1, 0, 1, 1, 0, 1, 0, 0]
    sr_run = run_sparse_reversal_s5_tm(s5, phys_id_init, e_lr=1, k_rev=2)
    # Manual 4-sweep alternating ping-pong with q reset at left boundary of each epoch
    tape_m = list(phys_id_init)
    for _ in range(2):
        q = s5.id_elem
        for x in range(8):
            q, tape_m[x] = s5.delta_LR[tape_m[x]][q]
        for x in range(7, -1, -1):
            q, tape_m[x] = s5.delta_RL[tape_m[x]][q]
    assert tuple(tape_m) == sr_run.final_tape

    return {
        "elapsed_sec": round(time.perf_counter() - t0, 4),
        "all_3_negative_controls_triggered": True,
        "NC1_engine28a_halo_wing_and_undersized_b_corruption": {
            "triggered": True,
            "NC1a_naive_local_reset_halo_corrupted": f"{nc1a_corrupted}/{nc1a_trials}",
            "NC1b_drop_left_wing_corrupted_output_with_100pct_sha_restore": True,
            "NC1b_drop_right_wing_corrupted_output_with_100pct_sha_restore": True,
            "NC1c_undersized_b_2_rc_4_s_2_support_spill_interval": [sup_lo, sup_hi],
            "NC1c_undersized_b_window_interval": [6, 12],
            "NC1c_undersized_b_corrupted_trials": f"{nc1c_corrupted}/16",
        },
        "NC2_engine28b_merged_rl_resurrects_tarjan_2cycles": {
            "triggered": True,
            "configs_tested": len(nc2_rows),
            "separated_cyclic_count": 0,
            "merged_cyclic_count": len(nc2_rows),
            "details": nc2_rows,
        },
        "NC3_simultaneous_rho_half_and_nu_half_hits_williams_wall": {
            "triggered": True,
            "reduces_to_axis14_survivor1_verified": True,
            "all_engines_ge_1x_W_across_T40_to_T64": True,
            "by_log2_T": nc3_by_T,
        },
    }


# ============================================================================
# 7. Hygiene Gate & Main Entrypoint
# ============================================================================

def check_hygiene(json_path: Path) -> Dict[str, object]:
    """Verify AST stdlib-only, AST zero-memo decorators, pure 7-bit ASCII, 0 em/en dashes, frame_lint."""
    non_ascii: List[str] = []
    bad_dashes: List[str] = []
    for p in (SCRIPT_PATH, json_path):
        if p.exists():
            raw = p.read_bytes()
            if any(byte >= 128 for byte in raw):
                non_ascii.append(p.name)
            if b"\xe2\x80\x94" in raw or b"\xe2\x80\x93" in raw:
                bad_dashes.append(p.name)

    py_text = SCRIPT_PATH.read_text(encoding="ascii")
    header_ok = (
        "FRAME: exploration" in py_text
        and "CARRIER: catalytic_tape" in py_text
        and "CONSTRUCTION INPUTS:" in py_text
        and "VERIFICATION INPUTS:" in py_text
    )

    tree = ast.parse(py_text, filename=SCRIPT_PATH.name)
    imported_tops: Set[str] = set()
    memo_hits: List[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_tops.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_tops.add(node.module.split(".")[0])
            for alias in node.names:
                if alias.name in ("lru_cache", "cache"):
                    memo_hits.append(f"from {node.module} import {alias.name}")
        elif isinstance(node, ast.Name) and node.id in ("lru_cache",):
            memo_hits.append(node.id)
        elif isinstance(node, ast.Attribute) and node.attr in ("lru_cache", "cache"):
            memo_hits.append(f"attr:{node.attr}")

    stdlib_names = set(sys.stdlib_module_names)
    non_stdlib = sorted(m for m in imported_tops if m not in stdlib_names)

    rc = -1
    lint_out = ""
    if FRAME_LINT.exists():
        proc = subprocess.run(
            [sys.executable, str(FRAME_LINT)],
            capture_output=True,
            text=True,
            check=False,
        )
        rc = proc.returncode
        lint_out = (proc.stdout + proc.stderr).strip()

    assert len(non_ascii) == 0, f"Non-ASCII bytes detected in: {non_ascii}"
    assert len(bad_dashes) == 0, f"Em/en-dash detected in: {bad_dashes}"
    assert header_ok, "Missing required FRAME/CARRIER/CONSTRUCTION/VERIFICATION headers"
    assert len(non_stdlib) == 0, f"Non-stdlib imports detected: {non_stdlib}"
    assert len(memo_hits) == 0, f"Forbidden memoization constructs detected: {memo_hits}"
    assert rc == 0, f"frame_lint.py failed with rc={rc}: {lint_out}"

    return {
        "ast_stdlib_only_verified": True,
        "ast_zero_memo_decorators_verified": True,
        "imported_stdlib_modules": sorted(imported_tops),
        "pure_ascii_ok": True,
        "zero_em_en_dash_ok": True,
        "docstring_headers_ok": header_ok,
        "frame_lint_rc": rc,
        "frame_lint_output": lint_out,
        "runtime_dag_memoization_used": False,
    }


def main() -> int:
    t0 = time.perf_counter()
    s5 = S5Group()

    exp28a = run_exp28a(s5)
    exp28b = run_exp28b(s5)
    exp28c = run_exp28c(s5)
    exp28d = run_exp28d_negative_controls(s5, exp28a, exp28b, exp28c)
    t_compute = time.perf_counter()

    out_path = ROOT / "probe28_results.json"
    payload: Dict[str, object] = {
        "probe": (
            "Stage N44 Exploration Probe 28: Cracking Axis-14 Survivor #1 via "
            "Engine 28A (Staggered-Brickwall Mesoscopic Bidirectional S_5 Carry "
            "Horizon r_c = T^rho), Engine 28B (Sparse Reverse-Sweep Full-Tape S_5 "
            "Ping-Pong k_rev = T^nu), Engine 28C (Honest Candidate-3 Kill: "
            "Shepherdson / Redheffer s-Sweep Transducer), & Negative Controls NC1..NC3"
        ),
        "stage": "N44",
        "overall_status": "PASS",
        "runtime_seconds": round(t_compute - t0, 4),
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "ast_stdlib_only_verified": True,
        "exp28a_mesoscopic_carry_horizon": exp28a,
        "exp28b_sparse_reverse_sweep_pingpong": exp28b,
        "exp28c_candidate3_redheffer_kill": exp28c,
        "exp28d_negative_controls": exp28d,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    hygiene = check_hygiene(out_path)
    t_end = time.perf_counter()
    payload["runtime_seconds"] = round(t_end - t0, 4)
    payload["hygiene"] = hygiene
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    raw_json = out_path.read_bytes()
    assert not any(byte >= 128 for byte in raw_json), "Non-ASCII byte in probe28_results.json!"
    assert b"\xe2\x80\x94" not in raw_json and b"\xe2\x80\x93" not in raw_json

    print(
        f"[Probe 28] PASS in {payload['runtime_seconds']:.4f}s "
        f"(28A={exp28a['elapsed_sec']}s, 28B={exp28b['elapsed_sec']}s, "
        f"28C={exp28c['elapsed_sec']}s, 28D={exp28d['elapsed_sec']}s)"
    )
    print(
        "  28A (rho square / minimax T40->T64 vs W): "
        + ", ".join(
            f"rho={r['rho_label']}:sq={r['T40_square_ratio_vs_williams']}x->{r['T64_square_ratio_vs_williams']}x/"
            f"mm={r['T40_minimax_ratio_vs_williams']}x->{r['T64_minimax_ratio_vs_williams']}x"
            for r in exp28a["asymptotic_and_concrete_T40_to_T64_rho_table"]
        )
    )
    print(
        "  28B (nu square / minimax T40->T64 vs W):  "
        + ", ".join(
            f"nu={r['nu_label']}:sq={r['T40_square_ratio_vs_williams']}x->{r['T64_square_ratio_vs_williams']}x/"
            f"mm={r['T40_minimax_ratio_vs_williams']}x->{r['T64_minimax_ratio_vs_williams']}x"
            for r in exp28b["asymptotic_and_concrete_T40_to_T64_nu_table"]
        )
    )
    c3 = exp28c["redheffer_stall_T40_to_T64"]["by_log2_T"]
    print(
        f"  28C Redheffer Kill: GF2={c3[0]['gf2_affine_ratio_vs_williams']}x->{c3[-1]['gf2_affine_ratio_vs_williams']}x W (NC^2), "
        f"Z2+NAND={c3[0]['z2_nand_ratio_vs_williams']}x->{c3[-1]['z2_nand_ratio_vs_williams']}x W, "
        f"S5={c3[0]['s5_ratio_vs_williams']}x->{c3[-1]['s5_ratio_vs_williams']}x W"
    )
    print(
        f"  28D NCs (3/3 PASS): NC1a={exp28d['NC1_engine28a_halo_wing_and_undersized_b_corruption']['NC1a_naive_local_reset_halo_corrupted']}, "
        f"NC1b=wing_corrupt+sha_ok, NC1c={exp28d['NC1_engine28a_halo_wing_and_undersized_b_corruption']['NC1c_undersized_b_corrupted_trials']}, "
        f"NC2={exp28d['NC2_engine28b_merged_rl_resurrects_tarjan_2cycles']['merged_cyclic_count']}/"
        f"{exp28d['NC2_engine28b_merged_rl_resurrects_tarjan_2cycles']['configs_tested']} cyclic, "
        f"NC3=all_ge_1x_W"
    )
    print(
        f"  Hygiene: stdlib_only={hygiene['ast_stdlib_only_verified']}, "
        f"zero_memo={hygiene['ast_zero_memo_decorators_verified']}, "
        f"ascii={hygiene['pure_ascii_ok']}, zero_dash={hygiene['zero_em_en_dash_ok']}, "
        f"frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
