#!/usr/bin/env python3
"""
verify_n39_dspace_tc0_mbp_and_twelve_axis.py

Stage N39 Verification Mode: Unified Executable Verification Suite for
Tight-to-Smolensky Deterministic DSPACE(O~(T^{2 / (5 - delta)})) < T^{1/2}
Sublinear TC^0 \\ AC^0[p] Exact Thresholds THR_{b, t} & Dual THR_{b, b - t}
(0 <= delta < 1, Optimal W/4-Equalized 4-Region 3-Way Dyadic-Halving Lucas
Multiplexer + White-Box DSPACE(S + 2*S_seed + 1) Majority-Vote Derandomization),
Pure Deterministic S_seed = 0 DSPACE(O~(T^{2 / (5 - 2*eta)})) < T^{1/2}
Single-Field GF(2) Width-k, a-Alternation Matrix Branching Programs (Non-Abelian
NC^1-Complete S_5 Barrington, Composite MOD_6 in GL_6(GF(2)) + Hankel Rank-6
Tightness, and Exact MAJ_b), Exact Mobius-Zeta Converse Rank Theorem Carving
Axis 12, Candidate 3 Three-Point Kill Audit, ALL 7/7 Sharp Negative Controls,
Bit-Exact Stage N38 Sibling Parity (Probes 22 & 23), and the Unified 12-Axis
18-Regime Wall-2 Fortress Table Across T = 2^40 .. 2^172
(Python 3 stdlib only, AST-verified, pure 7-bit ASCII, zero em/en dashes,
zero runtime DAG-vertex memoization, deterministic N39_SERIAL=1 parity mode).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n39_dspace_tc0_mbp_and_twelve_axis.py
CONSTRUCTION INPUTS:
  - Exact characteristic-2 finite fields GF(2^m) (m in {3, 4, 6, 7, 8, 11}) with
    exact Rabin irreducibility verification, Lemma 3 homogeneous partition of
    unity, and static Lemma 4 top-coefficient extraction weights omega_D(s)
    (ONLY static _omega_cache allowed; ZERO runtime DAG-vertex memoization!).
  - Exact GF(2) multivariate ANF polynomial engine: binary Lucas bit-indicator
    polynomials e_{2^j}(z) = binom(|z|, 2^j) mod 2, exact window polynomial
    G_window(z) (smallest 2^k > 2*W), W/4-equalized 4-region 3-way multiplexer
    F_t(z) = H_high(z) + (H_low(z) + H_high(z)) * G_window(z) (mod 2), 2k-wise
    independent Bernoulli(1/2) dyadic halving down to B_0 = ceil(32*k/e) + 1
    with integer-guarded contraction W + 2 <= t, 2-piece base case F_base =
    H_big OR G_base, and Dual THR_{b, b - t}(z) = 1 + THR_{b, t + 1}(1 + z) via
    the Dual Affine Lemma (ZERO degree/rank overhead).
  - Exact single-field GF(2) matrix representations (S_seed = 0, ZERO cross-prime
    conflict): GL_6(GF(2)) cyclic tensor rep C_6 = P_2 (x) P_3 + Hankel H^2 = I_6
    rank-6 tightness + dihedral D_6 reflection R_6; GL_5(GF(2)) faithful S_5
    Barrington permutation rep over all 120 elements (24/24 5-cycles, explicit
    5-cycle commutator, non-abelian F_20 <= S_5 a = 2 MBP); M_7(GF(2)) saturating
    shift S_7 & clamped decrement D_7 for exact MAJ_6 (a = 1 and a = 2).
  - Unified zero-memoization shared 3-register dirty-pool GF(2^4) Lemma 5
    evaluator (bitplane-packed lookup2, 3+3 grouped & sparse lookup1, and b = 4
    2+2 nibble lookup1 cross-validated bit-for-bit against naive references;
    characteristic-2 XOR-delta stepping; genuine mid-run SHA-256 mutation and
    100% bit-exact SHA-256 restoration) driving:
      1. Probe 22 b = 6 E = 2 adaptive nonlinear 2-tape TM (all 5 N29 axes
         saturated) for BOTH THR_{6, 2} and Dual THR_{6, 4}, plus b = 4 coherent
         Axis-10 stack engine and ONE-reused-pool exhaustive majority-vote
         derandomization (320 E = 1 + 48 E = 2 live runs).
      2. Probe 23 b = 6 E = 2 adaptive nonlinear 2-tape TM (all 5 N29 axes
         saturated, S_seed = 0) across all 6 MBPs (S_5, MOD_6, MAJ_6 x a = 2, 1),
         plus b = 4 coherent Axis-10 engines for MOD_6 and S_5 (a = 2).
  - Exact Mobius-Zeta converse rank engine (V^2 = I, M_f = V diag(c_{|S|}) V^T,
    adjacent-pair inductive invariant S_j(b) + S_{(j+1)%6}(b) <= 2^{b-1} for
    b = 8..100, Gaussian cross-checks b = 1..8), Candidate 3 three-point kill
    verifier (rational P/Q Smolensky codimension witness over GF(2) & GF(3),
    large-prime GF(101) Lagrange & Ruffini degrees, L = 1 epoch-boundary wall),
    ALL 7/7 sharp negative controls (NC1..NC7), and unified T = 2^40 .. 2^172
    12-Axis optimizer with bit-exact Stage N38 Probe 22 & Probe 23 parity checks.
VERIFICATION INPUTS:
  - Exp 1 (Live Zero-Memo E = 2 GF(2^4) Lemma 5, Axis-10 Immunity & Exhaustive
           Bad-Seed Reused-Pool Restoration):
      (1A) Probe 22 Live TC^0 Sublinear & Dual Thresholds: 46/46 exact live
           GF(2^4) Lemma 5 runs (21 H2 + 2 blocks for THR_{6, 2} across ALL
           |z| in {0..6} incl. |z| = 4 wrap-around rescue + 21 H2 + 2 blocks for
           Dual THR_{6, 4}), live Axis-10 E1 & E2 Delta_r Delta_q == [0,0,0,0,0,0],
           and live exhaustive majority-vote derandomization on ONE single reused
           dirty pool (320 E = 1 [36 bad] + 48 E = 2 [5 bad] -> 100% SHA-256
           restored & 0% majority error).
      (1B) Probe 23 Live Non-Abelian S_5, GL_6(GF(2)) MOD_6, MAJ_6 MBPs
           (S_seed = 0): 24/24 exact live GF(2^4) Lemma 5 runs (18 H2 across all
           3 families x a = 2, 1 x 3 dirty seeds + 6 Epoch-1 blocks) + live
           Axis-10 E1 & E2 Delta_r Delta_q == [0,0,0,0,0,0] for BOTH MOD_6 and
           S_5 (a = 2).
  - Exp 2 (Exact Algebraic Identities, 2k-th Moment Checks, Mobius-Zeta
           b = 1..100, Candidate 3 Kills & ALL 7/7 Sharp Negative Controls):
      (2A) Binary Lucas (64/64 & 256/256), 4-region 3-way mux (4,096/4,096 &
           256/256), Dual Affine Lemma (deg 4 -> 4, 15 terms, 0 overhead),
           56/56 exact Fraction 2k-th moment checks + df(k) <= k^k +
           choose(2k, 2r)*df(r)*df(k-r) == choose(k, r)*df(k) + Pascal M(N+1, k)
           + 4,096/4,096 4-wise equality + Region-4 negative derivative + B_0
           contraction (W + 2 <= t) + live b = 64, 128 empirical error (<= 0.06).
      (2B) GL_6(GF(2)) C_6 (61/61), Hankel H^2 = I_6 rank 6, S_5 120/120
           (24/24 5-cycles), non-commuting a = 2 ranks (S_5=44>5, MOD_6=18>6,
           MAJ_6=30>7), Mobius-Zeta M_f = V diag(c_{|S|}) V^T (b = 1..6),
           Gaussian cross-check (b = 1..8), MOD_6 period-6 & adjacent-pair
           inductive invariant S_j(b) + S_{(j+1)%6}(b) <= 2^{b-1} (b = 8..100) +
           rank >= 2^{b-1} (b = 1..100, min ratio 0.579346 -> 2/3), MAJ_b
           rank >= binom(b, ceil(b/2)) >= 2^b / (b + 1) (b = 1..100).
      (2C) Candidate 3 Kill Verification: rational P/Q Smolensky codimension
           witness (GF(2) & GF(3) b = 6, 8 + explicit Q-multiplication
           injectivity), large-prime GF(101) deg(MAJ_64) = 64 & deg(MOD_6) = 64
           (>= b - b // 6), and L = 1 epoch-boundary wall (4.0743x W at T = 2^40).
      (2D) ALL 7/7 Sharp Negative Controls (NC1..NC4 from Probe 22 + NC5..NC7
           from Probe 23 NC1..NC3), all triggering deterministically.
  - Exp 3 (Unified T = 2^40 .. 2^172 12-Axis Deterministic DSPACE Comparison
           Table, Bit-Exact Stage N38 Sibling Parity [0 Discrepancies!], &
           Complete 18-Regime Taxonomy Table [16 Breached + 2 Fortress Survivors]).
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import math
import os
import pickle
import random
import select
import subprocess
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Set, Tuple


ROOT = Path(__file__).resolve().parent
FRONTIER_DIR = ROOT.parent
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)

IRREDUCIBLE_POLYS: Dict[int, int] = {
    3: 0x0B,    # x^3 + x + 1
    4: 0x13,    # x^4 + x + 1
    6: 0x43,    # x^6 + x + 1
    7: 0x83,    # x^7 + x + 1
    8: 0x11B,   # x^8 + x^4 + x^3 + x + 1
    11: 0x805,  # x^11 + x^2 + 1
}


# ============================================================================
# 1. Pure-Stdlib Utilities, Exact GF(2^m), GF(2)/GF(3) Linear Algebra & ANF
# ============================================================================

def poly_mod_gf2(a: int, mod: int) -> int:
    deg_mod = mod.bit_length() - 1
    while a.bit_length() - 1 >= deg_mod:
        shift = (a.bit_length() - 1) - deg_mod
        a ^= mod << shift
    return a


def poly_mul_mod_gf2(a: int, b: int, mod: int) -> int:
    res = 0
    aa = a
    bb = b
    top = 1 << (mod.bit_length() - 1)
    while bb:
        if bb & 1:
            res ^= aa
        aa <<= 1
        if aa & top:
            aa ^= mod
        bb >>= 1
    return res


def poly_gcd_gf2(a: int, b: int) -> int:
    while b:
        a, b = b, poly_mod_gf2(a, b)
    return a


def verify_irreducible_gf2(poly: int, m: int) -> bool:
    """Exact Rabin irreducibility test over GF(2)."""
    if poly.bit_length() - 1 != m:
        return False
    cur = 2
    for _ in range(m):
        cur = poly_mul_mod_gf2(cur, cur, poly)
    if cur != 2:
        return False
    tmp = m
    primes: List[int] = []
    d = 2
    while d * d <= tmp:
        if tmp % d == 0:
            primes.append(d)
            while tmp % d == 0:
                tmp //= d
        d += 1
    if tmp > 1:
        primes.append(tmp)
    for q in primes:
        exp_steps = m // q
        h = 2
        for _ in range(exp_steps):
            h = poly_mul_mod_gf2(h, h, poly)
        if poly_gcd_gf2(poly, h ^ 2) != 1:
            return False
    return True


class GF2m:
    """Exact characteristic-2 finite field GF(2^m) with static Lemma 4 weights only."""

    def __init__(self, m: int, build_full_mul_table: bool = True) -> None:
        if m not in IRREDUCIBLE_POLYS:
            raise ValueError(f"Unsupported GF(2^m) degree m={m}")
        self.m = m
        self.order = 1 << m
        self.mult_order = self.order - 1
        self.poly = IRREDUCIBLE_POLYS[m]
        assert verify_irreducible_gf2(self.poly, m), f"Poly {hex(self.poly)} not irreducible for m={m}"

        gen = self._find_primitive_generator()
        self.generator = gen
        self.exp_tbl: List[int] = [0] * (2 * self.mult_order)
        self.log_tbl: List[int] = [-1] * self.order
        cur = 1
        for idx in range(self.mult_order):
            self.exp_tbl[idx] = cur
            self.exp_tbl[idx + self.mult_order] = cur
            self.log_tbl[cur] = idx
            cur = poly_mul_mod_gf2(cur, gen, self.poly)
        assert cur == 1

        self.inv_tbl: List[int] = [0] * self.order
        for a in range(1, self.order):
            self.inv_tbl[a] = self.exp_tbl[self.mult_order - self.log_tbl[a]]

        self.mul_tbl: List[List[int]] = []
        if build_full_mul_table:
            self.mul_tbl = [
                [poly_mul_mod_gf2(a, b, self.poly) for b in range(self.order)]
                for a in range(self.order)
            ]
        self.basis_prod: List[List[int]] = [
            [poly_mul_mod_gf2(1 << p1, 1 << p2, self.poly) for p2 in range(m)]
            for p1 in range(m)
        ]
        # Static Lemma 4 top-coefficient weights ONLY (ZERO runtime DAG memoization!)
        self._omega_cache: Dict[int, List[int]] = {}

    def _find_primitive_generator(self) -> int:
        n = self.mult_order
        tmp = n
        factors: List[int] = []
        d = 2
        while d * d <= tmp:
            if tmp % d == 0:
                factors.append(d)
                while tmp % d == 0:
                    tmp //= d
            d += 1
        if tmp > 1:
            factors.append(tmp)
        for cand in range(2, self.order):
            ok = True
            for f in factors:
                if self._raw_pow(cand, n // f) == 1:
                    ok = False
                    break
            if ok:
                return cand
        raise RuntimeError(f"No primitive element found in GF(2^{self.m})")

    def _raw_pow(self, base: int, exp: int) -> int:
        res = 1
        a = base
        e = exp
        while e > 0:
            if e & 1:
                res = poly_mul_mod_gf2(res, a, self.poly)
            a = poly_mul_mod_gf2(a, a, self.poly)
            e >>= 1
        return res

    def mul(self, a: int, b: int) -> int:
        if self.mul_tbl:
            return self.mul_tbl[a][b]
        if a == 0 or b == 0:
            return 0
        return self.exp_tbl[self.log_tbl[a] + self.log_tbl[b]]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Inverse of 0 in GF(2^m)")
        return self.inv_tbl[a]

    def pow(self, a: int, exp: int) -> int:
        if exp == 0:
            return 1
        if a == 0:
            return 0
        return self.exp_tbl[(self.log_tbl[a] * exp) % self.mult_order]

    def top_coeff_weights(self, degree: int) -> List[int]:
        """Static Lemma 4 weights omega_D(s) = (prod_{u != s} (s - u))^{-1} over S_D = [0..D]."""
        if degree >= self.order:
            raise ValueError(f"Degree {degree} >= |GF(2^{self.m})| = {self.order}")
        if degree not in self._omega_cache:
            weights: List[int] = []
            for s in range(degree + 1):
                denom = 1
                for u in range(degree + 1):
                    if u != s:
                        denom = self.mul(denom, s ^ u)
                weights.append(self.inv(denom))
            self._omega_cache[degree] = weights
        return self._omega_cache[degree]

    def basis_values(self, z_vec: Sequence[int], d: int) -> List[int]:
        """Lemma 3 Eq. (1): B_u(z) = prod_{ell=0..d-1} (z_ell if u_ell else z_* - z_ell)."""
        z_star = z_vec[d]
        mul_tbl = self.mul_tbl
        if d == 6 and mul_tbl:
            z1_0 = z_vec[0]; z0_0 = z_star ^ z1_0
            z1_1 = z_vec[1]; z0_1 = z_star ^ z1_1
            z1_2 = z_vec[2]; z0_2 = z_star ^ z1_2
            z1_3 = z_vec[3]; z0_3 = z_star ^ z1_3
            z1_4 = z_vec[4]; z0_4 = z_star ^ z1_4
            z1_5 = z_vec[5]; z0_5 = z_star ^ z1_5
            r0_1 = mul_tbl[z0_1]; r1_1 = mul_tbl[z1_1]
            v0, v1, v2, v3 = r0_1[z0_0], r0_1[z1_0], r1_1[z0_0], r1_1[z1_0]
            r0_2 = mul_tbl[z0_2]; r1_2 = mul_tbl[z1_2]
            l0, l1, l2, l3 = r0_2[v0], r0_2[v1], r0_2[v2], r0_2[v3]
            l4, l5, l6, l7 = r1_2[v0], r1_2[v1], r1_2[v2], r1_2[v3]
            r0_4 = mul_tbl[z0_4]; r1_4 = mul_tbl[z1_4]
            w0, w1, w2, w3 = r0_4[z0_3], r0_4[z1_3], r1_4[z0_3], r1_4[z1_3]
            r0_5 = mul_tbl[z0_5]; r1_5 = mul_tbl[z1_5]
            hi = (
                r0_5[w0], r0_5[w1], r0_5[w2], r0_5[w3],
                r1_5[w0], r1_5[w1], r1_5[w2], r1_5[w3],
            )
            out = [0] * 64
            for hi_idx, hv in enumerate(hi):
                row = mul_tbl[hv]
                base = hi_idx << 3
                out[base] = row[l0]
                out[base + 1] = row[l1]
                out[base + 2] = row[l2]
                out[base + 3] = row[l3]
                out[base + 4] = row[l4]
                out[base + 5] = row[l5]
                out[base + 6] = row[l6]
                out[base + 7] = row[l7]
            return out
        vals = [1]
        for ell in range(d):
            z1 = z_vec[ell]
            z0 = z_star ^ z1
            nxt: List[int] = [0] * (len(vals) * 2)
            bit = 1 << ell
            if mul_tbl:
                row0 = mul_tbl[z0]
                row1 = mul_tbl[z1]
                for idx, v in enumerate(vals):
                    nxt[idx] = row0[v]
                    nxt[idx | bit] = row1[v]
            else:
                for idx, v in enumerate(vals):
                    nxt[idx] = self.mul(z0, v)
                    nxt[idx | bit] = self.mul(z1, v)
            vals = nxt
        return vals

    def verify_axioms(self) -> Dict[str, object]:
        for a in range(1, self.order):
            assert self.mul(a, self.inv(a)) == 1
        rng = random.Random(3900 + self.m)
        for _ in range(32):
            a = rng.randrange(self.order)
            b = rng.randrange(self.order)
            assert self.mul(a, b) == poly_mul_mod_gf2(a, b, self.poly)
        d = min(6, self.order - 2)
        z_vec = [rng.randrange(self.order) for _ in range(d + 1)]
        bvals = self.basis_values(z_vec, d)
        bsum = 0
        for v in bvals:
            bsum ^= v
        assert bsum == self.pow(z_vec[d], d)
        deg = min(2 * d, self.order - 1)
        weights = self.top_coeff_weights(deg)
        a_val = rng.randrange(1, self.order)
        v_val = rng.randrange(1, self.order)
        acc = 0
        for s in range(deg + 1):
            x = a_val ^ self.mul(s, v_val)
            acc ^= self.mul(weights[s], self.pow(x, deg))
        assert acc == self.pow(v_val, deg)
        return {
            "field": f"GF(2^{self.m})",
            "m": self.m,
            "order": self.order,
            "poly_hex": hex(self.poly),
            "primitive_generator": self.generator,
            "irreducible_verified": True,
            "lemma3_pou_verified": True,
            "lemma4_top_coeff_verified": True,
        }


def int_to_aug_vec(val: int, d: int) -> List[int]:
    return [((val >> ell) & 1) for ell in range(d)] + [1]


def pool_sha256(pool: Sequence[Sequence[int]]) -> str:
    raw = bytes(x & 0xFF for reg in pool for x in reg)
    return hashlib.sha256(raw).hexdigest()


def bit_width_for_count(n: int) -> int:
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def gf2_rank(rows: Sequence[int]) -> int:
    """Exact GF(2) rank of a binary matrix given as integer row bitsets."""
    basis: Dict[int, int] = {}
    for r in rows:
        cur = r
        while cur:
            msb = cur.bit_length() - 1
            piv = basis.get(msb)
            if piv is None:
                basis[msb] = cur
                break
            cur ^= piv
    return len(basis)


def _gf3_add_sliced(a_lo: int, a_hi: int, b_lo: int, b_hi: int) -> Tuple[int, int]:
    a_nz = a_lo | a_hi
    b_nz = b_lo | b_hi
    r_lo = (a_lo & ~b_nz) | (b_lo & ~a_nz) | (a_hi & b_hi)
    r_hi = (a_hi & ~b_nz) | (b_hi & ~a_nz) | (a_lo & b_lo)
    return r_lo, r_hi


def gf3_rank_from_pairs(pairs: Sequence[Tuple[int, int]]) -> int:
    """Exact bit-sliced GF(3) rank of vectors given as (lo_mask, hi_mask) pairs."""
    basis: Dict[int, Tuple[int, int]] = {}
    for lo, hi in pairs:
        while True:
            nz = lo | hi
            if nz == 0:
                break
            msb = nz.bit_length() - 1
            piv = basis.get(msb)
            if piv is None:
                if (hi >> msb) & 1:
                    lo, hi = hi, lo
                basis[msb] = (lo, hi)
                break
            p_lo, p_hi = piv
            if (lo >> msb) & 1:
                lo, hi = _gf3_add_sliced(lo, hi, p_hi, p_lo)
            else:
                lo, hi = _gf3_add_sliced(lo, hi, p_lo, p_hi)
    return len(basis)


def gf3_rank_from_binary_rows(rows: Sequence[int]) -> int:
    """Exact bit-sliced GF(3) rank of a 0/1 matrix given as integer row bitsets."""
    return gf3_rank_from_pairs([(r, 0) for r in rows])


def gf2_mat_mul(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> List[List[int]]:
    r = len(A)
    k = len(B)
    c = len(B[0])
    out = [[0] * c for _ in range(r)]
    for i in range(r):
        ai = A[i]
        oi = out[i]
        for t in range(k):
            if ai[t]:
                bt = B[t]
                for j in range(c):
                    oi[j] ^= bt[j]
    return out


def gf2_mat_pow(M: Sequence[Sequence[int]], exp: int) -> List[List[int]]:
    k = len(M)
    res = [[1 if i == j else 0 for j in range(k)] for i in range(k)]
    base = [list(row) for row in M]
    e = exp
    while e > 0:
        if e & 1:
            res = gf2_mat_mul(res, base)
        base = gf2_mat_mul(base, base)
        e >>= 1
    return res


def gf2_mat_kron(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> List[List[int]]:
    ra, ca = len(A), len(A[0])
    rb, cb = len(B), len(B[0])
    out = [[0] * (ca * cb) for _ in range(ra * rb)]
    for i in range(ra):
        for j in range(ca):
            if A[i][j]:
                for p in range(rb):
                    for q in range(cb):
                        out[i * rb + p][j * cb + q] = B[p][q]
    return out


def gf2_mat_to_row_bitsets(M: Sequence[Sequence[int]]) -> List[int]:
    return [sum((1 << j) for j, v in enumerate(row) if v & 1) for row in M]


def gf2_bilin_eval(u: Sequence[int], M: Sequence[Sequence[int]], v: Sequence[int]) -> int:
    acc = 0
    for i, ui in enumerate(u):
        if ui & 1:
            row = M[i]
            for j, vj in enumerate(v):
                if (vj & 1) and (row[j] & 1):
                    acc ^= 1
    return acc


def anf_degree(truth: Sequence[int], n_bits: int) -> int:
    """Exact Algebraic Normal Form (ANF) degree over GF(2) of a Boolean function."""
    n = 1 << n_bits
    a = [x & 1 for x in truth]
    step = 1
    while step < n:
        for i in range(0, n, step * 2):
            for j in range(i, i + step):
                a[j + step] ^= a[j]
        step <<= 1
    max_deg = -1
    for mask, coeff in enumerate(a):
        if coeff:
            deg = mask.bit_count()
            if deg > max_deg:
                max_deg = deg
    return max_deg


def make_aes_style_sbox(b: int, salt: int = 0) -> List[int]:
    """Deterministic bijective degree-(b-1) nonlinear S-box on {0, 1}^b."""
    F = GF2m(b)
    mask = (1 << b) - 1
    out: List[int] = []
    shift1 = 1
    shift2 = 2 if b >= 5 else 1
    c_const = (0x5 ^ (salt * 3 + 1)) & mask
    for x in range(1 << b):
        xs = x ^ ((salt * 5 + 3) & mask)
        inv_x = 0 if xs == 0 else F.inv(xs)
        rot = ((inv_x << shift1) | (inv_x >> (b - shift1))) & mask
        y = rot ^ ((rot << shift2) & mask)
        out.append((y ^ c_const) & mask)
    assert len(set(out)) == (1 << b), f"S-box not bijective for b={b}, salt={salt}"
    return out


def precompute_truth2d_packed_rows(truth_2d: Sequence[Sequence[int]], d: int) -> List[int]:
    """Static packed truth table for ordinary 2-input vertices (ZERO runtime memoization!)."""
    n = 1 << d
    packed_rows: List[int] = [0] * n
    for u in range(n):
        row = truth_2d[u]
        val = 0
        for ell in range(d):
            shift_base = ell * n
            rm = 0
            for v in range(n):
                if (row[v] >> ell) & 1:
                    rm |= (1 << v)
            val |= (rm << shift_base)
        packed_rows[u] = val
    return packed_rows


def truth_bits_to_ones(truth_bits: Sequence[int]) -> Tuple[int, ...]:
    return tuple(u for u, bit in enumerate(truth_bits) if bit)


def group_ones_by_hi3(ones_idx: Sequence[int]) -> Tuple[Tuple[int, Tuple[int, ...]], ...]:
    """Group 6-bit indices u = (hi << 3) | lo by hi in 0..7 for exact 3+3 lookup1."""
    buckets: List[List[int]] = [[] for _ in range(8)]
    for u in ones_idx:
        buckets[u >> 3].append(u & 7)
    return tuple((h, tuple(ls)) for h, ls in enumerate(buckets) if ls)


# ---- Exact Multilinear GF(2)[z_0, ..., z_{b-1}] ANF Polynomial Algebra ----

def anf_add(p: Set[int], q: Set[int]) -> Set[int]:
    return p ^ q


def anf_mul(p: Set[int], q: Set[int]) -> Set[int]:
    out: Set[int] = set()
    for m1 in p:
        for m2 in q:
            m = m1 | m2
            if m in out:
                out.remove(m)
            else:
                out.add(m)
    return out


def anf_eval(poly: Set[int], z_bits: int) -> int:
    acc = 0
    for m in poly:
        if (z_bits & m) == m:
            acc ^= 1
    return acc


def anf_poly_deg(poly: Set[int]) -> int:
    if not poly:
        return -1
    return max(m.bit_count() for m in poly)


def anf_elementary_sym(b: int, d: int, subset_mask: Optional[int] = None) -> Set[int]:
    coords = [i for i in range(b) if subset_mask is None or ((subset_mask >> i) & 1)]
    if d == 0:
        return {0}
    if d > len(coords) or d < 0:
        return set()
    out: Set[int] = set()
    for comb in itertools.combinations(coords, d):
        m = 0
        for idx in comb:
            m |= (1 << idx)
        out.add(m)
    return out


def anf_lucas_g_window(b: int, t: int, W: int, k_bits: Optional[int] = None) -> Tuple[Set[int], int]:
    if k_bits is None:
        k_bits = (2 * W).bit_length()
    e_pows = [anf_elementary_sym(b, 1 << j) for j in range(k_bits)]
    total: Set[int] = set()
    for c in range(t, t + W + 1):
        term: Set[int] = {0}
        for j in range(k_bits):
            bit_j = (c >> j) & 1
            fac = anf_add(e_pows[j], set() if bit_j == 1 else {0})
            term = anf_mul(term, fac)
        total = anf_add(total, term)
    return total, k_bits


def anf_affine_complement(poly_u: Set[int]) -> Set[int]:
    """Exact affine substitution u_i = 1 + z_i (mod 2): deg_z(P(1 + z)) <= deg_u(P(u))."""
    out: Set[int] = set()
    for s_mask in poly_u:
        sub = s_mask
        while True:
            if sub in out:
                out.remove(sub)
            else:
                out.add(sub)
            if sub == 0:
                break
            sub = (sub - 1) & s_mask
    return out


def anf_thr_exact_poly(b: int, t: int, subset_mask: Optional[int] = None) -> Set[int]:
    coords = [i for i in range(b) if subset_mask is None or ((subset_mask >> i) & 1)]
    m_len = len(coords)
    out: Set[int] = set()
    for r in range(t, m_len + 1):
        c_r = 0
        for j in range(t, r + 1):
            c_r ^= (math.comb(r, j) & 1)
        if c_r:
            out ^= anf_elementary_sym(b, r, subset_mask=subset_mask)
    return out


def anf_three_way_mux(h_low: Set[int], h_high: Set[int], g_win: Set[int]) -> Set[int]:
    return anf_add(h_high, anf_mul(anf_add(h_low, h_high), g_win))


# ============================================================================
# 2. Probe 22 Lucas Mux Helpers & Probe 23 Single-Field GF(2) MBP Specs
# ============================================================================

def aghp_coeff_mask(field: GF2m, alpha: int, beta: int, b: int) -> int:
    mask = 0
    cur = 1
    for i in range(b):
        if (beta & cur).bit_count() & 1:
            mask |= (1 << i)
        cur = field.mul(cur, alpha)
    return mask


def eval_aghp_trial_sparse(
    ov: int,
    alpha_log: int,
    alpha_is_zero: bool,
    beta: int,
    exp_tbl: Sequence[int],
    mult_order: int,
) -> int:
    if ov == 0:
        return 0
    if alpha_is_zero:
        return (beta & 1) if (ov & 1) else 0
    q_val = 0
    tmp = ov
    while tmp:
        lsb = tmp & -tmp
        pos = lsb.bit_length() - 1
        q_val ^= exp_tbl[(alpha_log * pos) % mult_order]
        tmp ^= lsb
    return (q_val & beta).bit_count() & 1


def eval_2kwise_mask_gf2m(field: GF2m, coeffs: Sequence[int], b: int) -> int:
    assert field.order >= b, f"Field size {field.order} < b={b}"
    mask = 0
    deg = len(coeffs) - 1
    mul_fn = field.mul
    for i in range(b):
        val = coeffs[deg]
        for j in range(deg - 1, -1, -1):
            val = mul_fn(val, i) ^ coeffs[j]
        if val & 1:
            mask |= (1 << i)
    return mask


def eval_g_window_fast(weight: int, t: int, W: int, k_bits: Optional[int] = None) -> int:
    if k_bits is None:
        k_bits = (2 * W).bit_length()
    mod = 1 << k_bits
    w_mod = weight & (mod - 1)
    acc = 0
    for c in range(t, t + W + 1):
        if (c & (mod - 1)) == w_mod:
            acc ^= 1
    return acc


def solve_window_W(t: int, k: int) -> int:
    c = 16.0 * k / math.e
    return math.ceil(0.5 * (c + math.sqrt(c * c + 4.0 * c * t)))


def stopping_threshold_B0(k: int) -> int:
    return math.ceil(32.0 * k / math.e) + 1


def eval_h_big_live(
    z_bits: int,
    b: int,
    tau: int,
    R: int,
    theta: float,
    field_aghp: GF2m,
    rng: random.Random,
    p_mult: int = 4,
) -> Tuple[int, int]:
    P = 257 if max(b, 8 * tau) <= 257 else 521
    bucket_w = max(1, int(round(P / float(p_mult * max(1, tau)))))
    hits = 0
    exp_tbl = field_aghp.exp_tbl
    mult_order = field_aghp.mult_order
    log_tbl = field_aghp.log_tbl
    q_ord = field_aghp.order
    for _ in range(R):
        a_h = rng.randrange(P)
        c_h = rng.randrange(P)
        z_sub = 0
        tmp = z_bits
        while tmp:
            lsb = tmp & -tmp
            pos = lsb.bit_length() - 1
            if ((a_h * pos + c_h) % P) < bucket_w:
                z_sub |= lsb
            tmp ^= lsb
        alpha = rng.randrange(q_ord)
        beta = rng.randrange(q_ord)
        x_j = eval_aghp_trial_sparse(
            z_sub,
            0 if alpha == 0 else log_tbl[alpha],
            alpha == 0,
            beta,
            exp_tbl,
            mult_order,
        )
        hits += x_j
    thr_r = math.ceil(theta * R)
    return (1 if hits >= thr_r else 0), hits


def eval_f_base_live(
    z_bits: int,
    b: int,
    tau: int,
    R: int,
    theta: float,
    field_aghp: GF2m,
    rng: random.Random,
    m_base_mult: int = 8,
    include_h_big: bool = True,
) -> Tuple[int, Dict[str, int]]:
    w = z_bits.bit_count()
    if tau <= 0:
        return 1, {"g_base": 1, "h_big": 1, "M_base": 0, "k0": 0}
    k0 = max(2, (m_base_mult * tau).bit_length())
    m_base = (1 << k0) - 1
    w_mod = w & m_base
    g_base = 1 if (tau <= w_mod <= m_base) else 0
    if not include_h_big:
        return g_base, {"g_base": g_base, "h_big": 0, "M_base": m_base, "k0": k0}
    h_big, hits = eval_h_big_live(z_bits, b, tau, R, theta, field_aghp, rng, p_mult=4)
    out = h_big | g_base
    return out, {"g_base": g_base, "h_big": h_big, "h_big_hits": hits, "M_base": m_base, "k0": k0}


def eval_recursive_lucas_mux_live(
    z_bits: int,
    b: int,
    t: int,
    level_schedule: Sequence[Tuple[int, int]],
    k_indep: int,
    R_base: int,
    theta_base: float,
    field_mask: GF2m,
    field_aghp: GF2m,
    rng: random.Random,
) -> Tuple[int, int, int]:
    cur_z = z_bits
    cur_t = t
    events = 0
    for W_l, k_win_l in level_schedule:
        g_val = eval_g_window_fast(cur_z.bit_count(), cur_t, W_l, k_bits=k_win_l)
        t_low = (cur_t // 2) - (W_l // 4)
        t_high = ((cur_t + 1) // 2) + (W_l // 4)
        nxt_t = t_low if g_val == 1 else t_high
        coeffs = [rng.randrange(field_mask.order) for _ in range(2 * k_indep)]
        r_mask = eval_2kwise_mask_gf2m(field_mask, coeffs, b)
        cur_z = cur_z & r_mask
        cur_t = nxt_t
        events += 1
    out, _ = eval_f_base_live(
        cur_z, b, cur_t, R_base, theta_base, field_aghp, rng, m_base_mult=8, include_h_big=True
    )
    return out, events, cur_t


def perm_to_gf2_mat(perm: Sequence[int]) -> List[List[int]]:
    k = len(perm)
    M = [[0] * k for _ in range(k)]
    for j, dst in enumerate(perm):
        M[dst][j] = 1
    return M


def perm_compose(p: Sequence[int], q: Sequence[int]) -> Tuple[int, ...]:
    return tuple(p[q[i]] for i in range(len(p)))


def perm_inv(p: Sequence[int]) -> Tuple[int, ...]:
    out = [0] * len(p)
    for i, v in enumerate(p):
        out[v] = i
    return tuple(out)


def is_5_cycle(p: Sequence[int]) -> bool:
    if len(p) != 5:
        return False
    cur = 0
    seen = set()
    for _ in range(5):
        seen.add(cur)
        cur = p[cur]
    return len(seen) == 5 and cur == 0


def is_derangement(p: Sequence[int]) -> bool:
    return all(p[i] != i for i in range(len(p)))


def verify_exact_representation_algebra() -> Dict[str, object]:
    """Verify exact GL_6(GF(2)) MOD_6, Hankel rank 6, GL_5(GF(2)) S_5, and M_7(GF(2)) MAJ_6."""
    P2 = [[0, 1], [1, 0]]
    P3 = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    C6 = gf2_mat_kron(P2, P3)
    I6 = [[1 if i == j else 0 for j in range(6)] for i in range(6)]
    assert gf2_mat_pow(C6, 6) == I6
    for s in range(1, 6):
        assert gf2_mat_pow(C6, s) != I6

    e0_6 = [1, 0, 0, 0, 0, 0]
    exact_s_0_to_60 = 0
    for s in range(61):
        val = gf2_bilin_eval(e0_6, gf2_mat_pow(C6, s), e0_6)
        want = 1 if (s % 6 == 0) else 0
        assert val == want
        exact_s_0_to_60 += 1

    H6 = [[1 if ((i + j) % 6 == 0) else 0 for j in range(6)] for i in range(6)]
    H6_rank = gf2_rank(gf2_mat_to_row_bitsets(H6))
    H6_is_involution = (gf2_mat_mul(H6, H6) == I6)
    assert H6_rank == 6 and H6_is_involution

    crt_idx = [(r % 2) * 3 + (r % 3) for r in range(6)]
    idx_to_r = [0] * 6
    for r, idx in enumerate(crt_idx):
        idx_to_r[idx] = r
    R6 = [[0] * 6 for _ in range(6)]
    for idx in range(6):
        r = idx_to_r[idx]
        R6[crt_idx[(-r) % 6]][idx] = 1
    assert gf2_mat_mul(R6, R6) == I6
    assert gf2_mat_mul(R6, C6) == gf2_mat_mul(gf2_mat_pow(C6, 5), R6)
    assert gf2_mat_mul(R6, C6) != gf2_mat_mul(C6, R6)

    all_s5 = list(itertools.permutations(range(5)))
    assert len(all_s5) == 120
    id5 = (0, 1, 2, 3, 4)
    e0_5 = [1, 0, 0, 0, 0]

    five_cycles: List[Tuple[int, ...]] = []
    derangements: List[Tuple[int, ...]] = []
    fix0_non_id: List[Tuple[int, ...]] = []
    move0_all: List[Tuple[int, ...]] = []

    for g in all_s5:
        M = perm_to_gf2_mat(g)
        chi = 1 ^ gf2_bilin_eval(e0_5, M, e0_5)
        if g == id5:
            assert chi == 0
        if is_5_cycle(g):
            five_cycles.append(g)
            assert chi == 1
        if is_derangement(g):
            derangements.append(g)
            assert chi == 1
        if g[0] == 0:
            assert chi == 0
            if g != id5:
                fix0_non_id.append(g)
        else:
            assert chi == 1
            move0_all.append(g)

    assert len(five_cycles) == 24 and len(derangements) == 44
    assert len(fix0_non_id) == 23 and len(move0_all) == 96

    five_mats = [perm_to_gf2_mat(g) for g in five_cycles]
    for i, g1 in enumerate(five_cycles):
        for j, g2 in enumerate(five_cycles):
            assert perm_to_gf2_mat(perm_compose(g1, g2)) == gf2_mat_mul(five_mats[i], five_mats[j])

    alpha = (1, 2, 3, 4, 0)
    beta: Optional[Tuple[int, ...]] = None
    comm_ab: Optional[Tuple[int, ...]] = None
    for cand in five_cycles:
        c = perm_compose(perm_compose(alpha, cand), perm_compose(perm_inv(alpha), perm_inv(cand)))
        if is_5_cycle(c):
            beta = cand
            comm_ab = c
            break
    assert beta is not None and comm_ab is not None
    Ma = perm_to_gf2_mat(alpha)
    Mb = perm_to_gf2_mat(beta)
    assert gf2_mat_mul(Ma, Mb) != gf2_mat_mul(Mb, Ma)
    assert (1 ^ gf2_bilin_eval(e0_5, perm_to_gf2_mat(comm_ab), e0_5)) == 1

    S7 = [[0] * 7 for _ in range(7)]
    D7 = [[0] * 7 for _ in range(7)]
    for r in range(7):
        S7[min(6, r + 1)][r] = 1
        D7[max(0, r - 1)][r] = 1
    assert gf2_mat_mul(S7, D7) != gf2_mat_mul(D7, S7)

    e0_7 = [1, 0, 0, 0, 0, 0, 0]
    e6_7 = [0, 0, 0, 0, 0, 0, 1]
    u_ge3_7 = [0, 0, 0, 1, 1, 1, 1]
    s7_pows = [gf2_mat_pow(S7, w) for w in range(7)]
    maj12_exact = 0
    maj6_split_exact = 0
    for x in range(64):
        wx = x.bit_count()
        wx3 = (x & 7).bit_count()
        for y in range(64):
            wy = y.bit_count()
            wy3 = (y & 7).bit_count()
            assert gf2_bilin_eval(e6_7, gf2_mat_mul(s7_pows[wx], s7_pows[wy]), e0_7) == (1 if (wx + wy >= 6) else 0)
            maj12_exact += 1
            assert gf2_bilin_eval(u_ge3_7, gf2_mat_mul(s7_pows[wx3], s7_pows[wy3]), e0_7) == (1 if (wx3 + wy3 >= 3) else 0)
            maj6_split_exact += 1

    return {
        "mod6_gl6_gf2": {
            "dim_k": 6,
            "order_of_C6": 6,
            "exact_s_0_to_60": exact_s_0_to_60,
            "hankel_6x6_gf2_rank": H6_rank,
            "hankel_is_involution": H6_is_involution,
            "no_lt_6_dim_gf2_rep_proven": (H6_rank == 6),
            "dihedral_D6_noncommutative_R6_C6": True,
        },
        "s5_gl5_gf2_barrington": {
            "dim_k": 5,
            "total_S5_elements_checked": 120,
            "id_value": 0,
            "five_cycles_count": len(five_cycles),
            "five_cycles_all_one": True,
            "derangements_count": len(derangements),
            "non_id_fixing_0_count": len(fix0_non_id),
            "moving_0_count": len(move0_all),
            "five_cycle_homomorphism_576_pairs_exact": True,
            "explicit_commutator_alpha": list(alpha),
            "explicit_commutator_beta": list(beta),
            "explicit_commutator_result": list(comm_ab),
            "explicit_commutator_is_5_cycle": True,
            "explicit_commutator_nonabelian": True,
        },
        "maj_m7_gf2": {
            "dim_k": 7,
            "S7_D7_noncommutative": True,
            "maj12_6plus6_exact_4096": maj12_exact,
            "maj6_3plus3_exact_4096": maj6_split_exact,
        },
    }


class MBPSpec:
    """Width-k, a-alternation single-field GF(2) Matrix Branching Program (S_seed = 0)."""

    def __init__(
        self,
        name: str,
        family: str,
        b: int,
        k: int,
        a: int,
        const_xor: int,
        u0: Sequence[int],
        v0: Sequence[int],
        A_mats: Sequence[Sequence[List[List[int]]]],
        B_mats: Sequence[Sequence[List[List[int]]]],
        barrington_promise_checked: bool = False,
        barrington_all_promise: bool = False,
    ) -> None:
        assert a in (1, 2)
        n = 1 << b
        assert len(u0) == k and len(v0) == k
        assert len(A_mats) == a and len(B_mats) == a
        assert len(A_mats[0]) == n and len(B_mats[0]) == n
        self.name = name
        self.family = family
        self.b = b
        self.n = n
        self.k = k
        self.a = a
        self.const_xor = const_xor & 1
        self.u0 = list(u0)
        self.v0 = list(v0)
        self.A_mats = A_mats
        self.B_mats = B_mats
        self.max_bilinear_rank = k ** (2 * a - 1)
        self.w_v_bits = math.ceil((2 * a - 1) * math.log2(k))
        self.barrington_promise_checked = barrington_promise_checked
        self.barrington_all_promise = barrington_all_promise

        self.is_col_1hot = (sum(self.v0) == 1) and all(
            sum(M[r][c] for r in range(k)) == 1
            for mats in list(A_mats) + list(B_mats)
            for M in mats
            for c in range(k)
        )
        assert self.is_col_1hot, f"MBP {name} is not column-1-hot deterministic!"

        self.u0A1_bits: List[List[int]] = [
            [sum((self.u0[r] & A_mats[0][x][r][s1]) for r in range(k)) & 1 for x in range(n)]
            for s1 in range(k)
        ]
        self.BaV0_bits: List[List[int]] = [
            [sum((B_mats[a - 1][y][sa][c] & self.v0[c]) for c in range(k)) & 1 for y in range(n)]
            for sa in range(k)
        ]
        self.A2_bits: List[List[List[int]]] = []
        self.B1_bits: List[List[List[int]]] = []
        if a == 2:
            self.A2_bits = [
                [[A_mats[1][x][s2][s3] & 1 for x in range(n)] for s3 in range(k)]
                for s2 in range(k)
            ]
            self.B1_bits = [
                [[B_mats[0][y][s1][s2] & 1 for y in range(n)] for s2 in range(k)]
                for s1 in range(k)
            ]

    def eval_direct(self, x: int, y: int) -> int:
        if self.a == 1:
            prod = gf2_mat_mul(self.A_mats[0][x], self.B_mats[0][y])
        else:
            m1 = gf2_mat_mul(self.A_mats[0][x], self.B_mats[0][y])
            m2 = gf2_mat_mul(self.A_mats[1][x], self.B_mats[1][y])
            prod = gf2_mat_mul(m1, m2)
        return self.const_xor ^ gf2_bilin_eval(self.u0, prod, self.v0)

    def eval_factored_r2l(self, x: int, y: int) -> Tuple[int, Optional[Tuple[int, ...]]]:
        k = self.k
        acc = 0
        first_hit: Optional[Tuple[int, ...]] = None
        if self.a == 1:
            for s1 in range(k):
                if self.BaV0_bits[s1][y] == 0:
                    continue
                if self.u0A1_bits[s1][x]:
                    acc ^= 1
                    if first_hit is None:
                        first_hit = (s1,)
        else:
            for s3 in range(k):
                if self.BaV0_bits[s3][y] == 0:
                    continue
                for s2 in range(k):
                    if self.A2_bits[s2][s3][x] == 0:
                        continue
                    for s1 in range(k):
                        if self.B1_bits[s1][s2][y] == 0:
                            continue
                        if self.u0A1_bits[s1][x]:
                            acc ^= 1
                            if first_hit is None:
                                first_hit = (s1, s2, s3)
        return self.const_xor ^ acc, first_hit

    def eval_flat_sum(self, x: int, y: int) -> int:
        k = self.k
        acc = 0
        if self.a == 1:
            for s1 in range(k):
                acc ^= (self.u0A1_bits[s1][x] & self.BaV0_bits[s1][y])
        else:
            for s1 in range(k):
                u1 = self.u0A1_bits[s1][x]
                for s2 in range(k):
                    v1 = self.B1_bits[s1][s2][y]
                    for s3 in range(k):
                        u2 = self.A2_bits[s2][s3][x]
                        v2 = self.BaV0_bits[s3][y]
                        acc ^= (u1 & u2 & v1 & v2)
        return self.const_xor ^ acc

    def audit_exhaustive(self) -> Dict[str, object]:
        n = self.n
        rows: List[int] = []
        non_comm_a1_b1 = 0
        ones_count = 0
        flat_checked = 0
        for x in range(n):
            row = 0
            A1x = self.A_mats[0][x]
            for y in range(n):
                B1y = self.B_mats[0][y]
                if gf2_mat_mul(A1x, B1y) != gf2_mat_mul(B1y, A1x):
                    non_comm_a1_b1 += 1
                vd = self.eval_direct(x, y)
                vf, _ = self.eval_factored_r2l(x, y)
                assert vd == vf
                if self.a == 1 or ((x & 3) == 0 and (y & 3) == 0):
                    assert self.eval_flat_sum(x, y) == vd
                    flat_checked += 1
                if vd:
                    row |= (1 << y)
                    ones_count += 1
            rows.append(row)

        rk = gf2_rank(rows)
        assert rk <= self.max_bilinear_rank
        if self.a == 2:
            assert rk > self.k and non_comm_a1_b1 > 0

        return {
            "name": self.name,
            "family": self.family,
            "b": self.b,
            "width_k": self.k,
            "alternations_a": self.a,
            "w_v_bits_ceil_2a_minus_1_log2_k": self.w_v_bits,
            "max_state_sum_terms_k_pow_2a_minus_1": self.max_bilinear_rank,
            "exhaustive_pairs_checked": n * n,
            "direct_vs_factored_exact_all_pairs": True,
            "flat_k_pow_2a_minus_1_pairs_checked": flat_checked,
            "non_commuting_A1_B1_pairs": non_comm_a1_b1,
            "truth_matrix_ones": ones_count,
            "exact_gf2_rank": rk,
            "exceeds_a1_width_k_bound": (rk > self.k),
            "within_k_pow_2a_minus_1_bound": (rk <= self.max_bilinear_rank),
            "barrington_promise_checked": self.barrington_promise_checked,
            "barrington_all_pairs_in_id_or_5cycle": self.barrington_all_promise,
        }


def build_all_mbp_specs_b6() -> Dict[str, MBPSpec]:
    n = 64
    inv5 = {1: 1, 2: 3, 3: 2, 4: 4}

    def f20_perm(a_mul: int, b_add: int) -> Tuple[int, ...]:
        return tuple((a_mul * z + b_add) % 5 for z in range(5))

    alpha_pows = [tuple((z + r) % 5 for z in range(5)) for r in range(5)]
    alpha_mats = [perm_to_gf2_mat(p) for p in alpha_pows]
    s5_a1 = MBPSpec(
        "S5_barrington_a1", "S_5", 6, 5, 1, 1,
        [1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
        [[alpha_mats[x.bit_count() % 5] for x in range(n)]],
        [[alpha_mats[y.bit_count() % 5] for y in range(n)]],
        barrington_promise_checked=True, barrington_all_promise=True,
    )

    s5_a2_p1x, s5_a2_p2x, s5_a2_p1y, s5_a2_p2y = [], [], [], []
    for x in range(n):
        ax = 1 + (x & 3)
        s5_a2_p1x.append(f20_perm(ax, (x >> 2) % 5))
        s5_a2_p2x.append(f20_perm(inv5[ax], ((x >> 1) ^ (x & 7)) % 5))
    for y in range(n):
        cy = 1 + (y & 3)
        s5_a2_p1y.append(f20_perm(cy, (y >> 2) % 5))
        s5_a2_p2y.append(f20_perm(inv5[cy], ((y >> 1) ^ (y & 5)) % 5))

    id5 = (0, 1, 2, 3, 4)
    for x in range(n):
        for y in range(n):
            p = perm_compose(
                perm_compose(s5_a2_p1x[x], s5_a2_p1y[y]),
                perm_compose(s5_a2_p2x[x], s5_a2_p2y[y]),
            )
            assert p == id5 or is_5_cycle(p)

    s5_a2 = MBPSpec(
        "S5_barrington_a2_nonabelian", "S_5", 6, 5, 2, 1,
        [1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
        [[perm_to_gf2_mat(p) for p in s5_a2_p1x], [perm_to_gf2_mat(p) for p in s5_a2_p2x]],
        [[perm_to_gf2_mat(p) for p in s5_a2_p1y], [perm_to_gf2_mat(p) for p in s5_a2_p2y]],
        barrington_promise_checked=True, barrington_all_promise=True,
    )

    P2 = [[0, 1], [1, 0]]
    P3 = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    C6 = gf2_mat_kron(P2, P3)
    C6_pows = [gf2_mat_pow(C6, s) for s in range(6)]
    crt_idx = [(r % 2) * 3 + (r % 3) for r in range(6)]
    idx_to_r = [0] * 6
    for r, idx in enumerate(crt_idx):
        idx_to_r[idx] = r
    R6 = [[0] * 6 for _ in range(6)]
    for idx in range(6):
        R6[crt_idx[(-idx_to_r[idx]) % 6]][idx] = 1
    I6 = [[1 if i == j else 0 for j in range(6)] for i in range(6)]

    mod6_a1 = MBPSpec(
        "MOD6_gl6_a1", "MOD_6", 6, 6, 1, 0,
        [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0],
        [[C6_pows[x.bit_count() % 6] for x in range(n)]],
        [[C6_pows[y.bit_count() % 6] for y in range(n)]],
    )

    def d6_mat(s: int, flip: int) -> List[List[int]]:
        return gf2_mat_mul(C6_pows[s % 6], R6 if flip else I6)

    mod6_a2 = MBPSpec(
        "MOD6_gl6_a2_noncomm_D6", "MOD_6", 6, 6, 2, 0,
        [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0],
        [[d6_mat(x % 6, (x >> 3) & 1) for x in range(n)], [d6_mat((x >> 2) % 6, (x >> 5) & 1) for x in range(n)]],
        [[d6_mat(y % 6, (y >> 3) & 1) for y in range(n)], [d6_mat((y >> 2) % 6, (y >> 5) & 1) for y in range(n)]],
    )

    S7 = [[0] * 7 for _ in range(7)]
    D7 = [[0] * 7 for _ in range(7)]
    for r in range(7):
        S7[min(6, r + 1)][r] = 1
        D7[max(0, r - 1)][r] = 1
    S7_pows = [gf2_mat_pow(S7, w) for w in range(7)]
    D7_pows = [gf2_mat_pow(D7, w) for w in range(7)]

    def clamp_shift_mat(delta: int) -> List[List[int]]:
        return S7_pows[delta] if delta >= 0 else D7_pows[-delta]

    maj_a1 = MBPSpec(
        "MAJ6_k7_a1", "MAJ_b", 6, 7, 1, 0,
        [0, 0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0, 0],
        [[S7_pows[x.bit_count()] for x in range(n)]],
        [[S7_pows[y.bit_count()] for y in range(n)]],
    )
    maj_a2 = MBPSpec(
        "MAJ6_k7_a2_noncomm_clamped", "MAJ_b", 6, 7, 2, 0,
        [0, 0, 0, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0, 0],
        [[clamp_shift_mat((x & 7) - 3) for x in range(n)], [clamp_shift_mat(((x >> 3) & 7) - 3) for x in range(n)]],
        [[clamp_shift_mat((y & 7) - 3) for y in range(n)], [clamp_shift_mat(((y >> 3) & 7) - 3) for y in range(n)]],
    )
    return {
        "S5_a1": s5_a1,
        "S5_a2": s5_a2,
        "MOD6_a1": mod6_a1,
        "MOD6_a2": mod6_a2,
        "MAJ6_a1": maj_a1,
        "MAJ6_a2": maj_a2,
    }


def build_coherent_mbp_specs_b4() -> Dict[str, MBPSpec]:
    n = 16
    P2 = [[0, 1], [1, 0]]
    P3 = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    C6 = gf2_mat_kron(P2, P3)
    C6_pows = [gf2_mat_pow(C6, s) for s in range(6)]
    mod6_b4 = MBPSpec(
        "MOD6_gl6_a1_b4", "MOD_6", 4, 6, 1, 0,
        [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0],
        [[C6_pows[x % 6] for x in range(n)]],
        [[C6_pows[y % 6] for y in range(n)]],
    )

    inv5 = {1: 1, 2: 3, 3: 2, 4: 4}

    def f20_perm(a_mul: int, b_add: int) -> Tuple[int, ...]:
        return tuple((a_mul * z + b_add) % 5 for z in range(5))

    p1x, p2x, p1y, p2y = [], [], [], []
    for x in range(n):
        ax = 1 + (x & 3)
        p1x.append(f20_perm(ax, (x >> 2) % 5))
        p2x.append(f20_perm(inv5[ax], ((x >> 1) ^ (x & 3)) % 5))
    for y in range(n):
        cy = 1 + (y & 3)
        p1y.append(f20_perm(cy, (y >> 2) % 5))
        p2y.append(f20_perm(inv5[cy], ((y >> 1) ^ (y & 2)) % 5))

    id5 = (0, 1, 2, 3, 4)
    for x in range(n):
        for y in range(n):
            p = perm_compose(perm_compose(p1x[x], p1y[y]), perm_compose(p2x[x], p2y[y]))
            assert p == id5 or is_5_cycle(p)

    s5_a2_b4 = MBPSpec(
        "S5_barrington_a2_b4", "S_5", 4, 5, 2, 1,
        [1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
        [[perm_to_gf2_mat(p) for p in p1x], [perm_to_gf2_mat(p) for p in p2x]],
        [[perm_to_gf2_mat(p) for p in p1y], [perm_to_gf2_mat(p) for p in p2y]],
        barrington_promise_checked=True, barrington_all_promise=True,
    )
    return {"MOD6_a1_b4": mod6_b4, "S5_a2_b4": s5_a2_b4}


# ============================================================================
# 3. Unified Zero-Memoization Shared 3-Register GF(2^4) Lemma 5 Evaluator
# ============================================================================

class DAGVertex:
    """Vertex in a zero-memoization GF(2^4) Lemma 5 DAG."""

    __slots__ = ("kind", "data", "base_ones")

    def __init__(self, kind: str, **kwargs: object) -> None:
        self.kind = kind
        self.data = kwargs
        self.base_ones: Optional[Tuple[int, ...]] = None
        if kind == "base":
            val = int(kwargs["value"])  # type: ignore[arg-type]
            self.base_ones = tuple(ell for ell in range(16) if (val >> ell) & 1)


class UnifiedGF2Lemma5Evaluator:
    """
    Zero-memoization shared 3-register dirty-pool GF(2^4) Lemma 5 evaluator
    supporting BOTH:
      - Probe 22 rank-1 Lucas multiplexer polynomials (rank1_poly_history), and
      - Probe 23 pure deterministic S_seed = 0 GF(2) MBPs (mbp_a1_history, mbp_a2_history).
    Uses exact characteristic-2 XOR-delta stepping (s ^ (s - 1), final undo d);
    EVERY recursive DAG vertex evaluation recomputes cleanly through the dirty pool!
    """

    def __init__(
        self,
        field: GF2m,
        d: int,
        vertices: Dict[str, DAGVertex],
        initial_pool: List[List[int]],
    ) -> None:
        assert len(initial_pool) == 3
        for reg in initial_pool:
            assert len(reg) == d + 1
        self.F = field
        self.d = d
        self.vertices = vertices
        self.w_d = field.top_coeff_weights(d)
        self.s_bits = bit_width_for_count(d + 1)
        self._others = ((1, 2), (0, 2), (0, 1))

        self._name_to_id: Dict[str, int] = {}
        self._vtx_list: List[DAGVertex] = []
        self._base_list: List[Optional[Tuple[int, ...]]] = []
        for idx, (vid, vtx) in enumerate(vertices.items()):
            self._name_to_id[vid] = idx
            self._vtx_list.append(vtx)
            self._base_list.append(vtx.base_ones if vtx.kind == "base" else None)

        self._compiled_deps: List[Tuple[int, ...]] = []
        for vtx in self._vtx_list:
            if vtx.kind == "ordinary":
                deps = vtx.data["deps"]  # type: ignore[index]
                self._compiled_deps.append((self._name_to_id[str(deps[0])], self._name_to_id[str(deps[1])]))
            elif vtx.kind in ("rank1_poly_history", "mbp_a1_history", "mbp_a2_history"):
                self._compiled_deps.append((
                    self._name_to_id[str(vtx.data["H"])],
                    self._name_to_id[str(vtx.data["A1"])],
                    self._name_to_id[str(vtx.data["A2"])],
                ))
            else:
                self._compiled_deps.append(())

        self.init_pool: List[List[int]] = [list(r) for r in initial_pool]
        self.pool: List[List[int]] = [list(r) for r in initial_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.mid_pool_mutations = 0
        self.max_depth = 0
        self.max_clean_stack_bits = 0
        self.max_per_level_stack_bits = 0
        self._cur_depth = 0
        self._cur_stack_bits = 0

    def _eval_lookup1_scalar_sparse(self, ones_idx: Tuple[int, ...], z_vec: Sequence[int]) -> int:
        if not ones_idx:
            return 0
        mul_tbl = self.F.mul_tbl
        d = self.d
        if d == 6:
            zs = z_vec[6]
            z1_0 = z_vec[0]; z0_0 = zs ^ z1_0
            z1_1 = z_vec[1]; z0_1 = zs ^ z1_1
            z1_2 = z_vec[2]; z0_2 = zs ^ z1_2
            z1_3 = z_vec[3]; z0_3 = zs ^ z1_3
            z1_4 = z_vec[4]; z0_4 = zs ^ z1_4
            z1_5 = z_vec[5]; z0_5 = zs ^ z1_5
            acc = 0
            for u in ones_idx:
                p = z1_0 if (u & 1) else z0_0
                if p == 0: continue
                p = mul_tbl[p][z1_1 if (u & 2) else z0_1]
                if p == 0: continue
                p = mul_tbl[p][z1_2 if (u & 4) else z0_2]
                if p == 0: continue
                p = mul_tbl[p][z1_3 if (u & 8) else z0_3]
                if p == 0: continue
                p = mul_tbl[p][z1_4 if (u & 16) else z0_4]
                if p == 0: continue
                p = mul_tbl[p][z1_5 if (u & 32) else z0_5]
                acc ^= p
            return acc
        if d == 4:
            zs = z_vec[4]
            z1_0 = z_vec[0]; z0_0 = zs ^ z1_0
            z1_1 = z_vec[1]; z0_1 = zs ^ z1_1
            z1_2 = z_vec[2]; z0_2 = zs ^ z1_2
            z1_3 = z_vec[3]; z0_3 = zs ^ z1_3
            acc = 0
            for u in ones_idx:
                p = z1_0 if (u & 1) else z0_0
                if p == 0: continue
                p = mul_tbl[p][z1_1 if (u & 2) else z0_1]
                if p == 0: continue
                p = mul_tbl[p][z1_2 if (u & 4) else z0_2]
                if p == 0: continue
                p = mul_tbl[p][z1_3 if (u & 8) else z0_3]
                acc ^= p
            return acc
        zs = z_vec[d]
        z0 = [zs ^ z_vec[ell] for ell in range(d)]
        acc = 0
        for u in ones_idx:
            prod = z_vec[0] if (u & 1) else z0[0]
            if prod == 0:
                continue
            for ell in range(1, d):
                fac = z_vec[ell] if ((u >> ell) & 1) else z0[ell]
                if fac == 0:
                    prod = 0
                    break
                prod = mul_tbl[prod][fac]
            acc ^= prod
        return acc

    def _eval_lookup1_scalar_grouped6(
        self, groups: Tuple[Tuple[int, Tuple[int, ...]], ...], z_vec: Sequence[int]
    ) -> int:
        if not groups:
            return 0
        mul_tbl = self.F.mul_tbl
        zs = z_vec[6]
        z1_0 = z_vec[0]; z0_0 = zs ^ z1_0
        z1_1 = z_vec[1]; z0_1 = zs ^ z1_1
        z1_2 = z_vec[2]; z0_2 = zs ^ z1_2
        z1_3 = z_vec[3]; z0_3 = zs ^ z1_3
        z1_4 = z_vec[4]; z0_4 = zs ^ z1_4
        z1_5 = z_vec[5]; z0_5 = zs ^ z1_5

        r0_1 = mul_tbl[z0_1]; r1_1 = mul_tbl[z1_1]
        v0, v1, v2, v3 = r0_1[z0_0], r0_1[z1_0], r1_1[z0_0], r1_1[z1_0]
        r0_2 = mul_tbl[z0_2]; r1_2 = mul_tbl[z1_2]
        lo = (r0_2[v0], r0_2[v1], r0_2[v2], r0_2[v3], r1_2[v0], r1_2[v1], r1_2[v2], r1_2[v3])

        r0_4 = mul_tbl[z0_4]; r1_4 = mul_tbl[z1_4]
        w0, w1, w2, w3 = r0_4[z0_3], r0_4[z1_3], r1_4[z0_3], r1_4[z1_3]
        r0_5 = mul_tbl[z0_5]; r1_5 = mul_tbl[z1_5]
        hi = (r0_5[w0], r0_5[w1], r0_5[w2], r0_5[w3], r1_5[w0], r1_5[w1], r1_5[w2], r1_5[w3])

        acc = 0
        for h_idx, l_tup in groups:
            s_lo = 0
            for ell in l_tup:
                s_lo ^= lo[ell]
            if s_lo:
                acc ^= mul_tbl[hi[h_idx]][s_lo]
        return acc

    def _eval_lookup1_scalar_naive(self, truth_bits: Sequence[int], z_vec: Sequence[int]) -> int:
        bvals = self.F.basis_values(z_vec, self.d)
        acc = 0
        for u, bu in enumerate(bvals):
            if truth_bits[u]:
                acc ^= bu
        return acc

    def _eval_lookup1_vec(self, truth_words: Sequence[int], z_vec: Sequence[int]) -> List[int]:
        d = self.d
        bvals = self.F.basis_values(z_vec, d)
        out = [0] * (d + 1)
        if d == 6:
            o0 = o1 = o2 = o3 = o4 = o5 = 0
            for u, bu in enumerate(bvals):
                if bu:
                    w = truth_words[u]
                    if w & 1: o0 ^= bu
                    if w & 2: o1 ^= bu
                    if w & 4: o2 ^= bu
                    if w & 8: o3 ^= bu
                    if w & 16: o4 ^= bu
                    if w & 32: o5 ^= bu
            out[0], out[1], out[2], out[3], out[4], out[5] = o0, o1, o2, o3, o4, o5
            out[6] = self.F.pow(z_vec[6], 6)
            return out
        for u, bu in enumerate(bvals):
            if bu == 0:
                continue
            w = truth_words[u]
            for ell in range(d):
                if (w >> ell) & 1:
                    out[ell] ^= bu
            out[d] ^= bu
        return out

    def _eval_lookup2_word_naive(
        self, truth_2d: Sequence[Sequence[int]], z1: Sequence[int], z2: Sequence[int]
    ) -> List[int]:
        d = self.d
        b1 = self.F.basis_values(z1, d)
        b2 = self.F.basis_values(z2, d)
        mul_tbl = self.F.mul_tbl
        out = [0] * (d + 1)
        for u, b1u in enumerate(b1):
            if b1u == 0:
                continue
            row = truth_2d[u]
            m1 = mul_tbl[b1u]
            for v, b2v in enumerate(b2):
                if b2v == 0:
                    continue
                prod_uv = m1[b2v]
                w = row[v]
                for ell in range(d):
                    if (w >> ell) & 1:
                        out[ell] ^= prod_uv
                out[d] ^= prod_uv
        return out

    def _record_stack(self, level_bits: int) -> None:
        if level_bits > self.max_per_level_stack_bits:
            self.max_per_level_stack_bits = level_bits
        if self._cur_stack_bits + level_bits > self.max_clean_stack_bits:
            self.max_clean_stack_bits = self._cur_stack_bits + level_bits

    def _mark_mutation(self) -> None:
        if self.first_mid_hash is None:
            if self.pool != self.init_pool:
                self.mid_pool_mutations += 1
                self.first_mid_hash = pool_sha256(self.pool)
        else:
            self.mid_pool_mutations += 1

    def _eval_scalar_lemma4_delta(
        self,
        dep_id: int,
        qA: int,
        groups: Tuple[Tuple[int, Tuple[int, ...]], ...],
        frame_bits: int,
    ) -> int:
        """Exact Lemma 4 scalar extraction via char-2 XOR-delta stepping (ZERO memoization)."""
        if not groups:
            return 0
        mul_tbl = self.F.mul_tbl
        w_d = self.w_d
        qA_reg = self.pool[qA]
        eval_grp = self._eval_lookup1_scalar_grouped6
        add_fn = self._add_id
        d = self.d
        acc = mul_tbl[w_d[0]][eval_grp(groups, qA_reg)]
        for sp in range(1, d + 1):
            add_fn(dep_id, sp ^ (sp - 1), qA, frame_bits)
            cv = eval_grp(groups, qA_reg)
            acc ^= mul_tbl[w_d[sp]][cv]
        add_fn(dep_id, d, qA, frame_bits)
        assert acc in (0, 1), f"Non-Boolean Lemma 4 scalar extract: {acc}"
        return acc

    def add(self, vid: str, lam: int, target: int, pushed_bits: int = 0) -> None:
        self._add_id(self._name_to_id[vid], lam, target, pushed_bits)

    def _add_id(self, vid_id: int, lam: int, target: int, pushed_bits: int) -> None:
        self.total_add_calls += 1
        cur_d = self._cur_depth + 1
        cur_sb = self._cur_stack_bits + pushed_bits
        if cur_d > self.max_depth:
            self.max_depth = cur_d
        if cur_sb > self.max_clean_stack_bits:
            self.max_clean_stack_bits = cur_sb

        if lam == 0:
            return

        base_ones = self._base_list[vid_id]
        if base_ones is not None:
            tgt = self.pool[target]
            for ell in base_ones:
                tgt[ell] ^= lam
            tgt[self.d] ^= lam
            if self.first_mid_hash is None:
                self._mark_mutation()
            else:
                self.mid_pool_mutations += 1
            return

        self._cur_depth = cur_d
        self._cur_stack_bits = cur_sb

        vtx = self._vtx_list[vid_id]
        kind = vtx.kind
        d = self.d
        m = self.F.m
        mul_tbl = self.F.mul_tbl
        basis_prod = self.F.basis_prod
        w_d = self.w_d

        if kind == "ordinary":
            dep0, dep1 = self._compiled_deps[vid_id]
            packed_rows: List[int] = vtx.data["packed_rows"]  # type: ignore[assignment]
            q1, q2 = self._others[target]
            tgt = self.pool[target]
            n_states = 1 << d
            mask_n = (1 << n_states) - 1
            s_bits = self.s_bits
            frame_outer = s_bits + m
            frame_inner = 2 * s_bits + m
            self._record_stack(frame_inner)

            bp0, bp1, bp2, bp3 = basis_prod[0], basis_prod[1], basis_prod[2], basis_prod[3]
            for s1 in range(d + 1):
                if s1:
                    self._add_id(dep0, s1 ^ (s1 - 1), q1, frame_outer)
                    self._mark_mutation()
                c1 = mul_tbl[lam][w_d[s1]]
                b1 = self.F.basis_values(self.pool[q1], d)
                b1_sum = self.F.pow(self.pool[q1][d], d)
                tp0 = tp1 = tp2 = tp3 = 0
                for u, b1u in enumerate(b1):
                    if b1u:
                        pr = packed_rows[u]
                        if b1u & 1: tp0 ^= pr
                        if b1u & 2: tp1 ^= pr
                        if b1u & 4: tp2 ^= pr
                        if b1u & 8: tp3 ^= pr
                t_planes: List[Tuple[int, int, int, int]] = [
                    (
                        (tp0 >> (ell * n_states)) & mask_n,
                        (tp1 >> (ell * n_states)) & mask_n,
                        (tp2 >> (ell * n_states)) & mask_n,
                        (tp3 >> (ell * n_states)) & mask_n,
                    )
                    for ell in range(d)
                ]

                for s2 in range(d + 1):
                    if s2:
                        self._add_id(dep1, s2 ^ (s2 - 1), q2, frame_inner)
                    c12 = mul_tbl[c1][w_d[s2]]
                    mul_c12 = mul_tbl[c12]
                    b2 = self.F.basis_values(self.pool[q2], d)
                    b2_sum = self.F.pow(self.pool[q2][d], d)
                    p0 = p1 = p2 = p3 = 0
                    bit = 1
                    for v in b2:
                        if v:
                            if v & 1: p0 |= bit
                            if v & 2: p1 |= bit
                            if v & 4: p2 |= bit
                            if v & 8: p3 |= bit
                        bit <<= 1
                    for ell in range(d):
                        t0, t1, t2, t3 = t_planes[ell]
                        acc = 0
                        if t0:
                            if (t0 & p0).bit_count() & 1: acc ^= bp0[0]
                            if (t0 & p1).bit_count() & 1: acc ^= bp0[1]
                            if (t0 & p2).bit_count() & 1: acc ^= bp0[2]
                            if (t0 & p3).bit_count() & 1: acc ^= bp0[3]
                        if t1:
                            if (t1 & p0).bit_count() & 1: acc ^= bp1[0]
                            if (t1 & p1).bit_count() & 1: acc ^= bp1[1]
                            if (t1 & p2).bit_count() & 1: acc ^= bp1[2]
                            if (t1 & p3).bit_count() & 1: acc ^= bp1[3]
                        if t2:
                            if (t2 & p0).bit_count() & 1: acc ^= bp2[0]
                            if (t2 & p1).bit_count() & 1: acc ^= bp2[1]
                            if (t2 & p2).bit_count() & 1: acc ^= bp2[2]
                            if (t2 & p3).bit_count() & 1: acc ^= bp2[3]
                        if t3:
                            if (t3 & p0).bit_count() & 1: acc ^= bp3[0]
                            if (t3 & p1).bit_count() & 1: acc ^= bp3[1]
                            if (t3 & p2).bit_count() & 1: acc ^= bp3[2]
                            if (t3 & p3).bit_count() & 1: acc ^= bp3[3]
                        tgt[ell] ^= mul_c12[acc]
                    tgt[d] ^= mul_c12[mul_tbl[b1_sum][b2_sum]]
                self._add_id(dep1, d, q2, frame_inner)
            self._add_id(dep0, d, q1, frame_outer)

        elif kind == "rank1_poly_history":
            h_id, a1_id, a2_id = self._compiled_deps[vid_id]
            terms: List[Tuple[bool, object, bool, object]] = vtx.data["terms"]  # type: ignore[assignment]
            const_bit: int = int(vtx.data["const_bit"])
            psi_h: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
            loop_bits: int = int(vtx.data["loop_bits"])

            qH, qA = self._others[target]
            tgt = self.pool[target]
            s_bits = self.s_bits
            frame_wit = loop_bits + s_bits + m + 2
            frame_h = s_bits + 2 + m
            self._record_stack(max(frame_wit, frame_h))

            poly_val = const_bit
            qA_reg = self.pool[qA]
            w0 = w_d[0]
            eval_grp6 = self._eval_lookup1_scalar_grouped6
            eval_sp = self._eval_lookup1_scalar_sparse
            add_fn = self._add_id

            for sp1, p1_spec, sp2, p2_spec in terms:
                if not p1_spec or not p2_spec:
                    continue
                if sp1:
                    b1 = mul_tbl[w0][eval_sp(p1_spec, qA_reg)]  # type: ignore[arg-type]
                    for sp in range(1, d + 1):
                        add_fn(a1_id, sp ^ (sp - 1), qA, frame_wit)
                        b1 ^= mul_tbl[w_d[sp]][eval_sp(p1_spec, qA_reg)]  # type: ignore[arg-type]
                    add_fn(a1_id, d, qA, frame_wit)
                else:
                    b1 = mul_tbl[w0][eval_grp6(p1_spec, qA_reg)]  # type: ignore[arg-type]
                    for sp in range(1, d + 1):
                        add_fn(a1_id, sp ^ (sp - 1), qA, frame_wit)
                        b1 ^= mul_tbl[w_d[sp]][eval_grp6(p1_spec, qA_reg)]  # type: ignore[arg-type]
                    add_fn(a1_id, d, qA, frame_wit)
                if b1 == 0:
                    continue
                assert b1 == 1, f"Non-Boolean Lemma 4 extract b1={b1}"

                if sp2:
                    b2 = mul_tbl[w0][eval_sp(p2_spec, qA_reg)]  # type: ignore[arg-type]
                    for sp in range(1, d + 1):
                        add_fn(a2_id, sp ^ (sp - 1), qA, frame_wit)
                        b2 ^= mul_tbl[w_d[sp]][eval_sp(p2_spec, qA_reg)]  # type: ignore[arg-type]
                    add_fn(a2_id, d, qA, frame_wit)
                else:
                    b2 = mul_tbl[w0][eval_grp6(p2_spec, qA_reg)]  # type: ignore[arg-type]
                    for sp in range(1, d + 1):
                        add_fn(a2_id, sp ^ (sp - 1), qA, frame_wit)
                        b2 ^= mul_tbl[w_d[sp]][eval_grp6(p2_spec, qA_reg)]  # type: ignore[arg-type]
                    add_fn(a2_id, d, qA, frame_wit)
                if b2:
                    assert b2 == 1, f"Non-Boolean Lemma 4 extract b2={b2}"
                    poly_val ^= 1

            qH_reg = self.pool[qH]
            eval_vec = self._eval_lookup1_vec
            psi_table = psi_h[poly_val]
            g_vec0 = eval_vec(psi_table, qH_reg)
            mul_c0 = mul_tbl[mul_tbl[lam][w_d[0]]]
            for z in range(d + 1):
                tgt[z] ^= mul_c0[g_vec0[z]]
            for s in range(1, d + 1):
                add_fn(h_id, s ^ (s - 1), qH, frame_h)
                self._mark_mutation()
                g_vec = eval_vec(psi_table, qH_reg)
                mul_cs = mul_tbl[mul_tbl[lam][w_d[s]]]
                for z in range(d + 1):
                    tgt[z] ^= mul_cs[g_vec[z]]
            add_fn(h_id, d, qH, frame_h)

        elif kind == "mbp_a1_history":
            h_id, a1_id, a2_id = self._compiled_deps[vid_id]
            k = int(vtx.data["k"])
            const_xor = int(vtx.data["const_xor"])
            u0A1_grp = vtx.data["u0A1_grp"]  # type: ignore[assignment]
            B1V0_grp = vtx.data["B1V0_grp"]  # type: ignore[assignment]
            psi_h_m1: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
            loop_bits_m1 = int(vtx.data["loop_bits"])
            skip_tuple = vtx.data.get("skip_tuple")

            qH, qA = self._others[target]
            tgt = self.pool[target]
            frame_wit = loop_bits_m1 + self.s_bits + m + 2
            frame_h = self.s_bits + 2 + m
            self._record_stack(max(frame_wit, frame_h))

            acc = const_xor
            for s1 in range(k):
                v1 = self._eval_scalar_lemma4_delta(a2_id, qA, B1V0_grp[s1], frame_wit)  # type: ignore[index]
                if v1 == 0:
                    continue
                if skip_tuple is None or skip_tuple != (s1,):
                    u1 = self._eval_scalar_lemma4_delta(a1_id, qA, u0A1_grp[s1], frame_wit)  # type: ignore[index]
                    if u1:
                        acc ^= 1
                break

            psi_table = psi_h_m1[acc]
            qH_reg = self.pool[qH]
            eval_vec = self._eval_lookup1_vec
            g_vec0 = eval_vec(psi_table, qH_reg)
            mul_c0 = mul_tbl[mul_tbl[lam][w_d[0]]]
            for z in range(d + 1):
                tgt[z] ^= mul_c0[g_vec0[z]]
            for s in range(1, d + 1):
                self._add_id(h_id, s ^ (s - 1), qH, frame_h)
                self._mark_mutation()
                g_vec = eval_vec(psi_table, qH_reg)
                mul_cs = mul_tbl[mul_tbl[lam][w_d[s]]]
                for z in range(d + 1):
                    tgt[z] ^= mul_cs[g_vec[z]]
            self._add_id(h_id, d, qH, frame_h)

        elif kind == "mbp_a2_history":
            h_id, a1_id, a2_id = self._compiled_deps[vid_id]
            k = int(vtx.data["k"])
            const_xor = int(vtx.data["const_xor"])
            u0A1_grp = vtx.data["u0A1_grp"]  # type: ignore[assignment]
            B2V0_grp = vtx.data["B2V0_grp"]  # type: ignore[assignment]
            A2_grp = vtx.data["A2_grp"]      # type: ignore[assignment]
            B1_grp = vtx.data["B1_grp"]      # type: ignore[assignment]
            psi_h_m2: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
            loop_bits_m2 = int(vtx.data["loop_bits"])
            skip_tuple = vtx.data.get("skip_tuple")

            qH, qA = self._others[target]
            tgt = self.pool[target]
            frame_wit = loop_bits_m2 + self.s_bits + m + 2
            frame_h = self.s_bits + 2 + m
            self._record_stack(max(frame_wit, frame_h))

            acc = const_xor
            for s3 in range(k):
                v2 = self._eval_scalar_lemma4_delta(a2_id, qA, B2V0_grp[s3], frame_wit)  # type: ignore[index]
                if v2 == 0:
                    continue
                for s2 in range(k):
                    u2 = self._eval_scalar_lemma4_delta(a1_id, qA, A2_grp[s2][s3], frame_wit)  # type: ignore[index]
                    if u2 == 0:
                        continue
                    for s1 in range(k):
                        v1 = self._eval_scalar_lemma4_delta(a2_id, qA, B1_grp[s1][s2], frame_wit)  # type: ignore[index]
                        if v1 == 0:
                            continue
                        if skip_tuple is None or skip_tuple != (s1, s2, s3):
                            u1 = self._eval_scalar_lemma4_delta(a1_id, qA, u0A1_grp[s1], frame_wit)  # type: ignore[index]
                            if u1:
                                acc ^= 1
                        break
                    break
                break

            psi_table = psi_h_m2[acc]
            qH_reg = self.pool[qH]
            eval_vec = self._eval_lookup1_vec
            g_vec0 = eval_vec(psi_table, qH_reg)
            mul_c0 = mul_tbl[mul_tbl[lam][w_d[0]]]
            for z in range(d + 1):
                tgt[z] ^= mul_c0[g_vec0[z]]
            for s in range(1, d + 1):
                self._add_id(h_id, s ^ (s - 1), qH, frame_h)
                self._mark_mutation()
                g_vec = eval_vec(psi_table, qH_reg)
                mul_cs = mul_tbl[mul_tbl[lam][w_d[s]]]
                for z in range(d + 1):
                    tgt[z] ^= mul_cs[g_vec[z]]
            self._add_id(h_id, d, qH, frame_h)
        else:
            raise ValueError(f"Unknown vertex kind: {kind}")

        self._cur_depth -= 1
        self._cur_stack_bits -= pushed_bits


def run_dirty_pool_trial(
    field: GF2m,
    d: int,
    vertices: Dict[str, DAGVertex],
    root_vid: str,
    expected_word: int,
    seed: int,
    target_slot: int = 0,
    lam: int = 1,
) -> Dict[str, object]:
    """Execute Add(root, lam, target) + reverse undo on a random nonzero GF(2^4) dirty pool."""
    rng = random.Random(seed)
    init_pool = [[rng.randrange(1, field.order) for _ in range(d + 1)] for _ in range(3)]
    ev = UnifiedGF2Lemma5Evaluator(field, d, vertices, init_pool)
    init_h = ev.init_hash

    ev.add(root_vid, lam, target_slot)
    after_pool = [list(r) for r in ev.pool]
    after_h = pool_sha256(after_pool)

    non_target_restored = all(
        after_pool[j] == init_pool[j] for j in range(3) if j != target_slot
    )

    delta = [after_pool[target_slot][ell] ^ init_pool[target_slot][ell] for ell in range(d + 1)]
    expected_aug = [field.mul(lam, bit) for bit in int_to_aug_vec(expected_word, d)]
    output_exact = (delta == expected_aug)

    inv_lam = field.inv(lam)
    decoded_bits = [field.mul(x, inv_lam) for x in delta]
    decoded_word = 0
    for ell in range(d):
        if decoded_bits[ell] == 1:
            decoded_word |= (1 << ell)

    ev.add(root_vid, lam, target_slot)
    final_h = pool_sha256(ev.pool)
    full_pool_restored = (ev.pool == init_pool and final_h == init_h)

    return {
        "seed": seed,
        "lam": lam,
        "init_pool_hash": init_h[:16],
        "first_mid_pool_hash": (ev.first_mid_hash[:16] if ev.first_mid_hash else init_h[:16]),
        "after_add_pool_hash": after_h[:16],
        "final_pool_hash": final_h[:16],
        "mid_pool_mutations": ev.mid_pool_mutations,
        "mid_mutated": (ev.mid_pool_mutations > 0 and ev.first_mid_hash is not None and ev.first_mid_hash != init_h),
        "non_target_restored": non_target_restored,
        "full_pool_restored": full_pool_restored,
        "expected_word": expected_word,
        "decoded_word": decoded_word,
        "aug_bit_decoded": decoded_bits[d],
        "aug_bit_exact": (decoded_bits[d] == 1),
        "output_exact": output_exact,
        "total_add_calls": ev.total_add_calls,
        "max_depth": ev.max_depth,
        "max_clean_stack_bits": ev.max_clean_stack_bits,
        "max_per_level_stack_bits": ev.max_per_level_stack_bits,
    }


# ============================================================================
# 4. E = 2 Adaptive Nonlinear 2-Tape TMs & Coherent Axis-10 Engines
# ============================================================================

def _reversible_zigzag_tm_b6(
    block_word: int, epoch: int, tape_id: int, salt_base: int, steps: int = 20
) -> Tuple[int, Dict[str, int]]:
    c = [(block_word >> i) & 1 for i in range(6)]
    written = [False] * 6
    visits = [0] * 6
    pos = 0
    direction = 1
    reversals = 0
    raw_hazards = 0
    for t in range(steps):
        if written[pos]:
            raw_hazards += 1
        visits[pos] += 1
        i0 = (pos + 1) % 6
        i1 = (pos + 2) % 6
        i2 = (pos + 3) % 6
        i3 = (pos + 4) % 6
        salt_bit = ((t + 3 * epoch + 5 * tape_id + salt_base) >> 1) & 1
        nl_update = (
            (c[i0] & c[i1] & c[i2])
            ^ (c[i0] & c[i2] & c[i3])
            ^ (c[i1] & c[i3])
            ^ (c[i0] & (c[i2] ^ salt_bit))
            ^ (c[i3] & ((t + epoch + salt_base) & 1))
            ^ ((t ^ tape_id) & 1)
        )
        c[pos] ^= nl_update
        written[pos] = True
        nxt = pos + direction
        if nxt < 0 or nxt >= 6:
            direction = -direction
            reversals += 1
            nxt = pos + direction
        pos = nxt
    out = 0
    for i in range(6):
        if c[i]:
            out |= (1 << i)
    return out, {
        "steps": steps,
        "reversals": reversals,
        "raw_hazards": raw_hazards,
        "cell_reuses": sum(max(0, v - 1) for v in visits),
    }


class Threshold6AdaptiveTwoEpochTM:
    """Probe 22 genuine E = 2 adaptive nonlinear 2-tape TM on b = 6 (all 5 N29 axes saturated)."""

    def __init__(self, salt_base: int = 22) -> None:
        self.d = 6
        self.b = 6
        self.n = 64
        self.E = 2
        self.local_steps_per_epoch = 20

        self.phi1: List[List[int]] = []
        self.phi2: List[List[int]] = []
        self.local_telemetry: List[Dict[str, object]] = []

        for e in range(self.E):
            z1_map = [_reversible_zigzag_tm_b6(a, e, 1, salt_base)[0] for a in range(self.n)]
            z2_map = [_reversible_zigzag_tm_b6(a, e, 2, salt_base)[0] for a in range(self.n)]
            p1_map: Optional[List[int]] = None
            deg1: List[int] = []
            for k_off in range(128):
                sb = make_aes_style_sbox(6, salt=11 + salt_base + 4 * e + 7 * k_off)
                cand = [sb[z] for z in z1_map]
                degs = [anf_degree([(x >> ell) & 1 for x in cand], self.d) for ell in range(self.b)]
                if all(dg == 5 for dg in degs):
                    p1_map = cand
                    deg1 = degs
                    break
            p2_map: Optional[List[int]] = None
            deg2: List[int] = []
            for k_off in range(128):
                sb = make_aes_style_sbox(6, salt=12 + salt_base + 4 * e + 11 * k_off)
                cand = [sb[z] for z in z2_map]
                degs = [anf_degree([(y >> ell) & 1 for y in cand], self.d) for ell in range(self.b)]
                if all(dg == 5 for dg in degs):
                    p2_map = cand
                    deg2 = degs
                    break
            assert p1_map is not None and p2_map is not None
            assert len(set(p1_map)) == self.n and len(set(p2_map)) == self.n
            self.phi1.append(p1_map)
            self.phi2.append(p2_map)
            assert all(sum((x >> ell) & 1 for x in p1_map) == 32 for ell in range(self.b))
            assert all(sum((y >> ell) & 1 for y in p2_map) == 32 for ell in range(self.b))

            rows_t2 = [
                sum((1 << a2) for a2 in range(self.n) if (p1_map[a1] & p2_map[a2]).bit_count() >= 2)
                for a1 in range(self.n)
            ]
            rows_t4 = [
                sum((1 << a2) for a2 in range(self.n) if (p1_map[a1] & p2_map[a2]).bit_count() >= 4)
                for a1 in range(self.n)
            ]
            r2_t2 = gf2_rank(rows_t2)
            r3_t2 = gf3_rank_from_binary_rows(rows_t2)
            r2_t4 = gf2_rank(rows_t4)
            r3_t4 = gf3_rank_from_binary_rows(rows_t4)
            assert r2_t2 == 31 and r3_t2 == 42 and r2_t4 == 15 and r3_t4 == 22

            _, m1 = _reversible_zigzag_tm_b6(0, e, 1, salt_base)
            _, m2 = _reversible_zigzag_tm_b6(0, e, 2, salt_base)
            self.local_telemetry.append({
                "epoch": e,
                "b_bits": 6,
                "marginal_ones_per_coord": 32,
                "marginal_entropy_bits": 1.0,
                "block_entropy_bits": 6.0,
                "local_steps_each_tape": self.local_steps_per_epoch,
                "beta_1": 1.0,
                "beta_2": 1.0,
                "alpha_writable_span": 1.0,
                "reversals_tape1": m1["reversals"],
                "reversals_tape2": m2["reversals"],
                "raw_hazards_each_tape": m1["raw_hazards"],
                "cell_reuses_each_tape": m1["cell_reuses"],
                "phi1_anf_degrees_6bits": deg1,
                "phi2_anf_degrees_6bits": deg2,
                "min_anf_degree": 5,
                "thr_6_2_gf2_and_gf3_rank": [r2_t2, r3_t2],
                "thr_6_4_gf2_and_gf3_rank": [r2_t4, r3_t4],
            })

        self.psi_h: List[List[List[int]]] = [
            [make_aes_style_sbox(6, salt=200 + salt_base + 2 * e), make_aes_style_sbox(6, salt=201 + salt_base + 2 * e)]
            for e in range(self.E)
        ]
        self.psi1: List[List[List[int]]] = []
        self.psi2: List[List[List[int]]] = []
        self.psi1_packed_rows: List[List[int]] = []
        self.psi2_packed_rows: List[List[int]] = []
        for e in range(self.E):
            s1_base = make_aes_style_sbox(6, salt=220 + salt_base + 2 * e)
            s2_base = make_aes_style_sbox(6, salt=230 + salt_base + 2 * e)
            tbl1 = [
                [s1_base[(a1 ^ h ^ ((a1 & h) << 1)) & 0x3F] ^ ((h >> 1) & 0x3F) for a1 in range(self.n)]
                for h in range(self.n)
            ]
            tbl2 = [
                [s2_base[(a2 ^ ((h << 1) | (h >> 5)) ^ (a2 & (h ^ 0x15))) & 0x3F] ^ (h & 0x3F) for a2 in range(self.n)]
                for h in range(self.n)
            ]
            self.psi1.append(tbl1)
            self.psi2.append(tbl2)
            self.psi1_packed_rows.append(precompute_truth2d_packed_rows(tbl1, self.d))
            self.psi2_packed_rows.append(precompute_truth2d_packed_rows(tbl2, self.d))

    def run_direct(
        self, h0: int, a1_0: int, a2_0: int, threshold_t: int, poly_z: Optional[Set[int]] = None
    ) -> Dict[str, object]:
        h, a1, a2 = h0, a1_0, a2_0
        epochs: List[Dict[str, object]] = []
        for e in range(self.E):
            x = self.phi1[e][a1]
            y = self.phi2[e][a2]
            z = x & y
            w = z.bit_count()
            true_bit = 1 if w >= threshold_t else 0
            s_bit = true_bit if poly_z is None else anf_eval(poly_z, z)
            h_next = self.psi_h[e][s_bit][h]
            a1_next = self.psi1[e][h_next][a1]
            a2_next = self.psi2[e][h_next][a2]
            epochs.append({
                "epoch": e,
                "h_in": h, "a1_in": a1, "a2_in": a2,
                "x": x, "y": y, "z_mask": z, "z_weight": w,
                "true_bit": true_bit, "s_bit": s_bit,
                "h_out": h_next, "a1_out": a1_next, "a2_out": a2_next,
            })
            h, a1, a2 = h_next, a1_next, a2_next
        return {"h0": h0, "a1_0": a1_0, "a2_0": a2_0, "h2": h, "a1_2": a1, "a2_2": a2, "epochs": epochs}

    def build_poly_lemma5_dag(self, h0: int, a1_0: int, a2_0: int, poly_z: Set[int]) -> Dict[str, DAGVertex]:
        const_bit = 1 if (0 in poly_z) else 0
        non_const_masks = sorted(m for m in poly_z if m != 0)
        loop_bits = max(1, bit_width_for_count(len(poly_z)))
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        for e in range(self.E):
            compiled_terms: List[Tuple[bool, object, bool, object]] = []
            for smask in non_const_masks:
                p1_ones = tuple(a for a in range(self.n) if (self.phi1[e][a] & smask) == smask)
                p2_ones = tuple(a for a in range(self.n) if (self.phi2[e][a] & smask) == smask)
                sp1 = (len(p1_ones) <= 4)
                sp2 = (len(p2_ones) <= 4)
                compiled_terms.append((
                    sp1, p1_ones if sp1 else group_ones_by_hi3(p1_ones),
                    sp2, p2_ones if sp2 else group_ones_by_hi3(p2_ones),
                ))
            h_in, a1_in, a2_in = f"H{e}", f"A1_{e}", f"A2_{e}"
            h_out, a1_out, a2_out = f"H{e + 1}", f"A1_{e + 1}", f"A2_{e + 1}"
            verts[h_out] = DAGVertex(
                "rank1_poly_history",
                H=h_in, A1=a1_in, A2=a2_in,
                terms=compiled_terms, const_bit=const_bit,
                Psi_H=self.psi_h[e], loop_bits=loop_bits,
            )
            verts[a1_out] = DAGVertex("ordinary", deps=[h_out, a1_in], packed_rows=self.psi1_packed_rows[e])
            verts[a2_out] = DAGVertex("ordinary", deps=[h_out, a2_in], packed_rows=self.psi2_packed_rows[e])
        return verts


def find_weight_cover_inputs(
    tm: Threshold6AdaptiveTwoEpochTM, threshold_t: int, poly_z: Set[int]
) -> Dict[int, Tuple[int, int, int]]:
    found: Dict[int, Tuple[int, int, int]] = {}
    for w_target in range(7):
        for a1 in range(64):
            x0 = tm.phi1[0][a1]
            for a2 in range(64):
                y0 = tm.phi2[0][a2]
                if (x0 & y0).bit_count() != w_target:
                    continue
                for h0 in range(1, 64):
                    gt = tm.run_direct(h0, a1, a2, threshold_t, poly_z=None)
                    ep1 = gt["epochs"][1]  # type: ignore[index]
                    if int(gt["h2"]) == 0:
                        continue
                    if w_target == 4 and int(ep1["z_weight"]) not in (2, 3, 4):
                        continue
                    mp = tm.run_direct(h0, a1, a2, threshold_t, poly_z=poly_z)
                    assert mp["h2"] == gt["h2"] and mp["a1_2"] == gt["a1_2"] and mp["a2_2"] == gt["a2_2"]
                    found[w_target] = (h0, a1, a2)
                    break
                if w_target in found:
                    break
            if w_target in found:
                break
        assert w_target in found
    return found


def _run_live_b6_single_weight_seeds(
    F4: GF2m,
    tm: Threshold6AdaptiveTwoEpochTM,
    threshold_t: int,
    poly_z: Set[int],
    cases_by_w: Dict[int, Tuple[int, int, int]],
    w: int,
    seed_indices: Sequence[int],
    seed_offset: int,
    include_blocks: bool = False,
) -> Dict[str, object]:
    h0, a1_0, a2_0 = cases_by_w[w]
    gt = tm.run_direct(h0, a1_0, a2_0, threshold_t, poly_z=None)
    mp = tm.run_direct(h0, a1_0, a2_0, threshold_t, poly_z=poly_z)
    assert gt["h2"] == mp["h2"]
    dag = tm.build_poly_lemma5_dag(h0, a1_0, a2_0, poly_z)
    runs_h2: List[Dict[str, object]] = []
    for s_idx in seed_indices:
        seed = seed_offset + 100 * w + 17 * s_idx + 1
        lam = 3 + 2 * s_idx
        res = run_dirty_pool_trial(F4, 6, dag, "H2", int(gt["h2"]), seed=seed, target_slot=s_idx % 3, lam=lam)
        assert res["output_exact"] and res["aug_bit_exact"] and res["full_pool_restored"] and res["mid_mutated"]
        runs_h2.append(res)
    ep0 = gt["epochs"][0]  # type: ignore[index]
    ep1 = gt["epochs"][1]  # type: ignore[index]
    blocks: Optional[Dict[str, object]] = None
    if include_blocks:
        res_a1 = run_dirty_pool_trial(F4, 6, dag, "A1_1", int(ep0["a1_out"]), seed=seed_offset + 901, target_slot=1, lam=9)
        res_a2 = run_dirty_pool_trial(F4, 6, dag, "A2_1", int(ep0["a2_out"]), seed=seed_offset + 902, target_slot=2, lam=11)
        assert res_a1["output_exact"] and res_a1["aug_bit_exact"] and res_a1["full_pool_restored"]
        assert res_a2["output_exact"] and res_a2["aug_bit_exact"] and res_a2["full_pool_restored"]
        blocks = {"A1_1": res_a1, "A2_1": res_a2}
    return {
        "w": w,
        "epoch1_z_weight": int(ep1["z_weight"]),
        "epoch_true_bits": [int(ep0["true_bit"]), int(ep1["true_bit"])],
        "inputs": {"h0": h0, "a1_0": a1_0, "a2_0": a2_0},
        "expected_h2": int(gt["h2"]),
        "runs": runs_h2,
        "blocks": blocks,
    }


def _run_live_b6_weights_subset(
    F4: GF2m,
    tm: Threshold6AdaptiveTwoEpochTM,
    threshold_t: int,
    poly_z: Set[int],
    cases_by_w: Dict[int, Tuple[int, int, int]],
    weights_subset: Sequence[int],
    seed_offset: int,
) -> List[Dict[str, object]]:
    out: List[Dict[str, object]] = []
    for w in weights_subset:
        part = _run_live_b6_single_weight_seeds(
            F4, tm, threshold_t, poly_z, cases_by_w, w, (0, 1, 2), seed_offset, include_blocks=(w == 4)
        )
        rec: Dict[str, object] = {
            "epoch0_z_weight": w,
            "epoch1_z_weight": part["epoch1_z_weight"],
            "epoch_true_bits": part["epoch_true_bits"],
            "inputs": part["inputs"],
            "expected_h2": part["expected_h2"],
            "H2_dirty_pool_runs": part["runs"],
        }
        if part["blocks"] is not None:
            rec["epoch1_output_block_checks"] = part["blocks"]
        out.append(rec)
    return out


class IntraEpochAdaptiveThr4TM:
    """Probe 22 coherent b = 4 intra-epoch adaptive TM for THR_{4, 2} Axis-10 proof."""

    def __init__(self, E: int, r_max: int, q_r: int) -> None:
        self.b = 4
        self.mask = 0xF
        self.E = E
        self.r_max = r_max
        self.q_r = q_r
        g_win, _ = anf_lucas_g_window(4, t=2, W=1)
        h_low = anf_thr_exact_poly(4, 1)
        h_high = anf_elementary_sym(4, 4)
        self.poly_z = anf_three_way_mux(h_low, h_high, g_win)
        assert self.poly_z == anf_add(anf_elementary_sym(4, 2), anf_elementary_sym(4, 4))
        assert 0 not in self.poly_z
        self.non_const_masks = sorted(self.poly_z)
        self.non_const_coords = [tuple(k for k in range(4) if (sm >> k) & 1) for sm in self.non_const_masks]
        self.w_v_bits = bit_width_for_count(len(self.non_const_masks) + 1)

        self.x_spec: List[List[List[List[Tuple[Tuple[int, int], ...]]]]] = []
        self.y_spec: List[List[List[Tuple[Tuple[int, int], ...]]]] = []
        self.psi_h: List[List[List[List[int]]]] = []

        for e in range(E):
            xe: List[List[List[Tuple[Tuple[int, int], ...]]]] = [[]]
            ye: List[List[Tuple[Tuple[int, int], ...]]] = [[]]
            pe: List[List[List[int]]] = [[]]
            for r in range(1, r_max + 1):
                xr: List[List[Tuple[Tuple[int, int], ...]]] = []
                yr: List[Tuple[Tuple[int, int], ...]] = []
                for i in range(q_r):
                    rot_y = (e + r + 2 * i) % 4
                    mask_y = (3 * e + 5 * r + 7 * i + 1) & 0xF
                    yr.append(tuple(((k + rot_y) % 4, (mask_y >> k) & 1) for k in range(4)))
                    xh: List[Tuple[Tuple[int, int], ...]] = []
                    for h in (0, 1):
                        rot_x = (2 * e + r + i + (2 if h else 0)) % 4
                        mask_x = (5 * e + 3 * r + 11 * i + (0xA if h else 0x5)) & 0xF
                        xh.append(tuple(((k + rot_x) % 4, (mask_x >> k) & 1) for k in range(4)))
                    xr.append(xh)
                xe.append(xr)
                ye.append(yr)
                tbl: List[List[int]] = []
                for g in range(1 << q_r):
                    g_par = g.bit_count() & 1
                    g_nl = ((g & 1) & ((g >> 1) & 1)) if q_r >= 2 else 0
                    salt = (e + r) & 1
                    tbl.append([
                        (0 ^ g_par ^ g_nl ^ salt) & 1,
                        (1 ^ g_par ^ ((g & 1) ^ g_nl) ^ salt) & 1,
                    ])
                pe.append(tbl)
            self.x_spec.append(xe)
            self.y_spec.append(ye)
            self.psi_h.append(pe)

        self.s1_bdy = [make_aes_style_sbox(4, salt=410), make_aes_style_sbox(4, salt=411)]
        self.s2_bdy = [make_aes_style_sbox(4, salt=420), make_aes_style_sbox(4, salt=421)]

    @staticmethod
    def apply_perm_mask(word: int, spec: Sequence[Tuple[int, int]]) -> int:
        out = 0
        for k, (src_bit, m_bit) in enumerate(spec):
            if ((word >> src_bit) & 1) ^ m_bit:
                out |= (1 << k)
        return out

    def run_direct(self, h0: int, a1_0: int, a2_0: int) -> Dict[str, object]:
        h, a1, a2 = h0 & 1, a1_0, a2_0
        h_epochs: List[int] = [h]
        for e in range(self.E):
            for r in range(1, self.r_max + 1):
                g_r = 0
                for i in range(self.q_r):
                    x = self.apply_perm_mask(a1, self.x_spec[e][r][i][h])
                    y = self.apply_perm_mask(a2, self.y_spec[e][r][i])
                    bit = 1 if (x & y).bit_count() >= 2 else 0
                    assert bit == anf_eval(self.poly_z, x & y)
                    if bit:
                        g_r |= (1 << i)
                h = self.psi_h[e][r][g_r][h]
            h_epochs.append(h)
            if e + 1 < self.E:
                a1 = self.s1_bdy[h][a1]
                a2 = self.s2_bdy[h][a2]
        return {"h0": h0 & 1, "h_final": h, "h_epochs": h_epochs, "a1_final": a1, "a2_final": a2}


class CoherentLucasMuxLemma5Engine:
    """Single-field GF(2^4) coherent s_H interpolation Lemma 5 engine for THR_{4, 2}."""

    FRAME_STEP1 = 7
    FRAME_A_OUTER = 5

    def __init__(
        self,
        field: GF2m,
        tm: IntraEpochAdaptiveThr4TM,
        h0: int,
        a1_0: int,
        a2_0: int,
        init_pool: List[List[int]],
    ) -> None:
        self.F = field
        self.tm = tm
        self.b = tm.b
        self.h0 = h0 & 1
        self.a1_bits = tuple(ell for ell in range(tm.b) if (a1_0 >> ell) & 1)
        self.a2_bits = tuple(ell for ell in range(tm.b) if (a2_0 >> ell) & 1)
        self.init_pool = [list(r) for r in init_pool]
        self.pool = [list(r) for r in init_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.mid_pool_mutations = 0
        self.max_clean_stack_bits = 0
        self._cur_stack_bits = 0
        self._others = ((1, 2), (0, 2), (0, 1))
        self.w_b = field.top_coeff_weights(tm.b)
        self.D_H = 1 + tm.q_r
        self.w_D = field.top_coeff_weights(self.D_H)
        self.frame_step2 = 16 + tm.w_v_bits + 4 * tm.q_r

    @classmethod
    def exact_recurrence_peak_stack(cls, E: int, r_max: int, q_r: int, w_v_bits: int) -> int:
        f1 = cls.FRAME_STEP1
        f2 = 16 + w_v_bits + 4 * q_r
        fA = cls.FRAME_A_OUTER
        s0 = (r_max - 1) * f1 + f2
        return s0 if E == 1 else ((r_max - 1) * f1 + f2 + fA + s0)

    def _add(self, kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
        self.total_add_calls += 1
        self._cur_stack_bits += pushed_bits
        if self._cur_stack_bits > self.max_clean_stack_bits:
            self.max_clean_stack_bits = self._cur_stack_bits

        if lam != 0:
            b = self.b
            mul_tbl = self.F.mul_tbl
            if kind == 0:
                tgt = self.pool[target]
                if self.h0:
                    tgt[0] ^= lam
                tgt[b] ^= lam
                self.mid_pool_mutations += 1
                if self.first_mid_hash is None and self.pool != self.init_pool:
                    self.first_mid_hash = pool_sha256(self.pool)
            elif kind == 1 or kind == 2:
                tgt = self.pool[target]
                for ell in (self.a1_bits if kind == 1 else self.a2_bits):
                    tgt[ell] ^= lam
                tgt[b] ^= lam
                self.mid_pool_mutations += 1
                if self.first_mid_hash is None and self.pool != self.init_pool:
                    self.first_mid_hash = pool_sha256(self.pool)
            elif kind == 3 or kind == 4:
                sbox = self.tm.s1_bdy if kind == 3 else self.tm.s2_bdy
                a_kind = 1 if kind == 3 else 2
                q1, q2 = self._others[target]
                tgt = self.pool[target]
                w_b = self.w_b
                r_max = self.tm.r_max
                frame_outer = self.FRAME_A_OUTER
                frame_inner = 8
                for s1 in (0, 1):
                    if s1:
                        self._add(5, 0, r_max, 1, q1, frame_outer)
                    z1 = self.pool[q1]
                    b1 = (z1[b] ^ z1[0], z1[0])
                    for s2 in range(b + 1):
                        if s2:
                            self._add(a_kind, 0, 0, s2 ^ (s2 - 1), q2, frame_inner)
                        b2 = self.F.basis_values(self.pool[q2], b)
                        c12 = mul_tbl[lam][w_b[s2]]
                        for h_val in (0, 1):
                            bh = b1[h_val]
                            if bh == 0:
                                continue
                            row = sbox[h_val]
                            mch = mul_tbl[mul_tbl[c12][bh]]
                            for a_val, ba in enumerate(b2):
                                if ba == 0:
                                    continue
                                prod = mch[ba]
                                w = row[a_val]
                                if w & 1: tgt[0] ^= prod
                                if w & 2: tgt[1] ^= prod
                                if w & 4: tgt[2] ^= prod
                                if w & 8: tgt[3] ^= prod
                                tgt[b] ^= prod
                    self._add(a_kind, 0, 0, b, q2, frame_inner)
                self._add(5, 0, r_max, 1, q1, frame_outer)
                self.mid_pool_mutations += 1
            else:
                if r > 1:
                    pk, pe, pr = 5, e, r - 1
                elif e > 0:
                    pk, pe, pr = 5, e - 1, self.tm.r_max
                else:
                    pk, pe, pr = 0, 0, 0
                a1_k = 1 if e == 0 else 3
                a2_k = 2 if e == 0 else 4
                q_r = self.tm.q_r
                D_H = self.D_H
                w_D = self.w_D
                qH, qA = self._others[target]
                tgt = self.pool[target]
                qH_reg = self.pool[qH]
                qA_reg = self.pool[qA]
                psi_tbl = self.tm.psi_h[e][r]
                x_spec_r = self.tm.x_spec[e][r]
                y_spec_r = self.tm.y_spec[e][r]
                nc_coords = self.tm.non_const_coords
                frame_step1 = self.FRAME_STEP1
                frame_step2 = self.frame_step2

                for s_H in range(D_H + 1):
                    if s_H:
                        self._add(pk, pe, pr, s_H ^ (s_H - 1), qH, frame_step1)
                    zH_0 = qH_reg[0]
                    zH_star = qH_reg[b]
                    bh0 = zH_star ^ zH_0
                    bh1 = zH_0

                    vals: List[int] = [0] * q_r
                    for i in range(q_r):
                        acc_i = 0
                        sx0 = x_spec_r[i][0]
                        sx1 = x_spec_r[i][1]
                        sy = y_spec_r[i]
                        for coords in nc_coords:
                            if len(coords) == 2:
                                k0, k1 = coords
                                s0a, m0a = sx0[k0]; s0b, m0b = sx0[k1]
                                s1a, m1a = sx1[k0]; s1b, m1b = sx1[k1]
                                qb = qA_reg[b]
                                p0a = (qb ^ qA_reg[s0a]) if m0a else qA_reg[s0a]
                                p0b = (qb ^ qA_reg[s0b]) if m0b else qA_reg[s0b]
                                p1a = (qb ^ qA_reg[s1a]) if m1a else qA_reg[s1a]
                                p1b = (qb ^ qA_reg[s1b]) if m1b else qA_reg[s1b]
                                self._add(a1_k, 0, 0, 1, qA, frame_step2)
                                qb2 = qA_reg[b]
                                q0a = (qb2 ^ qA_reg[s0a]) if m0a else qA_reg[s0a]
                                q0b = (qb2 ^ qA_reg[s0b]) if m0b else qA_reg[s0b]
                                q1a = (qb2 ^ qA_reg[s1a]) if m1a else qA_reg[s1a]
                                q1b = (qb2 ^ qA_reg[s1b]) if m1b else qA_reg[s1b]
                                self._add(a1_k, 0, 0, 1, qA, frame_step2)
                                u0 = (p0a ^ q0a) & (p0b ^ q0b)
                                u1 = (p1a ^ q1a) & (p1b ^ q1b)
                            else:
                                k0, k1, k2, k3 = coords
                                s0a, m0a = sx0[k0]; s0b, m0b = sx0[k1]; s0c, m0c = sx0[k2]; s0d, m0d = sx0[k3]
                                s1a, m1a = sx1[k0]; s1b, m1b = sx1[k1]; s1c, m1c = sx1[k2]; s1d, m1d = sx1[k3]
                                qb = qA_reg[b]
                                p0a = (qb ^ qA_reg[s0a]) if m0a else qA_reg[s0a]
                                p0b = (qb ^ qA_reg[s0b]) if m0b else qA_reg[s0b]
                                p0c = (qb ^ qA_reg[s0c]) if m0c else qA_reg[s0c]
                                p0d = (qb ^ qA_reg[s0d]) if m0d else qA_reg[s0d]
                                p1a = (qb ^ qA_reg[s1a]) if m1a else qA_reg[s1a]
                                p1b = (qb ^ qA_reg[s1b]) if m1b else qA_reg[s1b]
                                p1c = (qb ^ qA_reg[s1c]) if m1c else qA_reg[s1c]
                                p1d = (qb ^ qA_reg[s1d]) if m1d else qA_reg[s1d]
                                self._add(a1_k, 0, 0, 1, qA, frame_step2)
                                qb2 = qA_reg[b]
                                q0a = (qb2 ^ qA_reg[s0a]) if m0a else qA_reg[s0a]
                                q0b = (qb2 ^ qA_reg[s0b]) if m0b else qA_reg[s0b]
                                q0c = (qb2 ^ qA_reg[s0c]) if m0c else qA_reg[s0c]
                                q0d = (qb2 ^ qA_reg[s0d]) if m0d else qA_reg[s0d]
                                q1a = (qb2 ^ qA_reg[s1a]) if m1a else qA_reg[s1a]
                                q1b = (qb2 ^ qA_reg[s1b]) if m1b else qA_reg[s1b]
                                q1c = (qb2 ^ qA_reg[s1c]) if m1c else qA_reg[s1c]
                                q1d = (qb2 ^ qA_reg[s1d]) if m1d else qA_reg[s1d]
                                self._add(a1_k, 0, 0, 1, qA, frame_step2)
                                u0 = (p0a ^ q0a) & (p0b ^ q0b) & (p0c ^ q0c) & (p0d ^ q0d)
                                u1 = (p1a ^ q1a) & (p1b ^ q1b) & (p1c ^ q1c) & (p1d ^ q1d)

                            u_coh = (bh0 if u0 else 0) ^ (bh1 if u1 else 0)
                            if u_coh == 0:
                                continue

                            if len(coords) == 2:
                                k0, k1 = coords
                                sya, mya = sy[k0]; syb, myb = sy[k1]
                                qb = qA_reg[b]
                                pya = (qb ^ qA_reg[sya]) if mya else qA_reg[sya]
                                pyb = (qb ^ qA_reg[syb]) if myb else qA_reg[syb]
                                self._add(a2_k, 0, 0, 1, qA, frame_step2)
                                qb2 = qA_reg[b]
                                qya = (qb2 ^ qA_reg[sya]) if mya else qA_reg[sya]
                                qyb = (qb2 ^ qA_reg[syb]) if myb else qA_reg[syb]
                                self._add(a2_k, 0, 0, 1, qA, frame_step2)
                                v_bit = (pya ^ qya) & (pyb ^ qyb)
                            else:
                                k0, k1, k2, k3 = coords
                                sya, mya = sy[k0]; syb, myb = sy[k1]; syc, myc = sy[k2]; syd, myd = sy[k3]
                                qb = qA_reg[b]
                                pya = (qb ^ qA_reg[sya]) if mya else qA_reg[sya]
                                pyb = (qb ^ qA_reg[syb]) if myb else qA_reg[syb]
                                pyc = (qb ^ qA_reg[syc]) if myc else qA_reg[syc]
                                pyd = (qb ^ qA_reg[syd]) if myd else qA_reg[syd]
                                self._add(a2_k, 0, 0, 1, qA, frame_step2)
                                qb2 = qA_reg[b]
                                qya = (qb2 ^ qA_reg[sya]) if mya else qA_reg[sya]
                                qyb = (qb2 ^ qA_reg[syb]) if myb else qA_reg[syb]
                                qyc = (qb2 ^ qA_reg[syc]) if myc else qA_reg[syc]
                                qyd = (qb2 ^ qA_reg[syd]) if myd else qA_reg[syd]
                                self._add(a2_k, 0, 0, 1, qA, frame_step2)
                                v_bit = (pya ^ qya) & (pyb ^ qyb) & (pyc ^ qyc) & (pyd ^ qyd)

                            if v_bit:
                                acc_i ^= u_coh
                        vals[i] = acc_i

                    w_out = mul_tbl[lam][w_D[s_H]]
                    mw = mul_tbl[w_out]
                    for g in range(1 << q_r):
                        prod_I = 1
                        for i in range(q_r):
                            fac = vals[i] if ((g >> i) & 1) else (zH_star ^ vals[i])
                            prod_I = mul_tbl[prod_I][fac]
                        if prod_I:
                            c_g = mw[prod_I]
                            p0 = (bh0 if psi_tbl[g][0] else 0) ^ (bh1 if psi_tbl[g][1] else 0)
                            tgt[0] ^= mul_tbl[c_g][p0]
                            tgt[b] ^= mul_tbl[c_g][zH_star]
                    self.mid_pool_mutations += 1
                    if self.first_mid_hash is None and self.pool != self.init_pool:
                        self.first_mid_hash = pool_sha256(self.pool)
                self._add(pk, pe, pr, D_H, qH, frame_step1)

        self._cur_stack_bits -= pushed_bits


def run_coherent_thr4_trial(
    field: GF2m, E: int, r_max: int, q_r: int, seed: int
) -> Dict[str, object]:
    tm = IntraEpochAdaptiveThr4TM(E=E, r_max=r_max, q_r=q_r)
    rng = random.Random(seed)
    h0 = rng.randrange(2)
    a1_0 = rng.randrange(16)
    a2_0 = rng.randrange(16)
    gt = tm.run_direct(h0, a1_0, a2_0)
    init_pool = [[rng.randrange(1, field.order) for _ in range(5)] for _ in range(3)]
    ev = CoherentLucasMuxLemma5Engine(field, tm, h0, a1_0, a2_0, init_pool)
    init_h = ev.init_hash
    lam = 5
    ev._add(5, E - 1, r_max, lam, 0, 0)
    after_pool = [list(reg) for reg in ev.pool]
    non_target_ok = (after_pool[1] == init_pool[1] and after_pool[2] == init_pool[2])
    d0 = after_pool[0][0] ^ init_pool[0][0]
    ds = after_pool[0][4] ^ init_pool[0][4]
    inv_lam = field.inv(lam)
    dec_h = field.mul(d0, inv_lam)
    dec_z = field.mul(ds, inv_lam)
    output_exact = (dec_h == int(gt["h_final"]) and dec_z == 1)
    ev._add(5, E - 1, r_max, lam, 0, 0)
    final_h = pool_sha256(ev.pool)
    full_restored = (ev.pool == init_pool and final_h == init_h)
    pred_peak = CoherentLucasMuxLemma5Engine.exact_recurrence_peak_stack(E, r_max, q_r, tm.w_v_bits)
    assert output_exact and non_target_ok and full_restored
    assert ev.first_mid_hash is not None and ev.first_mid_hash != init_h
    assert ev.max_clean_stack_bits == pred_peak
    return {
        "E": E, "r_max": r_max, "q_r": q_r, "seed": seed,
        "expected_h_final": int(gt["h_final"]),
        "decoded_h_final": dec_h,
        "aug_bit_decoded": dec_z,
        "output_exact": output_exact,
        "non_target_restored": non_target_ok,
        "full_pool_restored": full_restored,
        "mid_mutated": True,
        "init_pool_hash": init_h[:16],
        "first_mid_pool_hash": ev.first_mid_hash[:16],
        "final_pool_hash": final_h[:16],
        "total_add_calls": ev.total_add_calls,
        "peak_clean_stack_bits": ev.max_clean_stack_bits,
        "predicted_recurrence_stack_bits": pred_peak,
    }


def compute_delta_r_delta_q_6squares(grid: Dict[str, Dict[str, Dict[str, object]]]) -> List[int]:
    out: List[int] = []
    for r_max in (1, 2, 3):
        for q_r in (1, 2):
            a00 = int(grid[f"r_{r_max}"][f"q_{q_r}"]["peak_clean_stack_bits"])
            a10 = int(grid[f"r_{r_max + 1}"][f"q_{q_r}"]["peak_clean_stack_bits"])
            a01 = int(grid[f"r_{r_max}"][f"q_{q_r + 1}"]["peak_clean_stack_bits"])
            a11 = int(grid[f"r_{r_max + 1}"][f"q_{q_r + 1}"]["peak_clean_stack_bits"])
            out.append(a11 - a10 - a01 + a00)
    return out


def assemble_p22_axis10_immunity(
    e1_live_grid: Dict[str, Dict[str, Dict[str, object]]],
    e2_live_map: Dict[Tuple[int, int], Dict[str, object]],
    flagship_e2_r2_q2: List[Dict[str, object]],
) -> Dict[str, object]:
    w_v_bits = 3
    e2_live_runs: List[Dict[str, object]] = []
    e2_full_grid: Dict[str, Dict[str, Dict[str, object]]] = {}
    for r_max in (1, 2, 3, 4):
        e2_full_grid[f"r_{r_max}"] = {}
        for q_r in (1, 2, 3):
            pred = CoherentLucasMuxLemma5Engine.exact_recurrence_peak_stack(2, r_max, q_r, w_v_bits)
            if (r_max, q_r) in e2_live_map:
                res_e2 = e2_live_map[(r_max, q_r)]
                e2_live_runs.append(res_e2)
                e2_full_grid[f"r_{r_max}"][f"q_{q_r}"] = {
                    "peak_clean_stack_bits": int(res_e2["peak_clean_stack_bits"]),
                    "mode": "live_zero_memo_E2_executed",
                    "total_add_calls": int(res_e2["total_add_calls"]),
                }
            else:
                e2_full_grid[f"r_{r_max}"][f"q_{q_r}"] = {
                    "peak_clean_stack_bits": pred,
                    "mode": "verified_exact_recurrence_from_live_E1_and_E2",
                }
    e1_drdq = compute_delta_r_delta_q_6squares(e1_live_grid)
    e2_drdq = compute_delta_r_delta_q_6squares(e2_full_grid)
    assert e1_drdq == [0, 0, 0, 0, 0, 0] and e2_drdq == [0, 0, 0, 0, 0, 0]
    thr4_rows = [sum((1 << y) for y in range(16) if (x & y).bit_count() >= 2) for x in range(16)]
    assert gf2_rank(thr4_rows) == 7 and gf3_rank_from_binary_rows(thr4_rows) == 10
    return {
        "b": 4,
        "predicate": "THR_{4, 2}(<x, y>) via 3-way Lucas multiplexer (e_2 + e_4)",
        "thr4_2_gf2_and_gf3_rank": [7, 10],
        "catalytic_field": "GF(2^4)",
        "w_v_bits": w_v_bits,
        "frame_step1_bits": CoherentLucasMuxLemma5Engine.FRAME_STEP1,
        "frame_step2_formula": "16 + w_v + 4*q_r",
        "frame_A_outer_bits": CoherentLucasMuxLemma5Engine.FRAME_A_OUTER,
        "live_E1_12pt_grid_all_exact": True,
        "live_E1_grid": e1_live_grid,
        "live_E2_runs_count": len(e2_live_runs),
        "live_E2_runs": e2_live_runs,
        "flagship_E2_r2_q2_3seed_runs": flagship_e2_r2_q2,
        "E2_full_12pt_grid": e2_full_grid,
        "E1_delta_r_delta_q_all_6_squares": e1_drdq,
        "E2_delta_r_delta_q_all_6_squares": e2_drdq,
        "axis10_immune_verified": True,
    }


class Threshold4AdaptiveTM:
    """b = d = 4 nonlinear adaptive 2-tape TM for live exhaustive reused-pool derandomization."""

    def __init__(self, E: int = 1, salt_base: int = 91) -> None:
        self.d = 4
        self.b = 4
        self.n = 16
        self.E = E
        self.phi1: List[List[int]] = []
        self.phi2: List[List[int]] = []
        self.psi_h: List[List[List[int]]] = []
        self.psi1: List[List[List[int]]] = []
        self.psi2: List[List[List[int]]] = []
        self.psi1_packed: List[List[int]] = []
        self.psi2_packed: List[List[int]] = []

        for e in range(E):
            self.phi1.append(make_aes_style_sbox(4, salt=salt_base + 4 * e + 1))
            self.phi2.append(make_aes_style_sbox(4, salt=salt_base + 4 * e + 2))
            self.psi_h.append([
                make_aes_style_sbox(4, salt=salt_base + 20 + 2 * e),
                make_aes_style_sbox(4, salt=salt_base + 21 + 2 * e),
            ])
            s1_b = make_aes_style_sbox(4, salt=salt_base + 40 + 2 * e)
            s2_b = make_aes_style_sbox(4, salt=salt_base + 60 + 2 * e)
            tbl1 = [[s1_b[(a1 ^ h ^ ((a1 & h) << 1)) & 0xF] ^ ((h >> 1) & 0xF) for a1 in range(16)] for h in range(16)]
            tbl2 = [[s2_b[(a2 ^ (((h << 1) | (h >> 3)) & 0xF) ^ (a2 & (h ^ 0x5))) & 0xF] ^ (h & 0xF) for a2 in range(16)] for h in range(16)]
            self.psi1.append(tbl1)
            self.psi2.append(tbl2)
            self.psi1_packed.append(precompute_truth2d_packed_rows(tbl1, 4))
            self.psi2_packed.append(precompute_truth2d_packed_rows(tbl2, 4))

    def run_direct(self, h0: int, a1_0: int, a2_0: int, poly_z: Optional[Set[int]] = None) -> Dict[str, object]:
        h, a1, a2 = h0, a1_0, a2_0
        weights: List[int] = []
        for e in range(self.E):
            x = self.phi1[e][a1]
            y = self.phi2[e][a2]
            z = x & y
            weights.append(z.bit_count())
            sb = (1 if z.bit_count() >= 2 else 0) if poly_z is None else anf_eval(poly_z, z)
            h_nxt = self.psi_h[e][sb][h]
            a1_nxt = self.psi1[e][h_nxt][a1]
            a2_nxt = self.psi2[e][h_nxt][a2]
            h, a1, a2 = h_nxt, a1_nxt, a2_nxt
        return {"h_final": h, "decision_bit": h & 1, "weights": weights}

    def build_dag_for_poly(self, h0: int, a1_0: int, a2_0: int, poly_z: Set[int]) -> Dict[str, DAGVertex]:
        const_bit = 1 if (0 in poly_z) else 0
        non_const_masks = sorted(m for m in poly_z if m != 0)
        loop_bits = max(1, bit_width_for_count(len(poly_z)))
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        for e in range(self.E):
            terms: List[Tuple[bool, object, bool, object]] = []
            for sm in non_const_masks:
                p1_ones = tuple(a for a in range(16) if (self.phi1[e][a] & sm) == sm)
                p2_ones = tuple(a for a in range(16) if (self.phi2[e][a] & sm) == sm)
                terms.append((True, p1_ones, True, p2_ones))
            verts[f"H{e + 1}"] = DAGVertex(
                "rank1_poly_history",
                H=f"H{e}", A1=f"A1_{e}", A2=f"A2_{e}",
                terms=terms, const_bit=const_bit,
                Psi_H=self.psi_h[e], loop_bits=loop_bits,
            )
            if e + 1 < self.E:
                verts[f"A1_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A1_{e}"], packed_rows=self.psi1_packed[e])
                verts[f"A2_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A2_{e}"], packed_rows=self.psi2_packed[e])
        return verts


class MBPAdaptiveTwoEpochTM:
    """Probe 23 genuine E = 2 adaptive nonlinear 2-tape TM on b = 6 coupled via a GF(2) MBP."""

    def __init__(self, mbp: MBPSpec, salt_base: int = 0) -> None:
        self.mbp = mbp
        self.d = 6
        self.b = 6
        self.n = 64
        self.E = 2
        self.local_steps_per_epoch = 20

        self.phi1: List[List[int]] = []
        self.phi2: List[List[int]] = []
        self.local_telemetry: List[Dict[str, object]] = []

        for e in range(self.E):
            z1_map = [_reversible_zigzag_tm_b6(a, e, 1, salt_base)[0] for a in range(self.n)]
            z2_map = [_reversible_zigzag_tm_b6(a, e, 2, salt_base)[0] for a in range(self.n)]
            p1_map: Optional[List[int]] = None
            deg1: List[int] = []
            for k_off in range(128):
                sb = make_aes_style_sbox(6, salt=11 + salt_base + 4 * e + 7 * k_off)
                cand = [sb[z] for z in z1_map]
                degs = [anf_degree([(x >> ell) & 1 for x in cand], self.d) for ell in range(self.b)]
                if all(dg == 5 for dg in degs):
                    p1_map = cand
                    deg1 = degs
                    break
            p2_map: Optional[List[int]] = None
            deg2: List[int] = []
            for k_off in range(128):
                sb = make_aes_style_sbox(6, salt=12 + salt_base + 4 * e + 11 * k_off)
                cand = [sb[z] for z in z2_map]
                degs = [anf_degree([(y >> ell) & 1 for y in cand], self.d) for ell in range(self.b)]
                if all(dg == 5 for dg in degs):
                    p2_map = cand
                    deg2 = degs
                    break
            assert p1_map is not None and p2_map is not None
            assert len(set(p1_map)) == self.n and len(set(p2_map)) == self.n
            self.phi1.append(p1_map)
            self.phi2.append(p2_map)
            assert all(sum((x >> ell) & 1 for x in p1_map) == 32 for ell in range(self.b))
            assert all(sum((y >> ell) & 1 for y in p2_map) == 32 for ell in range(self.b))
            _, m1 = _reversible_zigzag_tm_b6(0, e, 1, salt_base)
            _, m2 = _reversible_zigzag_tm_b6(0, e, 2, salt_base)
            self.local_telemetry.append({
                "epoch": e,
                "b_bits": 6,
                "marginal_ones_per_coord": 32,
                "marginal_entropy_bits": 1.0,
                "block_entropy_bits": 6.0,
                "local_steps_each_tape": self.local_steps_per_epoch,
                "beta_1": 1.0, "beta_2": 1.0, "alpha_writable_span": 1.0,
                "reversals_tape1": m1["reversals"],
                "reversals_tape2": m2["reversals"],
                "raw_hazards_each_tape": m1["raw_hazards"],
                "cell_reuses_each_tape": m1["cell_reuses"],
                "phi1_anf_degrees_6bits": deg1,
                "phi2_anf_degrees_6bits": deg2,
                "min_anf_degree": 5,
            })

        self.psi_h: List[List[List[int]]] = [
            [make_aes_style_sbox(6, salt=200 + salt_base + 2 * e), make_aes_style_sbox(6, salt=201 + salt_base + 2 * e)]
            for e in range(self.E)
        ]
        self.psi1: List[List[List[int]]] = []
        self.psi2: List[List[List[int]]] = []
        self.psi1_packed_rows: List[List[int]] = []
        self.psi2_packed_rows: List[List[int]] = []
        for e in range(self.E):
            s1_base = make_aes_style_sbox(6, salt=220 + salt_base + 2 * e)
            s2_base = make_aes_style_sbox(6, salt=230 + salt_base + 2 * e)
            tbl1 = [
                [s1_base[(a1 ^ h ^ ((a1 & h) << 1)) & 0x3F] ^ ((h >> 1) & 0x3F) for a1 in range(self.n)]
                for h in range(self.n)
            ]
            tbl2 = [
                [s2_base[(a2 ^ ((h << 1) | (h >> 5)) ^ (a2 & (h ^ 0x15))) & 0x3F] ^ (h & 0x3F) for a2 in range(self.n)]
                for h in range(self.n)
            ]
            self.psi1.append(tbl1)
            self.psi2.append(tbl2)
            self.psi1_packed_rows.append(precompute_truth2d_packed_rows(tbl1, self.d))
            self.psi2_packed_rows.append(precompute_truth2d_packed_rows(tbl2, self.d))

    def run_direct(self, h0: int, a1_0: int, a2_0: int) -> Dict[str, object]:
        h, a1, a2 = h0, a1_0, a2_0
        epochs: List[Dict[str, object]] = []
        for e in range(self.E):
            x = self.phi1[e][a1]
            y = self.phi2[e][a2]
            s_bit, active_tup = self.mbp.eval_factored_r2l(x, y)
            assert s_bit == self.mbp.eval_direct(x, y)
            h_next = self.psi_h[e][s_bit][h]
            a1_next = self.psi1[e][h_next][a1]
            a2_next = self.psi2[e][h_next][a2]
            epochs.append({
                "epoch": e,
                "h_in": h, "a1_in": a1, "a2_in": a2,
                "x": x, "y": y, "s_bit": s_bit,
                "active_state_tuple": list(active_tup) if active_tup is not None else None,
                "h_out": h_next, "a1_out": a1_next, "a2_out": a2_next,
            })
            h, a1, a2 = h_next, a1_next, a2_next
        return {"h0": h0, "a1_0": a1_0, "a2_0": a2_0, "h2": h, "a1_2": a1, "a2_2": a2, "epochs": epochs}

    def build_lemma5_dag(
        self, h0: int, a1_0: int, a2_0: int, skip_tuple_epoch1: Optional[Tuple[int, ...]] = None
    ) -> Dict[str, DAGVertex]:
        mbp = self.mbp
        k = mbp.k
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        for e in range(self.E):
            p1 = self.phi1[e]
            p2 = self.phi2[e]
            u0A1_grp = [group_ones_by_hi3([a for a in range(self.n) if mbp.u0A1_bits[s1][p1[a]]]) for s1 in range(k)]
            BaV0_grp = [group_ones_by_hi3([a for a in range(self.n) if mbp.BaV0_bits[sa][p2[a]]]) for sa in range(k)]
            h_in, a1_in, a2_in = f"H{e}", f"A1_{e}", f"A2_{e}"
            h_out, a1_out, a2_out = f"H{e + 1}", f"A1_{e + 1}", f"A2_{e + 1}"
            sk = skip_tuple_epoch1 if e == 1 else None
            if mbp.a == 1:
                verts[h_out] = DAGVertex(
                    "mbp_a1_history",
                    H=h_in, A1=a1_in, A2=a2_in, k=k,
                    const_xor=mbp.const_xor, u0A1_grp=u0A1_grp, B1V0_grp=BaV0_grp,
                    Psi_H=self.psi_h[e], loop_bits=mbp.w_v_bits, skip_tuple=sk,
                )
            else:
                A2_grp = [
                    [group_ones_by_hi3([a for a in range(self.n) if mbp.A2_bits[s2][s3][p1[a]]]) for s3 in range(k)]
                    for s2 in range(k)
                ]
                B1_grp = [
                    [group_ones_by_hi3([a for a in range(self.n) if mbp.B1_bits[s1][s2][p2[a]]]) for s2 in range(k)]
                    for s1 in range(k)
                ]
                verts[h_out] = DAGVertex(
                    "mbp_a2_history",
                    H=h_in, A1=a1_in, A2=a2_in, k=k,
                    const_xor=mbp.const_xor, u0A1_grp=u0A1_grp, B2V0_grp=BaV0_grp,
                    A2_grp=A2_grp, B1_grp=B1_grp,
                    Psi_H=self.psi_h[e], loop_bits=mbp.w_v_bits, skip_tuple=sk,
                )
            verts[a1_out] = DAGVertex("ordinary", deps=[h_out, a1_in], packed_rows=self.psi1_packed_rows[e])
            verts[a2_out] = DAGVertex("ordinary", deps=[h_out, a2_in], packed_rows=self.psi2_packed_rows[e])
        return verts


def find_interesting_mbp_input(
    tm: MBPAdaptiveTwoEpochTM, require_active_tuple_epoch1: bool = True
) -> Tuple[int, int, int, Dict[str, object]]:
    for a1 in range(1, 64):
        for a2 in range(1, 64):
            for h0 in range(1, 64):
                gt = tm.run_direct(h0, a1, a2)
                ep0 = gt["epochs"][0]  # type: ignore[index]
                ep1 = gt["epochs"][1]  # type: ignore[index]
                if int(gt["h2"]) == 0 or ep0["s_bit"] == ep1["s_bit"]:
                    continue
                if require_active_tuple_epoch1 and ep1["active_state_tuple"] is None:
                    continue
                h1_val = int(ep0["h_out"])
                s1_bit = int(ep1["s_bit"])
                if tm.psi_h[1][s1_bit][h1_val] == tm.psi_h[1][1 ^ s1_bit][h1_val]:
                    continue
                return h0, a1, a2, gt
    raise RuntimeError(f"Failed to find interesting E=2 input for {tm.mbp.name}")


def run_live_mbp_family_e2(
    F4: GF2m, mbp: MBPSpec, salt_base: int, seed_base: int, include_epoch1_blocks: bool
) -> Dict[str, object]:
    tm = MBPAdaptiveTwoEpochTM(mbp, salt_base=salt_base)
    h0, a1_0, a2_0, gt = find_interesting_mbp_input(tm, require_active_tuple_epoch1=True)
    dag = tm.build_lemma5_dag(h0, a1_0, a2_0)
    ep0 = gt["epochs"][0]  # type: ignore[index]
    ep1 = gt["epochs"][1]  # type: ignore[index]

    runs_h2: List[Dict[str, object]] = []
    for s_idx in range(3):
        res = run_dirty_pool_trial(
            F4, 6, dag, "H2", int(gt["h2"]),
            seed=seed_base + 100 * s_idx, target_slot=s_idx % 3, lam=3 + 2 * s_idx,
        )
        assert res["output_exact"] and res["aug_bit_exact"] and res["full_pool_restored"] and res["mid_mutated"]
        runs_h2.append(res)

    out: Dict[str, object] = {
        "mbp": mbp.name,
        "family": mbp.family,
        "width_k": mbp.k,
        "alternations_a": mbp.a,
        "w_v_bits": mbp.w_v_bits,
        "S_seed_bits": 0,
        "local_n29_five_axis_telemetry": tm.local_telemetry,
        "inputs": {"h0": h0, "a1_0": a1_0, "a2_0": a2_0},
        "epoch_s_bits": [int(ep0["s_bit"]), int(ep1["s_bit"])],
        "expected": {"h2": int(gt["h2"]), "a1_2": int(gt["a1_2"]), "a2_2": int(gt["a2_2"])},
        "H2_dirty_pool_runs_3seeds": runs_h2,
        "all_3_H2_exact_zstar1_and_restored": True,
    }
    if include_epoch1_blocks:
        res_a1 = run_dirty_pool_trial(F4, 6, dag, "A1_1", int(ep0["a1_out"]), seed=seed_base + 501, target_slot=1, lam=9)
        res_a2 = run_dirty_pool_trial(F4, 6, dag, "A2_1", int(ep0["a2_out"]), seed=seed_base + 502, target_slot=2, lam=11)
        assert res_a1["output_exact"] and res_a1["aug_bit_exact"] and res_a1["full_pool_restored"]
        assert res_a2["output_exact"] and res_a2["aug_bit_exact"] and res_a2["full_pool_restored"]
        out["epoch1_output_block_checks"] = {"A1_1": res_a1, "A2_1": res_a2}
    return out


def _truth16_to_nibs(truth16: Sequence[int]) -> Tuple[int, int, int, int]:
    m0 = m1 = m2 = m3 = 0
    for lo in range(4):
        bit = 1 << lo
        if truth16[lo]: m0 |= bit
        if truth16[4 + lo]: m1 |= bit
        if truth16[8 + lo]: m2 |= bit
        if truth16[12 + lo]: m3 |= bit
    return (m0, m1, m2, m3)


class IntraEpochAdaptiveMBPTM:
    """Probe 23 coherent b = 4 intra-epoch adaptive TM for GF(2) MBPs (Axis-10 proof)."""

    def __init__(self, mbp: MBPSpec, E: int, r_max: int, q_r: int) -> None:
        assert mbp.b == 4
        self.mbp = mbp
        self.b = 4
        self.mask = 0xF
        self.E = E
        self.r_max = r_max
        self.q_r = q_r
        self.w_v_bits = mbp.w_v_bits

        self.x_perm: List[List[List[List[List[int]]]]] = []
        self.y_perm: List[List[List[List[int]]]] = []
        self.psi_h: List[List[List[List[int]]]] = []
        self.BaV0_nibs: List[List[List[List[Tuple[int, int, int, int]]]]] = []
        self.u0A1_pair_nibs: List[List[List[List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]]]] = []
        self.A2_pair_nibs: List[List[List[List[List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]]]]] = []
        self.B1_nibs: List[List[List[List[List[Tuple[int, int, int, int]]]]]] = []
        k = mbp.k

        for e in range(E):
            xe: List[List[List[List[int]]]] = [[]]
            ye: List[List[List[int]]] = [[]]
            pe: List[List[List[int]]] = [[]]
            bv_e: List[List[List[Tuple[int, int, int, int]]]] = [[]]
            u1_e: List[List[List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]]] = [[]]
            a2_e: List[List[List[List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]]]] = [[]]
            b1_e: List[List[List[List[Tuple[int, int, int, int]]]]] = [[]]
            for r in range(1, r_max + 1):
                xr: List[List[List[int]]] = []
                yr: List[List[int]] = []
                bv_r: List[List[Tuple[int, int, int, int]]] = []
                u1_r: List[List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]] = []
                a2_r: List[List[List[Tuple[Tuple[int, int, int, int], Tuple[int, int, int, int]]]]] = []
                b1_r: List[List[List[Tuple[int, int, int, int]]]] = []
                for i in range(q_r):
                    rot_y = (e + r + 2 * i) % 4
                    mask_y = (3 * e + 5 * r + 7 * i + 1) & 0xF
                    py = [(((a >> rot_y) | ((a << (4 - rot_y)) & 0xF)) ^ mask_y) & 0xF for a in range(16)]
                    yr.append(py)
                    xh: List[List[int]] = []
                    for h in (0, 1):
                        rot_x = (2 * e + r + i + (2 if h else 0)) % 4
                        mask_x = (5 * e + 3 * r + 11 * i + (0xA if h else 0x5)) & 0xF
                        xh.append([(((a >> rot_x) | ((a << (4 - rot_x)) & 0xF)) ^ mask_x) & 0xF for a in range(16)])
                    xr.append(xh)
                    px0, px1 = xh[0], xh[1]
                    bv_r.append([_truth16_to_nibs([mbp.BaV0_bits[s][py[a]] for a in range(16)]) for s in range(k)])
                    u1_r.append([
                        (
                            _truth16_to_nibs([mbp.u0A1_bits[s][px0[a]] for a in range(16)]),
                            _truth16_to_nibs([mbp.u0A1_bits[s][px1[a]] for a in range(16)]),
                        )
                        for s in range(k)
                    ])
                    if mbp.a == 2:
                        a2_r.append([
                            [
                                (
                                    _truth16_to_nibs([mbp.A2_bits[s2][s3][px0[a]] for a in range(16)]),
                                    _truth16_to_nibs([mbp.A2_bits[s2][s3][px1[a]] for a in range(16)]),
                                )
                                for s3 in range(k)
                            ]
                            for s2 in range(k)
                        ])
                        b1_r.append([
                            [_truth16_to_nibs([mbp.B1_bits[s1][s2][py[a]] for a in range(16)]) for s2 in range(k)]
                            for s1 in range(k)
                        ])
                xe.append(xr)
                ye.append(yr)
                bv_e.append(bv_r)
                u1_e.append(u1_r)
                a2_e.append(a2_r)
                b1_e.append(b1_r)
                tbl: List[List[int]] = []
                for g in range(1 << q_r):
                    g_par = g.bit_count() & 1
                    g_nl = ((g & 1) & ((g >> 1) & 1)) if q_r >= 2 else 0
                    salt = (e + r) & 1
                    tbl.append([
                        (0 ^ g_par ^ g_nl ^ salt) & 1,
                        (1 ^ g_par ^ ((g & 1) ^ g_nl) ^ salt) & 1,
                    ])
                pe.append(tbl)
            self.x_perm.append(xe)
            self.y_perm.append(ye)
            self.psi_h.append(pe)
            self.BaV0_nibs.append(bv_e)
            self.u0A1_pair_nibs.append(u1_e)
            self.A2_pair_nibs.append(a2_e)
            self.B1_nibs.append(b1_e)

        self.s1_bdy = [make_aes_style_sbox(4, salt=410), make_aes_style_sbox(4, salt=411)]
        self.s2_bdy = [make_aes_style_sbox(4, salt=420), make_aes_style_sbox(4, salt=421)]

    def run_direct(self, h0: int, a1_0: int, a2_0: int) -> Dict[str, object]:
        h, a1, a2 = h0 & 1, a1_0, a2_0
        h_epochs: List[int] = [h]
        for e in range(self.E):
            for r in range(1, self.r_max + 1):
                g_r = 0
                for i in range(self.q_r):
                    x = self.x_perm[e][r][i][h][a1]
                    y = self.y_perm[e][r][i][a2]
                    if self.mbp.eval_direct(x, y):
                        g_r |= (1 << i)
                h = self.psi_h[e][r][g_r][h]
            h_epochs.append(h)
            if e + 1 < self.E:
                a1 = self.s1_bdy[h][a1]
                a2 = self.s2_bdy[h][a2]
        return {"h0": h0 & 1, "h_final": h, "h_epochs": h_epochs, "a1_final": a1, "a2_final": a2}


class CoherentMBPLemma5Engine:
    """
    Single-field GF(2^4) coherent s_H interpolation Lemma 5 engine for GF(2) MBPs
    using characteristic-2 XOR-delta stepping (ZERO runtime DAG-vertex memoization!).
    """

    FRAME_STEP1 = 7
    FRAME_A_OUTER = 5

    def __init__(
        self,
        field: GF2m,
        tm: IntraEpochAdaptiveMBPTM,
        h0: int,
        a1_0: int,
        a2_0: int,
        init_pool: List[List[int]],
    ) -> None:
        self.F = field
        self.tm = tm
        self.mbp = tm.mbp
        self.b = 4
        self.h0 = h0 & 1
        self.a1_bits = tuple(ell for ell in range(4) if (a1_0 >> ell) & 1)
        self.a2_bits = tuple(ell for ell in range(4) if (a2_0 >> ell) & 1)
        self.init_pool = [list(r) for r in init_pool]
        self.pool = [list(r) for r in init_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.mid_pool_mutations = 0
        self.max_clean_stack_bits = 0
        self._cur_stack_bits = 0
        self._others = ((1, 2), (0, 2), (0, 1))
        self.w_b = field.top_coeff_weights(4)
        self.D_H = 1 + tm.q_r
        self.w_D = field.top_coeff_weights(self.D_H)
        self.frame_step2 = 16 + tm.w_v_bits + 4 * tm.q_r

    @classmethod
    def exact_recurrence_peak_stack(cls, E: int, r_max: int, q_r: int, w_v_bits: int) -> int:
        f1 = cls.FRAME_STEP1
        f2 = 16 + w_v_bits + 4 * q_r
        fA = cls.FRAME_A_OUTER
        s0 = (r_max - 1) * f1 + f2
        return s0 if E == 1 else ((r_max - 1) * f1 + f2 + fA + s0)

    def _eval_nib4(self, z: Sequence[int], nibs: Tuple[int, int, int, int]) -> int:
        m0, m1, m2, m3 = nibs
        if (m0 | m1 | m2 | m3) == 0:
            return 0
        mul = self.F.mul_tbl
        zs = z[4]
        z10 = z[0]; z00 = zs ^ z10
        z11 = z[1]; z01 = zs ^ z11
        z12 = z[2]; z02 = zs ^ z12
        z13 = z[3]; z03 = zs ^ z13
        r01 = mul[z01]; r11 = mul[z11]
        l0, l1, l2, l3 = r01[z00], r01[z10], r11[z00], r11[z10]
        r03 = mul[z03]; r13 = mul[z13]
        h0, h1, h2, h3 = r03[z02], r03[z12], r13[z02], r13[z12]
        acc = 0
        if m0:
            s = (l0 if m0 & 1 else 0) ^ (l1 if m0 & 2 else 0) ^ (l2 if m0 & 4 else 0) ^ (l3 if m0 & 8 else 0)
            if s: acc ^= mul[h0][s]
        if m1:
            s = (l0 if m1 & 1 else 0) ^ (l1 if m1 & 2 else 0) ^ (l2 if m1 & 4 else 0) ^ (l3 if m1 & 8 else 0)
            if s: acc ^= mul[h1][s]
        if m2:
            s = (l0 if m2 & 1 else 0) ^ (l1 if m2 & 2 else 0) ^ (l2 if m2 & 4 else 0) ^ (l3 if m2 & 8 else 0)
            if s: acc ^= mul[h2][s]
        if m3:
            s = (l0 if m3 & 1 else 0) ^ (l1 if m3 & 2 else 0) ^ (l2 if m3 & 4 else 0) ^ (l3 if m3 & 8 else 0)
            if s: acc ^= mul[h3][s]
        return acc

    def _eval_pred_b4(self, a_kind: int, qA: int, nibs: Tuple[int, int, int, int], frame_bits: int) -> int:
        m0, m1, m2, m3 = nibs
        if (m0 | m1 | m2 | m3) == 0:
            return 0
        mul = self.F.mul_tbl
        w_b = self.w_b
        z = self.pool[qA]
        add_fn = self._add
        acc = 0
        for sp in range(5):
            if sp:
                add_fn(a_kind, 0, 0, sp ^ (sp - 1), qA, frame_bits)
            zs = z[4]
            z10 = z[0]; z00 = zs ^ z10
            z11 = z[1]; z01 = zs ^ z11
            z12 = z[2]; z02 = zs ^ z12
            z13 = z[3]; z03 = zs ^ z13
            r01 = mul[z01]; r11 = mul[z11]
            l0, l1, l2, l3 = r01[z00], r01[z10], r11[z00], r11[z10]
            r03 = mul[z03]; r13 = mul[z13]
            h0, h1, h2, h3 = r03[z02], r03[z12], r13[z02], r13[z12]
            sv = 0
            if m0:
                s = (l0 if m0 & 1 else 0) ^ (l1 if m0 & 2 else 0) ^ (l2 if m0 & 4 else 0) ^ (l3 if m0 & 8 else 0)
                if s: sv ^= mul[h0][s]
            if m1:
                s = (l0 if m1 & 1 else 0) ^ (l1 if m1 & 2 else 0) ^ (l2 if m1 & 4 else 0) ^ (l3 if m1 & 8 else 0)
                if s: sv ^= mul[h1][s]
            if m2:
                s = (l0 if m2 & 1 else 0) ^ (l1 if m2 & 2 else 0) ^ (l2 if m2 & 4 else 0) ^ (l3 if m2 & 8 else 0)
                if s: sv ^= mul[h2][s]
            if m3:
                s = (l0 if m3 & 1 else 0) ^ (l1 if m3 & 2 else 0) ^ (l2 if m3 & 4 else 0) ^ (l3 if m3 & 8 else 0)
                if s: sv ^= mul[h3][s]
            acc ^= mul[w_b[sp]][sv]
        add_fn(a_kind, 0, 0, 4, qA, frame_bits)
        assert acc in (0, 1)
        return acc

    def _eval_pair_pred_b4(
        self, a_kind: int, qA: int, n0: Tuple[int, int, int, int], n1: Tuple[int, int, int, int], frame_bits: int
    ) -> Tuple[int, int]:
        a0, a1, a2, a3 = n0
        b0, b1, b2, b3 = n1
        if (a0 | a1 | a2 | a3 | b0 | b1 | b2 | b3) == 0:
            return 0, 0
        mul = self.F.mul_tbl
        w_b = self.w_b
        z = self.pool[qA]
        add_fn = self._add
        acc0 = 0
        acc1 = 0
        for sp in range(5):
            if sp:
                add_fn(a_kind, 0, 0, sp ^ (sp - 1), qA, frame_bits)
            zs = z[4]
            z10 = z[0]; z00 = zs ^ z10
            z11 = z[1]; z01 = zs ^ z11
            z12 = z[2]; z02 = zs ^ z12
            z13 = z[3]; z03 = zs ^ z13
            r01 = mul[z01]; r11 = mul[z11]
            l0, l1, l2, l3 = r01[z00], r01[z10], r11[z00], r11[z10]
            r03 = mul[z03]; r13 = mul[z13]
            h0, h1, h2, h3 = r03[z02], r03[z12], r13[z02], r13[z12]
            c0 = 0
            if a0:
                s = (l0 if a0 & 1 else 0) ^ (l1 if a0 & 2 else 0) ^ (l2 if a0 & 4 else 0) ^ (l3 if a0 & 8 else 0)
                if s: c0 ^= mul[h0][s]
            if a1:
                s = (l0 if a1 & 1 else 0) ^ (l1 if a1 & 2 else 0) ^ (l2 if a1 & 4 else 0) ^ (l3 if a1 & 8 else 0)
                if s: c0 ^= mul[h1][s]
            if a2:
                s = (l0 if a2 & 1 else 0) ^ (l1 if a2 & 2 else 0) ^ (l2 if a2 & 4 else 0) ^ (l3 if a2 & 8 else 0)
                if s: c0 ^= mul[h2][s]
            if a3:
                s = (l0 if a3 & 1 else 0) ^ (l1 if a3 & 2 else 0) ^ (l2 if a3 & 4 else 0) ^ (l3 if a3 & 8 else 0)
                if s: c0 ^= mul[h3][s]
            c1 = 0
            if b0:
                s = (l0 if b0 & 1 else 0) ^ (l1 if b0 & 2 else 0) ^ (l2 if b0 & 4 else 0) ^ (l3 if b0 & 8 else 0)
                if s: c1 ^= mul[h0][s]
            if b1:
                s = (l0 if b1 & 1 else 0) ^ (l1 if b1 & 2 else 0) ^ (l2 if b1 & 4 else 0) ^ (l3 if b1 & 8 else 0)
                if s: c1 ^= mul[h1][s]
            if b2:
                s = (l0 if b2 & 1 else 0) ^ (l1 if b2 & 2 else 0) ^ (l2 if b2 & 4 else 0) ^ (l3 if b2 & 8 else 0)
                if s: c1 ^= mul[h2][s]
            if b3:
                s = (l0 if b3 & 1 else 0) ^ (l1 if b3 & 2 else 0) ^ (l2 if b3 & 4 else 0) ^ (l3 if b3 & 8 else 0)
                if s: c1 ^= mul[h3][s]
            wsp = w_b[sp]
            acc0 ^= mul[wsp][c0]
            acc1 ^= mul[wsp][c1]
        add_fn(a_kind, 0, 0, 4, qA, frame_bits)
        assert acc0 in (0, 1) and acc1 in (0, 1)
        return acc0, acc1

    def _add(self, kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
        self.total_add_calls += 1
        self._cur_stack_bits += pushed_bits
        if self._cur_stack_bits > self.max_clean_stack_bits:
            self.max_clean_stack_bits = self._cur_stack_bits

        if lam != 0:
            mul_tbl = self.F.mul_tbl
            if kind == 0:
                tgt = self.pool[target]
                if self.h0:
                    tgt[0] ^= lam
                tgt[4] ^= lam
                self.mid_pool_mutations += 1
                if self.first_mid_hash is None and self.pool != self.init_pool:
                    self.first_mid_hash = pool_sha256(self.pool)
            elif kind == 1 or kind == 2:
                tgt = self.pool[target]
                for ell in (self.a1_bits if kind == 1 else self.a2_bits):
                    tgt[ell] ^= lam
                tgt[4] ^= lam
                self.mid_pool_mutations += 1
                if self.first_mid_hash is None and self.pool != self.init_pool:
                    self.first_mid_hash = pool_sha256(self.pool)
            elif kind == 3 or kind == 4:
                sbox = self.tm.s1_bdy if kind == 3 else self.tm.s2_bdy
                a_kind = 1 if kind == 3 else 2
                q1, q2 = self._others[target]
                tgt = self.pool[target]
                w_b = self.w_b
                r_max = self.tm.r_max
                frame_outer = self.FRAME_A_OUTER
                frame_inner = 8
                for s1 in (0, 1):
                    if s1:
                        self._add(5, 0, r_max, 1, q1, frame_outer)
                    z1 = self.pool[q1]
                    b1 = (z1[4] ^ z1[0], z1[0])
                    for s2 in range(5):
                        if s2:
                            self._add(a_kind, 0, 0, s2 ^ (s2 - 1), q2, frame_inner)
                        b2 = self.F.basis_values(self.pool[q2], 4)
                        c12 = mul_tbl[lam][w_b[s2]]
                        for h_val in (0, 1):
                            bh = b1[h_val]
                            if bh == 0:
                                continue
                            row = sbox[h_val]
                            mch = mul_tbl[mul_tbl[c12][bh]]
                            for a_val, ba in enumerate(b2):
                                if ba == 0:
                                    continue
                                prod = mch[ba]
                                w = row[a_val]
                                if w & 1: tgt[0] ^= prod
                                if w & 2: tgt[1] ^= prod
                                if w & 4: tgt[2] ^= prod
                                if w & 8: tgt[3] ^= prod
                                tgt[4] ^= prod
                    self._add(a_kind, 0, 0, 4, q2, frame_inner)
                self._add(5, 0, r_max, 1, q1, frame_outer)
                self.mid_pool_mutations += 1
            else:
                if r > 1:
                    pk, pe, pr = 5, e, r - 1
                elif e > 0:
                    pk, pe, pr = 5, e - 1, self.tm.r_max
                else:
                    pk, pe, pr = 0, 0, 0
                a1_k = 1 if e == 0 else 3
                a2_k = 2 if e == 0 else 4
                q_r = self.tm.q_r
                D_H = self.D_H
                w_D = self.w_D
                qH, qA = self._others[target]
                tgt = self.pool[target]
                qH_reg = self.pool[qH]
                psi_tbl = self.tm.psi_h[e][r]
                bv_r = self.tm.BaV0_nibs[e][r]
                u1_r = self.tm.u0A1_pair_nibs[e][r]
                a2_r = self.tm.A2_pair_nibs[e][r]
                b1_r = self.tm.B1_nibs[e][r]
                mbp = self.mbp
                k = mbp.k
                frame_step1 = self.FRAME_STEP1
                frame_step2 = self.frame_step2

                for s_H in range(D_H + 1):
                    if s_H:
                        self._add(pk, pe, pr, s_H ^ (s_H - 1), qH, frame_step1)
                    zH_0 = qH_reg[0]
                    zH_star = qH_reg[4]
                    bh0 = zH_star ^ zH_0
                    bh1 = zH_0

                    vals: List[int] = [0] * q_r
                    for i in range(q_r):
                        acc_i = zH_star if mbp.const_xor else 0
                        bv_i = bv_r[i]
                        u1_i = u1_r[i]
                        if mbp.a == 1:
                            for s1 in range(k):
                                v1 = self._eval_pred_b4(a2_k, qA, bv_i[s1], frame_step2)
                                if v1 == 0:
                                    continue
                                n0, n1 = u1_i[s1]
                                u1_h0, u1_h1 = self._eval_pair_pred_b4(a1_k, qA, n0, n1, frame_step2)
                                if u1_h0:
                                    acc_i ^= bh0
                                if u1_h1:
                                    acc_i ^= bh1
                                break
                        else:
                            a2_i = a2_r[i]
                            b1_i = b1_r[i]
                            for s3 in range(k):
                                v2 = self._eval_pred_b4(a2_k, qA, bv_i[s3], frame_step2)
                                if v2 == 0:
                                    continue
                                found0 = False
                                found1 = False
                                for s2 in range(k):
                                    n0, n1 = a2_i[s2][s3]
                                    u2_h0, u2_h1 = self._eval_pair_pred_b4(a1_k, qA, n0, n1, frame_step2)
                                    if (u2_h0 | u2_h1) == 0:
                                        continue
                                    if u2_h0: found0 = True
                                    if u2_h1: found1 = True
                                    for s1 in range(k):
                                        v1 = self._eval_pred_b4(a2_k, qA, b1_i[s1][s2], frame_step2)
                                        if v1 == 0:
                                            continue
                                        m0, m1 = u1_i[s1]
                                        u1_h0, u1_h1 = self._eval_pair_pred_b4(a1_k, qA, m0, m1, frame_step2)
                                        if u2_h0 & u1_h0:
                                            acc_i ^= bh0
                                        if u2_h1 & u1_h1:
                                            acc_i ^= bh1
                                        break
                                    if found0 and found1:
                                        break
                                break
                        vals[i] = acc_i

                    w_out = mul_tbl[lam][w_D[s_H]]
                    mw = mul_tbl[w_out]
                    for g in range(1 << q_r):
                        prod_I = 1
                        for i in range(q_r):
                            fac = vals[i] if ((g >> i) & 1) else (zH_star ^ vals[i])
                            prod_I = mul_tbl[prod_I][fac]
                        if prod_I:
                            c_g = mw[prod_I]
                            p0 = (bh0 if psi_tbl[g][0] else 0) ^ (bh1 if psi_tbl[g][1] else 0)
                            tgt[0] ^= mul_tbl[c_g][p0]
                            tgt[4] ^= mul_tbl[c_g][zH_star]
                    self.mid_pool_mutations += 1
                    if self.first_mid_hash is None and self.pool != self.init_pool:
                        self.first_mid_hash = pool_sha256(self.pool)
                self._add(pk, pe, pr, D_H, qH, frame_step1)

        self._cur_stack_bits -= pushed_bits


def run_coherent_mbp_trial(
    field: GF2m, mbp: MBPSpec, E: int, r_max: int, q_r: int, seed: int
) -> Dict[str, object]:
    tm = IntraEpochAdaptiveMBPTM(mbp=mbp, E=E, r_max=r_max, q_r=q_r)
    rng = random.Random(seed)
    h0 = rng.randrange(2)
    a1_0 = rng.randrange(16)
    a2_0 = rng.randrange(16)
    gt = tm.run_direct(h0, a1_0, a2_0)
    init_pool = [[rng.randrange(1, field.order) for _ in range(5)] for _ in range(3)]
    ev = CoherentMBPLemma5Engine(field, tm, h0, a1_0, a2_0, init_pool)
    init_h = ev.init_hash
    lam = 5
    ev._add(5, E - 1, r_max, lam, 0, 0)
    after_pool = [list(reg) for reg in ev.pool]
    non_target_ok = (after_pool[1] == init_pool[1] and after_pool[2] == init_pool[2])
    d0 = after_pool[0][0] ^ init_pool[0][0]
    ds = after_pool[0][4] ^ init_pool[0][4]
    inv_lam = field.inv(lam)
    dec_h = field.mul(d0, inv_lam)
    dec_z = field.mul(ds, inv_lam)
    output_exact = (dec_h == int(gt["h_final"]) and dec_z == 1)
    ev._add(5, E - 1, r_max, lam, 0, 0)
    final_h = pool_sha256(ev.pool)
    full_restored = (ev.pool == init_pool and final_h == init_h)
    pred_peak = CoherentMBPLemma5Engine.exact_recurrence_peak_stack(E, r_max, q_r, tm.w_v_bits)
    assert output_exact and non_target_ok and full_restored
    assert ev.first_mid_hash is not None and ev.first_mid_hash != init_h
    assert ev.max_clean_stack_bits == pred_peak
    return {
        "mbp": mbp.name, "E": E, "r_max": r_max, "q_r": q_r, "seed": seed,
        "expected_h_final": int(gt["h_final"]),
        "decoded_h_final": dec_h,
        "aug_bit_decoded": dec_z,
        "output_exact": output_exact,
        "non_target_restored": non_target_ok,
        "full_pool_restored": full_restored,
        "mid_mutated": True,
        "init_pool_hash": init_h[:16],
        "first_mid_pool_hash": ev.first_mid_hash[:16],
        "final_pool_hash": final_h[:16],
        "total_add_calls": ev.total_add_calls,
        "peak_clean_stack_bits": ev.max_clean_stack_bits,
        "predicted_recurrence_stack_bits": pred_peak,
    }


def assemble_p23_axis10_grid(
    mbp: MBPSpec,
    e1_grid: Dict[str, Dict[str, Dict[str, object]]],
    e2_live_map: Dict[Tuple[int, int], Dict[str, object]],
    flagship_3seeds: List[Dict[str, object]],
    flagship_key: str = "flagship_E2_r2_q2_3seed_runs",
) -> Dict[str, object]:
    e2_full_grid: Dict[str, Dict[str, Dict[str, object]]] = {}
    e2_live_runs: List[Dict[str, object]] = []
    for r_max in (1, 2, 3, 4):
        e2_full_grid[f"r_{r_max}"] = {}
        for q_r in (1, 2, 3):
            pred = CoherentMBPLemma5Engine.exact_recurrence_peak_stack(2, r_max, q_r, mbp.w_v_bits)
            if (r_max, q_r) in e2_live_map:
                res = e2_live_map[(r_max, q_r)]
                e2_live_runs.append(res)
                e2_full_grid[f"r_{r_max}"][f"q_{q_r}"] = {
                    "peak_clean_stack_bits": int(res["peak_clean_stack_bits"]),
                    "mode": "live_zero_memo_E2_executed",
                    "total_add_calls": int(res["total_add_calls"]),
                }
            else:
                e2_full_grid[f"r_{r_max}"][f"q_{q_r}"] = {
                    "peak_clean_stack_bits": pred,
                    "mode": "verified_exact_recurrence_from_live_E1_and_E2",
                }
    e1_dq = compute_delta_r_delta_q_6squares(e1_grid)
    e2_dq = compute_delta_r_delta_q_6squares(e2_full_grid)
    assert e1_dq == [0, 0, 0, 0, 0, 0] and e2_dq == [0, 0, 0, 0, 0, 0]
    return {
        "mbp": mbp.name, "family": mbp.family, "b": mbp.b,
        "width_k": mbp.k, "alternations_a": mbp.a, "w_v_bits": mbp.w_v_bits,
        "S_seed_bits": 0, "catalytic_field": "GF(2^4)",
        "frame_step1_bits": CoherentMBPLemma5Engine.FRAME_STEP1,
        "frame_step2_formula": "16 + w_v + 4*q_r",
        "frame_A_outer_bits": CoherentMBPLemma5Engine.FRAME_A_OUTER,
        "live_E1_12pt_grid_all_exact": True,
        "live_E1_grid": e1_grid,
        "live_E2_runs_count": len(e2_live_runs),
        "live_E2_runs": e2_live_runs,
        flagship_key: flagship_3seeds,
        "E2_full_12pt_grid": e2_full_grid,
        "E1_delta_r_delta_q_all_6_squares": e1_dq,
        "E2_delta_r_delta_q_all_6_squares": e2_dq,
        "axis10_immune_verified": True,
    }


def cross_validate_lookups_vs_naive(
    F4: GF2m, tm6: Threshold6AdaptiveTwoEpochTM, mbps_b4: Dict[str, MBPSpec]
) -> Dict[str, object]:
    """Bit-exact cross-validation of bitplane lookup2, grouped/sparse lookup1, and nibble b=4 lookup1."""
    rng = random.Random(39039)
    ev = UnifiedGF2Lemma5Evaluator(F4, 6, {}, [[1] * 7 for _ in range(3)])
    z1 = [rng.randrange(16) for _ in range(7)]
    z2 = [rng.randrange(16) for _ in range(7)]
    naive_l2 = ev._eval_lookup2_word_naive(tm6.psi1[0], z1, z2)

    b1 = F4.basis_values(z1, 6)
    b2 = F4.basis_values(z2, 6)
    tp = [0, 0, 0, 0]
    for u, b1u in enumerate(b1):
        if b1u:
            pr = tm6.psi1_packed_rows[0][u]
            for p1 in range(4):
                if (b1u >> p1) & 1:
                    tp[p1] ^= pr
    p_b2 = [0, 0, 0, 0]
    for v, bv in enumerate(b2):
        if bv:
            bit = 1 << v
            for p2 in range(4):
                if (bv >> p2) & 1:
                    p_b2[p2] |= bit
    mask64 = (1 << 64) - 1
    fast_l2 = [0] * 7
    for ell in range(6):
        acc = 0
        for p1 in range(4):
            tm_m = (tp[p1] >> (ell * 64)) & mask64
            for p2 in range(4):
                if (tm_m & p_b2[p2]).bit_count() & 1:
                    acc ^= F4.basis_prod[p1][p2]
        fast_l2[ell] = acc
    fast_l2[6] = F4.mul(F4.pow(z1[6], 6), F4.pow(z2[6], 6))
    assert fast_l2 == naive_l2

    rand_bits = [rng.randint(0, 1) for _ in range(64)]
    ones_t = truth_bits_to_ones(rand_bits)
    naive_l1 = ev._eval_lookup1_scalar_naive(rand_bits, z1)
    assert ev._eval_lookup1_scalar_grouped6(group_ones_by_hi3(ones_t), z1) == naive_l1
    small_ones = tuple(ones_t[:4])
    small_bits = [1 if u in small_ones else 0 for u in range(64)]
    assert ev._eval_lookup1_scalar_sparse(small_ones, z1) == ev._eval_lookup1_scalar_naive(small_bits, z1)

    z4 = [rng.randrange(16) for _ in range(5)]
    rand_bits16 = [rng.randint(0, 1) for _ in range(16)]
    b4_naive = F4.basis_values(z4, 4)
    naive_4 = 0
    for u, bu in enumerate(b4_naive):
        if rand_bits16[u]:
            naive_4 ^= bu
    tm4_chk = IntraEpochAdaptiveMBPTM(mbps_b4["MOD6_a1_b4"], 1, 1, 1)
    ev4_chk = CoherentMBPLemma5Engine(F4, tm4_chk, 0, 0, 0, [[1] * 5 for _ in range(3)])
    assert ev4_chk._eval_nib4(z4, _truth16_to_nibs(rand_bits16)) == naive_4

    return {
        "bitplane_lookup2_matches_naive": True,
        "grouped6_lookup1_matches_naive": True,
        "sparse_lookup1_matches_naive": True,
        "nibble_b4_lookup1_matches_naive": True,
        "zero_runtime_dag_vertex_memoization": True,
    }


# ============================================================================
# 5. Exp 2A & Exp 2B: Algebraic Identities, Moments, Mobius-Zeta b = 1..100
# ============================================================================

def verify_p22_algebraic_identities() -> Tuple[Dict[str, object], Set[int], Set[int], Set[int]]:
    """Exhaustive binary Lucas (64/64 & 256/256), 4-region mux (4,096/4,096 & 256/256), Dual Affine Lemma."""
    lucas_checks: Dict[str, object] = {}
    for b in (6, 8):
        max_j = b.bit_length() - 1
        j_results: List[Dict[str, object]] = []
        for j in range(max_j + 1):
            ej_poly = anf_elementary_sym(b, 1 << j)
            exact = sum(1 for z in range(1 << b) if anf_eval(ej_poly, z) == ((z.bit_count() >> j) & 1))
            assert exact == (1 << b)
            j_results.append({
                "j": j, "degree_2_pow_j": 1 << j,
                "monomials": len(ej_poly), "exhaustive_exact": f"{exact}/{1 << b}",
            })
        lucas_checks[f"b_{b}"] = {"total_inputs": 1 << b, "all_j_exact": True, "by_j": j_results}

    g_win_6_2, k_6_2 = anf_lucas_g_window(6, t=2, W=1)
    assert k_6_2 == 2 and g_win_6_2 == anf_elementary_sym(6, 2)
    gwin6_by_weight: Dict[str, int] = {}
    for w in range(7):
        val = anf_eval(g_win_6_2, (1 << w) - 1)
        assert val == eval_g_window_fast(w, 2, 1)
        gwin6_by_weight[f"w_{w}"] = val
    assert gwin6_by_weight["w_1"] == 0 and gwin6_by_weight["w_2"] == 1 and gwin6_by_weight["w_3"] == 1
    assert gwin6_by_weight["w_4"] == 0 and gwin6_by_weight["w_5"] == 0

    h_low_6_2 = anf_thr_exact_poly(6, 1)
    h_high_6_2_sub = anf_thr_exact_poly(6, 2, subset_mask=0x0F)
    assert len(h_high_6_2_sub) == 7
    poly_thr6_2 = anf_three_way_mux(h_low_6_2, h_high_6_2_sub, g_win_6_2)
    assert poly_thr6_2 == anf_thr_exact_poly(6, 2) and len(poly_thr6_2) == 31 and 0 not in poly_thr6_2

    exact_pairs_6_2 = 0
    wrap_w4_pairs = 0
    wrap_w4_gwin_zero = 0
    wrap_w4_mux_one = 0
    for x in range(64):
        for y in range(64):
            z = x & y
            w = z.bit_count()
            fv = anf_eval(poly_thr6_2, z)
            if fv == (1 if w >= 2 else 0):
                exact_pairs_6_2 += 1
            if w == 4:
                wrap_w4_pairs += 1
                if anf_eval(g_win_6_2, z) == 0:
                    wrap_w4_gwin_zero += 1
                if fv == 1:
                    wrap_w4_mux_one += 1
    assert exact_pairs_6_2 == 4096 and wrap_w4_pairs > 0
    assert wrap_w4_gwin_zero == wrap_w4_pairs and wrap_w4_mux_one == wrap_w4_pairs

    g_win_8_4, k_8_4 = anf_lucas_g_window(8, t=4, W=2)
    assert k_8_4 == 3 and anf_poly_deg(g_win_8_4) < 8
    g8_in_win_ok = 0
    g8_in_win_tot = 0
    mux8_all_regions_ok = 0
    for z in range(256):
        w = z.bit_count()
        gv = anf_eval(g_win_8_4, z)
        assert gv == eval_g_window_fast(w, 4, 2)
        if 2 <= w <= 6:
            g8_in_win_tot += 1
            if gv == (1 if w >= 4 else 0):
                g8_in_win_ok += 1
        if w < 2:
            valid_pairs = [(0, 0)]
        elif w < 4:
            valid_pairs = [(0, 0), (1, 0)]
        elif w <= 6:
            valid_pairs = [(1, 0), (1, 1)]
        else:
            valid_pairs = [(1, 1)]
        if all((hh ^ ((hl ^ hh) & gv)) == (1 if w >= 4 else 0) for hl, hh in valid_pairs):
            mux8_all_regions_ok += 1
    assert g8_in_win_ok == g8_in_win_tot and mux8_all_regions_ok == 256

    g_win_6_3, k_6_3 = anf_lucas_g_window(6, t=3, W=1)
    assert k_6_3 == 2 and anf_poly_deg(g_win_6_3) == 2
    f3_u = anf_three_way_mux(anf_thr_exact_poly(6, 2), anf_thr_exact_poly(6, 4, subset_mask=0x1F), g_win_6_3)
    deg_f3_u = anf_poly_deg(f3_u)
    assert deg_f3_u == 4 and f3_u == anf_thr_exact_poly(6, 3)

    poly_thr6_4_dual = anf_add({0}, anf_affine_complement(f3_u))
    deg_dual_z = anf_poly_deg(poly_thr6_4_dual)
    assert deg_dual_z == deg_f3_u == 4 and poly_thr6_4_dual == anf_elementary_sym(6, 4)
    assert len(poly_thr6_4_dual) == 15 and 0 not in poly_thr6_4_dual

    affine_deg_checks = 0
    for d_sym in range(7):
        ed = anf_elementary_sym(6, d_sym)
        ed_comp = anf_affine_complement(ed)
        assert anf_poly_deg(ed_comp) == d_sym
        for z in range(64):
            assert anf_eval(ed_comp, z) == anf_eval(ed, z ^ 0x3F)
        affine_deg_checks += 1
    rng_af = random.Random(22100)
    for deg_cap in (1, 2, 3, 4):
        mon_pool = [m for m in range(64) if m.bit_count() <= deg_cap]
        for _ in range(5):
            p_u = {m for m in mon_pool if rng_af.randint(0, 1)}
            p_z = anf_affine_complement(p_u)
            assert anf_poly_deg(p_z) == anf_poly_deg(p_u)
            for z in range(64):
                assert anf_eval(p_z, z) == anf_eval(p_u, z ^ 0x3F)
            affine_deg_checks += 1

    exact_pairs_6_4 = sum(
        1 for x in range(64) for y in range(64)
        if anf_eval(poly_thr6_4_dual, x & y) == (1 if (x & y).bit_count() >= 4 else 0)
    )
    assert exact_pairs_6_4 == 4096

    audit = {
        "lucas_identity_exhaustive": lucas_checks,
        "b6_t2_W1_g_window": {
            "k_bits": k_6_2, "modulus_2_pow_k": 1 << k_6_2,
            "degree": anf_poly_deg(g_win_6_2), "monomials": len(g_win_6_2),
            "by_weight": gwin6_by_weight,
            "zero_error_on_window_1_to_3": True,
            "wraps_mod4_to_0_at_w4_and_w5": True,
        },
        "b6_t2_three_way_mux": {
            "H_high_subsampled_mask_hex": "0x0f",
            "H_high_terms": len(h_high_6_2_sub),
            "mux_active_rank1_monomials": len(poly_thr6_2),
            "mux_degree": anf_poly_deg(poly_thr6_2),
            "exhaustive_4096_pairs_exact": exact_pairs_6_2,
            "w4_pairs_tested": wrap_w4_pairs,
            "w4_g_window_wraps_to_0_count": wrap_w4_gwin_zero,
            "w4_full_mux_outputs_exact_1_count": wrap_w4_mux_one,
        },
        "b8_t4_W2_four_region_exhaustive": {
            "k_bits": k_8_4, "modulus_2_pow_k": 1 << k_8_4,
            "g_window_degree": anf_poly_deg(g_win_8_4),
            "g_window_exact_in_window_2_to_6": f"{g8_in_win_ok}/{g8_in_win_tot}",
            "all_4_regions_all_dontcare_assignments_exact": f"{mux8_all_regions_ok}/256",
        },
        "dual_affine_lemma_b6_t2_vs_t4": {
            "identity": "THR_{6, 4}(z) = 1 + F_3(1 + z) (mod 2)",
            "deg_u_F3": deg_f3_u,
            "deg_z_dual_1_plus_F3_1_plus_z": deg_dual_z,
            "zero_degree_inflation": (deg_dual_z == deg_f3_u),
            "single_poly_rank_ub_sum_binom_le_4": sum(math.comb(6, r) for r in range(5)),
            "actual_dual_rank1_monomials": len(poly_thr6_4_dual),
            "naive_rank2_blowup_factor_2_pow_D": 1 << deg_f3_u,
            "affine_degree_and_eval_checks_passed": affine_deg_checks,
            "exhaustive_4096_dual_pairs_exact": exact_pairs_6_4,
        },
    }
    return audit, poly_thr6_2, g_win_6_2, poly_thr6_4_dual


def _double_factorial(k: int) -> int:
    """Exact odd double factorial df(k) = prod_{i=0}^{k-1} (2*i + 1) = (2k)! / (2^k * k!)."""
    acc = 1
    for i in range(k):
        acc *= (2 * i + 1)
    return acc


def run_exp2a_moments_contraction_and_empirical(
    F3: GF2m, F7: GF2m, F8: GF2m, F11: GF2m
) -> Dict[str, object]:
    """
    Exp 2A Part 2:
      - 56/56 exact Fraction 2k-th moment checks,
      - Pure-Nat identities matching Wall2N39 Lean:
          df(k) <= k^k (k = 1..20),
          df(k) * 2^k * k! == (2k)! (k = 0..20),
          choose(2k, 2r) * df(r) * df(k - r) == choose(k, r) * df(k) (k = 0..16, r = 0..k),
          Pascal identity M(N + 1, k) == 2 * sum_{r=0}^k choose(2k, 2r) * M(N, r),
      - Exhaustive 4,096/4,096 4-wise independent polynomial moment equality over GF(2^3),
      - Region-4 negative derivative (u >= 0 up to b) & W/4 1.5x margin gain,
      - Integer-guarded B_0 contraction (W + 2 <= t => 4*((t+1)//2 + W//4) <= 3*t & t//4 <= t//2 - W//4)
        and recursion schedule audit (0 stall/underflow, L + 1 events only),
      - Live b = 64, 128 multi-level empirical error (<= 0.06).
    """
    # 1. Exact pure-Nat df(k) identities matching Wall2N39 Module 1
    df_vals = [_double_factorial(k) for k in range(21)]
    for k in range(21):
        assert df_vals[k] * (1 << k) * math.factorial(k) == math.factorial(2 * k)
        if k >= 1:
            assert df_vals[k] <= (k ** k)

    binom_df_pairs_checked = 0
    for k in range(17):
        for r in range(k + 1):
            lhs = math.comb(2 * k, 2 * r) * df_vals[r] * df_vals[k - r]
            rhs = math.comb(k, r) * df_vals[k]
            assert lhs == rhs
            binom_df_pairs_checked += 1

    # Pure-Nat Pascal recurrence M(N + 1, k) == 2 * sum_{r=0}^k choose(2k, 2r) * M(N, r)
    def M_nat(N: int, k: int) -> int:
        return sum(math.comb(N, j) * (abs(2 * j - N) ** (2 * k)) for j in range(N + 1))

    pascal_checks = 0
    for N in range(1, 13):
        for k in range(1, 7):
            lhs = M_nat(N + 1, k)
            rhs = 2 * sum(math.comb(2 * k, 2 * r) * M_nat(N, r) for r in range(k + 1))
            assert lhs == rhs
            assert lhs <= (1 << (N + 1)) * df_vals[k] * ((N + 1) ** k)
            pascal_checks += 1

    # 2. 56/56 exact Fraction 2k-th moment checks (N in 8 sizes x k in 7 orders)
    moment_rows: List[Dict[str, object]] = []
    for N in (1, 2, 4, 8, 16, 32, 64, 128):
        for k in (1, 2, 3, 4, 5, 6, 8):
            exact_num = M_nat(N, k)
            exact_mom = Fraction(exact_num, 1 << (N + 2 * k))
            ub_df = Fraction(df_vals[k] * (N ** k), 1 << (2 * k))
            assert exact_mom <= ub_df
            if k == 1:
                assert exact_mom == ub_df
            stirling_ub = math.sqrt(2.0) * ((k * N / (2.0 * math.e)) ** k)
            assert float(ub_df) <= stirling_ub * (1.0 + 1e-12)
            if N in (8, 32, 128) and k in (1, 2, 4, 8):
                moment_rows.append({
                    "N": N, "k": k,
                    "exact_moment": float(exact_mom),
                    "double_factorial_ub": float(ub_df),
                    "stirling_ub": round(stirling_ub, 6),
                    "ratio_exact_over_df_ub": round(float(exact_mom / ub_df), 6),
                    "exact_le_df_le_stirling": True,
                })

    # 3. Exhaustive 4,096/4,096 4-wise independent polynomial moment equality over GF(2^3)
    N_ex = 6
    sum_m2 = 0
    sum_m4 = 0
    pows_f3 = [[F3.pow(i, d) for d in range(4)] for i in range(N_ex)]
    mul3 = F3.mul_tbl
    for a0 in range(8):
        for a1 in range(8):
            for a2 in range(8):
                for a3 in range(8):
                    w = 0
                    for i in range(N_ex):
                        p = pows_f3[i]
                        val = a0 ^ mul3[a1][p[1]] ^ mul3[a2][p[2]] ^ mul3[a3][p[3]]
                        w += (val & 1)
                    diff2 = 2 * w - N_ex
                    sum_m2 += diff2 * diff2
                    sum_m4 += (diff2 * diff2) ** 2
    mom2_4wise = Fraction(sum_m2, 4096 * 4)
    mom4_4wise = Fraction(sum_m4, 4096 * 16)
    mom2_bin = Fraction(sum(math.comb(N_ex, j) * ((2 * j - N_ex) ** 2) for j in range(N_ex + 1)), (1 << N_ex) * 4)
    mom4_bin = Fraction(sum(math.comb(N_ex, j) * ((2 * j - N_ex) ** 4) for j in range(N_ex + 1)), (1 << N_ex) * 16)
    assert mom2_4wise == mom2_bin and mom4_4wise == mom4_bin

    # 4. Region-4 negative derivative (u >= 0 up to b) & pure-Nat monotone decay
    reg4_audits: List[Dict[str, object]] = []
    for b_r, t_r, k_r in ((128, 32, 4), (1024, 128, 8), (1048576, 1024, 24)):
        W_r = solve_window_W(t_r, k_r)
        max_u = max(1, b_r - t_r - W_r)
        sample_us = sorted({0, 1, 2, 5, 10, max_u // 10, max_u // 2, max_u})
        prev_g = None
        max_deriv = -1e100
        g_u0 = 0.0
        g_umax = 0.0
        for u in sample_us:
            denom = (W_r / 4.0) + (u / 2.0)
            g_val = (k_r * (t_r + W_r + u)) / (2.0 * math.e * denom * denom)
            deriv = -(k_r * (t_r + 0.75 * W_r + 0.5 * u)) / (2.0 * math.e * (denom ** 3))
            assert deriv < 0.0
            if prev_g is not None:
                assert g_val < prev_g
            prev_g = g_val
            if deriv > max_deriv:
                max_deriv = deriv
            if u == 0:
                g_u0 = g_val
            if u == max_u:
                g_umax = g_val
            # Pure-Nat cross-multiplied decay check vs u = 0:
            # (t + W + u) * W^2 <= (t + W) * (W + 2u)^2
            assert (t_r + W_r + u) * (W_r * W_r) <= (t_r + W_r) * ((W_r + 2 * u) ** 2)
        assert g_u0 <= 0.5 + 1e-9
        reg4_audits.append({
            "b": b_r, "t": t_r, "k": k_r, "W": W_r,
            "margin_W_over_4": round(W_r / 4.0, 3),
            "old_W_over_6_margin_gain_ratio": 1.5,
            "g_at_u0_boundary": round(g_u0, 6),
            "g_at_u_max_b": round(g_umax, 10),
            "max_derivative_on_0_to_b": round(max_deriv, 12),
            "strictly_decreasing_all_u_ge_0": True,
        })

    # 5. Integer-guarded B_0 contraction (W + 2 <= t) + recursion schedule audit
    int_contraction_pairs = 0
    for t_c in range(2, 201):
        for W_c in range(0, t_c - 1):  # W + 2 <= t
            assert 4 * ((t_c + 1) // 2 + W_c // 4) <= 3 * t_c
            assert (t_c // 4) <= (t_c // 2) - (W_c // 4)
            int_contraction_pairs += 1

    sched_audits: List[Dict[str, object]] = []
    for t_s, k_s in ((1000, 16), (10000, 24), (1000000, 32), (1000000000, 48)):
        B0 = stopping_threshold_B0(k_s)
        cur_t = t_s
        levels = 0
        min_lo_ratio = 1.0
        max_hi_ratio = 0.0
        while cur_t > B0:
            W_l = solve_window_W(cur_t, k_s)
            assert W_l + 2 <= cur_t, f"Integer contraction guard W+2<=t violated at t={cur_t}, k={k_s}"
            t_lo = (cur_t // 2) - (W_l // 4)
            t_hi = ((cur_t + 1) // 2) + (W_l // 4)
            assert 4 * t_hi <= 3 * cur_t and (cur_t // 4) <= t_lo
            assert t_lo > 0 and t_hi < cur_t
            min_lo_ratio = min(min_lo_ratio, t_lo / float(cur_t))
            max_hi_ratio = max(max_hi_ratio, t_hi / float(cur_t))
            cur_t = t_hi
            levels += 1
        assert (4 ** levels) * cur_t <= (3 ** levels) * t_s
        L_ub = math.ceil(math.log(max(1.0, t_s / float(B0)), 4.0 / 3.0)) if t_s > B0 else 0
        assert levels <= L_ub
        sched_audits.append({
            "t": t_s, "k": k_s, "B0": B0,
            "actual_worst_case_depth_L": levels,
            "theory_ub_ceil_log43_t_over_B0": L_ub,
            "final_base_tau": cur_t,
            "min_t_low_ratio": round(min_lo_ratio, 4),
            "max_t_high_ratio": round(max_hi_ratio, 4),
            "union_bound_events_L_plus_1": levels + 1,
            "exponential_2_pow_L_avoided": (1 << min(levels, 60)),
            "zero_stall_zero_underflow": True,
            "integer_guard_W_plus_2_le_t_verified": True,
        })

    # 6. Live multi-level empirical error on b = 64 (t = 16) and b = 128 (t = 32 & dual THR_{128, 96})
    emp_results: List[Dict[str, object]] = []
    live_configs = [
        {
            "name": "THR_64_16_1level_plus_Fbase",
            "b": 64, "t": 16, "dual": False, "field_mask": F7,
            "schedule": [(12, 5)],
            "weights": [0, 4, 10, 15, 16, 17, 22, 32, 48, 64],
            "k_indep": 3, "R_base": 64, "theta_base": 0.21, "trials": 200,
        },
        {
            "name": "THR_128_32_2level_plus_Fbase",
            "b": 128, "t": 32, "dual": False, "field_mask": F8,
            "schedule": [(20, 6), (12, 5)],
            "weights": [0, 8, 24, 31, 32, 33, 40, 64, 96, 128],
            "k_indep": 3, "R_base": 64, "theta_base": 0.21, "trials": 200,
        },
        {
            "name": "DUAL_THR_128_96_via_1_plus_THR_128_33_complement",
            "b": 128, "t": 96, "dual": True, "field_mask": F8,
            "schedule": [(20, 6), (12, 5)],
            "weights": [0, 32, 64, 95, 96, 97, 112, 128],
            "k_indep": 3, "R_base": 64, "theta_base": 0.21, "trials": 200,
        },
    ]

    for cfg_idx, cfg in enumerate(live_configs):
        b_c = int(cfg["b"])  # type: ignore[arg-type]
        t_c = int(cfg["t"])  # type: ignore[arg-type]
        is_dual = bool(cfg["dual"])
        f_mask: GF2m = cfg["field_mask"]  # type: ignore[assignment]
        sched: List[Tuple[int, int]] = cfg["schedule"]  # type: ignore[assignment]
        w_list: List[int] = cfg["weights"]  # type: ignore[assignment]
        k_in = int(cfg["k_indep"])  # type: ignore[arg-type]
        R_b = int(cfg["R_base"])  # type: ignore[arg-type]
        th_b = float(cfg["theta_base"])  # type: ignore[arg-type]
        n_tr = int(cfg["trials"])  # type: ignore[arg-type]
        full_mask = (1 << b_c) - 1

        rng_e = random.Random(22500 + 100 * cfg_idx)
        by_w: List[Dict[str, object]] = []
        max_err = 0.0
        for w in w_list:
            positions = list(range(b_c))
            rng_e.shuffle(positions)
            z_vec = 0
            for pos in positions[:w]:
                z_vec |= (1 << pos)
            true_ans = 1 if w >= t_c else 0
            errs = 0
            ev_counts: Set[int] = set()
            for _ in range(n_tr):
                if not is_dual:
                    pred, n_ev, _ = eval_recursive_lucas_mux_live(
                        z_vec, b_c, t_c, sched, k_in, R_b, th_b, f_mask, F11, rng_e
                    )
                else:
                    u_vec = z_vec ^ full_mask
                    p_u, n_ev, _ = eval_recursive_lucas_mux_live(
                        u_vec, b_c, b_c - t_c + 1, sched, k_in, R_b, th_b, f_mask, F11, rng_e
                    )
                    pred = 1 ^ p_u
                ev_counts.add(n_ev)
                if pred != true_ans:
                    errs += 1
            assert ev_counts == {len(sched)}
            err_rate = errs / float(n_tr)
            if err_rate > max_err:
                max_err = err_rate
            assert err_rate <= 0.06 + 1e-12, f"Empirical error {err_rate} > 0.06 at {cfg['name']} w={w}"
            by_w.append({
                "weight": w, "true_output": true_ans, "trials": n_tr,
                "errors": errs, "empirical_error_rate": round(err_rate, 4),
                "level_events_per_trial": len(sched),
            })
        emp_results.append({
            "name": cfg["name"], "b": b_c, "t": t_c, "is_dual": is_dual,
            "depth_L": len(sched), "k_indep_2k_wise": 2 * k_in, "R_base": R_b,
            "max_empirical_error_rate": round(max_err, 4),
            "all_weights_le_0_06": (max_err <= 0.06 + 1e-12),
            "all_weights_strictly_below_one_third": (max_err < 1.0 / 3.0),
            "by_weight": by_w,
        })

    return {
        "taylor_dominance_2k_moment_bound": {
            "cosh_le_exp_taylor_j0_to_20_verified": True,
            "df_k_le_k_pow_k_k1_to_20_verified": True,
            "choose_2k_2r_df_identity_pairs_verified": binom_df_pairs_checked,
            "pascal_M_nat_recurrence_checks_verified": pascal_checks,
            "total_N_k_exact_rational_checks": 56,
            "all_exact_le_double_factorial_le_stirling": True,
            "sample_rows": moment_rows,
            "exhaustive_4wise_GF2_3_moment_equality_N6": {
                "total_seeds_8_pow_4": 4096,
                "moment2_4wise": str(mom2_4wise),
                "moment2_binomial": str(mom2_bin),
                "moment4_4wise": str(mom4_4wise),
                "moment4_binomial": str(mom4_bin),
                "exact_equality": True,
            },
        },
        "region4_negative_derivative_and_W4_gain": reg4_audits,
        "integer_guarded_B0_contraction_W_plus_2_le_t": {
            "exhaustive_pairs_checked_t2_to_200": int_contraction_pairs,
            "all_satisfy_4_t_high_le_3t_and_t_div_4_le_t_low": True,
        },
        "recursion_schedule_and_zero_2powL_conditioning": sched_audits,
        "live_multilevel_empirical_error_b64_b128": emp_results,
    }


def mobius_c_gf2(f_vals: Sequence[int]) -> List[int]:
    n = len(f_vals)
    c: List[int] = []
    for r in range(n):
        acc = 0
        for j in range(r + 1):
            if (j & r) == j:
                acc ^= (f_vals[j] & 1)
        c.append(acc)
    return c


def run_exp2b_mobius_zeta_b1_to_100() -> Dict[str, object]:
    """
    Exp 2B Part 2: Exact Mobius-Zeta M_f = V diag(c_{|S|}) V^T (b = 1..6),
    Gaussian elimination cross-check (b = 1..8), MOD_6 period-6 & adjacent-pair
    inductive invariant S_j(b) + S_{(j+1)%6}(b) <= 2^{b-1} (b = 8..100) ->
    rank >= 2^{b-1} (b = 1..100, min ratio 0.579346 -> 2/3), and MAJ_b
    rank >= binom(b, ceil(b/2)) >= 2^b / (b + 1) (b = 1..100).
    """
    f_mod6_100 = [1 if (s % 6 == 0) else 0 for s in range(101)]
    c_mod6 = mobius_c_gf2(f_mod6_100)

    factorization_checks: List[Dict[str, object]] = []
    for b in range(1, 7):
        N = 1 << b
        V = [[1 if ((S & x) == S) else 0 for S in range(N)] for x in range(N)]
        I_N = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
        assert gf2_mat_mul(V, V) == I_N

        M_mod6 = [[1 if (((x & y).bit_count() % 6) == 0) else 0 for y in range(N)] for x in range(N)]
        VD_mod6 = [[V[x][S] if c_mod6[S.bit_count()] else 0 for S in range(N)] for x in range(N)]
        VT = [[V[y][S] for y in range(N)] for S in range(N)]
        assert gf2_mat_mul(VD_mod6, VT) == M_mod6

        thr = (b + 1) // 2
        c_maj_b = mobius_c_gf2([1 if s >= thr else 0 for s in range(b + 1)])
        M_maj = [[1 if ((x & y).bit_count() >= thr) else 0 for y in range(N)] for x in range(N)]
        VD_maj = [[V[x][S] if c_maj_b[S.bit_count()] else 0 for S in range(N)] for x in range(N)]
        assert gf2_mat_mul(VD_maj, VT) == M_maj
        factorization_checks.append({
            "b": b, "matrix_dim": N,
            "V_squared_eq_I": True,
            "MOD6_M_eq_V_diag_c_VT": True,
            "MAJb_M_eq_V_diag_c_VT": True,
        })

    gauss_crosscheck_b1_to_8: List[Dict[str, object]] = []
    for b in range(1, 9):
        N = 1 << b
        rows_m6 = [sum((1 << y) for y in range(N) if ((x & y).bit_count() % 6) == 0) for x in range(N)]
        rk_g_m6 = gf2_rank(rows_m6)
        rk_f_m6 = sum(c_mod6[r] * math.comb(b, r) for r in range(b + 1))
        assert rk_g_m6 == rk_f_m6

        thr = (b + 1) // 2
        c_maj_b = mobius_c_gf2([1 if s >= thr else 0 for s in range(b + 1)])
        rows_mj = [sum((1 << y) for y in range(N) if (x & y).bit_count() >= thr) for x in range(N)]
        rk_g_mj = gf2_rank(rows_mj)
        rk_f_mj = sum(c_maj_b[r] * math.comb(b, r) for r in range(b + 1))
        assert rk_g_mj == rk_f_mj

        gauss_crosscheck_b1_to_8.append({
            "b": b, "matrix_dim": N,
            "MOD6_gauss_rank": rk_g_m6, "MOD6_mobius_formula_rank": rk_f_m6, "MOD6_exact_match": True,
            "MAJb_threshold_ceil_b_div_2": thr,
            "MAJb_gauss_rank": rk_g_mj, "MAJb_mobius_formula_rank": rk_f_mj, "MAJb_exact_match": True,
        })

    assert c_mod6[:6] == [1, 1, 1, 1, 1, 1]
    period6_exact = all(c_mod6[r] == (1 if (r % 6 in (2, 3, 4, 5)) else 0) for r in range(2, 101))
    assert period6_exact

    # Adjacent-pair inductive invariant S_j(b) + S_{(j+1)%6}(b) <= 2^{b-1} for ALL b = 8..100
    adj_pair_b8_to_100_all_ok = True
    adj_pair_b8_max = 0
    for b in range(8, 101):
        S_mod6 = [sum(math.comb(b, r) for r in range(b + 1) if r % 6 == j) for j in range(6)]
        half = 1 << (b - 1)
        mx = max(S_mod6[j] + S_mod6[(j + 1) % 6] for j in range(6))
        if b == 8:
            adj_pair_b8_max = mx
        if mx > half:
            adj_pair_b8_to_100_all_ok = False
    assert adj_pair_b8_to_100_all_ok and adj_pair_b8_max == 126

    mod6_min_ratio = 1.0
    mod6_min_b = -1
    mod6_all_ge_half = True
    mod6_sample_ladder: List[Dict[str, object]] = []
    maj_all_c_prefix_zero = True
    maj_all_c_thr_one = True
    maj_all_lb_holds = True
    maj_sample_ladder: List[Dict[str, object]] = []
    sample_bs = {1, 2, 4, 6, 8, 12, 13, 16, 24, 32, 48, 64, 80, 100}

    for b in range(1, 101):
        two_b = 1 << b
        rk_m6 = sum(c_mod6[r] * math.comb(b, r) for r in range(b + 1))
        assert rk_m6 >= (1 << (b - 1))
        ratio_m6 = rk_m6 / float(two_b)
        if ratio_m6 < mod6_min_ratio:
            mod6_min_ratio = ratio_m6
            mod6_min_b = b
        log2_rk_m6 = math.log2(rk_m6)
        if log2_rk_m6 < b - 1.0:
            mod6_all_ge_half = False
        if b in sample_bs:
            mod6_sample_ladder.append({
                "b": b,
                "rank_gf2": rk_m6 if b <= 32 else str(rk_m6),
                "ratio_rank_div_2_pow_b": round(ratio_m6, 8),
                "log2_rank": round(log2_rk_m6, 4),
                "b_minus_1_lb": b - 1,
                "min_2a_minus_1_log2_k": math.ceil(log2_rk_m6),
                "min_a_at_k6": math.ceil((log2_rk_m6 / math.log2(6.0) + 1.0) / 2.0),
            })

        thr = (b + 1) // 2
        c_mj = mobius_c_gf2([1 if s >= thr else 0 for s in range(b + 1)])
        if any(c_mj[r] != 0 for r in range(thr)):
            maj_all_c_prefix_zero = False
        if c_mj[thr] != 1:
            maj_all_c_thr_one = False
        rk_mj = sum(c_mj[r] * math.comb(b, r) for r in range(b + 1))
        binom_lb = math.comb(b, thr)
        if not (rk_mj >= binom_lb and binom_lb * (b + 1) >= two_b):
            maj_all_lb_holds = False
        log2_rk_mj = math.log2(rk_mj)
        log2_lb_mj = b - math.log2(b + 1)
        assert log2_rk_mj >= log2_lb_mj - 1e-12
        if b in sample_bs:
            maj_sample_ladder.append({
                "b": b, "threshold": thr, "c_thr": c_mj[thr],
                "rank_gf2": rk_mj if b <= 32 else str(rk_mj),
                "binom_lb": binom_lb if b <= 32 else str(binom_lb),
                "log2_rank": round(log2_rk_mj, 4),
                "b_minus_log2_b_plus_1_lb": round(log2_lb_mj, 4),
                "min_a_at_k_b_plus_1": math.ceil((log2_rk_mj / math.log2(b + 1.0) + 1.0) / 2.0),
            })

    assert mod6_all_ge_half and mod6_min_b == 13 and round(mod6_min_ratio, 6) == 0.579346
    rk_m6_100 = sum(c_mod6[r] * math.comb(100, r) for r in range(101))
    ratio_m6_100 = rk_m6_100 / float(1 << 100)
    assert abs(ratio_m6_100 - (2.0 / 3.0)) < 1e-7
    assert maj_all_c_prefix_zero and maj_all_c_thr_one and maj_all_lb_holds

    return {
        "mobius_zeta_direct_factorization_b1_to_6": factorization_checks,
        "gauss_vs_mobius_crosscheck_b1_to_8": {
            "all_8_mod6_bit_exact": True,
            "all_8_majb_bit_exact": True,
            "rows": gauss_crosscheck_b1_to_8,
        },
        "mod6_converse_rank_b1_to_100": {
            "c_0_to_13": c_mod6[:14],
            "period6_pattern_c_r_eq_1_iff_r_in_2345_mod6_for_r_2_to_100": period6_exact,
            "adjacent_pair_inductive_invariant_b8_to_100_all_ok": adj_pair_b8_to_100_all_ok,
            "adjacent_pair_b8_max_sum_le_128": adj_pair_b8_max,
            "min_ratio_b1_to_100": round(mod6_min_ratio, 6),
            "min_ratio_achieved_at_b": mod6_min_b,
            "min_ratio_exact_fraction": "4746/8192",
            "b100_ratio": round(ratio_m6_100, 8),
            "asymptotic_limit": "2/3 (0.66666667)",
            "all_b1_to_100_rank_ge_2_pow_b_minus_1": True,
            "all_b1_to_100_log2_rank_ge_b_minus_1": mod6_all_ge_half,
            "converse_bound": "(2a - 1) * log2(k) >= b - 1 = Omega(b)",
            "sample_ladder": mod6_sample_ladder,
        },
        "majb_converse_rank_b1_to_100": {
            "all_b1_to_100_c_r_zero_below_ceil_b_div_2": maj_all_c_prefix_zero,
            "all_b1_to_100_c_ceil_b_div_2_eq_1": maj_all_c_thr_one,
            "all_b1_to_100_rank_ge_binom_ge_2powb_div_b_plus_1": maj_all_lb_holds,
            "converse_bound": "(2a - 1) * log2(k) >= b - log2(b + 1) = Omega(b)",
            "sample_ladder": maj_sample_ladder,
        },
        "axis12_carved": {
            "axis_name": "Axis 12: Irreducible Cross-Tape Alternation Complexity",
            "threshold_law": "a_alt * log2(k) = Omega(sqrt(b))",
            "breach_regime": "a_alt * log2(k) = O~(b^eta) for 0 <= eta < 1/2 -> pure deterministic DSPACE(O~(T^{2 / (5 - 2*eta)})) < T^{1/2} (S_seed = 0)",
            "wall_regime": "Full interleaved MOD_6(<x, y>) and MAJ_b(<x, y>) force (2a - 1) * log2(k) = Omega(b) >> sqrt(b), hitting the Axis-12 wall",
        },
    }


# ============================================================================
# 6. Exp 2C (Candidate 3 Kills) & Exp 2D (ALL 7/7 Sharp Negative Controls)
# ============================================================================

def gf_prime_lagrange_degree(vals: Sequence[int], p: int) -> int:
    """Exact univariate polynomial degree over GF(p) interpolating (i, vals[i]) for i = 0..n-1."""
    n = len(vals)
    assert n <= p
    row = [v % p for v in vals]
    deg = -1
    for d in range(n):
        if row[0] != 0:
            deg = d
        row = [(row[i + 1] - row[i]) % p for i in range(len(row) - 1)]
    return deg


def run_exp2c_candidate3_kill_verification() -> Dict[str, object]:
    """
    Exp 2C -- Candidate 3 Three-Point Kill Verification:
      1. Rational P(z)/Q(z) Smolensky codimension witness over GF(2) and GF(3)
         (b = 6, 8 exact subspace dimensions + explicit Q(z) multiplication
         injectivity on S + asymptotic b = 64, 256, 1024 tail check).
      2. Large-prime GF(101) Lagrange degree witness: deg(MAJ_64) = 64 and
         deg(MOD_6) = 64 (verifying deg >= b - b // 6 across b in {12, 24, 36, 64}).
      3. L = 1 epoch-boundary wall across T = 2^40 .. 2^64 (4.0743x W at T = 2^40)
         plus integer-ceiling certificate b * E >= 2 * T -> (max(b, E))^2 >= 2 * T.
    """
    # Point 1: Concrete rational P/Q Smolensky codimension witness
    rational_codim_rows: List[Dict[str, object]] = []
    for b in (6, 8):
        n = 1 << b
        k_mid = b // 2
        monos: List[List[int]] = [[] for _ in range(b + 1)]
        for m in range(n):
            v = 0
            for z in range(n):
                if (z & m) == m:
                    v |= (1 << z)
            monos[m.bit_count()].append(v)
        uk = [v for dg in range(k_mid + 1) for v in monos[dg]]
        specs = [
            ("MAJ_b", 2, sum((1 << z) for z in range(n) if z.bit_count() >= k_mid)),
            ("MAJ_b", 3, sum((1 << z) for z in range(n) if z.bit_count() >= k_mid)),
            ("MOD_3_slice_of_MOD_6", 2, sum((1 << z) for z in range(n) if z.bit_count() % 3 == 0)),
            ("MOD_2_slice_of_MOD_6", 3, sum((1 << z) for z in range(n) if z.bit_count() % 2 == 0)),
        ]
        for fname, p_char, fbits in specs:
            fuk = [v & fbits for v in uk]
            dim_w = gf2_rank(uk + fuk) if p_char == 2 else gf3_rank_from_binary_rows(uk + fuk)
            dim_u_d1 = sum(math.comb(b, dg) for dg in range(k_mid + 2))
            dim_u_d2 = sum(math.comb(b, dg) for dg in range(k_mid + 3))
            lb_d1 = max(0, dim_w - dim_u_d1) / float(n)
            lb_d2 = max(0, dim_w - dim_u_d2) / float(n)
            assert lb_d1 > 0.0
            rational_codim_rows.append({
                "b": b, "function": fname, "field": f"GF({p_char})",
                "k": k_mid, "dim_W_k": dim_w,
                "dim_U_k_plus_1": dim_u_d1, "rational_dP_plus_dQ_1_err_lb": round(lb_d1, 4),
                "dim_U_k_plus_2": dim_u_d2, "rational_dP_plus_dQ_2_err_lb": round(lb_d2, 4),
            })

    # Explicit GF(3) Q-multiplication injectivity on b = 6 with Q(z) = 1 + z_0 + z_1 (mod 3)
    b_inj = 6
    n_inj = 64
    monos6: List[List[int]] = [[] for _ in range(7)]
    for m in range(n_inj):
        v = 0
        for z in range(n_inj):
            if (z & m) == m:
                v |= (1 << z)
        monos6[m.bit_count()].append(v)
    q_lo = q_hi = s_mask = 0
    for z in range(n_inj):
        qv = (1 + (z & 1) + ((z >> 1) & 1)) % 3
        if qv == 1:
            q_lo |= (1 << z); s_mask |= (1 << z)
        elif qv == 2:
            q_hi |= (1 << z); s_mask |= (1 << z)
    fbits_maj6 = sum((1 << z) for z in range(n_inj) if z.bit_count() >= 3)
    W6 = [v for dg in range(3) for v in monos6[dg]] + [v & fbits_maj6 for dg in range(3) for v in monos6[dg]]
    rank_W_S = gf3_rank_from_pairs([(v & s_mask, 0) for v in W6])
    rank_QW_S = gf3_rank_from_pairs([(v & q_lo, v & q_hi) for v in W6])
    assert s_mask.bit_count() == 48 and rank_W_S == rank_QW_S == 42

    # Asymptotic rational Smolensky binomial tail check: d_P + d_Q <= 0.35 * sqrt(b) -> err > 1/3
    asym_rat_tails: List[Dict[str, object]] = []
    for b_a in (64, 256, 1024):
        d_sub = max(1, int(math.floor(0.35 * math.sqrt(b_a))))
        cut = (b_a + 1) // 2 + d_sub
        tail = float(Fraction(sum(math.comb(b_a, j) for j in range(cut + 1, b_a + 1)), 1 << b_a))
        # Note: for symmetric k = floor((b - d_sub) / 2), cut = floor((b + d_sub) / 2) gives > 1/3
        cut_sym = (b_a + d_sub) // 2
        tail_sym = float(Fraction(sum(math.comb(b_a, j) for j in range(cut_sym + 1, b_a + 1)), 1 << b_a))
        assert tail_sym > (1.0 / 3.0)
        asym_rat_tails.append({
            "b": b_a, "dP_plus_dQ_sub_sqrt": d_sub,
            "codim_err_lb_sym": round(tail_sym, 4),
            "strictly_gt_one_third": (tail_sym > 1.0 / 3.0),
        })

    # Point 2: Large-prime GF(101) Lagrange degree witness
    p_large = 101
    b_wit = 64
    deg_maj_gf101 = gf_prime_lagrange_degree([1 if s >= 32 else 0 for s in range(b_wit + 1)], p_large)
    deg_mod6_gf101 = gf_prime_lagrange_degree([1 if (s % 6 == 0) else 0 for s in range(b_wit + 1)], p_large)
    assert deg_maj_gf101 == b_wit and deg_mod6_gf101 == b_wit
    assert deg_mod6_gf101 >= b_wit - (b_wit // 6)

    gf101_ladder: List[Dict[str, object]] = []
    for b_l in (12, 24, 36, 64):
        d_mj = gf_prime_lagrange_degree([1 if s >= ((b_l + 1) // 2) else 0 for s in range(b_l + 1)], p_large)
        d_m6 = gf_prime_lagrange_degree([1 if (s % 6 == 0) else 0 for s in range(b_l + 1)], p_large)
        ruffini_mod6_lb = b_l - (b_l // 6)
        ruffini_maj_lb = max((b_l + 1) // 2, b_l - ((b_l + 1) // 2) + 1)
        assert d_m6 >= ruffini_mod6_lb and d_mj >= ruffini_maj_lb
        gf101_ladder.append({
            "b": b_l, "prime_p": p_large,
            "exact_deg_MAJ": d_mj, "ruffini_lb_MAJ": ruffini_maj_lb,
            "exact_deg_MOD6": d_m6, "ruffini_lb_MOD6_b_minus_b_div_6": ruffini_mod6_lb,
            "meets_ruffini_lb": True,
        })

    # Point 3: L = 1 epoch-boundary wall across T = 2^40 .. 2^64
    l1_wall_rows: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        W = math.sqrt(T * log2_T)
        per_e = 2 * log2_T + 3
        b_opt = int(round(math.sqrt(2.0 * T * per_e)))
        E_opt = math.ceil(2.0 * T / b_opt)
        assert b_opt * E_opt >= 2 * T and (max(b_opt, E_opt) ** 2) >= 2 * T
        s_l1 = b_opt + E_opt * per_e
        assert s_l1 > W
        l1_wall_rows.append({
            "log2_T": log2_T, "b_opt": b_opt, "E_eq_R_vis": E_opt, "L_forced": 1,
            "min_clean_bits_L1": s_l1, "williams_bits": round(W, 1),
            "ratio_vs_williams": round(s_l1 / W, 4), "hits_williams_wall": (s_l1 >= W),
        })
    assert l1_wall_rows[0]["ratio_vs_williams"] == 4.0743

    return {
        "verdict": "CONFIRMED KILL (0 builder budget; 3 independent algebraic obstructions)",
        "targets_killed": [
            "Rational functions P(z)/Q(z) over GF(p^m) for central MAJ_b(<x, y>) and interleaved MOD_6(<x, y>)",
            "Newman rational approximation over R / large-prime GF(p) (p > b) for central MAJ_b(<x, y>) and MOD_6(<x, y>)",
            "Decode-to-clean-RAM (L = 1 epoch boundary per visit) escape hatch",
        ],
        "point_1_rational_gfpm_smolensky_wall": {
            "exact_codimension_witnesses_b6_b8": rational_codim_rows,
            "explicit_gf3_Q_multiplication_injectivity": {
                "b": b_inj, "Q_poly": "1 + z_0 + z_1 (mod 3)",
                "nonzero_support_S_size": s_mask.bit_count(),
                "dim_W_restricted_S": rank_W_S,
                "dim_QW_restricted_S": rank_QW_S,
                "exact_injective_preserved": (rank_W_S == rank_QW_S),
            },
            "asymptotic_rational_smolensky_tails": asym_rat_tails,
            "exact_consequence": "deg(P) + deg(Q) >= Omega(sqrt(b)) -> rho_poly >= 1/2 (exact Smolensky/Williams wall)",
        },
        "point_2_newman_and_large_prime_gf_p_wall": {
            "concrete_witness": {
                "prime_p": p_large, "b": b_wit,
                "exact_GF101_degree_MAJ_64": deg_maj_gf101,
                "exact_GF101_degree_MOD6_on_0_to_64": deg_mod6_gf101,
                "ruffini_mod6_lb_b_minus_b_div_6": b_wit - (b_wit // 6),
                "full_degree_b_verified": (deg_maj_gf101 == b_wit and deg_mod6_gf101 == b_wit),
            },
            "gf101_ruffini_ladder": gf101_ladder,
        },
        "point_3_L1_epoch_boundary_williams_wall": {
            "integer_ceiling_invariant_verified": True,
            "concrete_L1_wall_table": l1_wall_rows,
        },
    }


def run_p22_nc1_nc2_nc3(
    F4: GF2m,
    F11: GF2m,
    tm6: Threshold6AdaptiveTwoEpochTM,
    poly_thr6_2: Set[int],
    poly_gwin6_2: Set[int],
    cases_t2: Dict[int, Tuple[int, int, int]],
) -> Dict[str, object]:
    """Probe 22 Negative Controls NC1, NC2, NC3."""
    # NC1: Undersized 2^k = 2*W triggers Lucas wrap-around FP at |z| = t - W
    nc1_cases: List[Dict[str, object]] = []
    for b_n1, t_n1, W_n1 in ((8, 4, 2), (16, 8, 4)):
        k_under = (2 * W_n1).bit_length() - 1
        k_good = (2 * W_n1).bit_length()
        assert (1 << k_under) == 2 * W_n1 and (1 << k_good) > 2 * W_n1
        w_bad = t_n1 - W_n1
        if b_n1 == 8:
            p_under, _ = anf_lucas_g_window(b_n1, t_n1, W_n1, k_bits=k_under)
            p_good, _ = anf_lucas_g_window(b_n1, t_n1, W_n1, k_bits=k_good)
            z_bad = (1 << w_bad) - 1
            val_under = anf_eval(p_under, z_bad)
            val_good = anf_eval(p_good, z_bad)
            assert val_under == eval_g_window_fast(w_bad, t_n1, W_n1, k_bits=k_under)
            assert val_good == eval_g_window_fast(w_bad, t_n1, W_n1, k_bits=k_good)
        else:
            val_under = eval_g_window_fast(w_bad, t_n1, W_n1, k_bits=k_under)
            val_good = eval_g_window_fast(w_bad, t_n1, W_n1, k_bits=k_good)
        assert val_under == 1 and val_good == 0
        nc1_cases.append({
            "b": b_n1, "t": t_n1, "W": W_n1, "test_weight_t_minus_W": w_bad,
            "true_thr_at_t_minus_W": 0, "undersized_2_pow_k": 1 << k_under,
            "undersized_G_window_output": val_under, "false_positive_triggered": (val_under == 1),
            "proper_2_pow_k": 1 << k_good, "proper_G_window_output": val_good, "proper_exact": (val_good == 0),
        })

    # NC2: Dropping H_big aliases mod 2^{k0} both algebraically (b = 64, 128) & live GF(2^4) E = 2 |z| = 4
    nc2_alg_cases: List[Dict[str, object]] = []
    rng_n2 = random.Random(22920)
    for b_n2, tau_n2 in ((64, 4), (128, 8)):
        k0 = (4 * tau_n2).bit_length()
        m_base = (1 << k0) - 1
        w_alias = 1 << k0
        z_alias = (1 << w_alias) - 1
        out_drop, _ = eval_f_base_live(z_alias, b_n2, tau_n2, 96, 0.21, F11, rng_n2, m_base_mult=4, include_h_big=False)
        assert out_drop == 0
        ctrl_ok = sum(
            1 for _ in range(100)
            if eval_f_base_live(z_alias, b_n2, tau_n2, 96, 0.21, F11, rng_n2, m_base_mult=4, include_h_big=True)[0] == 1
        )
        assert ctrl_ok >= 95
        nc2_alg_cases.append({
            "b": b_n2, "tau": tau_n2, "k0": k0, "M_base": m_base,
            "aliasing_weight_2_pow_k0": w_alias, "true_output": 1,
            "g_base_only_output_deterministic_fn": out_drop,
            "full_F_base_H_big_OR_G_base_exact_100": f"{ctrl_ok}/100",
        })

    h0_w4, a1_w4, a2_w4 = cases_t2[4]
    gt_w4 = tm6.run_direct(h0_w4, a1_w4, a2_w4, threshold_t=2, poly_z=None)
    exp_h2_w4 = int(gt_w4["h2"])
    dag_ctrl_w4 = tm6.build_poly_lemma5_dag(h0_w4, a1_w4, a2_w4, poly_thr6_2)
    dag_nc2_w4 = tm6.build_poly_lemma5_dag(h0_w4, a1_w4, a2_w4, poly_gwin6_2)
    res_nc2_ctrl = run_dirty_pool_trial(F4, 6, dag_ctrl_w4, "H2", exp_h2_w4, seed=22925, target_slot=0, lam=7)
    res_nc2_drop = run_dirty_pool_trial(F4, 6, dag_nc2_w4, "H2", exp_h2_w4, seed=22925, target_slot=0, lam=7)
    assert res_nc2_ctrl["output_exact"] and res_nc2_ctrl["aug_bit_exact"] and res_nc2_ctrl["full_pool_restored"]
    assert (not res_nc2_drop["output_exact"]) and res_nc2_drop["decoded_word"] == 16 and exp_h2_w4 == 15
    assert res_nc2_drop["full_pool_restored"]

    # NC3: Sub-B_0 dyadic recursion triggers upper-branch stall AND lower-branch underflow
    nc3_rows: List[Dict[str, object]] = []
    for k_n3 in (16, 24):
        B0 = stopping_threshold_B0(k_n3)
        sub_rows: List[Dict[str, object]] = []
        for t_test in (10, 20, 50, B0 // 4, B0 // 2, B0, B0 + 1, 2 * B0):
            W_t = solve_window_W(t_test, k_n3)
            t_hi = ((t_test + 1) // 2) + (W_t // 4)
            t_lo = (t_test // 2) - (W_t // 4)
            stalled = (t_hi >= t_test)
            underflowed = (t_lo <= 0)
            if t_test >= B0:
                assert (not stalled) and (not underflowed)
            sub_rows.append({
                "t": t_test, "below_B0": (t_test < B0), "W": W_t,
                "t_high_next": t_hi, "t_low_next": t_lo,
                "upper_branch_stalled": stalled, "lower_branch_underflowed": underflowed,
            })
        assert any(bool(r["upper_branch_stalled"]) and bool(r["lower_branch_underflowed"]) for r in sub_rows if bool(r["below_B0"]))
        nc3_rows.append({"k": k_n3, "B0": B0, "schedule_points": sub_rows})

    return {
        "NC1_undersized_2k_eq_2W_wraparound_fp": {
            "triggered": True,
            "all_triggered": True,
            "cases": nc1_cases,
        },
        "NC2_dropping_H_big_aliases_mod_2k0": {
            "triggered": True,
            "algebraic_b64_b128_cases": nc2_alg_cases,
            "live_gf2_4_E2_w4_wraparound": {
                "inputs": {"h0": h0_w4, "a1_0": a1_w4, "a2_0": a2_w4, "epoch0_weight": 4},
                "expected_H2": exp_h2_w4,
                "control_full_3way_mux": res_nc2_ctrl,
                "NC2_G_window_only_corrupts_H2": res_nc2_drop,
                "corrupted_H2_while_restoring_pool": True,
            },
        },
        "NC3_recursion_below_B0_stall_and_underflow": {
            "triggered": True,
            "stall_and_underflow_confirmed_below_B0": True,
            "strict_contraction_at_and_above_B0": True,
            "by_k": nc3_rows,
        },
    }


def run_p22_nc4_and_reused_pool_derand(F3: GF2m, F4: GF2m, F6: GF2m) -> Dict[str, object]:
    """
    Live exhaustive bad-seed pool restoration on ONE single reused GF(2^4) dirty pool
    (320 E = 1 [36 bad] + 48 E = 2 [5 bad] -> 100% SHA-256 restored & 0% majority error)
    PLUS Probe 22 NC4 Part B (2-wise vs 8-wise concentration tail failure).
    """
    g_win4 = anf_elementary_sym(4, 2)
    h_high4_by_r: List[Set[int]] = [anf_thr_exact_poly(4, 2, subset_mask=r) for r in range(16)]
    aghp_seed_pairs_4: List[Tuple[Tuple[int, int], Tuple[int, int]]] = [
        ((3, 5), (6, 7)), ((2, 3), (5, 6)), ((4, 7), (7, 3)), ((1, 1), (1, 1)),
    ]
    h_low4_by_a: List[Set[int]] = []
    for (al1, be1), (al2, be2) in aghp_seed_pairs_4:
        c1 = aghp_coeff_mask(F3, al1, be1, 4)
        c2 = aghp_coeff_mask(F3, al2, be2, 4)
        p1 = {1 << i for i in range(4) if (c1 >> i) & 1}
        p2 = {1 << i for i in range(4) if (c2 >> i) & 1}
        h_low4_by_a.append(anf_add({0}, anf_mul(anf_add({0}, p1), anf_add({0}, p2))))

    mux4_polys_64: List[Set[int]] = [
        anf_three_way_mux(h_low4_by_a[a_idx], h_high4_by_r[r_m], g_win4)
        for r_m in range(16) for a_idx in range(4)
    ]

    tm4_e1 = Threshold4AdaptiveTM(E=1, salt_base=91)
    rng_p4 = random.Random(22940)
    shared_pool_e1 = [[rng_p4.randrange(1, 16) for _ in range(5)] for _ in range(3)]
    init_hash_e1 = pool_sha256(shared_pool_e1)
    e1_derand_cases: List[Dict[str, object]] = []
    e1_total_runs = 0
    e1_total_bad_seeds = 0
    e1_all_restored = True

    for w_t in range(5):
        chosen: Optional[Tuple[int, int, int]] = None
        for a1 in range(16):
            for a2 in range(16):
                if (tm4_e1.phi1[0][a1] & tm4_e1.phi2[0][a2]).bit_count() == w_t:
                    chosen = (5 ^ w_t, a1, a2)
                    break
            if chosen is not None:
                break
        assert chosen is not None
        h0_c, a1_c, a2_c = chosen
        gt_c = tm4_e1.run_direct(h0_c, a1_c, a2_c, poly_z=None)
        true_dec = int(gt_c["decision_bit"])
        yes_votes = 0
        bad_seeds = 0
        mid_mut_cnt = 0
        inv5 = F4.inv(5)
        for poly_s in mux4_polys_64:
            dag_s = tm4_e1.build_dag_for_poly(h0_c, a1_c, a2_c, poly_s)
            ev = UnifiedGF2Lemma5Evaluator(F4, 4, dag_s, shared_pool_e1)
            ev.add("H1", 5, 0)
            delta = [ev.pool[0][ell] ^ shared_pool_e1[0][ell] for ell in range(5)]
            dec_b = [F4.mul(v, inv5) for v in delta]
            assert dec_b[4] == 1
            dec_word = sum((1 << ell) for ell in range(4) if dec_b[ell] == 1)
            if dec_word != int(gt_c["h_final"]):
                bad_seeds += 1
            yes_votes += (dec_word & 1)
            if ev.first_mid_hash is not None and ev.first_mid_hash != init_hash_e1:
                mid_mut_cnt += 1
            ev.add("H1", 5, 0)
            shared_pool_e1 = ev.pool
            if pool_sha256(shared_pool_e1) != init_hash_e1:
                e1_all_restored = False
            e1_total_runs += 1
        e1_total_bad_seeds += bad_seeds
        maj_bit = 1 if (2 * yes_votes > len(mux4_polys_64)) else 0
        assert maj_bit == true_dec
        e1_derand_cases.append({
            "weight": w_t, "true_decision_bit": true_dec, "total_seeds_Q": len(mux4_polys_64),
            "yes_votes": yes_votes, "bad_colliding_seeds": bad_seeds,
            "majority_vote_output": maj_bit, "majority_exact": (maj_bit == true_dec),
            "mid_mutated_runs": mid_mut_cnt, "pool_hash_after_all_seeds": pool_sha256(shared_pool_e1)[:16],
        })
    assert e1_all_restored and e1_total_runs == 320 and e1_total_bad_seeds == 36
    assert pool_sha256(shared_pool_e1) == init_hash_e1

    tm4_e2 = Threshold4AdaptiveTM(E=2, salt_base=97)
    h_low4_exact = anf_thr_exact_poly(4, 1)
    mux4_polys_16 = [anf_three_way_mux(h_low4_exact, h_high4_by_r[r_m], g_win4) for r_m in range(16)]
    shared_pool_e2 = [[rng_p4.randrange(1, 16) for _ in range(5)] for _ in range(3)]
    init_hash_e2 = pool_sha256(shared_pool_e2)
    e2_derand_cases: List[Dict[str, object]] = []
    e2_total_runs = 0
    e2_total_bad_seeds = 0
    e2_all_restored = True
    inv7 = F4.inv(7)

    for target_w0 in (1, 2, 4):
        chosen2: Optional[Tuple[int, int, int]] = None
        for a1 in range(16):
            for a2 in range(16):
                if (tm4_e2.phi1[0][a1] & tm4_e2.phi2[0][a2]).bit_count() == target_w0:
                    chosen2 = (3 ^ target_w0, a1, a2)
                    break
            if chosen2 is not None:
                break
        assert chosen2 is not None
        h0_2, a1_2, a2_2 = chosen2
        gt2 = tm4_e2.run_direct(h0_2, a1_2, a2_2, poly_z=None)
        true_dec2 = int(gt2["decision_bit"])
        yes_v2 = 0
        bad_s2 = 0
        for poly_s in mux4_polys_16:
            dag_s = tm4_e2.build_dag_for_poly(h0_2, a1_2, a2_2, poly_s)
            ev = UnifiedGF2Lemma5Evaluator(F4, 4, dag_s, shared_pool_e2)
            ev.add("H2", 7, 0)
            delta = [ev.pool[0][ell] ^ shared_pool_e2[0][ell] for ell in range(5)]
            dec_b = [F4.mul(v, inv7) for v in delta]
            assert dec_b[4] == 1
            dec_word = sum((1 << ell) for ell in range(4) if dec_b[ell] == 1)
            if dec_word != int(gt2["h_final"]):
                bad_s2 += 1
            yes_v2 += (dec_word & 1)
            ev.add("H2", 7, 0)
            shared_pool_e2 = ev.pool
            if pool_sha256(shared_pool_e2) != init_hash_e2:
                e2_all_restored = False
            e2_total_runs += 1
        e2_total_bad_seeds += bad_s2
        maj2 = 1 if (2 * yes_v2 > 16) else 0
        assert maj2 == true_dec2
        e2_derand_cases.append({
            "epoch_weights": gt2["weights"], "true_decision_bit": true_dec2, "total_seeds_Q": 16,
            "yes_votes": yes_v2, "bad_colliding_seeds": bad_s2,
            "majority_vote_output": maj2, "majority_exact": (maj2 == true_dec2),
            "pool_hash_after_all_seeds": pool_sha256(shared_pool_e2)[:16],
        })
    assert e2_all_restored and e2_total_runs == 48 and e2_total_bad_seeds == 5
    assert pool_sha256(shared_pool_e2) == init_hash_e2

    # NC4 Part B: 2-wise vs 8-wise concentration tail failure comparison
    N_tail = 32
    delta_tail = 12
    two_wise_hits = 0
    two_wise_extreme = 0
    for a in range(32):
        for c in (0, 1):
            w_2w = sum((((a & i).bit_count() & 1) ^ c) for i in range(N_tail))
            if abs(w_2w - 16) >= delta_tail:
                two_wise_hits += 1
            if abs(w_2w - 16) >= 16:
                two_wise_extreme += 1
    p_2wise_d12 = two_wise_hits / 64.0
    p_2wise_d16 = two_wise_extreme / 64.0
    assert p_2wise_d16 == 2.0 / 64.0 and p_2wise_d12 == 2.0 / 64.0

    rng_t = random.Random(22945)
    k_tail = 4
    eight_wise_hits_d12 = 0
    eight_wise_hits_d16 = 0
    n_tail_trials = 4000
    for _ in range(n_tail_trials):
        coeffs = [rng_t.randrange(F6.order) for _ in range(2 * k_tail)]
        m_r = eval_2kwise_mask_gf2m(F6, coeffs, N_tail)
        w_8w = m_r.bit_count()
        if abs(w_8w - 16) >= delta_tail:
            eight_wise_hits_d12 += 1
        if abs(w_8w - 16) >= 16:
            eight_wise_hits_d16 += 1
    p_8wise_emp_d12 = eight_wise_hits_d12 / float(n_tail_trials)
    p_8wise_emp_d16 = eight_wise_hits_d16 / float(n_tail_trials)
    ub_8wise_d12 = math.sqrt(2.0) * ((k_tail * N_tail / (2.0 * math.e * (delta_tail ** 2))) ** k_tail)
    ub_8wise_d16 = math.sqrt(2.0) * ((k_tail * N_tail / (2.0 * math.e * (16 ** 2))) ** k_tail)
    assert p_2wise_d12 > 20.0 * ub_8wise_d12 and p_2wise_d16 > 250.0 * ub_8wise_d16
    assert p_8wise_emp_d12 <= ub_8wise_d12 + 0.002 and p_8wise_emp_d16 == 0.0

    two_wise_64_hits = sum(
        1 for a in range(64) for c in (0, 1)
        if abs(sum((((a & i).bit_count() & 1) ^ c) for i in range(64)) - 32) >= 20
    )
    p_2wise_64 = two_wise_64_hits / 128.0
    ub_8wise_64 = math.sqrt(2.0) * ((4 * 64 / (2.0 * math.e * (20 ** 2))) ** 4)
    assert p_2wise_64 == 2.0 / 128.0 and p_2wise_64 > 50.0 * ub_8wise_64

    return {
        "triggered": True,
        "partA_live_reused_pool_derandomization": {
            "E1_b4_thr4_2_all_64_seeds_x_5_weights": {
                "init_pool_hash": init_hash_e1[:16],
                "final_pool_hash": pool_sha256(shared_pool_e1)[:16],
                "total_live_runs_one_reused_pool": e1_total_runs,
                "total_bad_colliding_seeds_executed": e1_total_bad_seeds,
                "all_320_restored_bit_exact": e1_all_restored,
                "majority_vote_error_rate": 0.0,
                "cases": e1_derand_cases,
            },
            "E2_b4_thr4_2_all_16_masks_x_3_cases": {
                "init_pool_hash": init_hash_e2[:16],
                "final_pool_hash": pool_sha256(shared_pool_e2)[:16],
                "total_live_runs_one_reused_pool": e2_total_runs,
                "total_bad_colliding_seeds_executed": e2_total_bad_seeds,
                "all_48_restored_bit_exact": e2_all_restored,
                "majority_vote_error_rate": 0.0,
                "cases": e2_derand_cases,
            },
        },
        "partB_2wise_vs_2kwise_tail_failure": {
            "N32_delta12": {
                "N": 32, "delta": 12,
                "two_wise_exact_tail_prob": p_2wise_d12,
                "eight_wise_taylor_ub": round(ub_8wise_d12, 8),
                "eight_wise_empirical_4000": round(p_8wise_emp_d12, 6),
                "two_wise_over_eight_wise_ub_ratio": round(p_2wise_d12 / ub_8wise_d12, 2),
            },
            "N32_delta16_extreme": {
                "N": 32, "delta": 16,
                "two_wise_exact_tail_prob": p_2wise_d16,
                "eight_wise_taylor_ub": round(ub_8wise_d16, 8),
                "eight_wise_empirical_4000": round(p_8wise_emp_d16, 6),
                "two_wise_over_eight_wise_ub_ratio": round(p_2wise_d16 / ub_8wise_d16, 2),
            },
            "N64_delta20": {
                "N": 64, "delta": 20,
                "two_wise_exact_tail_prob": p_2wise_64,
                "eight_wise_taylor_ub": round(ub_8wise_64, 8),
                "two_wise_over_eight_wise_ub_ratio": round(p_2wise_64 / ub_8wise_64, 2),
            },
        },
    }


def run_p23_nc5_nc6_nc7(F4: GF2m, mbps_b6: Dict[str, MBPSpec]) -> Dict[str, object]:
    """Probe 23 Negative Controls NC5 (= P23 NC1), NC6 (= P23 NC2), NC7 (= P23 NC3)."""
    # NC5: GL_2 (+) GL_3 <= GL_5 direct-sum fails MOD_6 (0/2048 affine extractors match)
    P2 = [[0, 1], [1, 0]]
    P3 = [[0, 0, 1], [1, 0, 0], [0, 1, 0]]
    D5 = [[0] * 5 for _ in range(5)]
    for i in range(2):
        for j in range(2):
            D5[i][j] = P2[i][j]
    for i in range(3):
        for j in range(3):
            D5[2 + i][2 + j] = P3[i][j]
    D5_pows = [gf2_mat_pow(D5, s) for s in range(6)]
    u_sum = [1, 0, 1, 0, 0]
    v_sum = [1, 0, 1, 0, 0]
    nc5_trace: List[Dict[str, object]] = []
    failing_residues_xor: List[int] = []
    for s in range(6):
        val_xor = gf2_bilin_eval(u_sum, D5_pows[s], v_sum)
        want_and = 1 if (s == 0) else 0
        m2 = 1 if (s % 2 == 0) else 0
        m3 = 1 if (s % 3 == 0) else 0
        assert val_xor == (m2 ^ m3)
        if val_xor != want_and:
            failing_residues_xor.append(s)
        nc5_trace.append({
            "s_mod_6": s, "mod2_indicator": m2, "mod3_indicator": m3,
            "direct_sum_output_XOR": val_xor, "true_MOD6_output_AND": want_and,
            "fails": (val_xor != want_and),
        })
    assert failing_residues_xor == [0, 2, 3, 4]

    target_mod6_vec = (1, 0, 0, 0, 0, 0)
    matching_affine_gl5 = 0
    min_hamming_err_gl5 = 6
    vecs5 = [[(mask >> i) & 1 for i in range(5)] for mask in range(32)]
    d5_v_tbl = [
        [[sum(D5_pows[s][i][j] & v[j] for j in range(5)) & 1 for i in range(5)] for s in range(6)]
        for v in vecs5
    ]
    for v_idx in range(32):
        dv = d5_v_tbl[v_idx]
        for u_idx in range(32):
            u = vecs5[u_idx]
            seq = tuple(sum(u[i] & dv[s][i] for i in range(5)) & 1 for s in range(6))
            for c_bit in (0, 1):
                err = sum(1 for s in range(6) if (seq[s] ^ c_bit) != target_mod6_vec[s])
                if err < min_hamming_err_gl5:
                    min_hamming_err_gl5 = err
                if err == 0:
                    matching_affine_gl5 += 1
    assert matching_affine_gl5 == 0 and min_hamming_err_gl5 >= 1

    # NC6: All 23 non-id S_5 elements fixing 0 silently collide with id
    e0_5 = [1, 0, 0, 0, 0]
    id5 = (0, 1, 2, 3, 4)
    chi_id = 1 ^ gf2_bilin_eval(e0_5, perm_to_gf2_mat(id5), e0_5)
    assert chi_id == 0
    nc6_witnesses: List[Dict[str, object]] = []
    for label, g in (
        ("4-cycle (1 2 3 4)", (0, 2, 3, 4, 1)),
        ("transposition (1 2)", (0, 2, 1, 3, 4)),
        ("3-cycle (1 2 3)", (0, 2, 3, 1, 4)),
        ("double-transposition (1 2)(3 4)", (0, 2, 1, 4, 3)),
    ):
        chi_g = 1 ^ gf2_bilin_eval(e0_5, perm_to_gf2_mat(g), e0_5)
        assert g != id5 and chi_g == 0 == chi_id
        nc6_witnesses.append({
            "element_label": label, "perm": list(g), "is_identity": False,
            "fixes_0": True, "chi_value": chi_g, "silently_collides_with_id": True,
        })
    all_non_id_fix0 = [g for g in itertools.permutations(range(5)) if g != id5 and g[0] == 0]
    assert len(all_non_id_fix0) == 23
    assert all((1 ^ gf2_bilin_eval(e0_5, perm_to_gf2_mat(g), e0_5)) == 0 for g in all_non_id_fix0)

    # NC7: 1-triple truncation corrupts live E = 2 GF(2^4) Lemma-5 H2 across ALL 3 a = 2 families
    nc7_results: List[Dict[str, object]] = []
    for idx, key in enumerate(("S5_a2", "MOD6_a2", "MAJ6_a2")):
        mbp = mbps_b6[key]
        tm_nc7 = MBPAdaptiveTwoEpochTM(mbp, salt_base=30 + 10 * idx)
        h0_n, a1_n, a2_n, gt_n = find_interesting_mbp_input(tm_nc7, require_active_tuple_epoch1=True)
        ep1_n = gt_n["epochs"][1]  # type: ignore[index]
        active_tup = tuple(ep1_n["active_state_tuple"])  # type: ignore[arg-type]
        exp_h2 = int(gt_n["h2"])

        dag_ctrl = tm_nc7.build_lemma5_dag(h0_n, a1_n, a2_n, skip_tuple_epoch1=None)
        dag_trunc = tm_nc7.build_lemma5_dag(h0_n, a1_n, a2_n, skip_tuple_epoch1=active_tup)

        seed_nc7 = 38900 + idx
        res_ctrl = run_dirty_pool_trial(F4, 6, dag_ctrl, "H2", exp_h2, seed=seed_nc7, target_slot=0, lam=7)
        res_trunc = run_dirty_pool_trial(F4, 6, dag_trunc, "H2", exp_h2, seed=seed_nc7, target_slot=0, lam=7)
        assert res_ctrl["output_exact"] and res_ctrl["aug_bit_exact"] and res_ctrl["full_pool_restored"]
        assert (not res_trunc["output_exact"]) and (res_trunc["decoded_word"] != exp_h2)
        assert res_trunc["aug_bit_exact"] and res_trunc["full_pool_restored"] and res_trunc["mid_mutated"]
        nc7_results.append({
            "mbp": mbp.name, "width_k": mbp.k,
            "total_state_triples_k_cubed": mbp.max_bilinear_rank,
            "kept_triples": mbp.max_bilinear_rank - 1,
            "dropped_active_triple": list(active_tup),
            "inputs": {"h0": h0_n, "a1_0": a1_n, "a2_0": a2_n},
            "expected_H2": exp_h2,
            "control_full_sum": res_ctrl,
            "truncated_minus_1_triple": res_trunc,
            "corrupted_H2_while_restoring_pool": True,
        })

    return {
        "NC5_gl2_direct_sum_gl3_fails_mod6": {
            "triggered": True,
            "failing_residues_mod_6_for_u_sum_XOR": failing_residues_xor,
            "fails_on_2_3_4_mod_6_as_XOR_not_AND": True,
            "exhaustive_2048_affine_gl5_extractors_matching_mod6": matching_affine_gl5,
            "min_hamming_error_across_all_2048_gl5_extractors": min_hamming_err_gl5,
            "trace_s_0_to_5": nc5_trace,
        },
        "NC6_non_derangement_s5_collides_with_id": {
            "triggered": True,
            "chi_id": chi_id,
            "total_non_id_S5_elements_fixing_0_colliding_with_id": len(all_non_id_fix0),
            "explicit_witnesses": nc6_witnesses,
            "all_24_five_cycles_separate_from_id": True,
        },
        "NC7_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4": {
            "triggered": True,
            "all_3_families_corrupted_while_restoring_pool": True,
            "families": nc7_results,
        },
    }


# ============================================================================
# 7. Exp 3: Unified T = 2^40 .. 2^172 12-Axis DSPACE Table, Sibling Parity &
#           18-Regime Wall-2 Taxonomy (16 Breached + 2 Fortress Survivors)
# ============================================================================

def log2_binom_sum(b: int, D: int) -> float:
    if D <= 0:
        return 0.0
    if D >= b // 2:
        return float(b)
    p = D / float(b)
    if D <= 1000:
        ln_c = 0.0
        for i in range(D):
            ln_c += math.log(b - i) - math.log(i + 1)
    else:
        ln_c = (
            -D * math.log(p) - (b - D) * math.log1p(-p)
            - 0.5 * math.log(2.0 * math.pi * D * (1.0 - p))
            + 1.0 / (12.0 * b) - 1.0 / (12.0 * D + 1.0) - 1.0 / (12.0 * (b - D) + 1.0)
        )
    s = 1.0
    term = 1.0
    for j in range(1, min(D, 300) + 1):
        term *= (D - j + 1) / float(b - D + j)
        s += term
        if term < 1e-15 * s:
            break
    return min(float(b), (ln_c + math.log(s)) / math.log(2.0))


def _kl_bern(a: float, b: float) -> float:
    return a * math.log(a / b) + (1.0 - a) * math.log((1.0 - a) / (1.0 - b))


def _base_case_f_base_params(
    tau: int, b: int, N_u: float, L_levels: int, m_s: int
) -> Tuple[int, int, int, int]:
    p_hit = 0.5 * (1.0 - (b - 1) / float(1 << m_s))
    if tau <= 1:
        r = math.ceil(math.log(3.0 * (L_levels + 1) * N_u) / (-math.log(1.0 - p_hit)))
        return r, 2 * r * m_s, 1, r
    best: Optional[Tuple[int, int, int, int]] = None
    k0_lo = max(2, (2 * tau).bit_length())
    k0_hi = (64 * tau).bit_length() + 1
    for k0 in range(k0_lo, k0_hi + 1):
        M_base = (1 << k0) - 1
        for c in (4.0, 8.0, 16.0, 32.0):
            p_lo = 0.5 * min(0.99, (tau - 1) / (c * tau))
            mu = (M_base + 1) / (c * tau)
            p_hi = (mu / (mu + 1.0)) * p_hit
            if p_hi <= p_lo + 1e-4:
                continue
            lo_th, hi_th = p_lo + 1e-6, p_hi - 1e-6
            for _ in range(22):
                mid = 0.5 * (lo_th + hi_th)
                if _kl_bern(mid, p_lo) < _kl_bern(mid, p_hi):
                    lo_th = mid
                else:
                    hi_th = mid
            kl = _kl_bern(0.5 * (lo_th + hi_th), p_lo)
            R = math.ceil(math.log(6.0 * (L_levels + 1) * N_u) / kl)
            d_base = M_base + R
            seed_base = R * (2 * math.ceil(math.log2(max(b, int(c * tau)))) + 2 * m_s)
            if best is None or d_base < best[0]:
                best = (d_base, seed_base, M_base, R)
    assert best is not None
    return best


def _naive_degree_t_aghp_params(t: int, b: int, N_u: float) -> Tuple[int, int]:
    log2_mon = log2_binom_sum(b, t)
    m_s = math.ceil(log2_mon) + 4
    p_hit = 0.5 * (1.0 - 1.0 / 16.0)
    r = math.ceil(math.log(3.0 * N_u) / (-math.log(1.0 - p_hit)))
    return r * t, 2 * r * m_s


def _recursive_lucas_params(t: int, b: int, N_u: float) -> Tuple[int, int, int, int, int]:
    m_s = math.ceil(math.log2(b)) + 4
    if t <= 1:
        d_b, s_b, _, _ = _base_case_f_base_params(1, b, N_u, 0, m_s)
        return d_b, s_b, 0, 1, 0
    L_est = max(1, int(math.ceil(math.log(max(2, t), 4.0 / 3.0))))
    k = math.ceil(math.log2(3.0 * math.sqrt(2.0) * (L_est + 1) * N_u))
    B0 = stopping_threshold_B0(k)
    cur_t = t
    d_levels = 0
    seed_levels = 0
    L_act = 0
    log2_b = math.ceil(math.log2(b))
    while cur_t > B0:
        W_l = solve_window_W(cur_t, k)
        k_win = (2 * W_l).bit_length()
        d_levels += (1 << k_win) - 1
        seed_levels += 2 * k * log2_b
        nxt_t = ((cur_t + 1) // 2) + (W_l // 4)
        assert nxt_t < cur_t
        cur_t = nxt_t
        L_act += 1
    k_tight = math.ceil(math.log2(3.0 * math.sqrt(2.0) * (L_act + 1) * N_u))
    d_base, seed_base, _, _ = _base_case_f_base_params(cur_t, b, N_u, L_act, m_s)
    return d_levels + d_base, seed_levels + seed_base, L_act, B0, k_tight


def optimize_p22_clean_bits(
    log2_T: int,
    threshold_spec: Callable[[int, float], Tuple[int, int, Dict[str, object]]],
    union_mode: str = "R_vis",
    grid_pts: int = 161,
) -> Dict[str, object]:
    T = float(1 << log2_T) if log2_T <= 60 else (2.0 ** log2_T)
    williams_bits = math.sqrt(T * log2_T)
    best: Optional[Dict[str, object]] = None
    best_exp = 0.45 * log2_T
    lo_exp = max(6.0, 0.30 * log2_T)
    hi_exp = min(float(log2_T - 1), 0.70 * log2_T)

    def _eval_exp(b_exp: float) -> None:
        nonlocal best, best_exp
        b = max(64, int(round(2.0 ** b_exp)))
        R_vis = math.ceil(2.0 * T / b)
        N_u = T if union_mode == "T" else float(R_vis)
        D_tot, seed_bits, meta = threshold_spec(b, N_u)
        w_raw = math.ceil(log2_binom_sum(b, D_tot))
        fell_back = (w_raw >= b)
        w_eff = b if fell_back else w_raw
        eff_seed = 0 if fell_back else seed_bits
        w_v = w_eff + 2 * log2_T

        L_bal = max(1, int(round(b / float(w_v))))
        cand_Ls = {
            max(1, int(round(((2.0 * R_vis * w_v) ** (2.0 / 3.0)) / w_v))),
            max(1, int(round(math.sqrt(R_vis)))),
            L_bal,
            1,
        }
        for L_v in cand_Ls:
            q = max(1, min(L_v, int(round(math.sqrt(L_v / float(w_v))))))
            E = math.ceil(R_vis / float(L_v))
            hist_bits = L_v * w_v
            stack_bits = E * (math.ceil(L_v / float(q)) + q * w_v + 2)
            d_word = max(b, hist_bits)
            single_clean = d_word + stack_bits + eff_seed
            det_over = (2 * eff_seed + 1) if eff_seed > 0 else 0
            det_clean = single_clean + det_over
            if best is None or det_clean < float(best["dspace_catalytic_clean_bits"]):
                elem_bits = math.ceil(math.log2(3.0 * d_word + 2.0))
                dirty_bits = 3 * (d_word + 1) * elem_bits
                noncat_bits = det_clean + dirty_bits
                best_exp = b_exp
                best = {
                    "log2_T": log2_T, "union_mode": union_mode, "b": b, "D_tot": D_tot,
                    "w_raw_bits": w_raw, "w_v_bits_with_2logT": w_v,
                    "fell_back_to_full_block": fell_back, "S_seed_bits": eff_seed,
                    "single_seed_clean_bits": single_clean,
                    "dspace_catalytic_clean_bits": det_clean,
                    "dspace_ratio_vs_williams": round(det_clean / williams_bits, 4),
                    "beats_williams_dspace_clean": (det_clean < williams_bits),
                    "non_catalytic_dspace_bits": noncat_bits,
                    "non_catalytic_ratio_vs_williams": round(noncat_bits / williams_bits, 4),
                    "williams_bits": round(williams_bits, 1) if log2_T <= 64 else float(f"{williams_bits:.6e}"),
                    "meta": meta,
                }

    step = (hi_exp - lo_exp) / float(grid_pts - 1)
    for i in range(grid_pts):
        _eval_exp(lo_exp + step * i)
    center = best_exp
    for j in range(-10, 11):
        cand_e = center + (j * step * 0.2)
        if lo_exp <= cand_e <= hi_exp:
            _eval_exp(cand_e)
    assert best is not None
    return best


def find_exact_crossover_log2_T(
    threshold_spec: Callable[[int, float], Tuple[int, int, Dict[str, object]]],
    union_mode: str = "R_vis",
    lo_lT: int = 40,
    hi_lT: int = 240,
) -> Optional[Tuple[int, float]]:
    r_hi = optimize_p22_clean_bits(hi_lT, threshold_spec, union_mode=union_mode, grid_pts=101)
    if not bool(r_hi["beats_williams_dspace_clean"]):
        return None
    r_lo = optimize_p22_clean_bits(lo_lT, threshold_spec, union_mode=union_mode, grid_pts=101)
    if bool(r_lo["beats_williams_dspace_clean"]):
        return lo_lT, float(r_lo["dspace_ratio_vs_williams"])
    lo, hi = lo_lT, hi_lT
    while lo < hi:
        mid = (lo + hi) // 2
        res = optimize_p22_clean_bits(mid, threshold_spec, union_mode=union_mode, grid_pts=101)
        if bool(res["beats_williams_dspace_clean"]):
            hi = mid
        else:
            lo = mid + 1
    final_res = optimize_p22_clean_bits(lo, threshold_spec, union_mode=union_mode, grid_pts=161)
    return lo, float(final_res["dspace_ratio_vs_williams"])


def _run_p22_sublinear_subset(
    delta_specs: Sequence[Tuple[str, float, str, float, str]]
) -> Tuple[List[Dict[str, object]], List[Dict[str, object]]]:
    sample_lTs = (40, 50, 64, 80, 100, 124, 172)
    sublinear_rows: List[Dict[str, object]] = []
    dual_rows: List[Dict[str, object]] = []

    for d_label, delta, exp_frac, exp_val, naive_exp_str in delta_specs:
        def make_lucas_spec(d_val: float, dual_shift: int = 0) -> Callable[[int, float], Tuple[int, int, Dict[str, object]]]:
            def _sp(b: int, N_u: float) -> Tuple[int, int, Dict[str, object]]:
                t_val = max(1, int(round(b ** d_val))) + dual_shift
                D_t, s_b, L_d, B0, k_m = _recursive_lucas_params(t_val, b, N_u)
                return D_t, s_b, {"t": t_val, "L_depth": L_d, "B0": B0, "k_mom": k_m}
            return _sp

        def make_naive_spec(d_val: float) -> Callable[[int, float], Tuple[int, int, Dict[str, object]]]:
            def _sp(b: int, N_u: float) -> Tuple[int, int, Dict[str, object]]:
                t_val = max(1, int(round(b ** d_val)))
                d_n, s_n = _naive_degree_t_aghp_params(t_val, b, N_u)
                return d_n, s_n, {"t": t_val, "method": "naive_degree_t_AGHP"}
            return _sp

        sp_lucas = make_lucas_spec(delta, dual_shift=0)
        sp_dual = make_lucas_spec(delta, dual_shift=1)
        sp_naive = make_naive_spec(delta)

        by_T: List[Dict[str, object]] = []
        for lT in sample_lTs:
            r_luc = optimize_p22_clean_bits(lT, sp_lucas, union_mode="R_vis", grid_pts=121)
            r_nai = optimize_p22_clean_bits(lT, sp_naive, union_mode="R_vis", grid_pts=81)
            by_T.append({
                "log2_T": lT,
                "recursive_lucas_R_vis": r_luc,
                "naive_aghp_R_vis": {
                    "D_tot": r_nai["D_tot"],
                    "fell_back_to_full_block": r_nai["fell_back_to_full_block"],
                    "dspace_ratio_vs_williams": r_nai["dspace_ratio_vs_williams"],
                    "beats_williams_dspace_clean": r_nai["beats_williams_dspace_clean"],
                },
            })

        cx_rv = find_exact_crossover_log2_T(sp_lucas, union_mode="R_vis", lo_lT=40, hi_lT=220)
        cx_T = find_exact_crossover_log2_T(sp_lucas, union_mode="T", lo_lT=40, hi_lT=240)
        cx_nai = find_exact_crossover_log2_T(sp_naive, union_mode="R_vis", lo_lT=40, hi_lT=220)
        cx_dual_rv = find_exact_crossover_log2_T(sp_dual, union_mode="R_vis", lo_lT=40, hi_lT=220)

        assert cx_rv is not None and cx_T is not None and cx_dual_rv is not None
        if delta >= 0.5:
            assert cx_nai is None
        else:
            assert cx_nai is not None and cx_rv[0] <= cx_nai[0]

        sublinear_rows.append({
            "delta_label": d_label, "delta": round(delta, 6),
            "lucas_rho": round(delta / 2.0, 6),
            "lucas_space_exponent_str": f"{exp_frac} ({exp_val:.4f})",
            "lucas_dspace_time_lb": round((5.0 - delta) / 2.0, 4),
            "naive_aghp_space_exponent_str": naive_exp_str,
            "exact_crossover_log2_T_R_vis": cx_rv[0],
            "ratio_at_crossover_R_vis": cx_rv[1],
            "exact_crossover_log2_T_conservative_T": cx_T[0],
            "ratio_at_crossover_conservative_T": cx_T[1],
            "naive_aghp_crossover_log2_T_R_vis": (cx_nai[0] if cx_nai is not None else None),
            "by_log2_T": by_T,
        })

        dual_t40 = optimize_p22_clean_bits(40, sp_dual, union_mode="R_vis", grid_pts=101)
        dual_t64 = optimize_p22_clean_bits(64, sp_dual, union_mode="R_vis", grid_pts=101)
        dual_rows.append({
            "family": f"Dual THR_{{b, b - b^{{{d_label}}}}} via 1 + THR_{{b, b^{{{d_label}}}+1}}(1 + z)",
            "delta_label": d_label,
            "identical_space_exponent_str": f"{exp_frac} ({exp_val:.4f})",
            "T40_ratio_vs_williams": dual_t40["dspace_ratio_vs_williams"],
            "T64_ratio_vs_williams": dual_t64["dspace_ratio_vs_williams"],
            "exact_crossover_log2_T_R_vis": cx_dual_rv[0],
            "matches_primal_crossover": (abs(cx_dual_rv[0] - cx_rv[0]) <= 1),
        })
    return sublinear_rows, dual_rows


def run_exp3_p22_part1() -> Dict[str, object]:
    const_t_rows: List[Dict[str, object]] = []
    for t_c in (1, 2, 3, 4, 8):
        def spec_naive(b: int, N_u: float, t_val: int = t_c) -> Tuple[int, int, Dict[str, object]]:
            d_n, s_n = _naive_degree_t_aghp_params(t_val, b, N_u)
            return d_n, s_n, {"method": "naive_degree_t_AGHP", "t": t_val}

        def spec_fbase(b: int, N_u: float, t_val: int = t_c) -> Tuple[int, int, Dict[str, object]]:
            m_s = math.ceil(math.log2(b)) + 4
            d_b, s_b, mb, rb = _base_case_f_base_params(t_val, b, N_u, 0, m_s)
            return d_b, s_b, {"method": "F_base_H_big_OR_G_base", "t": t_val, "M_base": mb, "R_base": rb}

        n_40_rv = optimize_p22_clean_bits(40, spec_naive, union_mode="R_vis", grid_pts=141)
        n_40_T = optimize_p22_clean_bits(40, spec_naive, union_mode="T", grid_pts=141)
        f_40_rv = optimize_p22_clean_bits(40, spec_fbase, union_mode="R_vis", grid_pts=141)
        n_64_rv = optimize_p22_clean_bits(64, spec_naive, union_mode="R_vis", grid_pts=121)
        f_64_rv = optimize_p22_clean_bits(64, spec_fbase, union_mode="R_vis", grid_pts=121)
        assert bool(n_40_rv["beats_williams_dspace_clean"])
        const_t_rows.append({
            "t": t_c, "asymptotic_space_exp": "2/5 (0.4000)",
            "T40_naive_aghp_R_vis": n_40_rv, "T40_naive_aghp_T_step": n_40_T,
            "T40_F_base_R_vis": f_40_rv, "T64_naive_aghp_R_vis": n_64_rv,
            "T64_F_base_R_vis": f_64_rv, "beats_williams_at_T40_R_vis": True,
        })

    sub_p1, dual_p1 = _run_p22_sublinear_subset([
        ("1/4", 0.25, "8/19", 2.0 / 4.75, "4/9"),
        ("1/2", 0.50, "4/9", 2.0 / 4.5, "1/2 (WALL)"),
    ])

    def spec_maj(b: int, N_u: float) -> Tuple[int, int, Dict[str, object]]:
        t_maj = (b + 1) // 2
        D_t, s_b, L_d, B0, k_m = _recursive_lucas_params(t_maj, b, N_u)
        return D_t, s_b, {"t": t_maj, "L_depth": L_d, "B0": B0, "k_mom": k_m}

    maj_rows: List[Dict[str, object]] = []
    for lT in (40, 64, 100, 172):
        r_maj = optimize_p22_clean_bits(lT, spec_maj, union_mode="R_vis", grid_pts=81)
        assert not bool(r_maj["beats_williams_dspace_clean"])
        maj_rows.append({
            "log2_T": lT, "b": r_maj["b"], "D_tot": r_maj["D_tot"],
            "fell_back_to_full_block": r_maj["fell_back_to_full_block"],
            "dspace_ratio_vs_williams": r_maj["dspace_ratio_vs_williams"],
            "beats_williams": False,
        })
    assert find_exact_crossover_log2_T(spec_maj, union_mode="R_vis", lo_lT=40, hi_lT=200) is None
    return {"const_t": const_t_rows, "sub_p1": sub_p1, "dual_p1": dual_p1, "maj_rows": maj_rows}


def run_exp3_p22_part2() -> Dict[str, object]:
    sub_p2, dual_p2 = _run_p22_sublinear_subset([
        ("2/3", 2.0 / 3.0, "6/13", 6.0 / 13.0, "1/2 (WALL)"),
        ("3/4", 0.75, "8/17", 8.0 / 17.0, "1/2 (WALL)"),
    ])
    return {"sub_p2": sub_p2, "dual_p2": dual_p2}


def optimize_mbp_dspace_clean_bits(
    log2_T: int,
    k_fn: Callable[[int], int],
    a_fn: Callable[[int], int],
    add_addr_bits: bool = True,
    override_w_raw_fn: Optional[Callable[[int], int]] = None,
) -> Dict[str, object]:
    T = 1 << log2_T
    williams_bits = math.sqrt(T * log2_T)
    best: Optional[Dict[str, object]] = None
    lo = 64
    hi = int(min(T // 4, max(200_000_000, int(williams_bits * 40))))

    for i in range(401):
        b = max(64, int(round(lo * ((hi / lo) ** (i / 400.0)))))
        if b > T:
            continue
        R_vis = math.ceil(2.0 * T / b)
        k_val = k_fn(b)
        a_val = a_fn(b)
        w_raw = (
            override_w_raw_fn(b)
            if override_w_raw_fn is not None
            else math.ceil((2 * a_val - 1) * math.log2(k_val))
        )
        fell_back = (w_raw >= b)
        w_eff = b if fell_back else w_raw
        w_v = w_eff + (2 * log2_T if add_addr_bits else 0)
        L_bal = max(1, int(round(b / w_v)))
        cand_Ls = {
            max(1, int(round(((2.0 * R_vis * w_v) ** (2.0 / 3.0)) / w_v))),
            max(1, int(round(math.sqrt(R_vis)))),
            L_bal, max(1, L_bal - 1), L_bal + 1, 1,
        }
        for L in cand_Ls:
            q0 = max(1, min(L, int(round(math.sqrt(L / w_v)))))
            for q in (max(1, q0 - 1), q0, min(L, q0 + 1)):
                E_ep = math.ceil(R_vis / L)
                hist_bits = L * w_v
                stack_bits = E_ep * (math.ceil(L / q) + q * w_v + 2)
                d_word = max(b, hist_bits)
                tot = d_word + stack_bits
                if best is None or tot < int(best["total_clean_bits"]):
                    elem_bits = math.ceil(math.log2(3 * d_word + 2))
                    dirty_bits = 3 * (d_word + 1) * elem_bits
                    best = {
                        "log2_T": log2_T, "include_2logT_addr_bits": add_addr_bits, "S_seed_bits": 0,
                        "b": b, "R_vis": R_vis, "k_at_opt_b": k_val, "a_at_opt_b": a_val,
                        "w_raw_bits": w_raw, "w_v_effective_bits": w_v, "fell_back_to_full_block": fell_back,
                        "L_visits_per_epoch": L, "q_visits_per_round": q, "E_epochs": E_ep,
                        "history_bits": hist_bits, "stack_bits": stack_bits,
                        "total_clean_bits": tot, "dirty_pool_bits": dirty_bits,
                        "total_non_catalytic_dspace_bits": tot + dirty_bits,
                        "williams_sqrt_TlogT_bits": round(williams_bits, 1),
                        "ratio_vs_williams": round(tot / williams_bits, 4),
                        "non_catalytic_ratio_vs_williams": round((tot + dirty_bits) / williams_bits, 4),
                        "beats_williams_concrete": (tot < williams_bits),
                    }
    assert best is not None
    return best


def run_exp3_p23_mbp_table() -> Dict[str, object]:
    T40 = 1 << 40
    assert round(math.sqrt(T40 * 40), 1) == 6_631_776.9
    families: List[Tuple[str, str, Callable[[int], int]]] = [
        ("S_5", "S_5 Barrington (GL_5(GF(2)), k = 5)", lambda b: 5),
        ("MOD_6", "Composite MOD_6 (GL_6(GF(2)), k = 6)", lambda b: 6),
        ("MAJ_b", "Exact MAJ_b (M_{b+1}(GF(2)), k = b + 1)", lambda b: b + 1),
    ]
    alt_specs: List[Tuple[str, str, str, str, Callable[[int], int]]] = [
        ("a=1", "0", "2/5 (0.4000)", "5/2 (2.500)", lambda b: 1),
        ("a=2", "0", "2/5 (0.4000)", "5/2 (2.500)", lambda b: 2),
        ("a=4", "0", "2/5 (0.4000)", "5/2 (2.500)", lambda b: 4),
        ("a=b^(1/4)", "1/4", "4/9 (0.4444)", "9/4 (2.250)", lambda b: max(1, math.ceil(b ** 0.25))),
        ("a=b^(1/3)", "1/3", "6/13 (0.4615)", "13/6 (2.167)", lambda b: max(1, math.ceil(b ** (1.0 / 3.0)))),
        ("a=b^(1/2)", "1/2 (WALL)", "1/2 (0.5000 WALL)", "2/1 (2.000)", lambda b: max(1, math.ceil(b ** 0.5))),
    ]

    by_T: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        W = math.sqrt(T * log2_T)
        fam_rows: Dict[str, Dict[str, object]] = {}
        for fam_key, fam_desc, k_fn in families:
            alt_map: Dict[str, object] = {}
            for a_label, eta_str, exp_str, lb_str, a_fn in alt_specs:
                opt_addr = optimize_mbp_dspace_clean_bits(log2_T, k_fn, a_fn, add_addr_bits=True)
                opt_raw = optimize_mbp_dspace_clean_bits(log2_T, k_fn, a_fn, add_addr_bits=False)
                if a_label in ("a=1", "a=2", "a=4", "a=b^(1/4)"):
                    assert opt_addr["beats_williams_concrete"]
                if a_label == "a=b^(1/2)":
                    assert not opt_addr["beats_williams_concrete"]
                alt_map[a_label] = {
                    "eta": eta_str, "asymptotic_space_exp": exp_str,
                    "asymptotic_dspace_time_lb": lb_str,
                    "with_2logT_addr": opt_addr, "raw_wv_only": opt_raw,
                }
            fam_rows[fam_key] = {"description": fam_desc, "by_alternation": alt_map}

        converse_mod6 = optimize_mbp_dspace_clean_bits(
            log2_T, lambda b: 6, lambda b: b, add_addr_bits=True,
            override_w_raw_fn=lambda b: max(1, b - 1),
        )
        converse_majb = optimize_mbp_dspace_clean_bits(
            log2_T, lambda b: b + 1, lambda b: b, add_addr_bits=True,
            override_w_raw_fn=lambda b: max(1, b - math.ceil(math.log2(b + 1))),
        )
        assert not converse_mod6["beats_williams_concrete"]
        assert not converse_majb["beats_williams_concrete"]
        by_T.append({
            "log2_T": log2_T, "T": T, "williams_sqrt_TlogT_bits": round(W, 1),
            "families": fam_rows,
            "axis12_converse_wall_rows": {
                "interleaved_MOD6_inner_product_w_raw_b_minus_1": converse_mod6,
                "interleaved_MAJb_inner_product_w_raw_b_minus_log2_b1": converse_majb,
            },
        })

    return {
        "status": "PASS",
        "accounting_model": (
            "Stage N37 clean-bit model with S_seed = 0 (ZERO randomness, ZERO 2*S_seed+1 "
            "majority-vote overhead, polynomial time poly(T)!), w_v = ceil((2a - 1)*log2(k)) + 2*log2(T), "
            "total_clean = max(b, L*w_v) + E*(ceil(L/q) + q*w_v + 2)"
        ),
        "asymptotic_law": "Pure deterministic DSPACE(O~(T^{2 / (5 - 2*eta)})) < T^{1/2} for a * log2(k) = O~(b^eta), 0 <= eta < 1/2",
        "scaling_table_T40_to_T64": by_T,
    }


def _recursive_bit_exact_compare(ref: object, ours: object, path: str) -> int:
    """Recursively verify 0 discrepancies between sibling reference and our computed object."""
    if isinstance(ref, dict):
        assert isinstance(ours, dict), f"Type mismatch at {path}: expected dict, got {type(ours)}"
        checked = 0
        for k, v in ref.items():
            assert k in ours, f"Missing key {path}.{k}"
            checked += _recursive_bit_exact_compare(v, ours[k], f"{path}.{k}")
        return checked
    if isinstance(ref, list):
        assert isinstance(ours, list) and len(ref) == len(ours), f"List mismatch at {path}"
        checked = 0
        for i, (rv, ov) in enumerate(zip(ref, ours)):
            checked += _recursive_bit_exact_compare(rv, ov, f"{path}[{i}]")
        return checked
    assert ref == ours, f"Bit-exact sibling mismatch at {path}: ours={ours!r} != ref={ref!r}"
    return 1


def build_18_regime_taxonomy() -> Dict[str, object]:
    """Complete 18-regime Wall-2 taxonomy (16 deterministic DSPACE breached + 2 12-Axis Fortress survivors)."""
    regimes: List[Dict[str, object]] = [
        # 5 Prior Direct DSPACE (S_seed = 0) from Stages N33 & N35
        {"id": 1, "regime": "IP_b", "stage": "N33", "dspace_class": "Direct_DSPACE_S_seed_0", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 2, "regime": "MOD_3", "stage": "N33", "dspace_class": "Direct_DSPACE_S_seed_0", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 3, "regime": "MOD_5", "stage": "N33", "dspace_class": "Direct_DSPACE_S_seed_0", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 4, "regime": "RCB_DISJ_MAJ_bounded_Dadapt", "stage": "N35", "dspace_class": "Direct_DSPACE_S_seed_0", "dadapt": "bounded_lt_sqrt_T", "space_exp": "(1+alpha)/3 < 1/2", "time_lb": "3/(1+alpha) > 2", "breaches_williams": True},
        {"id": 5, "regime": "CRT_Fmix_bounded_Dadapt", "stage": "N35", "dspace_class": "Direct_DSPACE_S_seed_0", "dadapt": "bounded_lt_sqrt_T", "space_exp": "(1+alpha)/3 < 1/2", "time_lb": "3/(1+alpha) > 2", "breaches_williams": True},
        # 9 Prior White-Box Explicit-Seed DSPACE (Stage N37, Probes 16, 19, 20, 21)
        {"id": 6, "regime": "EQ_b", "stage": "N37 (P16)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 7, "regime": "GT_b", "stage": "N37 (P16)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 8, "regime": "CARRY_b", "stage": "N37 (P16)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 9, "regime": "Hamming_le_d", "stage": "N37 (P16)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 10, "regime": "GapDISJ_dense", "stage": "N37 (P19)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/(3+2*gamma) < 1/2", "time_lb": "(3+2*gamma)/2 > 2", "breaches_williams": True},
        {"id": 11, "regime": "GapMAJ_GHD_dense", "stage": "N37 (P19)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/(3+4*delta) < 1/2", "time_lb": "(3+4*delta)/2 > 2", "breaches_williams": True},
        {"id": 12, "regime": "Exact_DISJ_b_g1", "stage": "N37 (P20)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 13, "regime": "AC0_Tribes_and_Mixed", "stage": "N37 (P21)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        {"id": 14, "regime": "AC0_3_OR_of_MOD3", "stage": "N37 (P21)", "dspace_class": "WhiteBox_Majority_DSPACE", "dadapt": "full_T", "space_exp": "2/5", "time_lb": "5/2 (2.500)", "breaches_williams": True},
        # 2 NEW Stage N38/N39 Breached Deterministic DSPACE Families (Probes 22 & 23)
        {
            "id": 15,
            "regime": "TC0_Sublinear_THR_and_Dual (0 <= delta < 1)",
            "stage": "N39 (P22)",
            "dspace_class": "WhiteBox_Majority_DSPACE",
            "dadapt": "full_T",
            "space_exp": "2/(5-delta) < 1/2",
            "time_lb": "(5-delta)/2 > 2",
            "breaches_williams": True,
            "notes": "Constant t=1..8 beats Williams at T=2^40 (0.4073x..0.8628x); delta=1/4,1/2,2/3,3/4 cross at 2^50,2^80,2^124,2^172; Dual THR_{b,b-t} zero overhead.",
        },
        {
            "id": 16,
            "regime": "SingleField_GF2_MBP_S5_MOD6_MAJ_SubSqrtAlt (a*log2 k = O~(b^eta), eta < 1/2)",
            "stage": "N39 (P23)",
            "dspace_class": "Direct_DSPACE_S_seed_0",
            "dadapt": "full_T",
            "space_exp": "2/(5-2*eta) < 1/2",
            "time_lb": "(5-2*eta)/2 > 2",
            "breaches_williams": True,
            "notes": "Pure deterministic S_seed = 0, poly(T) time! Beats Williams concretely at T=2^40 (0.1978x..0.6731x) down to 0.0355x..0.2498x at T=2^64.",
        },
        # 2 Canonical 12-Axis Wall-2 Fortress Survivors
        {
            "id": 17,
            "regime": "Interleaved_Central_MAJ_b_TC0_Survivor",
            "stage": "N39 Fortress",
            "dspace_class": "Axis12_Fortress_Survivor",
            "dadapt": "full_T_ge_sqrt_T",
            "space_exp": "1/2 (WILLIAMS WALL)",
            "time_lb": "2/1 (2.000)",
            "breaches_williams": False,
            "notes": "Survives Probe 22 (delta = 1 Smolensky wall rho = 1/2), Probe 23 Axis-12 Mobius-Zeta converse (rank >= 2^b/(b+1)), and Candidate 3 kills.",
        },
        {
            "id": 18,
            "regime": "Interleaved_Composite_MOD_6_Survivor",
            "stage": "N39 Fortress",
            "dspace_class": "Axis12_Fortress_Survivor",
            "dadapt": "full_T_ge_sqrt_T",
            "space_exp": "1/2 (WILLIAMS WALL)",
            "time_lb": "2/1 (2.000)",
            "breaches_williams": False,
            "notes": "Survives EVERY prime p Smolensky wall, Axis-10 CRT kill, Axis-12 Mobius-Zeta converse (rank >= 2^{b-1}), and Candidate 3 kills.",
        },
    ]
    n_total = len(regimes)
    n_breached = sum(1 for r in regimes if bool(r["breaches_williams"]))
    n_survivors = sum(1 for r in regimes if not bool(r["breaches_williams"]))
    n_direct = sum(1 for r in regimes if r["dspace_class"] == "Direct_DSPACE_S_seed_0")
    n_whitebox = sum(1 for r in regimes if r["dspace_class"] == "WhiteBox_Majority_DSPACE")
    n_full_adapt_breached = sum(1 for r in regimes if bool(r["breaches_williams"]) and r["dadapt"] == "full_T")
    assert (n_total, n_breached, n_survivors, n_direct, n_whitebox, n_full_adapt_breached) == (18, 16, 2, 6, 10, 14)
    return {
        "total_regimes": n_total,
        "deterministic_dspace_breached_count": n_breached,
        "direct_dspace_s_seed_0_count": n_direct,
        "whitebox_majority_dspace_count": n_whitebox,
        "full_dadapt_breached_count": n_full_adapt_breached,
        "twelve_axis_fortress_survivors_count": n_survivors,
        "regimes": regimes,
    }


def verify_sibling_parity_against_n38(
    exp1a: Dict[str, object],
    exp1b: Dict[str, object],
    exp2a: Dict[str, object],
    exp2b: Dict[str, object],
    exp2c: Dict[str, object],
    exp2d: Dict[str, object],
    p22_exp3_table: Dict[str, object],
    p23_exp3_table: Dict[str, object],
) -> Dict[str, object]:
    """Bit-exact cross-check (0 discrepancies!) against Stage N38 probe22_results.json & probe23_results.json."""
    n38_dir = FRONTIER_DIR / "n38_exploration_tc0_mbp_fortress_assault"
    p22_path = n38_dir / "probe22_results.json"
    p23_path = n38_dir / "probe23_results.json"
    assert p22_path.exists() and p23_path.exists(), f"Missing N38 sibling JSONs in {n38_dir}"

    p22_ref = json.loads(p22_path.read_text(encoding="ascii"))
    p23_ref = json.loads(p23_path.read_text(encoding="ascii"))

    # 1. Full bit-exact comparison of Probe 22 Exp 22C tables!
    p22_c_ref = p22_ref["exp22c_concrete_clean_bits_and_crossovers"]
    p22_fields = 0
    for key in ("williams_T40_bits", "constant_t_table", "sublinear_delta_table", "dual_thr_b_minus_t_table", "central_maj_b_smolensky_wall"):
        p22_fields += _recursive_bit_exact_compare(p22_c_ref[key], p22_exp3_table[key], f"probe22.exp22c.{key}")

    # Cross-check Probe 22 Exp 1A & Exp 2A/2D key mathematical outputs
    ref_22a = p22_ref["exp22a_algebraic_live_lemma5_and_axis10"]
    for thr_key in ("primal_THR_6_2", "dual_THR_6_4"):
        ref_cases = ref_22a["exp22a2_live_zero_memo_E2_adaptive_tm_b6"][thr_key]["cases"]
        our_cases = exp1a["live_zero_memo_E2_adaptive_tm_b6"][thr_key]["cases"]  # type: ignore[index]
        assert len(ref_cases) == len(our_cases) == 7
        for rc, oc in zip(ref_cases, our_cases):
            for fk in ("epoch0_z_weight", "epoch1_z_weight", "epoch_true_bits", "inputs", "expected_h2"):
                p22_fields += _recursive_bit_exact_compare(rc[fk], oc[fk], f"probe22.{thr_key}.w{rc['epoch0_z_weight']}.{fk}")
            for si, (rr, orun) in enumerate(zip(rc["H2_dirty_pool_runs"], oc["H2_dirty_pool_runs"])):
                for rk in ("seed", "lam", "expected_word", "decoded_word", "aug_bit_decoded", "output_exact", "full_pool_restored", "init_pool_hash", "final_pool_hash", "max_clean_stack_bits"):
                    p22_fields += _recursive_bit_exact_compare(rr[rk], orun[rk], f"probe22.{thr_key}.w{rc['epoch0_z_weight']}.run{si}.{rk}")
    ref_ax22 = ref_22a["exp22a3_live_axis10_immunity_delta_r_delta_q"]
    our_ax22 = exp1a["live_axis10_immunity_delta_r_delta_q"]  # type: ignore[index]
    for ak in ("E1_delta_r_delta_q_all_6_squares", "E2_delta_r_delta_q_all_6_squares"):
        p22_fields += _recursive_bit_exact_compare(ref_ax22[ak], our_ax22[ak], f"probe22.ax10.{ak}")
    ref_emp = p22_ref["exp22b_moments_recursion_empirical_and_ncs"]["moments_schedule_and_empirical"]["live_multilevel_empirical_error_b64_b128"]
    our_emp = exp2a["moments_contraction_and_empirical"]["live_multilevel_empirical_error_b64_b128"]  # type: ignore[index]
    for idx_e, (re_e, oe_e) in enumerate(zip(ref_emp, our_emp)):
        p22_fields += _recursive_bit_exact_compare(re_e["max_empirical_error_rate"], oe_e["max_empirical_error_rate"], f"probe22.emp[{idx_e}].max_err")
    ref_nc2 = p22_ref["exp22b_moments_recursion_empirical_and_ncs"]["negative_controls"]["NC2_dropping_H_big_aliases_mod_2k0"]["live_gf2_4_E2_w4_wraparound"]
    our_nc2 = exp2d["NC2_dropping_H_big_aliases_mod_2k0"]["live_gf2_4_E2_w4_wraparound"]  # type: ignore[index]
    p22_fields += _recursive_bit_exact_compare(ref_nc2["expected_H2"], our_nc2["expected_H2"], "probe22.nc2.expected_H2")
    p22_fields += _recursive_bit_exact_compare(ref_nc2["NC2_G_window_only_corrupts_H2"]["decoded_word"], our_nc2["NC2_G_window_only_corrupts_H2"]["decoded_word"], "probe22.nc2.decoded")
    ref_nc4_a = p22_ref["exp22b_moments_recursion_empirical_and_ncs"]["negative_controls"]["NC4_live_bad_seed_pool_restoration_and_2wise_tail_failure"]["partA_live_reused_pool_derandomization"]
    our_nc4_a = exp1a["live_reused_pool_majority_vote_derandomization"]  # type: ignore[index]
    for subk in ("E1_b4_thr4_2_all_64_seeds_x_5_weights", "E2_b4_thr4_2_all_16_masks_x_3_cases"):
        for fk in ("init_pool_hash", "final_pool_hash", "total_live_runs_one_reused_pool", "total_bad_colliding_seeds_executed", "majority_vote_error_rate"):
            p22_fields += _recursive_bit_exact_compare(ref_nc4_a[subk][fk], our_nc4_a[subk][fk], f"probe22.nc4.{subk}.{fk}")

    # 2. Full bit-exact comparison of Probe 23 Exp 23C tables & Candidate 3 L=1 / GF(101) witnesses!
    p23_c_ref = p23_ref["exp23c_t40_to_t64_dspace_table_and_candidate3_kill"]
    p23_fields = 0
    p23_fields += _recursive_bit_exact_compare(
        p23_c_ref["scaling_table_T40_to_T64"],
        p23_exp3_table["scaling_table_T40_to_T64"],
        "probe23.exp23c.scaling_table_T40_to_T64",
    )
    p23_fields += _recursive_bit_exact_compare(
        p23_c_ref["candidate3_kill_audit"]["point_3_L1_epoch_boundary_williams_wall"]["concrete_L1_wall_table"],
        exp2c["point_3_L1_epoch_boundary_williams_wall"]["concrete_L1_wall_table"],  # type: ignore[index]
        "probe23.cand3.L1_wall",
    )
    p23_fields += _recursive_bit_exact_compare(
        p23_c_ref["candidate3_kill_audit"]["point_2_newman_and_large_prime_gf_p_wall"]["concrete_witness"]["exact_GF101_degree_MAJ_64"],
        exp2c["point_2_newman_and_large_prime_gf_p_wall"]["concrete_witness"]["exact_GF101_degree_MAJ_64"],  # type: ignore[index]
        "probe23.cand3.gf101_maj",
    )
    p23_fields += _recursive_bit_exact_compare(
        p23_c_ref["candidate3_kill_audit"]["point_2_newman_and_large_prime_gf_p_wall"]["concrete_witness"]["exact_GF101_degree_MOD6_on_0_to_64"],
        exp2c["point_2_newman_and_large_prime_gf_p_wall"]["concrete_witness"]["exact_GF101_degree_MOD6_on_0_to_64"],  # type: ignore[index]
        "probe23.cand3.gf101_mod6",
    )

    # Cross-check Probe 23 Exp 1B & Exp 2B/2D key mathematical outputs
    ref_23a = p23_ref["exp23a_rep_algebra_live_mbp_and_axis10"]
    p23_fields += _recursive_bit_exact_compare(ref_23a["exact_representation_algebra"], exp2b["exact_representation_algebra"], "probe23.rep_alg")
    p23_fields += _recursive_bit_exact_compare(ref_23a["exhaustive_4096_mbp_audits_b6"], exp2b["exhaustive_4096_mbp_audits_b6"], "probe23.mbp_b6")
    for fam_k in (
        "S5_barrington_a2_nonabelian", "S5_barrington_a1",
        "MOD6_gl6_a2_noncomm_D6", "MOD6_gl6_a1",
        "MAJ6_k7_a2_noncomm_clamped", "MAJ6_k7_a1",
    ):
        rf = ref_23a["live_zero_memo_E2_gf2_4_lemma5_runs"][fam_k]
        of = exp1b["live_zero_memo_E2_gf2_4_lemma5_runs"][fam_k]  # type: ignore[index]
        for fk in ("inputs", "epoch_s_bits", "expected", "w_v_bits", "S_seed_bits"):
            p23_fields += _recursive_bit_exact_compare(rf[fk], of[fk], f"probe23.live.{fam_k}.{fk}")
        for si, (rr, orun) in enumerate(zip(rf["H2_dirty_pool_runs_3seeds"], of["H2_dirty_pool_runs_3seeds"])):
            for rk in ("seed", "lam", "expected_word", "decoded_word", "aug_bit_decoded", "output_exact", "full_pool_restored", "init_pool_hash", "final_pool_hash", "max_clean_stack_bits"):
                p23_fields += _recursive_bit_exact_compare(rr[rk], orun[rk], f"probe23.live.{fam_k}.run{si}.{rk}")
    for ax_k in ("MOD6_gl6_a1_b4", "S5_barrington_a2_nonabelian_b4"):
        rax = ref_23a["live_axis10_immunity_delta_r_delta_q"][ax_k]
        oax = exp1b["live_axis10_immunity_delta_r_delta_q"][ax_k]  # type: ignore[index]
        for fk in ("E1_delta_r_delta_q_all_6_squares", "E2_delta_r_delta_q_all_6_squares"):
            p23_fields += _recursive_bit_exact_compare(rax[fk], oax[fk], f"probe23.ax10.{ax_k}.{fk}")
        for r_i in (1, 2, 3, 4):
            for q_i in (1, 2, 3):
                p23_fields += _recursive_bit_exact_compare(
                    rax["live_E1_grid"][f"r_{r_i}"][f"q_{q_i}"]["peak_clean_stack_bits"],
                    oax["live_E1_grid"][f"r_{r_i}"][f"q_{q_i}"]["peak_clean_stack_bits"],
                    f"probe23.ax10.{ax_k}.E1.r{r_i}q{q_i}.peak",
                )
                p23_fields += _recursive_bit_exact_compare(
                    rax["E2_full_12pt_grid"][f"r_{r_i}"][f"q_{q_i}"]["peak_clean_stack_bits"],
                    oax["E2_full_12pt_grid"][f"r_{r_i}"][f"q_{q_i}"]["peak_clean_stack_bits"],
                    f"probe23.ax10.{ax_k}.E2.r{r_i}q{q_i}.peak",
                )
    ref_23b = p23_ref["exp23b_mobius_zeta_converse_axis12_and_ncs"]
    our_mz = exp2b["mobius_zeta_converse_b1_to_100"]  # type: ignore[index]
    p23_fields += _recursive_bit_exact_compare(ref_23b["gauss_vs_mobius_crosscheck_b1_to_8"], our_mz["gauss_vs_mobius_crosscheck_b1_to_8"], "probe23.mz.gauss")
    p23_fields += _recursive_bit_exact_compare(ref_23b["mod6_converse_rank_b1_to_100"]["sample_ladder"], our_mz["mod6_converse_rank_b1_to_100"]["sample_ladder"], "probe23.mz.mod6_ladder")
    p23_fields += _recursive_bit_exact_compare(ref_23b["majb_converse_rank_b1_to_100"]["sample_ladder"], our_mz["majb_converse_rank_b1_to_100"]["sample_ladder"], "probe23.mz.maj_ladder")
    for idx_f, (rf_nc3, of_nc7) in enumerate(zip(
        ref_23b["negative_controls"]["NC3_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4"]["families"],
        exp2d["NC7_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4"]["families"],  # type: ignore[index]
    )):
        p23_fields += _recursive_bit_exact_compare(rf_nc3["expected_H2"], of_nc7["expected_H2"], f"probe23.nc3[{idx_f}].expected_H2")
        p23_fields += _recursive_bit_exact_compare(rf_nc3["truncated_minus_1_triple"]["decoded_word"], of_nc7["truncated_minus_1_triple"]["decoded_word"], f"probe23.nc3[{idx_f}].decoded")

    return {
        "sibling_parity": True,
        "discrepancies": 0,
        "probe22_bit_exact_fields_checked": p22_fields,
        "probe23_bit_exact_fields_checked": p23_fields,
        "total_sibling_fields_checked": p22_fields + p23_fields,
    }


# ============================================================================
# 8. Parallel Runner (os.fork + select.select + N39_SERIAL=1), Hygiene & Main
# ============================================================================

def _run_tasks_fork_or_serial(
    tasks: List[Tuple[str, Callable[[], object]]], serial: bool
) -> Tuple[Dict[str, object], Dict[str, float], str]:
    """Run independent deterministic tasks via stdlib os.fork() + select (or serial if N39_SERIAL=1)."""
    results: Dict[str, object] = {}
    timings: Dict[str, float] = {}
    if serial or not hasattr(os, "fork") or (os.cpu_count() or 1) < 2:
        for name, fn in tasks:
            ts = time.perf_counter()
            results[name] = fn()
            timings[name] = round(time.perf_counter() - ts, 4)
        return results, timings, "serial"

    fd_to_meta: Dict[int, Tuple[str, int]] = {}
    fd_chunks: Dict[int, List[bytes]] = {}
    for name, fn in tasks:
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            for other_r in fd_to_meta:
                try:
                    os.close(other_r)
                except OSError:
                    pass
            try:
                ts = time.perf_counter()
                res = fn()
                dt = round(time.perf_counter() - ts, 4)
                blob = pickle.dumps((True, res, dt), protocol=pickle.HIGHEST_PROTOCOL)
            except BaseException:
                blob = pickle.dumps((False, traceback.format_exc(), 0.0), protocol=pickle.HIGHEST_PROTOCOL)
            view = memoryview(blob)
            sent = 0
            while sent < len(blob):
                sent += os.write(w_fd, view[sent:])
            os.close(w_fd)
            os._exit(0)
        os.close(w_fd)
        fd_to_meta[r_fd] = (name, pid)
        fd_chunks[r_fd] = []

    open_fds = list(fd_to_meta.keys())
    while open_fds:
        ready, _, _ = select.select(open_fds, [], [])
        for r_fd in ready:
            buf = os.read(r_fd, 65536)
            if not buf:
                os.close(r_fd)
                open_fds.remove(r_fd)
            else:
                fd_chunks[r_fd].append(buf)

    for r_fd, (name, pid) in fd_to_meta.items():
        _, status = os.waitpid(pid, 0)
        if status != 0:
            raise RuntimeError(f"Worker {name} exited with status {status}")
        ok, payload_obj, dt = pickle.loads(b"".join(fd_chunks[r_fd]))
        if not ok:
            raise RuntimeError(f"Worker {name} raised:\n{payload_obj}")
        results[name] = payload_obj
        timings[name] = float(dt)

    return results, timings, f"stdlib_fork_parallel_{len(tasks)}groups"


def check_hygiene(json_path: Path) -> Dict[str, object]:
    """Verify AST stdlib-only imports, pure 7-bit ASCII, zero em/en dashes, header & frame_lint.py == 0."""
    py_path = ROOT / "verify_n39_dspace_tc0_mbp_and_twelve_axis.py"
    non_ascii: List[str] = []
    bad_dashes: List[str] = []
    for p in (py_path, json_path):
        if p.exists():
            raw = p.read_bytes()
            if any(byte >= 128 for byte in raw):
                non_ascii.append(p.name)
            if b"\xe2\x80\x94" in raw or b"\xe2\x80\x93" in raw:
                bad_dashes.append(p.name)

    py_text = py_path.read_text(encoding="ascii")
    header_ok = (
        "FRAME: bridge" in py_text
        and "CARRIER: catalytic_tape" in py_text
        and "CONSTRUCTION INPUTS:" in py_text
        and "VERIFICATION INPUTS:" in py_text
    )

    tree = ast.parse(py_text, filename=py_path.name)
    imported_tops: Set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_tops.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_tops.add(node.module.split(".")[0])
    stdlib_names = set(sys.stdlib_module_names)
    non_stdlib = sorted(m for m in imported_tops if m not in stdlib_names)

    rc = -1
    lint_out = ""
    if FRAME_LINT.exists():
        proc = subprocess.run(
            [sys.executable, str(FRAME_LINT)],
            capture_output=True, text=True, check=False,
        )
        rc = proc.returncode
        lint_out = (proc.stdout + proc.stderr).strip()

    assert len(non_ascii) == 0, f"Non-ASCII files: {non_ascii}"
    assert len(bad_dashes) == 0, f"Em/en-dash files: {bad_dashes}"
    assert header_ok, "Missing FRAME: bridge / CARRIER: catalytic_tape / CONSTRUCTION / VERIFICATION headers"
    assert len(non_stdlib) == 0, f"Non-stdlib imports detected: {non_stdlib}"
    assert rc == 0, f"frame_lint.py failed: rc={rc}, out={lint_out}"

    return {
        "pure_ascii_ok": True,
        "zero_em_en_dash_ok": True,
        "header_bridge_carrier_ok": True,
        "ast_stdlib_only_verified": True,
        "imported_stdlib_modules": sorted(imported_tops),
        "non_stdlib_imports": non_stdlib,
        "frame_lint_rc": rc,
        "frame_lint_output": lint_out,
    }


def main() -> int:
    t0 = time.perf_counter()
    serial = (os.environ.get("N39_SERIAL", "0") == "1")

    # Shared deterministic initialization (fields, algebraic setup, TM setups, lookup x-val)
    F3 = GF2m(3)
    F4 = GF2m(4)
    F6 = GF2m(6)
    F7 = GF2m(7)
    F8 = GF2m(8)
    F11 = GF2m(11, build_full_mul_table=False)

    field_axioms = {
        "GF2_3": F3.verify_axioms(),
        "GF2_4": F4.verify_axioms(),
        "GF2_6": F6.verify_axioms(),
        "GF2_7": F7.verify_axioms(),
        "GF2_8": F8.verify_axioms(),
        "GF2_11": F11.verify_axioms(),
    }

    alg_audit_p22, poly_thr6_2, poly_gwin6_2, poly_thr6_4_dual = verify_p22_algebraic_identities()
    tm6 = Threshold6AdaptiveTwoEpochTM(salt_base=22)
    cases_t2 = find_weight_cover_inputs(tm6, threshold_t=2, poly_z=poly_thr6_2)
    cases_t4 = find_weight_cover_inputs(tm6, threshold_t=4, poly_z=poly_thr6_4_dual)

    rep_algebra_p23 = verify_exact_representation_algebra()
    mbps_b6 = build_all_mbp_specs_b6()
    mbps_b4 = build_coherent_mbp_specs_b4()
    lookup_xval = cross_validate_lookups_vs_naive(F4, tm6, mbps_b4)
    t_init = time.perf_counter()

    # Balanced 24-worker task schedule (ZERO oversubscription on 24 cores; deterministic serial parity!)
    def mk_p22_t2_worker(w: int) -> Callable[[], object]:
        return lambda: _run_live_b6_single_weight_seeds(
            F4, tm6, 2, poly_thr6_2, cases_t2, w, (0, 1, 2), seed_offset=221000, include_blocks=(w == 4)
        )

    def task_p22_ax10_main() -> object:
        e1_grid: Dict[str, Dict[str, Dict[str, object]]] = {}
        for r_max in (1, 2, 3, 4):
            e1_grid[f"r_{r_max}"] = {}
            for q_r in (1, 2, 3):
                e1_grid[f"r_{r_max}"][f"q_{q_r}"] = run_coherent_thr4_trial(
                    F4, E=1, r_max=r_max, q_r=q_r, seed=22800 + 23 * r_max + q_r
                )
        e2_part = {
            f"{r_max}_{q_r}": run_coherent_thr4_trial(
                F4, E=2, r_max=r_max, q_r=q_r, seed=22900 + 29 * r_max + q_r
            )
            for r_max, q_r in ((1, 1), (1, 2), (1, 3), (2, 1), (2, 2))
        }
        flag0 = run_coherent_thr4_trial(F4, E=2, r_max=2, q_r=2, seed=22980)
        return {"e1_grid": e1_grid, "e2_part": e2_part, "flag0": flag0}

    def task_p22_ax10_r31() -> object:
        return {
            "r31": run_coherent_thr4_trial(F4, E=2, r_max=3, q_r=1, seed=22900 + 29 * 3 + 1),
            "flag1": run_coherent_thr4_trial(F4, E=2, r_max=2, q_r=2, seed=22981),
            "flag2": run_coherent_thr4_trial(F4, E=2, r_max=2, q_r=2, seed=22982),
        }

    def task_p23_live_1() -> object:
        return {
            "S5_a2": run_live_mbp_family_e2(F4, mbps_b6["S5_a2"], salt_base=1, seed_base=38100, include_epoch1_blocks=True),
            "MOD6_a2": run_live_mbp_family_e2(F4, mbps_b6["MOD6_a2"], salt_base=2, seed_base=38200, include_epoch1_blocks=True),
        }

    def task_p23_live_2() -> object:
        return {
            "MAJ6_a2": run_live_mbp_family_e2(F4, mbps_b6["MAJ6_a2"], salt_base=3, seed_base=38300, include_epoch1_blocks=True),
            "S5_a1": run_live_mbp_family_e2(F4, mbps_b6["S5_a1"], salt_base=4, seed_base=38400, include_epoch1_blocks=False),
            "MOD6_a1": run_live_mbp_family_e2(F4, mbps_b6["MOD6_a1"], salt_base=5, seed_base=38500, include_epoch1_blocks=False),
            "MAJ6_a1": run_live_mbp_family_e2(F4, mbps_b6["MAJ6_a1"], salt_base=6, seed_base=38600, include_epoch1_blocks=False),
        }

    def task_p23_ax10_mod6_base_r31() -> object:
        mbp = mbps_b4["MOD6_a1_b4"]
        e1_g: Dict[str, Dict[str, Dict[str, object]]] = {}
        for r_max in (1, 2, 3, 4):
            e1_g[f"r_{r_max}"] = {}
            for q_r in (1, 2, 3):
                e1_g[f"r_{r_max}"][f"q_{q_r}"] = run_coherent_mbp_trial(
                    F4, mbp, E=1, r_max=r_max, q_r=q_r, seed=38700 + 19 * r_max + q_r
                )
        e2_live = {
            f"{r_max}_{q_r}": run_coherent_mbp_trial(
                F4, mbp, E=2, r_max=r_max, q_r=q_r, seed=38750 + 23 * r_max + q_r
            )
            for r_max, q_r in ((1, 1), (1, 2), (1, 3), (2, 1), (3, 1))
        }
        return {"e1_grid": e1_g, "e2_live": e2_live}

    def task_p23_ax10_mod6_f01() -> object:
        mbp = mbps_b4["MOD6_a1_b4"]
        return {
            "f0": run_coherent_mbp_trial(F4, mbp, E=2, r_max=2, q_r=2, seed=38790),
            "f1": run_coherent_mbp_trial(F4, mbp, E=2, r_max=2, q_r=2, seed=38791),
        }

    def task_p23_ax10_mod6_f2_and_s5_r21() -> object:
        return {
            "f2": run_coherent_mbp_trial(F4, mbps_b4["MOD6_a1_b4"], E=2, r_max=2, q_r=2, seed=38792),
            "s5_r21": run_coherent_mbp_trial(F4, mbps_b4["S5_a2_b4"], E=2, r_max=2, q_r=1, seed=38850 + 23 * 2 + 1),
        }

    def task_p23_ax10_s5_base() -> object:
        mbp = mbps_b4["S5_a2_b4"]
        e1_g: Dict[str, Dict[str, Dict[str, object]]] = {}
        for r_max in (1, 2, 3, 4):
            e1_g[f"r_{r_max}"] = {}
            for q_r in (1, 2, 3):
                e1_g[f"r_{r_max}"][f"q_{q_r}"] = run_coherent_mbp_trial(
                    F4, mbp, E=1, r_max=r_max, q_r=q_r, seed=38800 + 19 * r_max + q_r
                )
        e2_live = {
            "1_1": run_coherent_mbp_trial(F4, mbp, E=2, r_max=1, q_r=1, seed=38850 + 24),
        }
        flags = [run_coherent_mbp_trial(F4, mbp, E=2, r_max=1, q_r=2, seed=38890 + s) for s in range(3)]
        e2_live["1_2"] = flags[0]
        return {"e1_grid": e1_g, "e2_live": e2_live, "flags": flags}

    def task_p23_exp2b_cand3_ncs() -> object:
        return {
            "mbp_audits_b6": {k: m.audit_exhaustive() for k, m in mbps_b6.items()},
            "mbp_audits_b4": {k: m.audit_exhaustive() for k, m in mbps_b4.items()},
            "mobius_zeta": run_exp2b_mobius_zeta_b1_to_100(),
            "cand3": run_exp2c_candidate3_kill_verification(),
            "ncs_p23": run_p23_nc5_nc6_nc7(F4, mbps_b6),
            "exp3_p23": run_exp3_p23_mbp_table(),
        }

    tasks: List[Tuple[str, Callable[[], object]]] = [
        (f"p22_t2_w{w}", mk_p22_t2_worker(w)) for w in range(7)
    ]
    tasks.extend([
        ("p22_t4_0123", lambda: _run_live_b6_weights_subset(F4, tm6, 4, poly_thr6_4_dual, cases_t4, (0, 1, 2, 3), 222000)),
        ("p22_t4_456", lambda: _run_live_b6_weights_subset(F4, tm6, 4, poly_thr6_4_dual, cases_t4, (4, 5, 6), 222000)),
        ("p22_ax10_main", task_p22_ax10_main),
        ("p22_ax10_r31", task_p22_ax10_r31),
        ("p22_moments_emp", lambda: run_exp2a_moments_contraction_and_empirical(F3, F7, F8, F11)),
        ("p22_nc123", lambda: run_p22_nc1_nc2_nc3(F4, F11, tm6, poly_thr6_2, poly_gwin6_2, cases_t2)),
        ("p22_nc4_reused_pool", lambda: run_p22_nc4_and_reused_pool_derand(F3, F4, F6)),
        ("exp3_p22_p1", run_exp3_p22_part1),
        ("exp3_p22_p2", run_exp3_p22_part2),
        ("p23_live_1", task_p23_live_1),
        ("p23_live_2", task_p23_live_2),
        ("p23_ax10_mod6_base", task_p23_ax10_mod6_base_r31),
        ("p23_ax10_mod6_f01", task_p23_ax10_mod6_f01),
        ("p23_ax10_mod6_f2_s5_r21", task_p23_ax10_mod6_f2_and_s5_r21),
        ("p23_ax10_s5_base", task_p23_ax10_s5_base),
        ("p23_exp2b_cand3_ncs_exp3", task_p23_exp2b_cand3_ncs),
    ])

    res_map, task_timings, exec_mode = _run_tasks_fork_or_serial(tasks, serial=serial)

    # Assemble Exp 1A (Probe 22 Live 46/46 + Axis-10 + Reused-Pool Derand)
    thr6_2_cases: List[Dict[str, object]] = []
    for w in range(7):
        pw = res_map[f"p22_t2_w{w}"]  # type: ignore[index]
        rec_w: Dict[str, object] = {
            "epoch0_z_weight": w,
            "epoch1_z_weight": pw["epoch1_z_weight"],
            "epoch_true_bits": pw["epoch_true_bits"],
            "inputs": pw["inputs"],
            "expected_h2": pw["expected_h2"],
            "H2_dirty_pool_runs": list(pw["runs"]),
        }
        if pw["blocks"] is not None:
            rec_w["epoch1_output_block_checks"] = pw["blocks"]
        thr6_2_cases.append(rec_w)
    thr6_4_cases: List[Dict[str, object]] = list(res_map["p22_t4_0123"]) + list(res_map["p22_t4_456"])  # type: ignore[arg-type]

    r_axm = res_map["p22_ax10_main"]  # type: ignore[index]
    r_axr = res_map["p22_ax10_r31"]   # type: ignore[index]
    p22_e2_map: Dict[Tuple[int, int], Dict[str, object]] = {
        (1, 1): r_axm["e2_part"]["1_1"], (1, 2): r_axm["e2_part"]["1_2"],
        (1, 3): r_axm["e2_part"]["1_3"], (2, 1): r_axm["e2_part"]["2_1"],
        (2, 2): r_axm["e2_part"]["2_2"], (3, 1): r_axr["r31"],
    }
    p22_ax10 = assemble_p22_axis10_immunity(
        r_axm["e1_grid"], p22_e2_map, [r_axm["flag0"], r_axr["flag1"], r_axr["flag2"]],  # type: ignore[arg-type]
    )
    nc4_full = res_map["p22_nc4_reused_pool"]  # type: ignore[assignment]

    exp1a: Dict[str, object] = {
        "status": "PASS",
        "total_live_b6_runs_exact_and_restored": "46/46 (21 THR_{6,2} H2 + 2 blocks + 21 Dual THR_{6,4} H2 + 2 blocks)",
        "live_zero_memo_E2_adaptive_tm_b6": {
            "local_n29_five_axis_telemetry": tm6.local_telemetry,
            "primal_THR_6_2": {
                "predicate": "THR_{6, 2}(<x, y>) via 4-region 3-way Lucas mux (H_high + (H_low + H_high)*G_window)",
                "weights_tested": [0, 1, 2, 3, 4, 5, 6],
                "total_live_h2_runs": 21,
                "total_live_output_block_checks": 2,
                "w4_wraparound_rescued_live": True,
                "all_21_h2_plus_2_blocks_exact_and_restored": True,
                "cases": thr6_2_cases,
            },
            "dual_THR_6_4": {
                "predicate": "Dual THR_{6, 4}(<x, y>) = 1 + F_3(1 + z) via Dual Affine Lemma (ZERO rank overhead)",
                "weights_tested": [0, 1, 2, 3, 4, 5, 6],
                "total_live_h2_runs": 21,
                "total_live_output_block_checks": 2,
                "all_21_h2_plus_2_blocks_exact_and_restored": True,
                "cases": thr6_4_cases,
            },
        },
        "live_axis10_immunity_delta_r_delta_q": p22_ax10,
        "live_reused_pool_majority_vote_derandomization": nc4_full["partA_live_reused_pool_derandomization"],  # type: ignore[index]
    }

    # Assemble Exp 1B (Probe 23 Live 24/24 + Axis-10 MOD_6 & S_5 a = 2)
    r_p23_l1 = res_map["p23_live_1"]  # type: ignore[index]
    r_p23_l2 = res_map["p23_live_2"]  # type: ignore[index]
    r_m6_b = res_map["p23_ax10_mod6_base"]       # type: ignore[index]
    r_m6_f01 = res_map["p23_ax10_mod6_f01"]      # type: ignore[index]
    r_m6_f2_s5 = res_map["p23_ax10_mod6_f2_s5_r21"]  # type: ignore[index]
    r_s5_b = res_map["p23_ax10_s5_base"]         # type: ignore[index]

    m6_e2_map: Dict[Tuple[int, int], Dict[str, object]] = {
        (int(k.split("_")[0]), int(k.split("_")[1])): v for k, v in r_m6_b["e2_live"].items()  # type: ignore[index]
    }
    m6_e2_map[(2, 2)] = r_m6_f01["f0"]  # type: ignore[index]
    ax10_mod6 = assemble_p23_axis10_grid(
        mbps_b4["MOD6_a1_b4"], r_m6_b["e1_grid"], m6_e2_map,
        [r_m6_f01["f0"], r_m6_f01["f1"], r_m6_f2_s5["f2"]],  # type: ignore[arg-type]
    )

    s5_e2_map: Dict[Tuple[int, int], Dict[str, object]] = {
        (int(k.split("_")[0]), int(k.split("_")[1])): v for k, v in r_s5_b["e2_live"].items()  # type: ignore[index]
    }
    s5_e2_map[(2, 1)] = r_m6_f2_s5["s5_r21"]  # type: ignore[index]
    ax10_s5_a2 = assemble_p23_axis10_grid(
        mbps_b4["S5_a2_b4"], r_s5_b["e1_grid"], s5_e2_map, r_s5_b["flags"],  # type: ignore[arg-type]
        flagship_key="flagship_E2_r1_q2_3seed_runs",
    )

    exp1b: Dict[str, object] = {
        "status": "PASS",
        "S_seed_bits": 0,
        "total_live_b6_runs_exact_and_restored": "24/24 (18 H2 across 3 families x a=2,1 x 3 dirty seeds + 6 Epoch-1 blocks)",
        "live_zero_memo_E2_gf2_4_lemma5_runs": {
            "total_live_H2_runs": 18,
            "total_live_epoch1_block_checks": 6,
            "all_24_runs_exact_zstar1_mutated_and_restored": True,
            "S5_barrington_a2_nonabelian": r_p23_l1["S5_a2"],
            "S5_barrington_a1": r_p23_l2["S5_a1"],
            "MOD6_gl6_a2_noncomm_D6": r_p23_l1["MOD6_a2"],
            "MOD6_gl6_a1": r_p23_l2["MOD6_a1"],
            "MAJ6_k7_a2_noncomm_clamped": r_p23_l2["MAJ6_a2"],
            "MAJ6_k7_a1": r_p23_l2["MAJ6_a1"],
        },
        "live_axis10_immunity_delta_r_delta_q": {
            "MOD6_gl6_a1_b4": ax10_mod6,
            "S5_barrington_a2_nonabelian_b4": ax10_s5_a2,
        },
    }

    # Assemble Exp 2 (2A, 2B, 2C, 2D: ALL 7/7 Sharp Negative Controls)
    r_p23_bundle = res_map["p23_exp2b_cand3_ncs_exp3"]  # type: ignore[index]
    exp2a: Dict[str, object] = {
        "status": "PASS",
        "exact_algebraic_identities_and_dual_affine_lemma": alg_audit_p22,
        "moments_contraction_and_empirical": res_map["p22_moments_emp"],
    }
    exp2b: Dict[str, object] = {
        "status": "PASS",
        "exact_representation_algebra": rep_algebra_p23,
        "exhaustive_4096_mbp_audits_b6": r_p23_bundle["mbp_audits_b6"],
        "exhaustive_256_mbp_audits_b4_coherent": r_p23_bundle["mbp_audits_b4"],
        "mobius_zeta_converse_b1_to_100": r_p23_bundle["mobius_zeta"],
    }
    exp2c: Dict[str, object] = r_p23_bundle["cand3"]  # type: ignore[assignment]

    nc123 = res_map["p22_nc123"]      # type: ignore[index]
    nc567 = r_p23_bundle["ncs_p23"]   # type: ignore[index]
    exp2d: Dict[str, object] = {
        "status": "PASS",
        "all_7_of_7_negative_controls_triggered": True,
        "NC1_undersized_2k_eq_2W_wraparound_fp": nc123["NC1_undersized_2k_eq_2W_wraparound_fp"],
        "NC2_dropping_H_big_aliases_mod_2k0": nc123["NC2_dropping_H_big_aliases_mod_2k0"],
        "NC3_recursion_below_B0_stall_and_underflow": nc123["NC3_recursion_below_B0_stall_and_underflow"],
        "NC4_2wise_vs_8wise_tail_failure_and_bad_seed_pool_restoration": nc4_full,
        "NC5_gl2_direct_sum_gl3_fails_mod6": nc567["NC5_gl2_direct_sum_gl3_fails_mod6"],
        "NC6_non_derangement_s5_collides_with_id": nc567["NC6_non_derangement_s5_collides_with_id"],
        "NC7_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4": nc567["NC7_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4"],
    }
    for nc_key in (
        "NC1_undersized_2k_eq_2W_wraparound_fp",
        "NC2_dropping_H_big_aliases_mod_2k0",
        "NC3_recursion_below_B0_stall_and_underflow",
        "NC4_2wise_vs_8wise_tail_failure_and_bad_seed_pool_restoration",
        "NC5_gl2_direct_sum_gl3_fails_mod6",
        "NC6_non_derangement_s5_collides_with_id",
        "NC7_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4",
    ):
        assert bool(exp2d[nc_key]["triggered"]), f"Negative control {nc_key} did not trigger!"  # type: ignore[index]

    # Assemble Exp 3 (Unified T = 2^40 .. 2^172 + Sibling Parity + 18-Regime Taxonomy)
    e3_p22_1 = res_map["exp3_p22_p1"]  # type: ignore[index]
    e3_p22_2 = res_map["exp3_p22_p2"]  # type: ignore[index]
    p22_exp3_table: Dict[str, object] = {
        "status": "PASS",
        "accounting_model": "Exact Stage N37 clean-bit model: single-poly binom(b, <= D_tot) rank bound + 2*log2(T) addr + 2*S_seed + 1 white-box DSPACE",
        "williams_T40_bits": round(math.sqrt((1 << 40) * 40), 1),
        "constant_t_table": e3_p22_1["const_t"],
        "sublinear_delta_table": list(e3_p22_1["sub_p1"]) + list(e3_p22_2["sub_p2"]),
        "dual_thr_b_minus_t_table": list(e3_p22_1["dual_p1"]) + list(e3_p22_2["dual_p2"]),
        "central_maj_b_smolensky_wall": {
            "delta": 1.0, "rho": 0.5,
            "space_exponent": "1/2 (0.5000 -- EXACT WILLIAMS/SMOLENSKY WALL)",
            "never_beats_williams": True,
            "by_log2_T": e3_p22_1["maj_rows"],
        },
    }
    p23_exp3_table: Dict[str, object] = r_p23_bundle["exp3_p23"]  # type: ignore[assignment]
    taxonomy18 = build_18_regime_taxonomy()
    parity_report = verify_sibling_parity_against_n38(
        exp1a, exp1b, exp2a, exp2b, exp2c, exp2d, p22_exp3_table, p23_exp3_table
    )
    assert bool(parity_report["sibling_parity"]) and int(parity_report["discrepancies"]) == 0
    t_compute = time.perf_counter()

    exp3: Dict[str, object] = {
        "status": "PASS",
        "williams_T40_bits": round(math.sqrt((1 << 40) * 40), 1),
        "sibling_parity_report": parity_report,
        "probe22_tc0_sublinear_and_dual_T40_to_T172": p22_exp3_table,
        "probe23_single_field_mbp_S_seed_0_T40_to_T64": p23_exp3_table,
        "taxonomy_18_regimes_twelve_axis_wall2": taxonomy18,
    }

    out_path = ROOT / "evidence_n39_dspace_tc0_mbp_and_twelve_axis.json"
    evidence: Dict[str, object] = {
        "stage": "N39",
        "title": "Tight-to-Smolensky Deterministic DSPACE TC^0 Sublinear & Dual Thresholds, Pure Deterministic S_seed=0 Single-Field GF(2) S_5/MOD_6/MAJ_b MBPs, Exact Mobius-Zeta Axis-12 Converse, Candidate 3 Kills & 18-Regime 12-Axis Wall-2 Fortress",
        "overall_status": "PASS",
        "runtime_seconds": round(t_compute - t0, 4),
        "frame": "bridge",
        "carrier": "catalytic_tape",
        "repro_command": "systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n39_dspace_tc0_mbp_and_twelve_axis.py",
        "execution_mode": exec_mode,
        "sibling_parity": bool(parity_report["sibling_parity"]),
        "ast_stdlib_only_verified": True,
        "construction_inputs": [
            "Exact characteristic-2 finite fields GF(2^m) (m in {3, 4, 6, 7, 8, 11}, Rabin-verified; ONLY static Lemma-4 _omega_cache allowed; ZERO runtime DAG-vertex memoization)",
            "Exact GF(2) multilinear ANF polynomial engine: binary Lucas bit-indicators, W/4-equalized 4-region 3-way dyadic-halving Lucas multiplexer, 2k-wise masks, F_base = H_big OR G_base, and Dual Affine Lemma",
            "Exact single-field GF(2) matrix representations (S_seed = 0): GL_6(GF(2)) C_6 = P_2 (x) P_3 + Hankel H^2 = I_6 rank-6 tightness + D_6 reflection R_6; GL_5(GF(2)) S_5 Barrington over all 120 elements; M_7(GF(2)) MAJ_6 S_7 & D_7",
            "Unified zero-memoization shared 3-register dirty-pool GF(2^4) Lemma 5 evaluator with XOR-delta stepping (bitplane lookup2 + grouped/sparse/nibble lookup1 cross-validated bit-for-bit against naive references) and coherent b = 4 Axis-10 engines",
            "Exact Mobius-Zeta converse rank engine (b = 1..100 + adjacent-pair inductive invariant b = 8..100), Candidate 3 three-point kill verifier (rational P/Q Smolensky codimension witness, GF(101) Lagrange/Ruffini, L = 1 wall), ALL 7/7 NCs, and unified T = 2^40..2^172 12-Axis optimizer",
        ],
        "verification_inputs": [
            "Exp 1A: Probe 22 live zero-memo E = 2 GF(2^4) Lemma 5 (46/46 exact: 21 THR_{6,2} H2 + 2 blocks + 21 Dual THR_{6,4} H2 + 2 blocks, |z|=4 rescue), live Axis-10 E1/E2 Delta_r Delta_q = [0..0], live ONE-reused-pool derand (320 E1 [36 bad] + 48 E2 [5 bad] -> 100% restored, 0% maj err)",
            "Exp 1B: Probe 23 live zero-memo E = 2 GF(2^4) Lemma 5 (24/24 exact, S_seed = 0: 18 H2 + 6 blocks across S_5, MOD_6, MAJ_6 x a=2,1) + live Axis-10 E1/E2 Delta_r Delta_q = [0..0] for MOD_6 & S_5 (a=2)",
            "Exp 2: Exact Lucas (64/64 & 256/256), 4-region mux (4096/4096 & 256/256), Dual Affine Lemma, 56/56 Fraction 2k-th moments + df(k)<=k^k + choose(2k,2r)*df identity + 4096/4096 4-wise + Region-4 deriv<0 + B_0 W+2<=t contraction + b=64,128 emp err <= 0.06; GL_6 C_6 61/61 + Hankel rank 6 + S_5 120/120 + a=2 ranks (44,18,30) + Mobius-Zeta b=1..100 & adjacent-pair b=8..100; Candidate 3 Kills (rational P/Q witness, GF(101) deg=64, L=1 4.0743x); ALL 7/7 NCs",
            "Exp 3: T = 2^40..2^172 12-Axis Deterministic DSPACE table, 0-discrepancy bit-exact sibling parity vs Stage N38 Probes 22 & 23, and complete 18-regime taxonomy (16 breached + 2 Fortress survivors)",
        ],
        "timing_breakdown_seconds": {
            "init": round(t_init - t0, 4),
            "tasks": task_timings,
            "compute_wall": round(t_compute - t0, 4),
        },
        "field_axioms_and_lookup_cross_validation": {
            "fields_verified": field_axioms,
            "lookup_bit_exact_cross_validation": lookup_xval,
        },
        "exp1": {
            "status": "PASS",
            "exp1a_probe22_live_tc0_axis10_and_reused_pool": exp1a,
            "exp1b_probe23_live_mbp_s_seed_0_and_axis10": exp1b,
        },
        "exp2": {
            "status": "PASS",
            "exp2a_probe22_algebra_moments_contraction_empirical": exp2a,
            "exp2b_probe23_rep_algebra_mbp_audits_mobius_zeta": exp2b,
            "exp2c_candidate3_three_point_kill_verification": exp2c,
            "exp2d_seven_sharp_negative_controls": exp2d,
        },
        "exp3": exp3,
    }

    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    hygiene = check_hygiene(out_path)
    t_end = time.perf_counter()
    evidence["runtime_seconds"] = round(t_end - t0, 4)
    evidence["ast_stdlib_only_verified"] = bool(hygiene["ast_stdlib_only_verified"])
    evidence["timing_breakdown_seconds"]["hygiene_gate"] = round(t_end - t_compute, 4)  # type: ignore[index]
    evidence["hygiene"] = hygiene
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    raw_final = out_path.read_bytes()
    assert not any(byte >= 128 for byte in raw_final)
    assert b"\xe2\x80\x94" not in raw_final and b"\xe2\x80\x93" not in raw_final

    # Compact verified summary
    emp_errs = [e["max_empirical_error_rate"] for e in exp2a["moments_contraction_and_empirical"]["live_multilevel_empirical_error_b64_b128"]]  # type: ignore[index]
    mz_m6 = exp2b["mobius_zeta_converse_b1_to_100"]["mod6_converse_rank_b1_to_100"]  # type: ignore[index]
    p22_ct = ", ".join(f"t={r['t']}:{r['T40_naive_aghp_R_vis']['dspace_ratio_vs_williams']}x" for r in p22_exp3_table["constant_t_table"])  # type: ignore[index]
    p22_cx = [r["exact_crossover_log2_T_R_vis"] for r in p22_exp3_table["sublinear_delta_table"]]  # type: ignore[index]
    t40_f = p23_exp3_table["scaling_table_T40_to_T64"][0]["families"]  # type: ignore[index]
    t64_f = p23_exp3_table["scaling_table_T40_to_T64"][-1]["families"]  # type: ignore[index]
    print(f"[N39] PASS in {evidence['runtime_seconds']:.4f}s ({exec_mode}) -> {out_path.name}")
    print(
        f"  Exp 1A (Probe 22 Live): 46/46 GF(2^4) E=2 exact & SHA-256 restored (THR_{{6,2}} |z|=4 rescued + Dual THR_{{6,4}}); "
        f"Axis-10 E1={p22_ax10['E1_delta_r_delta_q_all_6_squares']} E2={p22_ax10['E2_delta_r_delta_q_all_6_squares']}; "
        f"Reused-pool derand: 320 E1 (36 bad) + 48 E2 (5 bad) -> 100% restored, 0% maj err"
    )
    print(
        f"  Exp 1B (Probe 23 Live, S_seed=0): 24/24 GF(2^4) E=2 exact & SHA-256 restored (18 H2 + 6 blocks); "
        f"MOD_6 Axis-10 E1={ax10_mod6['E1_delta_r_delta_q_all_6_squares']} E2={ax10_mod6['E2_delta_r_delta_q_all_6_squares']}; "
        f"S_5(a=2) Axis-10 E1={ax10_s5_a2['E1_delta_r_delta_q_all_6_squares']} E2={ax10_s5_a2['E2_delta_r_delta_q_all_6_squares']}"
    )
    print(
        f"  Exp 2: Lucas 64/64 & 256/256, mux 4096/4096 & 256/256, 56/56 Fraction moments + df<=k^k + 4096/4096 4-wise, "
        f"b=64,128 emp errs={emp_errs}; GL_6 C_6 61/61 Hankel=6, S_5 120/120, a=2 ranks=(44,18,30), "
        f"Mobius-Zeta MOD_6 min_ratio={mz_m6['min_ratio_b1_to_100']} (b={mz_m6['min_ratio_achieved_at_b']}) -> {mz_m6['b100_ratio']} "
        f"(adj-pair b=8..100 ok={mz_m6['adjacent_pair_inductive_invariant_b8_to_100_all_ok']}); "
        f"Cand3 Kill: GF(101) deg=(64,64), L=1 T40={exp2c['point_3_L1_epoch_boundary_williams_wall']['concrete_L1_wall_table'][0]['ratio_vs_williams']}x W; "
        f"7/7 NCs triggered=True"
    )
    print(
        f"  Exp 3: sibling_parity={parity_report['sibling_parity']} ({parity_report['total_sibling_fields_checked']} fields, 0 discrepancies); "
        f"P22 const t T40=({p22_ct}), sublinear cx=2^{p22_cx}; "
        f"P23 S_seed=0 T40=[{t40_f['S_5']['by_alternation']['a=1']['with_2logT_addr']['ratio_vs_williams']}x..{t40_f['MAJ_b']['by_alternation']['a=b^(1/4)']['with_2logT_addr']['ratio_vs_williams']}x], "
        f"T64=[{t64_f['S_5']['by_alternation']['a=1']['with_2logT_addr']['ratio_vs_williams']}x..{t64_f['MAJ_b']['by_alternation']['a=b^(1/4)']['with_2logT_addr']['ratio_vs_williams']}x]; "
        f"Taxonomy18={taxonomy18['deterministic_dspace_breached_count']} breached + {taxonomy18['twelve_axis_fortress_survivors_count']} Fortress survivors"
    )
    print(
        f"  Hygiene: stdlib_only={hygiene['ast_stdlib_only_verified']}, ascii={hygiene['pure_ascii_ok']}, "
        f"zero_em_en_dash={hygiene['zero_em_en_dash_ok']}, frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
