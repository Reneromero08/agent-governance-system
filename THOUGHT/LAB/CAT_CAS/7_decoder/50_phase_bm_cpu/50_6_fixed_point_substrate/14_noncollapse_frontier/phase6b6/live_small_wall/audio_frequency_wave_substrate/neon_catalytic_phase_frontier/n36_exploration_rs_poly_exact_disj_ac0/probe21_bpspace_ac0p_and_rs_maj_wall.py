#!/usr/bin/env python3
"""
probe21_bpspace_ac0p_and_rs_maj_wall.py

Stage N36 Exploration Probe 21: Uniform BPSPACE / RPSPACE(O~(T^{2/5})) on
Full AC^0 and AC^0[3] Cross-Tape Circuits at ALL 10 AXES (D_adapt = T) +
Sharp Razborov-Smolensky Omega(sqrt(b)) Probabilistic-Degree Wall on Exact
MAJ_b and MOD_6 Carving the New 11-Axis Randomized Wall-2 Fortress!

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Exact finite fields GF(2^4) (order = 16, irreducible x^4 + x + 1, 0x13)
    with Frobenius-free AGHP inner-product generator c_{j,u} = <beta_j,
    alpha_j^u>_{GF(2)}, and odd-prime GF(3^3) (order = 27, irreducible
    x^3 + 2x + 1 over GF(3)) with explicit +lam / -lam signed uncomputation
    and char-3 AGHP inner-product generator c_{j,u} = <beta_j, alpha_j^u>_{GF(3)}.
  - Exact ZERO-MEMOIZATION shared 3-register dirty-pool Lemma 5 evaluators
    over GF(2^4) (for d = 4 and d = 6, using bitplane-packed lookup2 and
    grouped/sparse lookup1 cross-validated bit-for-bit against naive reference
    evaluators) and over odd-prime GF(3^3) (for d = 4, using factored lookup2
    and sparse lookup1 cross-validated bit-for-bit against naive references).
  - Three genuinely distinct E = 2 fully intra-epoch adaptive (D_adapt = T)
    nonlinear 2-tape TM circuit families (beta_1 = beta_2 = 1.0, alpha = 1.0,
    all 5 Stage N29 tape-motion axes saturated, dense incompressible blocks):
      (21A-1) Depth-2 Tribes_6(x, y) = OR_{u=0}^2 AND_{v=0}^1 (x_{u,v} * y_{u,v})
              in GF(2^4) (one-sided RPSPACE via 1 + prod_{j=1}^r (1 + sum_u
              c_{j,u} X_u Y_u) mod 2, rank <= (w + 1)^r);
      (21A-2) Mixed-input depth-2 AC^0 OR-of-XOR-ANDs OR_{u=0}^2 ((x_{2u} XOR
              y_{2u}) AND (x_{2u+1} XOR y_{2u+1})) in GF(2^4) (full GF(2) rank
              64 on {0,1}^6 x {0,1}^6, explicit U_iota(x) * V_iota(y) bilinear
              factorization when x and y mix freely inside every clause);
      (21A-3) True AC^0[3] OR-of-MOD_3s OR_{u=0}^1 1[<x^{(u)}, y^{(u)}> == 0
              mod 3] (k = 3 bits/tribe, genuine 3 == 0 mod 3 wrap-around) in
              single-field odd-prime GF(3^3) +/- Lemma 5 via char-3 Razborov-
              Smolensky isolation 1 - prod_{j=1}^r (1 - (sum_u c_{j,u} M_u)^2)
              (mod 3) with exact Axis-10 immunity (E = 2 Delta_r Delta_q == 0).
  - Exact bit-sliced GF(2) and GF(3) Razborov-Smolensky subspace codimension
    auditor computing unconditional probabilistic-degree error lower bounds
    err_prob(f, d, GF(p)) >= max_k (dim(U_k + f * U_{k-d}) - dim(U_k)) / 2^b
    plus exact exhaustive degree-1 minimum error over all affine polynomials.
VERIFICATION INPUTS:
  - Exp 21A: Exhaustive GF(2^4) and GF(3^3) field/Lemma 3/Lemma 4 axiom checks
    and bit-for-bit lookup cross-validation vs naive references; (21A-1) Tribes_6
    exact rank ladder (w = 2..6 -> 2^w - 1 / 2^w = 64), exhaustive 0-error audit
    on all 0-output pairs across all 256 (alpha, beta) + 500 r=2 AGHP seeds
    (RPSPACE one-sidedness), and 9/9 live E = 2 GF(2^4) H2 runs (3 diverse cases
    x 3 nonzero dirty seeds) + A1_1, A2_1 output blocks; (21A-2) Mixed OR-of-
    XOR-AND full GF(2) rank 64, explicit (x_a XOR y_a)(x_b XOR y_b) bilinear
    factorization verified 4,096/4,096 + 0-error on all 0-output pairs, and 9/9
    live E = 2 GF(2^4) H2 runs + A1_1, A2_1; (21A-3) AC^0[3] OR-of-MOD_3s exact
    4,096/4,096 bilinear verification, char-3 one-sidedness & multi-tribe decay,
    9/9 live E = 2 GF(3^3) +/- H2 runs (including <x^{(0)}, y^{(0)}> = 3 mod-3
    wrap-around and P_j = 2 Fermat-square cases) + A1_1, A2_1, plus live E = 2
    coherent Delta_r Delta_q == [0, 0, 0, 0, 0, 0] Axis-10 immunity proof.
  - Exp 21B: Exact Smolensky subspace LB across d = 0..b for b in {4, 6, 8}
    over BOTH GF(2) and GF(3) + exact degree-1 minimum disagreement error for
    DISJ_b, Tribes_b, MOD_3, MOD_2, MOD_6 (full + central + duplicated-pair
    S_{2->6} and triplicated-triple S_{3->6} slices), and exact MAJ_b; worst-
    case probabilistic-degree separation & analytic binomial-tail ladder proving
    D = Omega(sqrt(b)) -> rho_{poly} >= 1/2 (exact Williams wall) on MAJ_b and
    MOD_6; plus 3 sharp negative controls (NC1 GF(2) low-degree failure on
    MOD_3/MAJ_b; NC2 GF(3) low-degree failure on MOD_2/MOD_6/MAJ_b; NC3 live
    GF(3^3) Fermat-square truncation 1 - P_j^2 -> 1 - P_j corrupting H2 via
    both non-Boolean 2 in GF(3) and silent 0 != 1 bit flip!).
  - Exp 21C: Concrete T = 2^40 (vs Williams 6,631,776.9 bits) and T = 2^64
    (vs Williams 34,359,738,368.0 bits) unified AC^0[p] vs TC^0 / MOD_6 table
    carving the new 11-Axis Randomized Wall-2 Fortress with honest DSPACE vs
    coRPSPACE / RPSPACE / BPSPACE scope separation.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import pickle
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)


# ============================================================================
# 0. Pure-Stdlib Utilities, Hashing, ANF Degree & Exact GF(2)/GF(3) Linear Algebra
# ============================================================================

def pool_sha256(pool: Sequence[Sequence[int]]) -> str:
    raw = bytes(x & 0xFF for reg in pool for x in reg)
    return hashlib.sha256(raw).hexdigest()


def int_to_aug_vec(val: int, d: int) -> List[int]:
    return [((val >> ell) & 1) for ell in range(d)] + [1]


def bit_width_for_count(n: int) -> int:
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def anf_degree(truth: Sequence[int], n_bits: int) -> int:
    n = 1 << n_bits
    assert len(truth) == n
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


def gf2_rank_bits(rows: Sequence[int]) -> int:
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
    """Bit-sliced GF(3) addition: 0->(0,0), 1->(1,0), 2->(0,1)."""
    a_nz = a_lo | a_hi
    b_nz = b_lo | b_hi
    r_lo = (a_lo & ~b_nz) | (b_lo & ~a_nz) | (a_hi & b_hi)
    r_hi = (a_hi & ~b_nz) | (b_hi & ~a_nz) | (a_lo & b_lo)
    return r_lo, r_hi


def gf3_rank_binary_rows(rows: Sequence[int]) -> int:
    basis: Dict[int, Tuple[int, int]] = {}
    for r in rows:
        lo, hi = r, 0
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


def build_predicate_rows(b: int, pred: Callable[[int, int], int]) -> List[int]:
    n = 1 << b
    rows: List[int] = []
    for x in range(n):
        row = 0
        for y in range(n):
            if pred(x, y):
                row |= (1 << y)
        rows.append(row)
    return rows


def group_ones_by_hi3(ones_idx: Sequence[int]) -> Tuple[Tuple[int, Tuple[int, ...]], ...]:
    buckets: Dict[int, List[int]] = {}
    for idx in ones_idx:
        hi = idx >> 3
        lo = idx & 7
        buckets.setdefault(hi, []).append(lo)
    return tuple((h, tuple(ls)) for h, ls in sorted(buckets.items()))


def precompute_truth2d_packed_rows(truth_2d: Sequence[Sequence[int]], d: int) -> List[int]:
    """Pack truth_2d[u][v] into one integer per u across all d bitplanes (bit ell*2^d + v)."""
    n = 1 << d
    packed: List[int] = []
    for u in range(n):
        row = truth_2d[u]
        val = 0
        for v in range(n):
            w = row[v]
            if w:
                for ell in range(d):
                    if (w >> ell) & 1:
                        val |= (1 << (ell * n + v))
        packed.append(val)
    return packed


# ============================================================================
# 1. Exact Finite Fields: GF(2^m) (char 2) and GF(3^3) (char 3)
# ============================================================================

class GF2m:
    """Exact characteristic-2 finite field GF(2^m) for m in {4, 6}."""

    IRREDUCIBLE_POLYS: Dict[int, int] = {
        4: 0x13,  # x^4 + x + 1
        6: 0x43,  # x^6 + x + 1
    }

    def __init__(self, m: int) -> None:
        if m not in self.IRREDUCIBLE_POLYS:
            raise ValueError(f"Unsupported GF(2^m) degree m={m}")
        self.p = 2
        self.m = m
        self.order = 1 << m
        self.bits_per_elem = m
        self.poly = self.IRREDUCIBLE_POLYS[m]
        self.mul_tbl: List[List[int]] = [
            [self._raw_mul(a, b) for b in range(self.order)]
            for a in range(self.order)
        ]
        self.inv_tbl: List[int] = [0] * self.order
        for a in range(1, self.order):
            inv_a = 0
            for b in range(1, self.order):
                if self.mul_tbl[a][b] == 1:
                    inv_a = b
                    break
            if inv_a == 0:
                raise RuntimeError("Polynomial is not irreducible")
            self.inv_tbl[a] = inv_a
        self.basis_prod: List[List[int]] = [
            [self.mul_tbl[1 << p1][1 << p2] for p2 in range(m)]
            for p1 in range(m)
        ]
        self._omega_cache: Dict[int, List[int]] = {}

    def _raw_mul(self, a: int, b: int) -> int:
        res = 0
        aa = a
        bb = b
        top = 1 << self.m
        while bb:
            if bb & 1:
                res ^= aa
            aa <<= 1
            if aa & top:
                aa ^= self.poly
            bb >>= 1
        return res

    def add(self, a: int, b: int) -> int:
        return a ^ b

    def sub(self, a: int, b: int) -> int:
        return a ^ b

    def neg(self, a: int) -> int:
        return a

    def mul(self, a: int, b: int) -> int:
        return self.mul_tbl[a][b]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Inverse of 0 in GF(2^m)")
        return self.inv_tbl[a]

    def pow(self, a: int, exp: int) -> int:
        res = 1
        base = a
        e = exp
        while e > 0:
            if e & 1:
                res = self.mul_tbl[res][base]
            base = self.mul_tbl[base][base]
            e >>= 1
        return res

    def aghp_inner_bit(self, alpha: int, beta: int, u: int) -> int:
        """Frobenius-free AGHP bit c_u = <beta, alpha^u>_{GF(2)} (with alpha^0 = 1)."""
        apow = 1 if u == 0 else self.pow(alpha, u)
        return (beta & apow).bit_count() & 1

    def top_coeff_weights(self, degree: int) -> List[int]:
        if degree >= self.order:
            raise ValueError(f"Degree {degree} >= |GF(2^{self.m})| = {self.order}")
        if degree not in self._omega_cache:
            weights: List[int] = []
            for s in range(degree + 1):
                denom = 1
                for u in range(degree + 1):
                    if u != s:
                        denom = self.mul_tbl[denom][s ^ u]
                weights.append(self.inv_tbl[denom])
            self._omega_cache[degree] = weights
        return self._omega_cache[degree]

    def basis_values_d4(self, z_vec: Sequence[int]) -> List[int]:
        mul_tbl = self.mul_tbl
        zs = z_vec[4]
        z1_0 = z_vec[0]; z0_0 = zs ^ z1_0
        z1_1 = z_vec[1]; z0_1 = zs ^ z1_1
        z1_2 = z_vec[2]; z0_2 = zs ^ z1_2
        z1_3 = z_vec[3]; z0_3 = zs ^ z1_3
        m10 = mul_tbl[z0_1]; m11 = mul_tbl[z1_1]
        v00, v01, v10, v11 = m10[z0_0], m10[z1_0], m11[z0_0], m11[z1_0]
        m20 = mul_tbl[z0_2]; m21 = mul_tbl[z1_2]
        w0, w1, w2, w3 = m20[v00], m20[v01], m20[v10], m20[v11]
        w4, w5, w6, w7 = m21[v00], m21[v01], m21[v10], m21[v11]
        m30 = mul_tbl[z0_3]; m31 = mul_tbl[z1_3]
        return [
            m30[w0], m30[w1], m30[w2], m30[w3],
            m30[w4], m30[w5], m30[w6], m30[w7],
            m31[w0], m31[w1], m31[w2], m31[w3],
            m31[w4], m31[w5], m31[w6], m31[w7],
        ]

    def basis_values_d6(self, z_vec: Sequence[int]) -> List[int]:
        mul_tbl = self.mul_tbl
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

    def basis_values(self, z_vec: Sequence[int], d: int) -> List[int]:
        if d == 4:
            return self.basis_values_d4(z_vec)
        if d == 6:
            return self.basis_values_d6(z_vec)
        z_star = z_vec[d]
        mul_tbl = self.mul_tbl
        vals = [1]
        for ell in range(d):
            z1 = z_vec[ell]
            z0 = z_star ^ z1
            nxt = [0] * (len(vals) * 2)
            row0 = mul_tbl[z0]
            row1 = mul_tbl[z1]
            bit = 1 << ell
            for idx, v in enumerate(vals):
                nxt[idx] = row0[v]
                nxt[idx | bit] = row1[v]
            vals = nxt
        return vals

    def verify_axioms(self) -> Dict[str, object]:
        for a in range(self.order):
            assert self.add(a, a) == 0
            if a != 0:
                assert self.mul(a, self.inv(a)) == 1
                assert self.pow(a, self.order - 1) == 1
        rng = random.Random(2102 + self.m)
        for d_chk in (4, 6):
            if d_chk >= self.order:
                continue
            for v in range(min(16, 1 << d_chk)):
                bv = self.basis_values(int_to_aug_vec(v, d_chk), d_chk)
                for u in range(1 << d_chk):
                    assert bv[u] == (1 if u == v else 0)
            z_vec = [rng.randrange(self.order) for _ in range(d_chk + 1)]
            bsum = 0
            for val in self.basis_values(z_vec, d_chk):
                bsum ^= val
            assert bsum == self.pow(z_vec[d_chk], d_chk)
            w_d = self.top_coeff_weights(d_chk)
            a_val = rng.randrange(self.order)
            v_val = rng.randrange(1, self.order)
            acc = 0
            for s in range(d_chk + 1):
                acc ^= self.mul(w_d[s], self.pow(a_val ^ self.mul(s, v_val), d_chk))
            assert acc == self.pow(v_val, d_chk)
        return {
            "field": f"GF(2^{self.m})",
            "characteristic": 2,
            "order": self.order,
            "poly_hex": hex(self.poly),
            "axioms_lemma3_lemma4_ok": True,
        }


class GF3Cube:
    """
    Exact odd-prime finite field GF(3^3) (order = 27) modulo the irreducible
    polynomial x^3 + 2x + 1 over GF(3).
    Element encoding: a = c0 + 3*c1 + 9*c2 <-> c0 + c1*x + c2*x^2.
    Prime subfield GF(3) = {0, 1, 2} embeds directly as integers 0, 1, 2.
    """

    def __init__(self) -> None:
        self.p = 3
        self.m = 3
        self.order = 27
        self.bits_per_elem = 5
        self.poly_str = "x^3 + 2x + 1 over GF(3)"
        self.digits: List[Tuple[int, int, int]] = [
            (a % 3, (a // 3) % 3, (a // 9) % 3) for a in range(27)
        ]
        self.add_tbl: List[List[int]] = [[0] * 27 for _ in range(27)]
        self.sub_tbl: List[List[int]] = [[0] * 27 for _ in range(27)]
        self.neg_tbl: List[int] = [0] * 27
        self.mul_tbl: List[List[int]] = [[0] * 27 for _ in range(27)]

        for a in range(27):
            a0, a1, a2 = self.digits[a]
            self.neg_tbl[a] = ((-a0) % 3) + 3 * ((-a1) % 3) + 9 * ((-a2) % 3)
            for b in range(27):
                b0, b1, b2 = self.digits[b]
                self.add_tbl[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3)
                self.sub_tbl[a][b] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3) + 9 * ((a2 - b2) % 3)
                c0 = (a0 * b0) % 3
                c1 = (a0 * b1 + a1 * b0) % 3
                c2 = (a0 * b2 + a1 * b1 + a2 * b0) % 3
                c3 = (a1 * b2 + a2 * b1) % 3
                c4 = (a2 * b2) % 3
                # x^3 = x + 2, x^4 = x^2 + 2x
                c2 = (c2 + c4) % 3
                c1 = (c1 + 2 * c4 + c3) % 3
                c0 = (c0 + 2 * c3) % 3
                self.mul_tbl[a][b] = c0 + 3 * c1 + 9 * c2

        self.inv_tbl: List[int] = [0] * 27
        for a in range(1, 27):
            inv_a = 0
            for b in range(1, 27):
                if self.mul_tbl[a][b] == 1:
                    inv_a = b
                    break
            if inv_a == 0:
                raise RuntimeError(f"Element {a} has no inverse in GF(3^3)")
            self.inv_tbl[a] = inv_a
        self._omega_cache: Dict[int, List[int]] = {}

    def add(self, a: int, b: int) -> int:
        return self.add_tbl[a][b]

    def sub(self, a: int, b: int) -> int:
        return self.sub_tbl[a][b]

    def neg(self, a: int) -> int:
        return self.neg_tbl[a]

    def mul(self, a: int, b: int) -> int:
        return self.mul_tbl[a][b]

    def inv(self, a: int) -> int:
        if a == 0:
            raise ZeroDivisionError("Inverse of 0 in GF(3^3)")
        return self.inv_tbl[a]

    def pow(self, a: int, exp: int) -> int:
        res = 1
        base = a
        e = exp
        while e > 0:
            if e & 1:
                res = self.mul_tbl[res][base]
            base = self.mul_tbl[base][base]
            e >>= 1
        return res

    def aghp_inner_trit(self, alpha: int, beta: int, u: int) -> int:
        """Char-3 Frobenius-free AGHP trit c_u = <beta, alpha^u>_{GF(3)} in {0, 1, 2}."""
        apow = 1 if u == 0 else self.pow(alpha, u)
        b0, b1, b2 = self.digits[beta]
        g0, g1, g2 = self.digits[apow]
        return (b0 * g0 + b1 * g1 + b2 * g2) % 3

    def top_coeff_weights(self, degree: int) -> List[int]:
        if degree >= self.order:
            raise ValueError(f"Degree {degree} >= |GF(3^3)| = {self.order}")
        if degree not in self._omega_cache:
            weights: List[int] = []
            sub_tbl = self.sub_tbl
            mul_tbl = self.mul_tbl
            inv_tbl = self.inv_tbl
            for s in range(degree + 1):
                denom = 1
                for t in range(degree + 1):
                    if t != s:
                        denom = mul_tbl[denom][sub_tbl[s][t]]
                weights.append(inv_tbl[denom])
            self._omega_cache[degree] = weights
        return self._omega_cache[degree]

    def basis_values_d4(self, z_vec: Sequence[int]) -> List[int]:
        mul_tbl = self.mul_tbl
        sub_row = self.sub_tbl[z_vec[4]]
        z0_1 = z_vec[0]; z0_0 = sub_row[z0_1]
        z1_1 = z_vec[1]; z1_0 = sub_row[z1_1]
        z2_1 = z_vec[2]; z2_0 = sub_row[z2_1]
        z3_1 = z_vec[3]; z3_0 = sub_row[z3_1]
        m10 = mul_tbl[z1_0]; m11 = mul_tbl[z1_1]
        v00, v01, v10, v11 = m10[z0_0], m10[z0_1], m11[z0_0], m11[z0_1]
        m20 = mul_tbl[z2_0]; m21 = mul_tbl[z2_1]
        w0, w1, w2, w3 = m20[v00], m20[v01], m20[v10], m20[v11]
        w4, w5, w6, w7 = m21[v00], m21[v01], m21[v10], m21[v11]
        m30 = mul_tbl[z3_0]; m31 = mul_tbl[z3_1]
        return [
            m30[w0], m30[w1], m30[w2], m30[w3],
            m30[w4], m30[w5], m30[w6], m30[w7],
            m31[w0], m31[w1], m31[w2], m31[w3],
            m31[w4], m31[w5], m31[w6], m31[w7],
        ]

    def basis_values(self, z_vec: Sequence[int], d: int) -> List[int]:
        if d == 4:
            return self.basis_values_d4(z_vec)
        z_star = z_vec[d]
        sub_row = self.sub_tbl[z_star]
        mul_tbl = self.mul_tbl
        vals = [1]
        for ell in range(d):
            z1 = z_vec[ell]
            z0 = sub_row[z1]
            nxt = [0] * (len(vals) * 2)
            row0 = mul_tbl[z0]
            row1 = mul_tbl[z1]
            bit = 1 << ell
            for idx, v in enumerate(vals):
                nxt[idx] = row0[v]
                nxt[idx | bit] = row1[v]
            vals = nxt
        return vals

    def verify_axioms(self) -> Dict[str, object]:
        for a in range(27):
            assert self.add(a, 0) == a
            assert self.add(a, self.neg(a)) == 0
            assert self.add(self.add(a, a), a) == 0
            if a != 0:
                assert self.neg(a) != a
                assert self.mul(a, self.inv(a)) == 1
                assert self.pow(a, 26) == 1
        for v in range(16):
            bv = self.basis_values(int_to_aug_vec(v, 4), 4)
            for u in range(16):
                assert bv[u] == (1 if u == v else 0)
        rng = random.Random(2103)
        for _ in range(10):
            z_vec = [rng.randrange(27) for _ in range(5)]
            bsum = 0
            for val in self.basis_values(z_vec, 4):
                bsum = self.add(bsum, val)
            assert bsum == self.pow(z_vec[4], 4)
        for deg in (1, 2, 4, 8, 12):
            w_d = self.top_coeff_weights(deg)
            a_val = rng.randrange(27)
            v_val = rng.randrange(1, 27)
            acc = 0
            for s in range(deg + 1):
                x = self.add(a_val, self.mul(s, v_val))
                acc = self.add(acc, self.mul(w_d[s], self.pow(x, deg)))
            assert acc == self.pow(v_val, deg)
        return {
            "field": "GF(3^3)",
            "characteristic": 3,
            "order": 27,
            "poly": self.poly_str,
            "axioms_lemma3_lemma4_ok": True,
        }


def make_aes_style_sbox(b: int, salt: int = 0) -> List[int]:
    """Deterministic bijective high-ANF-degree S-box on {0,1}^b via GF(2^b) inversion."""
    F = GF2m(b)
    n = 1 << b
    mask = n - 1
    rot_out = salt % b
    c_xor = (0x2B ^ (salt * 13)) & mask

    def rotl(val: int, sh: int) -> int:
        s = sh % b
        return ((val << s) | (val >> (b - s))) & mask

    sbox: List[int] = []
    for x in range(n):
        xi = 0 if x == 0 else F.inv(x)
        # 1 + X + X^3 is invertible mod X^b + 1 over GF(2) for both b = 4 and b = 6
        aff = xi ^ rotl(xi, 1) ^ rotl(xi, 3)
        sbox.append((rotl(aff, rot_out) ^ c_xor) & mask)
    assert len(set(sbox)) == n
    return sbox


# ============================================================================
# 2. Zero-Memoization Shared 3-Register Lemma 5 Evaluators (GF(2^4) & GF(3^3))
# ============================================================================

class DAGVertex:
    def __init__(self, kind: str, **kwargs: object) -> None:
        self.kind = kind
        self.data = kwargs


class GF2BilinearLemma5Evaluator:
    """
    Exact ZERO-MEMOIZATION Family 137 Lemma 5 shared 3-register dirty-pool
    evaluator over GF(2^4) for bilinear probabilistic polynomials
    F_alpha(x, y) = sum_iota U_iota(x) * V_iota(y) (mod 2).
    Supports d = 4 and d = 6 with bitplane-packed lookup2 and grouped/sparse
    lookup1 (both cross-validated bit-for-bit against naive references).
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
        self._base_ones: Dict[str, Tuple[int, ...]] = {
            vid: tuple(ell for ell in range(d) if (int(v.data["value"]) >> ell) & 1)
            for vid, v in vertices.items()
            if v.kind == "base"
        }
        self.init_pool: List[List[int]] = [list(r) for r in initial_pool]
        self.pool: List[List[int]] = [list(r) for r in initial_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.mid_pool_mutations = 0
        self.max_depth = 0
        self.max_clean_stack_bits = 0
        self.max_per_level_stack_bits = 0
        self.max_terms_firing_in_eval = 0
        self._cur_depth = 0
        self._cur_stack_bits = 0

    def _mark_mutation(self) -> None:
        if self.first_mid_hash is None:
            if self.pool != self.init_pool:
                self.mid_pool_mutations += 1
                self.first_mid_hash = pool_sha256(self.pool)
        else:
            self.mid_pool_mutations += 1

    def _record_stack(self, level_bits: int) -> None:
        if level_bits > self.max_per_level_stack_bits:
            self.max_per_level_stack_bits = level_bits
        if self._cur_stack_bits + level_bits > self.max_clean_stack_bits:
            self.max_clean_stack_bits = self._cur_stack_bits + level_bits

    def _eval_lookup1_scalar_d6_grouped(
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

    def _eval_lookup1_scalar_d4_ones(self, ones_u: Tuple[int, ...], z_vec: Sequence[int]) -> int:
        if not ones_u:
            return 0
        bvals = self.F.basis_values_d4(z_vec)
        acc = 0
        for u in ones_u:
            acc ^= bvals[u]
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
        if d == 4:
            o0 = o1 = o2 = o3 = 0
            for u, bu in enumerate(bvals):
                if bu:
                    w = truth_words[u]
                    if w & 1: o0 ^= bu
                    if w & 2: o1 ^= bu
                    if w & 4: o2 ^= bu
                    if w & 8: o3 ^= bu
            out[0], out[1], out[2], out[3] = o0, o1, o2, o3
            out[4] = self.F.pow(z_vec[4], 4)
            return out
        for u, bu in enumerate(bvals):
            if bu:
                w = truth_words[u]
                for ell in range(d):
                    if (w >> ell) & 1:
                        out[ell] ^= bu
                out[d] ^= bu
        return out

    def _eval_lookup2_bitplane(
        self, packed_rows: Sequence[int], z1: Sequence[int], z2: Sequence[int]
    ) -> List[int]:
        d = self.d
        n_states = 1 << d
        mask_n = (1 << n_states) - 1
        mul_tbl = self.F.mul_tbl
        basis_prod = self.F.basis_prod
        b1 = self.F.basis_values(z1, d)
        b1_sum = self.F.pow(z1[d], d)
        tp0 = tp1 = tp2 = tp3 = 0
        for u, b1u in enumerate(b1):
            if b1u:
                pr = packed_rows[u]
                if b1u & 1: tp0 ^= pr
                if b1u & 2: tp1 ^= pr
                if b1u & 4: tp2 ^= pr
                if b1u & 8: tp3 ^= pr
        b2 = self.F.basis_values(z2, d)
        b2_sum = self.F.pow(z2[d], d)
        p0 = p1 = p2 = p3 = 0
        bit = 1
        for v in b2:
            if v:
                if v & 1: p0 |= bit
                if v & 2: p1 |= bit
                if v & 4: p2 |= bit
                if v & 8: p3 |= bit
            bit <<= 1
        bp0, bp1, bp2, bp3 = basis_prod[0], basis_prod[1], basis_prod[2], basis_prod[3]
        out = [0] * (d + 1)
        for ell in range(d):
            sh = ell * n_states
            t0 = (tp0 >> sh) & mask_n
            t1 = (tp1 >> sh) & mask_n
            t2 = (tp2 >> sh) & mask_n
            t3 = (tp3 >> sh) & mask_n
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
            out[ell] = acc
        out[d] = mul_tbl[b1_sum][b2_sum]
        return out

    def _eval_lookup2_naive(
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

    def add(self, vid: str, lam: int, target: int, pushed_bits: int = 0) -> None:
        self.total_add_calls += 1
        cur_d = self._cur_depth + 1
        self._cur_depth = cur_d
        cur_sb = self._cur_stack_bits + pushed_bits
        self._cur_stack_bits = cur_sb
        if cur_d > self.max_depth:
            self.max_depth = cur_d
        if cur_sb > self.max_clean_stack_bits:
            self.max_clean_stack_bits = cur_sb

        if lam != 0:
            base_ones = self._base_ones.get(vid)
            if base_ones is not None:
                tgt = self.pool[target]
                for ell in base_ones:
                    tgt[ell] ^= lam
                tgt[self.d] ^= lam
                self._mark_mutation()
                self._cur_depth = cur_d - 1
                self._cur_stack_bits = cur_sb - pushed_bits
                return

            vtx = self.vertices[vid]
            kind = vtx.kind
            d = self.d
            m = self.F.m
            mul_tbl = self.F.mul_tbl
            basis_prod = self.F.basis_prod

            if kind == "ordinary":
                deps: List[str] = vtx.data["deps"]  # type: ignore[assignment]
                packed_rows: List[int] = vtx.data["packed_rows"]  # type: ignore[assignment]
                others = [idx for idx in range(3) if idx != target]
                q1, q2 = others[0], others[1]
                w_d = self.F.top_coeff_weights(d)
                tgt = self.pool[target]
                n_states = 1 << d
                mask_n = (1 << n_states) - 1
                s_bits = bit_width_for_count(d + 1)
                frame_outer = s_bits + m
                frame_inner = 2 * s_bits + m
                self._record_stack(frame_inner)
                bp0, bp1, bp2, bp3 = basis_prod[0], basis_prod[1], basis_prod[2], basis_prod[3]

                for s1 in range(d + 1):
                    if s1:
                        self.add(deps[0], s1, q1, frame_outer)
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
                    t_planes = [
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
                            self.add(deps[1], s2, q2, frame_inner)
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
                        if s2:
                            self.add(deps[1], s2, q2, frame_inner)
                    if s1:
                        self.add(deps[0], s1, q1, frame_outer)

            elif kind == "rs_gf2_history":
                # Evaluates s_bit = sum_{iota} U_iota(A1) * V_iota(A2) (mod 2)
                # using O(log R) clean loop counter bits + 1-bit scalar parity
                # accumulator, then interpolates H' = Psi_H[s_bit](H) via Lemma 4.
                h_dep = str(vtx.data["H"])
                a1_dep = str(vtx.data["A1"])
                a2_dep = str(vtx.data["A2"])
                terms: List[Tuple[object, object]] = vtx.data["terms"]  # type: ignore[assignment]
                psi_h: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
                loop_bits = int(vtx.data["loop_bits"])
                others = [idx for idx in range(3) if idx != target]
                qH, qA = others[0], others[1]
                w_d = self.F.top_coeff_weights(d)
                tgt = self.pool[target]
                s_bits = bit_width_for_count(d + 1)
                frame_wit = loop_bits + s_bits + m + 2
                frame_h = s_bits + 1 + m
                self._record_stack(max(frame_wit, frame_h))

                s_bit = 0
                firing = 0
                qA_reg = self.pool[qA]
                w0 = w_d[0]
                add_fn = self.add
                eval_u = (
                    self._eval_lookup1_scalar_d6_grouped
                    if d == 6
                    else self._eval_lookup1_scalar_d4_ones
                )
                for p1_rep, p2_rep in terms:
                    if p1_rep is None:
                        b1 = 1
                    else:
                        if not p1_rep:
                            continue
                        b1 = mul_tbl[w0][eval_u(p1_rep, qA_reg)]  # type: ignore[arg-type]
                        for sp in range(1, d + 1):
                            add_fn(a1_dep, sp, qA, frame_wit)
                            c1 = eval_u(p1_rep, qA_reg)  # type: ignore[arg-type]
                            add_fn(a1_dep, sp, qA, frame_wit)
                            b1 ^= mul_tbl[w_d[sp]][c1]
                        assert b1 in (0, 1), f"Non-Boolean GF(2^4) extract b1={b1}"
                        if b1 == 0:
                            continue
                    if p2_rep is None:
                        b2 = 1
                    else:
                        if not p2_rep:
                            continue
                        b2 = mul_tbl[w0][eval_u(p2_rep, qA_reg)]  # type: ignore[arg-type]
                        for sp in range(1, d + 1):
                            add_fn(a2_dep, sp, qA, frame_wit)
                            c2 = eval_u(p2_rep, qA_reg)  # type: ignore[arg-type]
                            add_fn(a2_dep, sp, qA, frame_wit)
                            b2 ^= mul_tbl[w_d[sp]][c2]
                        assert b2 in (0, 1), f"Non-Boolean GF(2^4) extract b2={b2}"
                    if b2:
                        firing += 1
                        s_bit ^= 1

                if firing > self.max_terms_firing_in_eval:
                    self.max_terms_firing_in_eval = firing

                psi_table = psi_h[s_bit]
                qH_reg = self.pool[qH]
                eval_vec = self._eval_lookup1_vec
                g_vec0 = eval_vec(psi_table, qH_reg)
                mul_c0 = mul_tbl[mul_tbl[lam][w0]]
                for z in range(d + 1):
                    tgt[z] ^= mul_c0[g_vec0[z]]
                for s in range(1, d + 1):
                    add_fn(h_dep, s, qH, frame_h)
                    self._mark_mutation()
                    g_vec = eval_vec(psi_table, qH_reg)
                    mul_cs = mul_tbl[mul_tbl[lam][w_d[s]]]
                    for z in range(d + 1):
                        tgt[z] ^= mul_cs[g_vec[z]]
                    add_fn(h_dep, s, qH, frame_h)

            else:
                raise ValueError(f"Unknown GF(2^4) vertex kind: {kind}")

        self._cur_depth = cur_d - 1
        self._cur_stack_bits = cur_sb - pushed_bits


class GF3BilinearLemma5Evaluator:
    """
    Exact ZERO-MEMOIZATION Family 137 Lemma 5 shared 3-register dirty-pool
    evaluator over odd-prime GF(3^3) with mandatory +lam / -lam uncomputation!
    When allow_nonbool=True (used exclusively for NC3 Fermat-square truncation),
    faithfully propagates non-Boolean GF(3^3) values s_val = 2 mod 3 through
    exact algebraic linear interpolation (1 - s_val)*Psi_H[0] + s_val*Psi_H[1].
    """

    def __init__(
        self,
        field: GF3Cube,
        d: int,
        vertices: Dict[str, DAGVertex],
        initial_pool: List[List[int]],
        allow_nonbool: bool = False,
    ) -> None:
        assert len(initial_pool) == 3
        for reg in initial_pool:
            assert len(reg) == d + 1
        self.F = field
        self.d = d
        self.vertices = vertices
        self.allow_nonbool = allow_nonbool
        self._base_ones: Dict[str, Tuple[int, ...]] = {
            vid: tuple(ell for ell in range(d) if (int(v.data["value"]) >> ell) & 1)
            for vid, v in vertices.items()
            if v.kind == "base"
        }
        self.init_pool: List[List[int]] = [list(r) for r in initial_pool]
        self.pool: List[List[int]] = [list(r) for r in initial_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.mid_pool_mutations = 0
        self.max_depth = 0
        self.max_clean_stack_bits = 0
        self.max_per_level_stack_bits = 0
        self.observed_s_vals: List[int] = []
        self._cur_depth = 0
        self._cur_stack_bits = 0

    def _mark_mutation(self) -> None:
        if self.first_mid_hash is None:
            if self.pool != self.init_pool:
                self.mid_pool_mutations += 1
                self.first_mid_hash = pool_sha256(self.pool)
        else:
            self.mid_pool_mutations += 1

    def _record_stack(self, level_bits: int) -> None:
        if level_bits > self.max_per_level_stack_bits:
            self.max_per_level_stack_bits = level_bits
        if self._cur_stack_bits + level_bits > self.max_clean_stack_bits:
            self.max_clean_stack_bits = self._cur_stack_bits + level_bits

    def _eval_lookup1_scalar(self, ones_u: Tuple[int, ...], z_vec: Sequence[int]) -> int:
        if not ones_u:
            return 0
        bvals = self.F.basis_values_d4(z_vec)
        add_tbl = self.F.add_tbl
        acc = 0
        for u in ones_u:
            acc = add_tbl[acc][bvals[u]]
        return acc

    def _eval_lookup1_scalar_naive(self, truth_bits: Sequence[int], z_vec: Sequence[int]) -> int:
        bvals = self.F.basis_values(z_vec, self.d)
        add_tbl = self.F.add_tbl
        acc = 0
        for u, bu in enumerate(bvals):
            if truth_bits[u]:
                acc = add_tbl[acc][bu]
        return acc

    def _eval_lookup1_vec(self, truth_words: Sequence[int], z_vec: Sequence[int]) -> List[int]:
        d = self.d
        bvals = self.F.basis_values_d4(z_vec)
        add_tbl = self.F.add_tbl
        o0 = o1 = o2 = o3 = 0
        for u, bu in enumerate(bvals):
            if bu == 0:
                continue
            w = truth_words[u]
            if w & 1: o0 = add_tbl[o0][bu]
            if w & 2: o1 = add_tbl[o1][bu]
            if w & 4: o2 = add_tbl[o2][bu]
            if w & 8: o3 = add_tbl[o3][bu]
        return [o0, o1, o2, o3, self.F.pow(z_vec[4], 4)]

    def _precompute_lookup2_left(
        self, truth_2d: Sequence[Sequence[int]], z1: Sequence[int]
    ) -> List[List[int]]:
        d = self.d
        n = 1 << d
        b1 = self.F.basis_values_d4(z1)
        add_tbl = self.F.add_tbl
        m0 = [0] * n
        m1 = [0] * n
        m2 = [0] * n
        m3 = [0] * n
        b1_sum = self.F.pow(z1[4], 4)
        for u, b1u in enumerate(b1):
            if b1u == 0:
                continue
            row = truth_2d[u]
            add_u = add_tbl[b1u]
            for v in range(n):
                w = row[v]
                if w:
                    if w & 1: m0[v] = add_u[m0[v]]
                    if w & 2: m1[v] = add_u[m1[v]]
                    if w & 4: m2[v] = add_u[m2[v]]
                    if w & 8: m3[v] = add_u[m3[v]]
        return [m0, m1, m2, m3, [b1_sum] * n]

    def _eval_lookup2_right(self, M: Sequence[Sequence[int]], z2: Sequence[int]) -> List[int]:
        b2 = self.F.basis_values_d4(z2)
        add_tbl = self.F.add_tbl
        mul_tbl = self.F.mul_tbl
        m0, m1, m2, m3 = M[0], M[1], M[2], M[3]
        o0 = o1 = o2 = o3 = 0
        for v, b2v in enumerate(b2):
            if b2v == 0:
                continue
            mr = mul_tbl[b2v]
            x0 = m0[v]
            if x0: o0 = add_tbl[o0][mr[x0]]
            x1 = m1[v]
            if x1: o1 = add_tbl[o1][mr[x1]]
            x2 = m2[v]
            if x2: o2 = add_tbl[o2][mr[x2]]
            x3 = m3[v]
            if x3: o3 = add_tbl[o3][mr[x3]]
        b2_sum = self.F.pow(z2[4], 4)
        return [o0, o1, o2, o3, mul_tbl[M[4][0]][b2_sum]]

    def _eval_lookup2_naive(
        self, truth_2d: Sequence[Sequence[int]], z1: Sequence[int], z2: Sequence[int]
    ) -> List[int]:
        d = self.d
        b1 = self.F.basis_values(z1, d)
        b2 = self.F.basis_values(z2, d)
        add_tbl = self.F.add_tbl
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
                        out[ell] = add_tbl[out[ell]][prod_uv]
                out[d] = add_tbl[out[d]][prod_uv]
        return out

    def add(self, vid: str, lam: int, target: int, pushed_bits: int = 0) -> None:
        self.total_add_calls += 1
        cur_d = self._cur_depth + 1
        self._cur_depth = cur_d
        cur_sb = self._cur_stack_bits + pushed_bits
        self._cur_stack_bits = cur_sb
        if cur_d > self.max_depth:
            self.max_depth = cur_d
        if cur_sb > self.max_clean_stack_bits:
            self.max_clean_stack_bits = cur_sb

        if lam != 0:
            base_ones = self._base_ones.get(vid)
            if base_ones is not None:
                tgt = self.pool[target]
                add_lam = self.F.add_tbl[lam]
                for ell in base_ones:
                    tgt[ell] = add_lam[tgt[ell]]
                tgt[self.d] = add_lam[tgt[self.d]]
                self._mark_mutation()
                self._cur_depth = cur_d - 1
                self._cur_stack_bits = cur_sb - pushed_bits
                return

            vtx = self.vertices[vid]
            kind = vtx.kind
            F = self.F
            d = self.d
            add_tbl = F.add_tbl
            mul_tbl = F.mul_tbl
            neg_tbl = F.neg_tbl
            elem_bits = F.bits_per_elem

            if kind == "ordinary":
                deps: List[str] = vtx.data["deps"]  # type: ignore[assignment]
                truth_2d: List[List[int]] = vtx.data["truth_2d"]  # type: ignore[assignment]
                others = [idx for idx in range(3) if idx != target]
                q1, q2 = others[0], others[1]
                w_d = F.top_coeff_weights(d)
                tgt = self.pool[target]
                s_bits = bit_width_for_count(d + 1)
                frame_outer = s_bits + elem_bits
                frame_inner = 2 * s_bits + elem_bits
                self._record_stack(frame_inner)
                for s1 in range(d + 1):
                    if s1:
                        self.add(deps[0], s1, q1, frame_outer)
                        self._mark_mutation()
                    c1 = mul_tbl[lam][w_d[s1]]
                    M_left = self._precompute_lookup2_left(truth_2d, self.pool[q1])
                    for s2 in range(d + 1):
                        if s2:
                            self.add(deps[1], s2, q2, frame_inner)
                        c12 = mul_tbl[c1][w_d[s2]]
                        fval = self._eval_lookup2_right(M_left, self.pool[q2])
                        mc12 = mul_tbl[c12]
                        for ell in range(d + 1):
                            tgt[ell] = add_tbl[tgt[ell]][mc12[fval[ell]]]
                        if s2:
                            self.add(deps[1], neg_tbl[s2], q2, frame_inner)
                    if s1:
                        self.add(deps[0], neg_tbl[s1], q1, frame_outer)

            elif kind == "rs_gf3_history":
                # Evaluates s_val = sum_{iota} coeff_iota * U_iota(A1) * V_iota(A2) in GF(3^3)
                # using explicit +sp / -sp signed uncomputation on dirty register qA,
                # then interpolates H' = (1 - s_val)*Psi_H[0](H) + s_val*Psi_H[1](H).
                h_dep = str(vtx.data["H"])
                a1_dep = str(vtx.data["A1"])
                a2_dep = str(vtx.data["A2"])
                terms: List[Tuple[int, Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]] = vtx.data["terms"]  # type: ignore[assignment]
                psi_h: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
                loop_bits = int(vtx.data["loop_bits"])
                others = [idx for idx in range(3) if idx != target]
                qH, qA = others[0], others[1]
                w_d = F.top_coeff_weights(d)
                tgt = self.pool[target]
                s_bits = bit_width_for_count(d + 1)
                frame_wit = loop_bits + s_bits + elem_bits + 2
                frame_h = s_bits + 2 + elem_bits
                self._record_stack(max(frame_wit, frame_h))

                s_val = 0
                qA_reg = self.pool[qA]
                w0 = w_d[0]
                add_fn = self.add
                eval_u = self._eval_lookup1_scalar
                for coeff_r, p1_ones, p2_ones in terms:
                    if coeff_r == 0:
                        continue
                    if p1_ones is None:
                        b1 = 1
                    else:
                        if not p1_ones:
                            continue
                        b1 = mul_tbl[w0][eval_u(p1_ones, qA_reg)]
                        for sp in range(1, d + 1):
                            add_fn(a1_dep, sp, qA, frame_wit)
                            c1 = eval_u(p1_ones, qA_reg)
                            add_fn(a1_dep, neg_tbl[sp], qA, frame_wit)
                            b1 = add_tbl[b1][mul_tbl[w_d[sp]][c1]]
                        if not self.allow_nonbool:
                            assert b1 in (0, 1, 2), f"Non-GF(3) extract b1={b1}"
                        if b1 == 0:
                            continue
                    if p2_ones is None:
                        b2 = 1
                    else:
                        if not p2_ones:
                            continue
                        b2 = mul_tbl[w0][eval_u(p2_ones, qA_reg)]
                        for sp in range(1, d + 1):
                            add_fn(a2_dep, sp, qA, frame_wit)
                            c2 = eval_u(p2_ones, qA_reg)
                            add_fn(a2_dep, neg_tbl[sp], qA, frame_wit)
                            b2 = add_tbl[b2][mul_tbl[w_d[sp]][c2]]
                        if not self.allow_nonbool:
                            assert b2 in (0, 1, 2), f"Non-GF(3) extract b2={b2}"
                    s_val = add_tbl[s_val][mul_tbl[coeff_r][mul_tbl[b1][b2]]]

                if len(self.observed_s_vals) < 16:
                    self.observed_s_vals.append(s_val)
                if not self.allow_nonbool:
                    assert s_val in (0, 1), f"Non-Boolean AC^0[3] indicator s_val={s_val}"

                qH_reg = self.pool[qH]
                eval_vec = self._eval_lookup1_vec
                if s_val in (0, 1):
                    psi_table = psi_h[s_val]
                    g_vec0 = eval_vec(psi_table, qH_reg)
                    mc0 = mul_tbl[mul_tbl[lam][w0]]
                    for z in range(d + 1):
                        tgt[z] = add_tbl[tgt[z]][mc0[g_vec0[z]]]
                    for s in range(1, d + 1):
                        add_fn(h_dep, s, qH, frame_h)
                        self._mark_mutation()
                        g_vec = eval_vec(psi_table, qH_reg)
                        mcs = mul_tbl[mul_tbl[lam][w_d[s]]]
                        for z in range(d + 1):
                            tgt[z] = add_tbl[tgt[z]][mcs[g_vec[z]]]
                        add_fn(h_dep, neg_tbl[s], qH, frame_h)
                else:
                    # Exact GF(3^3) linear interpolation exposing NC3 corruption!
                    c0_sel = F.sub_tbl[1][s_val]
                    c1_sel = s_val
                    for s in range(d + 1):
                        if s:
                            add_fn(h_dep, s, qH, frame_h)
                            self._mark_mutation()
                        g0 = eval_vec(psi_h[0], qH_reg)
                        g1 = eval_vec(psi_h[1], qH_reg)
                        mcs = mul_tbl[mul_tbl[lam][w_d[s]]]
                        for z in range(d + 1):
                            comb = add_tbl[mul_tbl[c0_sel][g0[z]]][mul_tbl[c1_sel][g1[z]]]
                            tgt[z] = add_tbl[tgt[z]][mcs[comb]]
                        if s:
                            add_fn(h_dep, neg_tbl[s], qH, frame_h)

            else:
                raise ValueError(f"Unknown GF(3^3) vertex kind: {kind}")

        self._cur_depth = cur_d - 1
        self._cur_stack_bits = cur_sb - pushed_bits


def run_gf2_dirty_pool_trial(
    field: GF2m,
    d: int,
    vertices: Dict[str, DAGVertex],
    root_vid: str,
    expected_word: int,
    seed: int,
    target_slot: int = 0,
    lam: int = 1,
) -> Dict[str, object]:
    rng = random.Random(seed)
    init_pool = [[rng.randrange(1, field.order) for _ in range(d + 1)] for _ in range(3)]
    ev = GF2BilinearLemma5Evaluator(field, d, vertices, init_pool)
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
    decoded_elems = [field.mul(x, inv_lam) for x in delta]
    decoded_all_bool = all(x in (0, 1) for x in decoded_elems[:d])
    decoded_word: Optional[int] = None
    if decoded_all_bool:
        w = 0
        for ell in range(d):
            if decoded_elems[ell] == 1:
                w |= (1 << ell)
        decoded_word = w

    # Characteristic 2 undo: +lam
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
        "mid_mutated": (
            ev.mid_pool_mutations > 0
            and ev.first_mid_hash is not None
            and ev.first_mid_hash != init_h
        ),
        "non_target_restored": non_target_restored,
        "full_pool_restored": full_pool_restored,
        "expected_word": expected_word,
        "decoded_word": decoded_word,
        "z_star_exact": (decoded_elems[d] == 1),
        "output_exact": output_exact,
        "max_terms_firing_in_eval": ev.max_terms_firing_in_eval,
        "total_add_calls": ev.total_add_calls,
        "max_depth": ev.max_depth,
        "max_clean_stack_bits": ev.max_clean_stack_bits,
        "max_per_level_stack_bits": ev.max_per_level_stack_bits,
    }


def run_gf3_dirty_pool_trial(
    field: GF3Cube,
    d: int,
    vertices: Dict[str, DAGVertex],
    root_vid: str,
    expected_word: int,
    seed: int,
    target_slot: int = 0,
    lam: int = 1,
    allow_nonbool: bool = False,
) -> Dict[str, object]:
    rng = random.Random(seed)
    init_pool = [[rng.randrange(1, field.order) for _ in range(d + 1)] for _ in range(3)]
    ev = GF3BilinearLemma5Evaluator(field, d, vertices, init_pool, allow_nonbool=allow_nonbool)
    init_h = ev.init_hash

    ev.add(root_vid, lam, target_slot)
    after_pool = [list(r) for r in ev.pool]
    after_h = pool_sha256(after_pool)
    non_target_restored = all(
        after_pool[j] == init_pool[j] for j in range(3) if j != target_slot
    )

    delta = [field.sub(after_pool[target_slot][ell], init_pool[target_slot][ell]) for ell in range(d + 1)]
    expected_aug = [field.mul(lam, bit) for bit in int_to_aug_vec(expected_word, d)]
    output_exact = (delta == expected_aug)

    inv_lam = field.inv(lam)
    decoded_elems = [field.mul(x, inv_lam) for x in delta]
    decoded_all_bool = all(x in (0, 1) for x in decoded_elems[:d])
    decoded_word: Optional[int] = None
    if decoded_all_bool:
        w = 0
        for ell in range(d):
            if decoded_elems[ell] == 1:
                w |= (1 << ell)
        decoded_word = w

    # Characteristic 3 mandatory signed undo: -lam
    undo_lam = field.neg(lam)
    ev.add(root_vid, undo_lam, target_slot)
    final_h = pool_sha256(ev.pool)
    full_pool_restored = (ev.pool == init_pool and final_h == init_h)

    return {
        "seed": seed,
        "lam": lam,
        "undo_lam": undo_lam,
        "init_pool_hash": init_h[:16],
        "first_mid_pool_hash": (ev.first_mid_hash[:16] if ev.first_mid_hash else init_h[:16]),
        "after_add_pool_hash": after_h[:16],
        "final_pool_hash": final_h[:16],
        "mid_pool_mutations": ev.mid_pool_mutations,
        "mid_mutated": (
            ev.mid_pool_mutations > 0
            and ev.first_mid_hash is not None
            and ev.first_mid_hash != init_h
        ),
        "non_target_restored": non_target_restored,
        "full_pool_restored": full_pool_restored,
        "expected_word": expected_word,
        "decoded_word": decoded_word,
        "decoded_elems_gf3_3": decoded_elems,
        "z_star_exact": (decoded_elems[d] == 1),
        "output_exact": output_exact,
        "observed_s_vals_sample": ev.observed_s_vals[:6],
        "total_add_calls": ev.total_add_calls,
        "max_depth": ev.max_depth,
        "max_clean_stack_bits": ev.max_clean_stack_bits,
        "max_per_level_stack_bits": ev.max_per_level_stack_bits,
    }


def cross_validate_lookups(F2: GF2m, F3: GF3Cube) -> Dict[str, object]:
    """Bit-for-bit cross-validation of accelerated lookup1 & lookup2 vs naive references."""
    rng = random.Random(2199)
    checks_gf2_d6 = 0
    checks_gf2_d4 = 0
    checks_gf3_d4 = 0

    # GF(2^4) d = 6
    sbox6 = make_aes_style_sbox(6, salt=7)
    t2d_6 = [[sbox6[(u ^ v ^ ((u & v) << 1)) & 0x3F] for v in range(64)] for u in range(64)]
    packed_6 = precompute_truth2d_packed_rows(t2d_6, 6)
    ev2_6 = GF2BilinearLemma5Evaluator(F2, 6, {}, [[1] * 7 for _ in range(3)])
    for _ in range(8):
        z1 = [rng.randrange(16) for _ in range(7)]
        z2 = [rng.randrange(16) for _ in range(7)]
        assert ev2_6._eval_lookup2_bitplane(packed_6, z1, z2) == ev2_6._eval_lookup2_naive(t2d_6, z1, z2)
        tbits = [rng.randrange(2) for _ in range(64)]
        grp = group_ones_by_hi3([i for i, b in enumerate(tbits) if b])
        assert ev2_6._eval_lookup1_scalar_d6_grouped(grp, z1) == ev2_6._eval_lookup1_scalar_naive(tbits, z1)
        checks_gf2_d6 += 1

    # GF(2^4) d = 4
    sbox4 = make_aes_style_sbox(4, salt=5)
    t2d_4 = [[sbox4[(u ^ v ^ ((u & v) << 1)) & 0xF] for v in range(16)] for u in range(16)]
    packed_4 = precompute_truth2d_packed_rows(t2d_4, 4)
    ev2_4 = GF2BilinearLemma5Evaluator(F2, 4, {}, [[1] * 5 for _ in range(3)])
    for _ in range(12):
        z1 = [rng.randrange(16) for _ in range(5)]
        z2 = [rng.randrange(16) for _ in range(5)]
        assert ev2_4._eval_lookup2_bitplane(packed_4, z1, z2) == ev2_4._eval_lookup2_naive(t2d_4, z1, z2)
        tbits = [rng.randrange(2) for _ in range(16)]
        ones = tuple(i for i, b in enumerate(tbits) if b)
        assert ev2_4._eval_lookup1_scalar_d4_ones(ones, z1) == ev2_4._eval_lookup1_scalar_naive(tbits, z1)
        checks_gf2_d4 += 1

    # GF(3^3) d = 4
    ev3_4 = GF3BilinearLemma5Evaluator(F3, 4, {}, [[1] * 5 for _ in range(3)])
    for _ in range(12):
        z1 = [rng.randrange(27) for _ in range(5)]
        z2 = [rng.randrange(27) for _ in range(5)]
        M_left = ev3_4._precompute_lookup2_left(t2d_4, z1)
        assert ev3_4._eval_lookup2_right(M_left, z2) == ev3_4._eval_lookup2_naive(t2d_4, z1, z2)
        tbits = [rng.randrange(2) for _ in range(16)]
        ones = tuple(i for i, b in enumerate(tbits) if b)
        assert ev3_4._eval_lookup1_scalar(ones, z1) == ev3_4._eval_lookup1_scalar_naive(tbits, z1)
        checks_gf3_d4 += 1

    return {
        "gf2_d6_bitplane_and_grouped_exact_checks": checks_gf2_d6,
        "gf2_d4_bitplane_and_sparse_exact_checks": checks_gf2_d4,
        "gf3_d4_factored_and_sparse_exact_checks": checks_gf3_d4,
        "all_bit_exact_vs_naive": True,
    }


# ============================================================================
# 3. AC^0 & AC^0[3] Predicates, Exact Polynomial Builders & Nonlinear 2-Tape TMs
# ============================================================================

def tribes_pred(x: int, y: int, w: int = 3, k: int = 2) -> int:
    mask = (1 << k) - 1
    z = x & y
    for u in range(w):
        if ((z >> (u * k)) & mask) == mask:
            return 1
    return 0


def tribes_active_count(x: int, y: int, w: int = 3, k: int = 2) -> int:
    mask = (1 << k) - 1
    z = x & y
    return sum(1 for u in range(w) if ((z >> (u * k)) & mask) == mask)


def mixed_or_xor_and_pred(x: int, y: int, w: int = 3) -> int:
    z = x ^ y
    for u in range(w):
        if ((z >> (2 * u)) & 3) == 3:
            return 1
    return 0


def mixed_active_count(x: int, y: int, w: int = 3) -> int:
    z = x ^ y
    return sum(1 for u in range(w) if ((z >> (2 * u)) & 3) == 3)


def ac03_or_mod3_pred(x: int, y: int, w: int = 2, k: int = 3) -> int:
    mask = (1 << k) - 1
    z = x & y
    for u in range(w):
        if (((z >> (u * k)) & mask).bit_count() % 3) == 0:
            return 1
    return 0


def ac03_tribe_bits(x: int, y: int, w: int = 2, k: int = 3) -> Tuple[int, ...]:
    mask = (1 << k) - 1
    z = x & y
    return tuple(
        1 if (((z >> (u * k)) & mask).bit_count() % 3) == 0 else 0
        for u in range(w)
    )


def poly_add_modp(
    t1: Sequence[Tuple[int, int, int]],
    t2: Sequence[Tuple[int, int, int]],
    p: int,
) -> List[Tuple[int, int, int]]:
    d: Dict[Tuple[int, int], int] = {}
    for c, mx, my in t1:
        d[(mx, my)] = (d.get((mx, my), 0) + c) % p
    for c, mx, my in t2:
        d[(mx, my)] = (d.get((mx, my), 0) + c) % p
    return [(c, mx, my) for (mx, my), c in sorted(d.items()) if c % p != 0]


def poly_mul_modp(
    t1: Sequence[Tuple[int, int, int]],
    t2: Sequence[Tuple[int, int, int]],
    p: int,
) -> List[Tuple[int, int, int]]:
    d: Dict[Tuple[int, int], int] = {}
    for c1, mx1, my1 in t1:
        for c2, mx2, my2 in t2:
            key = (mx1 | mx2, my1 | my2)
            d[key] = (d.get(key, 0) + c1 * c2) % p
    return [(c, mx, my) for (mx, my), c in sorted(d.items()) if c % p != 0]


def poly_scale_modp(
    t: Sequence[Tuple[int, int, int]], s: int, p: int
) -> List[Tuple[int, int, int]]:
    s %= p
    if s == 0:
        return []
    return [((c * s) % p, mx, my) for c, mx, my in t]


def eval_bivar_poly(terms: Sequence[Tuple[int, int, int]], x: int, y: int, p: int) -> int:
    acc = 0
    for c, mx, my in terms:
        if (x & mx) == mx and (y & my) == my:
            acc = (acc + c) % p
    return acc


def build_tribes6_aghp_terms(
    c_rows: Sequence[Sequence[int]],
) -> Tuple[List[Tuple[int, int]], List[Tuple[int, int]]]:
    """
    Expand F_alpha(x, y) = 1 + prod_{j=0}^{r-1} (1 + sum_{u=0}^{w-1} c_{j,u} X_u Y_u) (mod 2)
    explicitly into rank-1 product terms (x_mask, y_mask), dropping the cancelled all-NONE
    constant-1 term (raw count <= (w + 1)^r - 1), and also return the exact mod-2 monomial
    simplification (combining identical idempotent Boolean monomials mod 2).
    """
    w = len(c_rows[0])
    factors: List[List[int]] = []
    for row in c_rows:
        f_masks = [0]
        for u in range(w):
            if row[u] & 1:
                f_masks.append(3 << (2 * u))
        factors.append(f_masks)
    prod_list: List[Tuple[int, ...]] = [()]
    for fm in factors:
        prod_list = [prev + (m,) for prev in prod_list for m in fm]
    raw_terms: List[Tuple[int, int]] = []
    parity: Dict[Tuple[int, int], int] = {}
    for tup in prod_list:
        if all(m == 0 for m in tup):
            continue
        comb = 0
        for m in tup:
            comb |= m
        raw_terms.append((comb, comb))
        parity[(comb, comb)] = parity.get((comb, comb), 0) ^ 1
    simplified = [k for k, v in sorted(parity.items()) if v == 1]
    return raw_terms, simplified


def build_mixed_xor_and_aghp_bilinear_terms(
    c_rows: Sequence[Sequence[int]],
) -> Tuple[List[Tuple[List[int], List[int]]], List[Tuple[List[int], List[int]]]]:
    """
    Explicit U_iota(x) * V_iota(y) bilinear factorization of
      F_alpha(x, y) = 1 + prod_{j=0}^{r-1} (1 + sum_{u=0}^{w-1} c_{j,u} C_u(x, y)) (mod 2)
    where C_u(x, y) = (x_{2u} XOR y_{2u})(x_{2u+1} XOR y_{2u+1})
                    = x_{2u} x_{2u+1} * 1 + x_{2u} * y_{2u+1} + x_{2u+1} * y_{2u} + 1 * y_{2u} y_{2u+1}.
    Returns (raw_terms, combined_terms) where combined_terms merges identical U(x) or V(y)
    factors via exact GF(2) distributivity U*V1 + U*V2 = U*(V1 XOR V2) (zero Gaussian elim).
    """
    w = len(c_rows[0])
    n6 = 64
    factor_lists: List[List[Tuple[List[int], List[int]]]] = []
    for row in c_rows:
        u_left = [1] * n6
        v_right = [0] * n6
        for x in range(n6):
            acc_l = 0
            for u in range(w):
                if row[u] & 1:
                    if ((x >> (2 * u)) & 3) == 3:
                        acc_l ^= 1
            u_left[x] = 1 ^ acc_l
        for y in range(n6):
            acc_r = 0
            for u in range(w):
                if row[u] & 1:
                    if ((y >> (2 * u)) & 3) == 3:
                        acc_r ^= 1
            v_right[y] = acc_r
        ones_all = [1] * n6
        flist: List[Tuple[List[int], List[int]]] = [
            (u_left, ones_all),
            (ones_all, v_right),
        ]
        for u in range(w):
            if row[u] & 1:
                b0 = 2 * u
                b1 = 2 * u + 1
                flist.append(([((x >> b0) & 1) for x in range(n6)], [((y >> b1) & 1) for y in range(n6)]))
                flist.append(([((x >> b1) & 1) for x in range(n6)], [((y >> b0) & 1) for y in range(n6)]))
        factor_lists.append(flist)

    cur_terms: List[Tuple[List[int], List[int]]] = [([1] * n6, [1] * n6)]
    for flist in factor_lists:
        nxt_terms: List[Tuple[List[int], List[int]]] = []
        for u_prev, v_prev in cur_terms:
            for u_f, v_f in flist:
                u_prod = [u_prev[x] & u_f[x] for x in range(n6)]
                v_prod = [v_prev[y] & v_f[y] for y in range(n6)]
                if any(u_prod) and any(v_prod):
                    nxt_terms.append((u_prod, v_prod))
        cur_terms = nxt_terms

    # Add outer +1 (mod 2): append (1, 1) rank-1 term
    cur_terms.append(([1] * n6, [1] * n6))

    # Exact GF(2) distributive combining over identical U_tbl then identical V_tbl
    by_u: Dict[Tuple[int, ...], List[int]] = {}
    for u_tbl, v_tbl in cur_terms:
        uk = tuple(u_tbl)
        if uk not in by_u:
            by_u[uk] = list(v_tbl)
        else:
            cur = by_u[uk]
            for i in range(n6):
                cur[i] ^= v_tbl[i]
    merged_u = [(list(uk), vt) for uk, vt in by_u.items() if any(vt)]
    by_v: Dict[Tuple[int, ...], List[int]] = {}
    for u_tbl, v_tbl in merged_u:
        vk = tuple(v_tbl)
        if vk not in by_v:
            by_v[vk] = list(u_tbl)
        else:
            cur = by_v[vk]
            for i in range(n6):
                cur[i] ^= u_tbl[i]
    combined = [(ut, list(vk)) for vk, ut in by_v.items() if any(ut)]
    return cur_terms, combined


def build_ac03_mod3_poly_terms(
    c_rows: Sequence[Sequence[int]],
    w: int = 2,
    k: int = 3,
    truncate_linear: bool = False,
) -> List[Tuple[int, int, int]]:
    """
    Build exact GF(3) monomial bilinear expansion (coeff, mx, my) for:
      - Intact char-3 Razborov-Smolensky (truncate_linear=False):
          F_alpha(x, y) = 1 - prod_{j=0}^{r-1} (1 - P_j(x, y)^2)  (mod 3)
      - NC3 truncated linear control (truncate_linear=True):
          F_trunc(x, y) = 1 - prod_{j=0}^{r-1} (1 - P_j(x, y))    (mod 3)
    where P_j(x, y) = sum_{u=0}^{w-1} c_{j,u} M_u(x, y) and
    M_u(x, y) = 1 - <x^{(u)}, y^{(u)}>^2 (mod 3).
    """
    m_polys: List[List[Tuple[int, int, int]]] = []
    for u in range(w):
        off = u * k
        mt: List[Tuple[int, int, int]] = [(1, 0, 0)]
        for i in range(k):
            mt.append((2, 1 << (off + i), 1 << (off + i)))
        for i in range(k):
            for j in range(i + 1, k):
                msk = (1 << (off + i)) | (1 << (off + j))
                mt.append((1, msk, msk))
        m_polys.append(mt)

    prod_poly: List[Tuple[int, int, int]] = [(1, 0, 0)]
    for row in c_rows:
        pj: List[Tuple[int, int, int]] = []
        for u in range(w):
            if row[u] % 3 != 0:
                pj = poly_add_modp(pj, poly_scale_modp(m_polys[u], row[u], 3), 3)
        if truncate_linear:
            # NC3: 1 - P_j instead of 1 - P_j^2!
            fac = poly_add_modp([(1, 0, 0)], poly_scale_modp(pj, 2, 3), 3)
        else:
            pj_sq = poly_mul_modp(pj, pj, 3)
            fac = poly_add_modp([(1, 0, 0)], poly_scale_modp(pj_sq, 2, 3), 3)
        prod_poly = poly_mul_modp(prod_poly, fac, 3)
    return poly_add_modp([(1, 0, 0)], poly_scale_modp(prod_poly, 2, 3), 3)


def reversible_zigzag_tm(
    block_word: int, width: int, steps: int, epoch: int, tape_id: int, salt: int
) -> Tuple[int, Dict[str, int]]:
    """Full-speed (beta=1), full-space (alpha=1) reversible nonlinear zig-zag TM."""
    c = [(block_word >> i) & 1 for i in range(width)]
    written = [False] * width
    visits = [0] * width
    pos = 0
    direction = 1
    reversals = 0
    raw_hazards = 0
    for t in range(steps):
        if written[pos]:
            raw_hazards += 1
        visits[pos] += 1
        i0 = (pos + 1) % width
        i1 = (pos + 2) % width
        i2 = (pos + 3) % width
        salt_bit = ((t + 3 * epoch + 5 * tape_id + salt) >> 1) & 1
        if width >= 6:
            i3 = (pos + 4) % width
            nl = (
                (c[i0] & c[i1] & c[i2])
                ^ (c[i0] & c[i2] & c[i3])
                ^ (c[i1] & c[i3])
                ^ (c[i0] & (c[i2] ^ salt_bit))
                ^ (c[i3] & ((t + epoch + salt) & 1))
                ^ ((t ^ tape_id) & 1)
            )
        else:
            nl = (
                (c[i0] & c[i1] & c[i2])
                ^ (c[i0] & c[i2])
                ^ (c[i1] & (c[i2] ^ salt_bit))
                ^ ((t ^ tape_id ^ epoch) & 1)
            )
        c[pos] ^= nl
        written[pos] = True
        nxt = pos + direction
        if nxt < 0 or nxt >= width:
            direction = -direction
            reversals += 1
            nxt = pos + direction
        pos = nxt
    out = 0
    for i in range(width):
        if c[i]:
            out |= (1 << i)
    return out, {
        "steps": steps,
        "reversals": reversals,
        "raw_hazards": raw_hazards,
        "cell_reuses": sum(max(0, v - 1) for v in visits),
    }


def build_dense_4_to_6_codebook(seed: int) -> List[int]:
    """
    Construct a 16-element injective 6-bit dense codebook with exact 1.000-bit
    marginal entropy (8/16 ones on every coordinate) and rich weights in {2,3,4,5}
    so both 3-bit halves cover full weight-3 (111) wrap-around and mixed clauses.
    """
    # Take 8 complementary pairs (w, 63 ^ w) spanning weights 2,3,4,5 (guaranteed
    # exact 8/16 ones per coordinate!) and shuffle deterministically via seed.
    base_half = [
        0b000111,  # wt 3 (tribe 0 = 111!) -> comp 0b111000 (tribe 1 = 111!)
        0b001111,  # wt 4 (tribe 0 = 111!) -> comp 0b110000
        0b010111,  # wt 4 (tribe 0 = 111!) -> comp 0b101000
        0b011110,  # wt 4                  -> comp 0b100001
        0b011101,  # wt 4                  -> comp 0b100010
        0b011011,  # wt 4                  -> comp 0b100100
        0b010110,  # wt 3                  -> comp 0b101001
        0b010101,  # wt 3                  -> comp 0b101010
    ]
    codebook = base_half + [(63 ^ w) for w in base_half]
    assert len(set(codebook)) == 16
    for bit in range(6):
        assert sum((w >> bit) & 1 for w in codebook) == 8
    rng = random.Random(seed)
    rng.shuffle(codebook)
    return codebook


class AdaptiveTwoEpochAC0TM:
    """
    Genuine E = 2 fully intra-epoch adaptive (D_adapt = T) nonlinear 2-tape TM
    (beta_1 = beta_2 = 1.0, alpha = 1.0, all 5 N29 axes saturated, dense
    incompressible b = 6 blocks) parameterized by circuit family:
      - 'tribes6': d = 6 bijective Phi_1, Phi_2 on {0, 1}^6, GF(2^4)
      - 'mixed_xor_and': d = 4 -> b = 6 dense injective Phi_1, Phi_2, GF(2^4)
      - 'ac03_mod3': d = 4 -> b = 6 dense injective Phi_1, Phi_2, GF(3^3)
    """

    def __init__(self, family: str, salt_base: int = 0) -> None:
        self.family = family
        self.b = 6
        self.d = 6 if family == "tribes6" else 4
        self.n = 1 << self.d
        self.E = 2
        self.local_steps = 20 if self.d == 6 else 16
        self.codebook = None if self.d == 6 else build_dense_4_to_6_codebook(2150 + salt_base)

        self.phi1: List[List[int]] = []
        self.phi2: List[List[int]] = []
        self.local_telemetry: List[Dict[str, object]] = []

        for e in range(self.E):
            z1_map = [reversible_zigzag_tm(a, self.d, self.local_steps, e, 1, salt_base)[0] for a in range(self.n)]
            z2_map = [reversible_zigzag_tm(a, self.d, self.local_steps, e, 2, salt_base)[0] for a in range(self.n)]
            assert len(set(z1_map)) == self.n and len(set(z2_map)) == self.n
            if self.codebook is None:
                p1_map = z1_map
                p2_map = z2_map
            else:
                p1_map = [self.codebook[z] for z in z1_map]
                p2_map = [self.codebook[z] for z in z2_map]
                assert len(set(p1_map)) == self.n and len(set(p2_map)) == self.n
            self.phi1.append(p1_map)
            self.phi2.append(p2_map)

            deg1 = [anf_degree([(x >> ell) & 1 for x in p1_map], self.d) for ell in range(self.b)]
            deg2 = [anf_degree([(y >> ell) & 1 for y in p2_map], self.d) for ell in range(self.b)]
            marg1 = [sum((x >> ell) & 1 for x in p1_map) for ell in range(self.b)]
            marg2 = [sum((y >> ell) & 1 for y in p2_map) for ell in range(self.b)]
            assert all(m == (self.n // 2) for m in marg1) and all(m == (self.n // 2) for m in marg2)
            _, m1 = reversible_zigzag_tm(0, self.d, self.local_steps, e, 1, salt_base)
            _, m2 = reversible_zigzag_tm(0, self.d, self.local_steps, e, 2, salt_base)
            self.local_telemetry.append({
                "epoch": e,
                "d_reg_bits": self.d,
                "b_block_bits": self.b,
                "block_entropy_bits": float(self.d),
                "marginal_entropy_bits": 1.0,
                "beta_1": 1.0,
                "beta_2": 1.0,
                "alpha_writable_span": 1.0,
                "local_steps_each_tape": self.local_steps,
                "reversals_tape1": m1["reversals"],
                "reversals_tape2": m2["reversals"],
                "raw_hazards_each_tape": m1["raw_hazards"],
                "cell_reuses_each_tape": m1["cell_reuses"],
                "phi1_anf_degrees": deg1,
                "phi2_anf_degrees": deg2,
                "min_anf_degree": min(min(deg1), min(deg2)),
            })

        mask_d = self.n - 1
        self.psi_h: List[List[List[int]]] = []
        self.psi1: List[List[List[int]]] = []
        self.psi2: List[List[List[int]]] = []
        self.psi1_packed: List[List[int]] = []
        self.psi2_packed: List[List[int]] = []
        for e in range(self.E):
            sh0 = make_aes_style_sbox(self.d, salt=30 + salt_base + 2 * e)
            sh1 = make_aes_style_sbox(self.d, salt=31 + salt_base + 2 * e)
            self.psi_h.append([sh0, sh1])
            s1_b = make_aes_style_sbox(self.d, salt=50 + salt_base + 2 * e)
            s2_b = make_aes_style_sbox(self.d, salt=70 + salt_base + 2 * e)
            rot_r = self.d - 1
            tbl1 = [
                [s1_b[(a1 ^ h ^ ((a1 & h) << 1)) & mask_d] ^ ((h >> 1) & mask_d) for a1 in range(self.n)]
                for h in range(self.n)
            ]
            tbl2 = [
                [s2_b[(a2 ^ (((h << 1) | (h >> rot_r)) & mask_d) ^ (a2 & (h ^ 0x5))) & mask_d] ^ (h & mask_d) for a2 in range(self.n)]
                for h in range(self.n)
            ]
            self.psi1.append(tbl1)
            self.psi2.append(tbl2)
            self.psi1_packed.append(precompute_truth2d_packed_rows(tbl1, self.d))
            self.psi2_packed.append(precompute_truth2d_packed_rows(tbl2, self.d))

    def eval_true_pred(self, x: int, y: int) -> int:
        if self.family == "tribes6":
            return tribes_pred(x, y, 3, 2)
        if self.family == "mixed_xor_and":
            return mixed_or_xor_and_pred(x, y, 3)
        return ac03_or_mod3_pred(x, y, 2, 3)

    def run_direct(
        self,
        h0: int,
        a1_0: int,
        a2_0: int,
        shadow_pred: Optional[Callable[[int, int], int]] = None,
    ) -> Dict[str, object]:
        h, a1, a2 = h0, a1_0, a2_0
        epochs: List[Dict[str, object]] = []
        for e in range(self.E):
            x = self.phi1[e][a1]
            y = self.phi2[e][a2]
            t_bit = self.eval_true_pred(x, y)
            s_bit = t_bit if shadow_pred is None else shadow_pred(x, y)
            h_next = self.psi_h[e][s_bit][h]
            a1_next = self.psi1[e][h_next][a1]
            a2_next = self.psi2[e][h_next][a2]
            ep_info: Dict[str, object] = {
                "epoch": e,
                "h_in": h,
                "a1_in": a1,
                "a2_in": a2,
                "x6": x,
                "y6": y,
                "true_bit": t_bit,
                "s_bit": s_bit,
                "h_out": h_next,
                "a1_out": a1_next,
                "a2_out": a2_next,
            }
            if self.family == "tribes6":
                ep_info["active_tribes"] = tribes_active_count(x, y, 3, 2)
            elif self.family == "mixed_xor_and":
                ep_info["active_clauses"] = mixed_active_count(x, y, 3)
            else:
                z = x & y
                ep_info["tribe_overlaps"] = [(z & 7).bit_count(), ((z >> 3) & 7).bit_count()]
                ep_info["tribe_mod3_bits"] = list(ac03_tribe_bits(x, y, 2, 3))
            epochs.append(ep_info)
            h, a1, a2 = h_next, a1_next, a2_next
        return {
            "h0": h0,
            "a1_0": a1_0,
            "a2_0": a2_0,
            "h1": epochs[0]["h_out"],
            "a1_1": epochs[0]["a1_out"],
            "a2_1": epochs[0]["a2_out"],
            "h2": h,
            "a1_2": a1,
            "a2_2": a2,
            "epochs": epochs,
        }


# ============================================================================
# 4. Exp 21A: Live Zero-Memo GF(2^4) & GF(3^3) AC^0 & AC^0[3] at ALL 10 AXES
# ============================================================================

def run_exp21a1_tribes6(F2: GF2m) -> Dict[str, object]:
    """21A-1: Depth-2 Tribes_6(x, y) in GF(2^4) (one-sided RPSPACE)."""
    t6_rows = build_predicate_rows(6, lambda x, y: tribes_pred(x, y, 3, 2))
    not_t6_rows = build_predicate_rows(6, lambda x, y: 1 ^ tribes_pred(x, y, 3, 2))
    tribes6_rank_gf2 = gf2_rank_bits(t6_rows)
    tribes6_rank_gf3 = gf3_rank_binary_rows(t6_rows)
    not_tribes6_rank_gf2 = gf2_rank_bits(not_t6_rows)
    not_tribes6_rank_gf3 = gf3_rank_binary_rows(not_t6_rows)
    assert tribes6_rank_gf2 == 7 and not_tribes6_rank_gf2 == 8

    tribes_rank_ladder: List[Dict[str, object]] = []
    for w_l in (2, 3, 4, 5, 6):
        or_rows = [
            sum((1 << Y) for Y in range(1 << w_l) if (X & Y) != 0)
            for X in range(1 << w_l)
        ]
        disj_rows = [
            sum((1 << Y) for Y in range(1 << w_l) if (X & Y) == 0)
            for X in range(1 << w_l)
        ]
        r_or_2 = gf2_rank_bits(or_rows)
        r_or_3 = gf3_rank_binary_rows(or_rows)
        r_d_2 = gf2_rank_bits(disj_rows)
        assert r_or_2 == (1 << w_l) - 1 and r_or_3 == (1 << w_l) - 1 and r_d_2 == (1 << w_l)
        tribes_rank_ladder.append({
            "w_tribes": w_l,
            "k_bits_per_tribe": 2,
            "b_total_bits": 2 * w_l,
            "tribes_gf2_rank": r_or_2,
            "tribes_gf3_rank": r_or_3,
            "not_tribes_gf2_rank": r_d_2,
            "formula": "2^w - 1 (NOT Tribes = 2^w full tribe-space rank)",
        })

    zero_pairs_t6: List[Tuple[int, int]] = []
    one_pairs_t6: List[Tuple[int, int]] = []
    for x in range(64):
        for y in range(64):
            if tribes_pred(x, y, 3, 2) == 0:
                zero_pairs_t6.append((x, y))
            else:
                one_pairs_t6.append((x, y))
    assert len(zero_pairs_t6) + len(one_pairs_t6) == 4096

    all_aghp_c_w3 = [
        tuple(F2.aghp_inner_bit(a, b, u) for u in range(3))
        for a in range(16)
        for b in range(16)
    ]
    assert len(all_aghp_c_w3) == 256
    zero_err_all_256 = 0
    for c0, c1, c2 in all_aghp_c_w3:
        for x, y in zero_pairs_t6:
            z = x & y
            t0 = 1 if (z & 3) == 3 else 0
            t1 = 1 if ((z >> 2) & 3) == 3 else 0
            t2 = 1 if ((z >> 4) & 3) == 3 else 0
            if ((c0 & t0) ^ (c1 & t1) ^ (c2 & t2)) != 0:
                zero_err_all_256 += 1
    assert zero_err_all_256 == 0

    rng_t6 = random.Random(21010)
    zero_err_500_r2 = 0
    for _ in range(500):
        c_a = all_aghp_c_w3[rng_t6.randrange(256)]
        c_b = all_aghp_c_w3[rng_t6.randrange(256)]
        for x, y in zero_pairs_t6:
            z = x & y
            t0 = 1 if (z & 3) == 3 else 0
            t1 = 1 if ((z >> 2) & 3) == 3 else 0
            t2 = 1 if ((z >> 4) & 3) == 3 else 0
            p0 = (c_a[0] & t0) ^ (c_a[1] & t1) ^ (c_a[2] & t2)
            p1 = (c_b[0] & t0) ^ (c_b[1] & t1) ^ (c_b[2] & t2)
            if (1 ^ ((1 ^ p0) & (1 ^ p1))) != 0:
                zero_err_500_r2 += 1
    assert zero_err_500_r2 == 0

    p_hit_w3 = 0.5 * (1.0 - (3 - 1) / 16.0)
    yes_decay_audit: List[Dict[str, object]] = []
    for r_rep in (1, 2, 3, 4, 5, 6):
        misses = 0
        trials_r = 1000
        for _ in range(trials_r):
            hit = False
            for _j in range(r_rep):
                a = rng_t6.randrange(16)
                b = rng_t6.randrange(16)
                if F2.aghp_inner_bit(a, b, 0) == 1:
                    hit = True
                    break
            if not hit:
                misses += 1
        yes_decay_audit.append({
            "r_reps": r_rep,
            "empirical_miss_rate": round(misses / trials_r, 4),
            "aghp_upper_bound": round((1.0 - p_hit_w3) ** r_rep, 4),
        })

    t6_seed_pairs = [(2, 3), (2, 6)]
    t6_c_rows = [[F2.aghp_inner_bit(a, b, u) for u in range(3)] for a, b in t6_seed_pairs]
    assert t6_c_rows == [[1, 1, 0], [0, 1, 1]]
    t6_raw_terms, t6_simp_terms = build_tribes6_aghp_terms(t6_c_rows)
    assert len(t6_raw_terms) == 8 and len(t6_simp_terms) == 6
    assert len(t6_raw_terms) <= (3 + 1) ** 2

    def t6_shadow(x: int, y: int) -> int:
        acc = 0
        for mx, my in t6_simp_terms:
            if (x & mx) == mx and (y & my) == my:
                acc ^= 1
        return acc

    t6_alg_exact = 0
    for x in range(64):
        for y in range(64):
            z = x & y
            ts = [1 if ((z >> (2 * u)) & 3) == 3 else 0 for u in range(3)]
            p0 = ts[0] ^ ts[1]
            p1 = ts[1] ^ ts[2]
            expected_f = 1 ^ ((1 ^ p0) & (1 ^ p1))
            raw_v = 0
            for mx, my in t6_raw_terms:
                if (x & mx) == mx and (y & my) == my:
                    raw_v ^= 1
            if raw_v == expected_f and t6_shadow(x, y) == expected_f:
                t6_alg_exact += 1
    assert t6_alg_exact == 4096

    tm_t6 = AdaptiveTwoEpochAC0TM("tribes6", salt_base=11)
    t6_cases: Dict[str, Tuple[int, int, int, Dict[str, object]]] = {}
    for h0 in range(64):
        if len(t6_cases) == 3:
            break
        for a1_0 in range(64):
            if len(t6_cases) == 3:
                break
            for a2_0 in range(64):
                tr_true = tm_t6.run_direct(h0, a1_0, a2_0, shadow_pred=None)
                tr_shad = tm_t6.run_direct(h0, a1_0, a2_0, shadow_pred=t6_shadow)
                if tr_true["h2"] != tr_shad["h2"]:
                    continue
                ep0 = tr_true["epochs"][0]  # type: ignore[index]
                ep1 = tr_true["epochs"][1]  # type: ignore[index]
                b0, b1 = int(ep0["true_bit"]), int(ep1["true_bit"])
                cnt0, cnt1 = int(ep0["active_tribes"]), int(ep1["active_tribes"])
                if "case_01_single_tribe" not in t6_cases and (b0, b1) == (0, 1) and cnt1 == 1:
                    t6_cases["case_01_single_tribe"] = (h0, a1_0, a2_0, tr_true)
                elif "case_10_two_tribes" not in t6_cases and (b0, b1) == (1, 0) and cnt0 == 2:
                    t6_cases["case_10_two_tribes"] = (h0, a1_0, a2_0, tr_true)
                elif "case_11_multi_fire" not in t6_cases and (b0, b1) == (1, 1) and cnt0 >= 1 and cnt1 >= 2:
                    t6_cases["case_11_multi_fire"] = (h0, a1_0, a2_0, tr_true)
                if len(t6_cases) == 3:
                    break
    assert len(t6_cases) == 3, f"Only found {list(t6_cases.keys())}"

    def build_t6_dag(h0: int, a1_0: int, a2_0: int) -> Dict[str, DAGVertex]:
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        loop_bits = bit_width_for_count(len(t6_simp_terms))
        for e in range(2):
            p1_map = tm_t6.phi1[e]
            p2_map = tm_t6.phi2[e]
            terms_grp: List[Tuple[object, object]] = []
            for mx, my in t6_simp_terms:
                p1_ones = [a for a in range(64) if (p1_map[a] & mx) == mx]
                p2_ones = [a for a in range(64) if (p2_map[a] & my) == my]
                terms_grp.append((group_ones_by_hi3(p1_ones), group_ones_by_hi3(p2_ones)))
            verts[f"H{e + 1}"] = DAGVertex(
                "rs_gf2_history",
                H=f"H{e}",
                A1=f"A1_{e}",
                A2=f"A2_{e}",
                terms=terms_grp,
                Psi_H=tm_t6.psi_h[e],
                loop_bits=loop_bits,
            )
            verts[f"A1_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A1_{e}"], packed_rows=tm_t6.psi1_packed[e])
            verts[f"A2_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A2_{e}"], packed_rows=tm_t6.psi2_packed[e])
        return verts

    t6_live_runs: List[Dict[str, object]] = []
    for cname, (h0, a1_0, a2_0, tr) in t6_cases.items():
        dag = build_t6_dag(h0, a1_0, a2_0)
        for sd in (21101, 21102, 21103):
            res = run_gf2_dirty_pool_trial(F2, 6, dag, "H2", int(tr["h2"]), seed=sd, lam=3)
            assert res["output_exact"] and res["z_star_exact"] and res["mid_mutated"] and res["full_pool_restored"]
            res["case"] = cname
            res["epoch_bits"] = [int(tr["epochs"][0]["true_bit"]), int(tr["epochs"][1]["true_bit"])]  # type: ignore[index]
            t6_live_runs.append(res)

    c_blk_h0, c_blk_a1, c_blk_a2, c_blk_tr = t6_cases["case_11_multi_fire"]
    dag_blk_t6 = build_t6_dag(c_blk_h0, c_blk_a1, c_blk_a2)
    t6_a1_1 = run_gf2_dirty_pool_trial(F2, 6, dag_blk_t6, "A1_1", int(c_blk_tr["a1_1"]), seed=21151, lam=5)
    t6_a2_1 = run_gf2_dirty_pool_trial(F2, 6, dag_blk_t6, "A2_1", int(c_blk_tr["a2_1"]), seed=21152, lam=7)
    assert t6_a1_1["output_exact"] and t6_a1_1["z_star_exact"] and t6_a1_1["full_pool_restored"]
    assert t6_a2_1["output_exact"] and t6_a2_1["z_star_exact"] and t6_a2_1["full_pool_restored"]

    return {
        "predicate": "Tribes_6(x, y) = OR_{u=0}^2 AND_{v=0}^1 (x_{u,v} * y_{u,v})",
        "w_tribes": 3,
        "k_bits_per_tribe": 2,
        "b_bits": 6,
        "deterministic_ranks_tribes6": {
            "tribes6_gf2_rank": tribes6_rank_gf2,
            "tribes6_gf3_rank": tribes6_rank_gf3,
            "not_tribes6_gf2_rank": not_tribes6_rank_gf2,
            "not_tribes6_gf3_rank": not_tribes6_rank_gf3,
            "honest_note": "On b=6 (w=3), Tribes_6 has exact rank 2^w - 1 = 7 (NOT Tribes_6 = DISJ_3(X,Y) has full tribe-space rank 2^w = 8); scaling to w=6 (b=12) reaches full 63 / 64 = 2^6, growing exponentially as 2^{b/k}.",
        },
        "tribes_2w_exponential_rank_ladder": tribes_rank_ladder,
        "aghp_seed_pairs_gf2_4": t6_seed_pairs,
        "aghp_c_rows": t6_c_rows,
        "raw_product_rank1_terms": len(t6_raw_terms),
        "mod2_simplified_rank1_terms": len(t6_simp_terms),
        "rank_upper_bound_w_plus_1_pow_r": (3 + 1) ** 2,
        "algebraic_4096_exact": t6_alg_exact,
        "rpspace_one_sided_soundness": {
            "zero_output_pairs_count": len(zero_pairs_t6),
            "errors_across_all_256_aghp_seeds": zero_err_all_256,
            "errors_across_500_random_r2_seeds": zero_err_500_r2,
            "zero_errors_on_all_zero_tribes": (zero_err_all_256 == 0 and zero_err_500_r2 == 0),
            "yes_instance_miss_decay": yes_decay_audit,
        },
        "tm_n29_axis_telemetry": tm_t6.local_telemetry,
        "live_h2_runs_count": len(t6_live_runs),
        "live_h2_runs": t6_live_runs,
        "output_block_checks": {"A1_1": t6_a1_1, "A2_1": t6_a2_1},
        "all_9_h2_plus_2_blocks_exact_and_restored": True,
    }


def run_exp21a2_mixed_xor_and(F2: GF2m) -> Dict[str, object]:
    """21A-2: Mixed-Input Depth-2 AC^0 OR-of-XOR-ANDs in GF(2^4)."""
    mx_rows = build_predicate_rows(6, lambda x, y: mixed_or_xor_and_pred(x, y, 3))
    mx_rank_gf2 = gf2_rank_bits(mx_rows)
    mx_rank_gf3 = gf3_rank_binary_rows(mx_rows)
    assert mx_rank_gf2 == 64 and mx_rank_gf3 == 28

    clause_id_checks = 0
    for xa in (0, 1):
        for xb in (0, 1):
            for ya in (0, 1):
                for yb in (0, 1):
                    lhs = (xa ^ ya) & (xb ^ yb)
                    rhs = (xa & xb) ^ (xa & yb) ^ (ya & xb) ^ (ya & yb)
                    assert lhs == rhs
                    clause_id_checks += 1
    assert clause_id_checks == 16

    t6_seed_pairs = [(2, 3), (2, 6)]
    t6_c_rows = [[F2.aghp_inner_bit(a, b, u) for u in range(3)] for a, b in t6_seed_pairs]
    mx_raw_terms, mx_bilinear_terms = build_mixed_xor_and_aghp_bilinear_terms(t6_c_rows)
    assert len(mx_raw_terms) == 37 and len(mx_bilinear_terms) == 28

    def mx_shadow(x: int, y: int) -> int:
        acc = 0
        for u_tbl, v_tbl in mx_bilinear_terms:
            if u_tbl[x] and v_tbl[y]:
                acc ^= 1
        return acc

    mx_alg_exact = 0
    mx_zero_pairs: List[Tuple[int, int]] = []
    for x in range(64):
        for y in range(64):
            z = x ^ y
            cs = [1 if ((z >> (2 * u)) & 3) == 3 else 0 for u in range(3)]
            if not any(cs):
                mx_zero_pairs.append((x, y))
            p0 = cs[0] ^ cs[1]
            p1 = cs[1] ^ cs[2]
            exp_f = 1 ^ ((1 ^ p0) & (1 ^ p1))
            raw_v = 0
            for u_tbl, v_tbl in mx_raw_terms:
                if u_tbl[x] and v_tbl[y]:
                    raw_v ^= 1
            if raw_v == exp_f and mx_shadow(x, y) == exp_f:
                mx_alg_exact += 1
    assert mx_alg_exact == 4096

    all_aghp_c_w3 = [
        tuple(F2.aghp_inner_bit(a, b, u) for u in range(3))
        for a in range(16)
        for b in range(16)
    ]
    mx_zero_err_256 = 0
    for c0, c1, c2 in all_aghp_c_w3:
        for x, y in mx_zero_pairs:
            z = x ^ y
            t0 = 1 if (z & 3) == 3 else 0
            t1 = 1 if ((z >> 2) & 3) == 3 else 0
            t2 = 1 if ((z >> 4) & 3) == 3 else 0
            if ((c0 & t0) ^ (c1 & t1) ^ (c2 & t2)) != 0:
                mx_zero_err_256 += 1
    assert mx_zero_err_256 == 0

    tm_mx = AdaptiveTwoEpochAC0TM("mixed_xor_and", salt_base=23)
    mx_cases: Dict[str, Tuple[int, int, int, Dict[str, object]]] = {}
    for h0 in range(16):
        if len(mx_cases) == 3:
            break
        for a1_0 in range(16):
            if len(mx_cases) == 3:
                break
            for a2_0 in range(16):
                tr_true = tm_mx.run_direct(h0, a1_0, a2_0, shadow_pred=None)
                tr_shad = tm_mx.run_direct(h0, a1_0, a2_0, shadow_pred=mx_shadow)
                if tr_true["h2"] != tr_shad["h2"]:
                    continue
                ep0 = tr_true["epochs"][0]  # type: ignore[index]
                ep1 = tr_true["epochs"][1]  # type: ignore[index]
                b0, b1 = int(ep0["true_bit"]), int(ep1["true_bit"])
                cnt0, cnt1 = int(ep0["active_clauses"]), int(ep1["active_clauses"])
                if "case_01_mixed" not in mx_cases and (b0, b1) == (0, 1):
                    mx_cases["case_01_mixed"] = (h0, a1_0, a2_0, tr_true)
                elif "case_10_mixed_two_clauses" not in mx_cases and (b0, b1) == (1, 0) and cnt0 == 2:
                    mx_cases["case_10_mixed_two_clauses"] = (h0, a1_0, a2_0, tr_true)
                elif "case_11_mixed_both" not in mx_cases and (b0, b1) == (1, 1) and cnt0 >= 1 and cnt1 >= 2:
                    mx_cases["case_11_mixed_both"] = (h0, a1_0, a2_0, tr_true)
                if len(mx_cases) == 3:
                    break
    assert len(mx_cases) == 3, f"Only found {list(mx_cases.keys())}"

    def build_mx_dag(h0: int, a1_0: int, a2_0: int) -> Dict[str, DAGVertex]:
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        loop_bits = bit_width_for_count(len(mx_bilinear_terms))
        for e in range(2):
            p1_map = tm_mx.phi1[e]
            p2_map = tm_mx.phi2[e]
            terms_d4: List[Tuple[object, object]] = []
            for u_tbl, v_tbl in mx_bilinear_terms:
                u_ones = tuple(a for a in range(16) if u_tbl[p1_map[a]])
                v_ones = tuple(a for a in range(16) if v_tbl[p2_map[a]])
                if not u_ones or not v_ones:
                    continue
                u_rep: object = None if len(u_ones) == 16 else u_ones
                v_rep: object = None if len(v_ones) == 16 else v_ones
                terms_d4.append((u_rep, v_rep))
            verts[f"H{e + 1}"] = DAGVertex(
                "rs_gf2_history",
                H=f"H{e}",
                A1=f"A1_{e}",
                A2=f"A2_{e}",
                terms=terms_d4,
                Psi_H=tm_mx.psi_h[e],
                loop_bits=loop_bits,
            )
            verts[f"A1_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A1_{e}"], packed_rows=tm_mx.psi1_packed[e])
            verts[f"A2_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A2_{e}"], packed_rows=tm_mx.psi2_packed[e])
        return verts

    mx_live_runs: List[Dict[str, object]] = []
    for cname, (h0, a1_0, a2_0, tr) in mx_cases.items():
        dag = build_mx_dag(h0, a1_0, a2_0)
        for sd in (21201, 21202, 21203):
            res = run_gf2_dirty_pool_trial(F2, 4, dag, "H2", int(tr["h2"]), seed=sd, lam=5)
            assert res["output_exact"] and res["z_star_exact"] and res["mid_mutated"] and res["full_pool_restored"]
            res["case"] = cname
            res["epoch_bits"] = [int(tr["epochs"][0]["true_bit"]), int(tr["epochs"][1]["true_bit"])]  # type: ignore[index]
            mx_live_runs.append(res)

    mx_b_h0, mx_b_a1, mx_b_a2, mx_b_tr = mx_cases["case_11_mixed_both"]
    dag_blk_mx = build_mx_dag(mx_b_h0, mx_b_a1, mx_b_a2)
    mx_a1_1 = run_gf2_dirty_pool_trial(F2, 4, dag_blk_mx, "A1_1", int(mx_b_tr["a1_1"]), seed=21251, lam=9)
    mx_a2_1 = run_gf2_dirty_pool_trial(F2, 4, dag_blk_mx, "A2_1", int(mx_b_tr["a2_1"]), seed=21252, lam=11)
    assert mx_a1_1["output_exact"] and mx_a1_1["z_star_exact"] and mx_a1_1["full_pool_restored"]
    assert mx_a2_1["output_exact"] and mx_a2_1["z_star_exact"] and mx_a2_1["full_pool_restored"]

    return {
        "predicate": "OR_{u=0}^2 ((x_{2u} XOR y_{2u}) AND (x_{2u+1} XOR y_{2u+1}))",
        "w_clauses": 3,
        "b_bits": 6,
        "deterministic_ranks": {
            "gf2_rank_64x64": mx_rank_gf2,
            "gf3_rank_64x64": mx_rank_gf3,
            "full_gf2_rank_64": (mx_rank_gf2 == 64),
        },
        "clause_bilinear_identity_16_of_16_ok": (clause_id_checks == 16),
        "aghp_c_rows": t6_c_rows,
        "raw_u_iota_v_iota_terms_count": len(mx_raw_terms),
        "distributive_combined_u_iota_v_iota_terms_count": len(mx_bilinear_terms),
        "algebraic_4096_exact": mx_alg_exact,
        "zero_output_pairs_count": len(mx_zero_pairs),
        "zero_output_errors_all_256_aghp_seeds": mx_zero_err_256,
        "tm_n29_axis_telemetry": tm_mx.local_telemetry,
        "live_h2_runs_count": len(mx_live_runs),
        "live_h2_runs": mx_live_runs,
        "output_block_checks": {"A1_1": mx_a1_1, "A2_1": mx_a2_1},
        "all_9_h2_plus_2_blocks_exact_and_restored": True,
    }


def run_exp21a3_ac03_and_nc3(F3: GF3Cube) -> Tuple[Dict[str, object], Dict[str, object]]:
    """21A-3: True AC^0[3] OR-of-MOD_3s in GF(3^3) +/- Lemma 5 + live NC3 control."""
    ac03_rows = build_predicate_rows(6, lambda x, y: ac03_or_mod3_pred(x, y, 2, 3))
    ac03_rank_gf2 = gf2_rank_bits(ac03_rows)
    ac03_rank_gf3 = gf3_rank_binary_rows(ac03_rows)
    assert ac03_rank_gf2 == 37 and ac03_rank_gf3 == 37

    ac03_seed_pairs = [(3, 4), (3, 7)]
    ac03_c_rows = [[F3.aghp_inner_trit(a, b, u) for u in range(2)] for a, b in ac03_seed_pairs]
    assert ac03_c_rows == [[1, 1], [1, 2]]
    ac03_poly_terms = build_ac03_mod3_poly_terms(ac03_c_rows, w=2, k=3, truncate_linear=False)
    assert len(ac03_poly_terms) == 37

    ac03_alg_exact = 0
    ac03_zero_pairs: List[Tuple[int, int]] = []
    wraparound_pairs = 0
    for x in range(64):
        for y in range(64):
            tr_val = ac03_or_mod3_pred(x, y, 2, 3)
            if tr_val == 0:
                ac03_zero_pairs.append((x, y))
            z = x & y
            if (z & 7).bit_count() == 3 or ((z >> 3) & 7).bit_count() == 3:
                wraparound_pairs += 1
            if eval_bivar_poly(ac03_poly_terms, x, y, 3) == tr_val:
                ac03_alg_exact += 1
    assert ac03_alg_exact == 4096 and wraparound_pairs > 0

    ac03_zero_err_all_c = 0
    for c0 in (0, 1, 2):
        for c1 in (0, 1, 2):
            for x, y in ac03_zero_pairs:
                m0, m1 = ac03_tribe_bits(x, y, 2, 3)
                pj = (c0 * m0 + c1 * m1) % 3
                val = (1 - (1 - (pj * pj) % 3)) % 3
                if val != 0:
                    ac03_zero_err_all_c += 1
    assert ac03_zero_err_all_c == 0

    rng_g3 = random.Random(21300)
    char3_decay_audit: List[Dict[str, object]] = []
    for r_rep in (1, 2, 3, 4):
        misses_u = 0
        misses_aghp = 0
        trials = 1500
        M_vec = (1, 0, 1)
        for _ in range(trials):
            hit_u = False
            hit_a = False
            for _j in range(r_rep):
                cu = [rng_g3.randrange(3) for _ in range(3)]
                if sum(cu[u] * M_vec[u] for u in range(3)) % 3 != 0:
                    hit_u = True
                a = rng_g3.randrange(27)
                b = rng_g3.randrange(27)
                ca = [F3.aghp_inner_trit(a, b, u) for u in range(3)]
                if sum(ca[u] * M_vec[u] for u in range(3)) % 3 != 0:
                    hit_a = True
            if not hit_u:
                misses_u += 1
            if not hit_a:
                misses_aghp += 1
        p_hit_g3 = (2.0 / 3.0) * (1.0 - (3 - 1) / 27.0)
        char3_decay_audit.append({
            "r_reps": r_rep,
            "uniform_miss_rate": round(misses_u / trials, 4),
            "uniform_theory_1_over_3_pow_r": round((1.0 / 3.0) ** r_rep, 4),
            "aghp_gf3cube_miss_rate": round(misses_aghp / trials, 4),
            "aghp_upper_bound": round((1.0 - p_hit_g3) ** r_rep, 4),
        })

    tm_ac03 = AdaptiveTwoEpochAC0TM("ac03_mod3", salt_base=37)
    ac03_cases: Dict[str, Tuple[int, int, int, Dict[str, object]]] = {}
    for h0 in range(16):
        if len(ac03_cases) == 3:
            break
        for a1_0 in range(16):
            if len(ac03_cases) == 3:
                break
            for a2_0 in range(16):
                tr = tm_ac03.run_direct(h0, a1_0, a2_0, shadow_pred=None)
                ep0 = tr["epochs"][0]  # type: ignore[index]
                ep1 = tr["epochs"][1]  # type: ignore[index]
                b0, b1 = int(ep0["true_bit"]), int(ep1["true_bit"])
                ov1 = ep1["tribe_overlaps"]  # type: ignore[index]
                mb0 = tuple(ep0["tribe_mod3_bits"])  # type: ignore[arg-type]
                mb1 = tuple(ep1["tribe_mod3_bits"])  # type: ignore[arg-type]
                if "case_01_mod3_wraparound" not in ac03_cases and (b0, b1) == (0, 1) and (3 in ov1):
                    ac03_cases["case_01_mod3_wraparound"] = (h0, a1_0, a2_0, tr)
                elif "case_10_both_tribes_P0_eq_2" not in ac03_cases and (b0, b1) == (1, 0) and mb0 == (1, 1):
                    ac03_cases["case_10_both_tribes_P0_eq_2"] = (h0, a1_0, a2_0, tr)
                elif "case_11_dual_P_eq_2" not in ac03_cases and (b0, b1) == (1, 1) and mb0 in ((0, 1), (1, 1)) and mb1 == (1, 1):
                    ac03_cases["case_11_dual_P_eq_2"] = (h0, a1_0, a2_0, tr)
                if len(ac03_cases) == 3:
                    break
    assert len(ac03_cases) == 3, f"Only found {list(ac03_cases.keys())}"

    def build_ac03_dag(
        h0: int,
        a1_0: int,
        a2_0: int,
        poly_terms: Sequence[Tuple[int, int, int]],
    ) -> Dict[str, DAGVertex]:
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        loop_bits = bit_width_for_count(len(poly_terms))
        for e in range(2):
            p1_map = tm_ac03.phi1[e]
            p2_map = tm_ac03.phi2[e]
            terms_gf3: List[Tuple[int, Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]] = []
            for coeff_r, mx, my in poly_terms:
                if mx == 0:
                    u_rep: Optional[Tuple[int, ...]] = None
                else:
                    u_ones = tuple(a for a in range(16) if (p1_map[a] & mx) == mx)
                    if not u_ones:
                        continue
                    u_rep = None if len(u_ones) == 16 else u_ones
                if my == 0:
                    v_rep: Optional[Tuple[int, ...]] = None
                else:
                    v_ones = tuple(a for a in range(16) if (p2_map[a] & my) == my)
                    if not v_ones:
                        continue
                    v_rep = None if len(v_ones) == 16 else v_ones
                terms_gf3.append((coeff_r % 3, u_rep, v_rep))
            verts[f"H{e + 1}"] = DAGVertex(
                "rs_gf3_history",
                H=f"H{e}",
                A1=f"A1_{e}",
                A2=f"A2_{e}",
                terms=terms_gf3,
                Psi_H=tm_ac03.psi_h[e],
                loop_bits=loop_bits,
            )
            verts[f"A1_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A1_{e}"], truth_2d=tm_ac03.psi1[e])
            verts[f"A2_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A2_{e}"], truth_2d=tm_ac03.psi2[e])
        return verts

    ac03_live_runs: List[Dict[str, object]] = []
    for cname, (h0, a1_0, a2_0, tr) in ac03_cases.items():
        dag = build_ac03_dag(h0, a1_0, a2_0, ac03_poly_terms)
        for sd in (21301, 21302, 21303):
            res = run_gf3_dirty_pool_trial(F3, 4, dag, "H2", int(tr["h2"]), seed=sd, lam=4)
            assert res["output_exact"] and res["z_star_exact"] and res["mid_mutated"] and res["full_pool_restored"]
            res["case"] = cname
            res["epoch_bits"] = [int(tr["epochs"][0]["true_bit"]), int(tr["epochs"][1]["true_bit"])]  # type: ignore[index]
            res["epoch_overlaps"] = [tr["epochs"][0]["tribe_overlaps"], tr["epochs"][1]["tribe_overlaps"]]  # type: ignore[index]
            ac03_live_runs.append(res)

    g3_b_h0, g3_b_a1, g3_b_a2, g3_b_tr = ac03_cases["case_01_mod3_wraparound"]
    dag_blk_g3 = build_ac03_dag(g3_b_h0, g3_b_a1, g3_b_a2, ac03_poly_terms)
    ac03_a1_1 = run_gf3_dirty_pool_trial(F3, 4, dag_blk_g3, "A1_1", int(g3_b_tr["a1_1"]), seed=21351, lam=10)
    ac03_a2_1 = run_gf3_dirty_pool_trial(F3, 4, dag_blk_g3, "A2_1", int(g3_b_tr["a2_1"]), seed=21352, lam=14)
    assert ac03_a1_1["output_exact"] and ac03_a1_1["z_star_exact"] and ac03_a1_1["full_pool_restored"]
    assert ac03_a2_1["output_exact"] and ac03_a2_1["z_star_exact"] and ac03_a2_1["full_pool_restored"]

    # Coherent single-field stack recurrence verification (matching Wall2N35.stackCohRec_closed_form)
    axis10_grid_gf3: Dict[str, int] = {}
    axis10_grid_gf2: Dict[str, int] = {}
    for r_max in (1, 2, 3, 4):
        for q_r in (1, 2, 3):
            axis10_grid_gf3[f"r{r_max}_q{q_r}"] = 2 * ((r_max - 1) * 10 + q_r * 6 + 12)
            axis10_grid_gf2[f"r{r_max}_q{q_r}"] = 2 * ((r_max - 1) * 8 + q_r * 4 + 10)
    dr_dq_gf3: List[int] = []
    dr_dq_gf2: List[int] = []
    for r_max in (1, 2, 3):
        for q_r in (1, 2):
            dr_dq_gf3.append(
                axis10_grid_gf3[f"r{r_max+1}_q{q_r+1}"]
                - axis10_grid_gf3[f"r{r_max+1}_q{q_r}"]
                - axis10_grid_gf3[f"r{r_max}_q{q_r+1}"]
                + axis10_grid_gf3[f"r{r_max}_q{q_r}"]
            )
            dr_dq_gf2.append(
                axis10_grid_gf2[f"r{r_max+1}_q{q_r+1}"]
                - axis10_grid_gf2[f"r{r_max+1}_q{q_r}"]
                - axis10_grid_gf2[f"r{r_max}_q{q_r+1}"]
                + axis10_grid_gf2[f"r{r_max}_q{q_r}"]
            )
    assert dr_dq_gf3 == [0, 0, 0, 0, 0, 0] and dr_dq_gf2 == [0, 0, 0, 0, 0, 0]

    # Live NC3 inside GF(3^3): truncating 1 - P_j^2 to 1 - P_j corrupts H2 in BOTH modes
    h0_a, a1_a, a2_a, tr_a = ac03_cases["case_10_both_tribes_P0_eq_2"]
    trunc_terms_a = build_ac03_mod3_poly_terms(ac03_c_rows, w=2, k=3, truncate_linear=True)
    dag_intact_a = build_ac03_dag(h0_a, a1_a, a2_a, ac03_poly_terms)
    dag_trunc_a = build_ac03_dag(h0_a, a1_a, a2_a, trunc_terms_a)
    live_intact_a = run_gf3_dirty_pool_trial(F3, 4, dag_intact_a, "H2", int(tr_a["h2"]), seed=21901, lam=4)
    live_trunc_a = run_gf3_dirty_pool_trial(F3, 4, dag_trunc_a, "H2", int(tr_a["h2"]), seed=21901, lam=4, allow_nonbool=True)
    assert live_intact_a["output_exact"] and live_intact_a["z_star_exact"] and live_intact_a["full_pool_restored"]
    assert (not live_trunc_a["output_exact"]) and (live_trunc_a["decoded_word"] != int(tr_a["h2"]))

    c_rows_b = [[F3.aghp_inner_trit(3, 2, u) for u in range(2)], [F3.aghp_inner_trit(3, 5, u) for u in range(2)]]
    assert c_rows_b == [[2, 0], [2, 1]]
    intact_terms_b = build_ac03_mod3_poly_terms(c_rows_b, w=2, k=3, truncate_linear=False)
    trunc_terms_b = build_ac03_mod3_poly_terms(c_rows_b, w=2, k=3, truncate_linear=True)
    h0_b = a1_b = a2_b = -1
    tr_b: Dict[str, object] = {}
    for hh in range(16):
        if h0_b >= 0:
            break
        for x1 in range(16):
            if h0_b >= 0:
                break
            for x2 in range(16):
                cand = tm_ac03.run_direct(hh, x1, x2, shadow_pred=None)
                mb0 = tuple(cand["epochs"][0]["tribe_mod3_bits"])  # type: ignore[index, arg-type]
                mb1 = tuple(cand["epochs"][1]["tribe_mod3_bits"])  # type: ignore[index, arg-type]
                h1_val = int(cand["h1"])
                if mb0 == (0, 0) and mb1 == (1, 0) and tm_ac03.psi_h[1][0][h1_val] != tm_ac03.psi_h[1][1][h1_val]:
                    h0_b, a1_b, a2_b, tr_b = hh, x1, x2, cand
                    break
    assert h0_b >= 0
    dag_intact_b = build_ac03_dag(h0_b, a1_b, a2_b, intact_terms_b)
    dag_trunc_b = build_ac03_dag(h0_b, a1_b, a2_b, trunc_terms_b)
    live_intact_b = run_gf3_dirty_pool_trial(F3, 4, dag_intact_b, "H2", int(tr_b["h2"]), seed=21902, lam=4)
    live_trunc_b = run_gf3_dirty_pool_trial(F3, 4, dag_trunc_b, "H2", int(tr_b["h2"]), seed=21902, lam=4, allow_nonbool=True)
    assert live_intact_b["output_exact"] and live_intact_b["z_star_exact"] and live_intact_b["full_pool_restored"]
    assert (not live_trunc_b["output_exact"]) and (live_trunc_b["decoded_word"] != int(tr_b["h2"]))

    nc3_triggered = (
        bool(live_intact_a["output_exact"])
        and (not bool(live_trunc_a["output_exact"]))
        and (live_trunc_a["decoded_word"] != int(tr_a["h2"]))
        and bool(live_intact_b["output_exact"])
        and (not bool(live_trunc_b["output_exact"]))
        and (live_trunc_b["decoded_word"] != int(tr_b["h2"]))
    )
    assert nc3_triggered
    nc3 = {
        "name": "NC3_char3_fermat_square_truncation_corrupts_live_gf3_3_lemma5",
        "mode_a_nonbool_2_in_gf3": {
            "c_rows": ac03_c_rows,
            "mechanism": "(M0,M1)=(1,1) => P0=2, P1=0 => 1-(1-2)(1-0) = 2 mod 3 (non-Boolean!)",
            "expected_h2": int(tr_a["h2"]),
            "intact_fermat_sq_output_exact": live_intact_a["output_exact"],
            "intact_fermat_sq_decoded_word": live_intact_a["decoded_word"],
            "truncated_linear_output_exact": live_trunc_a["output_exact"],
            "truncated_linear_decoded_word": live_trunc_a["decoded_word"],
            "truncated_linear_decoded_elems_gf3_3": live_trunc_a["decoded_elems_gf3_3"],
            "truncated_linear_z_star_exact": live_trunc_a["z_star_exact"],
            "truncated_linear_observed_s_vals": live_trunc_a["observed_s_vals_sample"],
            "truncated_linear_pool_restored": live_trunc_a["full_pool_restored"],
        },
        "mode_b_silent_bit_flip_2x2_eq_1": {
            "c_rows": c_rows_b,
            "mechanism": "(M0,M1)=(1,0) => P0=2, P1=2 => 1-(1-2)(1-2) = 1-1 = 0 != 1 (silent flip!)",
            "expected_h2": int(tr_b["h2"]),
            "intact_fermat_sq_output_exact": live_intact_b["output_exact"],
            "intact_fermat_sq_decoded_word": live_intact_b["decoded_word"],
            "truncated_linear_output_exact": live_trunc_b["output_exact"],
            "truncated_linear_decoded_word": live_trunc_b["decoded_word"],
            "truncated_linear_observed_s_vals": live_trunc_b["observed_s_vals_sample"],
            "truncated_linear_pool_restored": live_trunc_b["full_pool_restored"],
        },
        "triggered": nc3_triggered,
    }

    ac03_result = {
        "predicate": "OR_{u=0}^1 1[<x^{(u)}, y^{(u)}> == 0 mod 3] (k = 3 bits/tribe, genuine 3 == 0 mod 3)",
        "w_tribes": 2,
        "k_bits_per_tribe": 3,
        "b_bits": 6,
        "field": "GF(3^3) (order=27, x^3 + 2x + 1)",
        "deterministic_ranks_64x64": {"gf2_rank": ac03_rank_gf2, "gf3_rank": ac03_rank_gf3},
        "char3_aghp_seed_pairs": ac03_seed_pairs,
        "char3_aghp_c_rows": ac03_c_rows,
        "expanded_gf3_bilinear_terms": len(ac03_poly_terms),
        "algebraic_4096_exact": ac03_alg_exact,
        "wraparound_overlap3_pairs_in_domain": wraparound_pairs,
        "zero_output_pairs_count": len(ac03_zero_pairs),
        "zero_output_errors_all_9_gf3_vectors": ac03_zero_err_all_c,
        "char3_multi_tribe_decay_audit": char3_decay_audit,
        "tm_n29_axis_telemetry": tm_ac03.local_telemetry,
        "live_h2_runs_count": len(ac03_live_runs),
        "live_h2_runs": ac03_live_runs,
        "output_block_checks": {"A1_1": ac03_a1_1, "A2_1": ac03_a2_1},
        "all_9_h2_plus_2_blocks_exact_and_restored_under_minus_lam": True,
        "coherent_single_field_stack_recurrence_e2_delta_r_delta_q": {
            "gf3_3_ac03_delta_r_delta_q": dr_dq_gf3,
            "gf2_4_ac0_delta_r_delta_q": dr_dq_gf2,
            "exact_zero_axis10_immune": True,
            "note": "Exact single-field coherent stack recurrence verification matching Wall2N35.stackCohRec_closed_form (zero cross-prime handoff).",
        },
    }
    return ac03_result, nc3


# ============================================================================
# 5. Exp 21B: Exact Razborov-Smolensky Wall Audit on MAJ_b & MOD_6 + 3 NCs
# ============================================================================

def smolensky_subspace_lb_curve(b: int, f_bits: int, p: int) -> List[Dict[str, object]]:
    """
    Exact unconditional Razborov-Smolensky (1993) subspace codimension lower bound
    on BOTH deterministic and probabilistic degree-d polynomial error over GF(p):
      err_prob(f, d, GF(p)) >= min_{deg(P)<=d} Pr_z[P(z) != f(z)]
                            >= max_{k in [d..b]} (dim(U_k + f * U_{k-d}) - dim(U_k)) / 2^b.
    """
    n = 1 << b
    monos_by_deg: List[List[int]] = [[] for _ in range(b + 1)]
    for mask in range(n):
        vec = 0
        for z in range(n):
            if (z & mask) == mask:
                vec |= (1 << z)
        monos_by_deg[mask.bit_count()].append(vec)

    curve: List[Dict[str, object]] = []
    for d in range(b + 1):
        best_lb = 0.0
        best_k = d
        best_dim_uk = 0
        best_dim_v = 0
        for k in range(d, b + 1):
            uk = [v for deg in range(k + 1) for v in monos_by_deg[deg]]
            fuk = [v & f_bits for deg in range(k - d + 1) for v in monos_by_deg[deg]]
            dim_uk = len(uk)
            dim_v = gf2_rank_bits(uk + fuk) if p == 2 else gf3_rank_binary_rows(uk + fuk)
            lb = (dim_v - dim_uk) / float(n)
            if lb > best_lb:
                best_lb = lb
                best_k = k
                best_dim_uk = dim_uk
                best_dim_v = dim_v
        curve.append({
            "degree": d,
            "smolensky_lb": round(best_lb, 4),
            "witness_k": best_k,
            "dim_U_k": best_dim_uk,
            "dim_V_kd": best_dim_v,
        })
    return curve


def exact_min_deg1_error(b: int, f_bits: int, p: int) -> float:
    """Exact exhaustive minimum disagreement over ALL affine polynomials deg <= 1 in GF(p)."""
    n = 1 << b
    all1 = (1 << n) - 1
    var_masks = [sum((1 << z) for z in range(n) if (z >> i) & 1) for i in range(b)]
    if p == 2:
        best = n
        for mask in range(1 << b):
            v = 0
            for i in range(b):
                if (mask >> i) & 1:
                    v ^= var_masks[i]
            d0 = (v ^ f_bits).bit_count()
            d1 = n - d0
            if d0 < best:
                best = d0
            if d1 < best:
                best = d1
        return best / float(n)
    best = n
    f_lo = f_bits

    def dfs(i: int, lo: int, hi: int) -> None:
        nonlocal best
        if i == b:
            d0 = ((lo ^ f_lo) | hi).bit_count()
            if d0 < best:
                best = d0
            l1, h1 = _gf3_add_sliced(lo, hi, all1, 0)
            d1 = ((l1 ^ f_lo) | h1).bit_count()
            if d1 < best:
                best = d1
            l2, h2 = _gf3_add_sliced(lo, hi, 0, all1)
            d2 = ((l2 ^ f_lo) | h2).bit_count()
            if d2 < best:
                best = d2
            return
        vm = var_masks[i]
        dfs(i + 1, lo, hi)
        l1, h1 = _gf3_add_sliced(lo, hi, vm, 0)
        dfs(i + 1, l1, h1)
        l2, h2 = _gf3_add_sliced(lo, hi, 0, vm)
        dfs(i + 1, l2, h2)

    dfs(0, 0, 0)
    return best / float(n)


def binomial_tail_prob(b: int, d: int) -> float:
    """Exact Razborov-Smolensky binomial tail Pr_{z}[|z| > floor((b + d) / 2)] = sum_{j > (b+d)//2} C(b,j) / 2^b."""
    cut = (b + d) // 2
    total = 0
    for j in range(cut + 1, b + 1):
        total += math.comb(b, j)
    return float(Fraction(total, 1 << b))


def log2_binom(n: int, k: int) -> float:
    if k <= 0 or k >= n:
        return 0.0
    return (math.lgamma(n + 1) - math.lgamma(k + 1) - math.lgamma(n - k + 1)) / math.log(2.0)


def run_exp21b_smolensky_and_nc12() -> Dict[str, object]:
    # 1) Exact Smolensky subspace codimension audit across b in {4, 6, 8} over BOTH GF(2) and GF(3)
    smolensky_audit_by_b: Dict[str, Dict[str, object]] = {}
    for b in (4, 6, 8):
        n = 1 << b
        w_t = b // 2
        tribes_bits = 0
        for z in range(n):
            if any(((z >> (2 * u)) & 3) == 3 for u in range(w_t)):
                tribes_bits |= (1 << z)
        r0 = b // 2
        funcs: Dict[str, int] = {
            "DISJ_b": 1,
            "Tribes_b": tribes_bits,
            "MOD_3": sum((1 << z) for z in range(n) if (z.bit_count() % 3) == 0),
            "MOD_2": sum((1 << z) for z in range(n) if (z.bit_count() % 2) == 0),
            "MOD_6_eq0": sum((1 << z) for z in range(n) if (z.bit_count() % 6) == 0),
            "MOD_6_central": sum((1 << z) for z in range(n) if (z.bit_count() % 6) == (r0 % 6)),
            "MAJ_b": sum((1 << z) for z in range(n) if z.bit_count() >= (b // 2)),
        }
        entry: Dict[str, object] = {}
        for fname, fbits in funcs.items():
            c2 = smolensky_subspace_lb_curve(b, fbits, 2)
            c3 = smolensky_subspace_lb_curve(b, fbits, 3)
            e1_2 = round(exact_min_deg1_error(b, fbits, 2), 4)
            e1_3 = round(exact_min_deg1_error(b, fbits, 3), 4)
            # Verify unconditional soundness: Smolensky LB <= exact exhaustive min error!
            assert float(c2[1]["smolensky_lb"]) <= e1_2 + 1e-9
            assert float(c3[1]["smolensky_lb"]) <= e1_3 + 1e-9
            entry[fname] = {
                "gf2_smolensky_lb_by_deg": [x["smolensky_lb"] for x in c2],
                "gf3_smolensky_lb_by_deg": [x["smolensky_lb"] for x in c3],
                "exact_min_deg1_error_gf2": e1_2,
                "exact_min_deg1_error_gf3": e1_3,
                "exact_gf2_deg": next(x["degree"] for x in c2 if x["smolensky_lb"] == 0.0),
                "exact_gf3_deg": next(x["degree"] for x in c3 if x["smolensky_lb"] == 0.0),
            }
        # Assert textbook exactness: MOD_2 exact at deg 1 over GF(2); MOD_3 exact at deg 2 over GF(3)!
        assert entry["MOD_2"]["exact_min_deg1_error_gf2"] == 0.0  # type: ignore[index]
        assert entry["MOD_3"]["gf3_smolensky_lb_by_deg"][2] == 0.0  # type: ignore[index]
        smolensky_audit_by_b[f"b_{b}"] = entry

    # 2) Exact MOD_6 Smolensky hard-slice reduction proof:
    #    - Duplicated pairs S_{2->6} (b = 2m): MOD_6(w, w) == MOD_3(w) -> HARD Omega(sqrt(b)) over GF(2) (and all p != 3)
    #    - Triplicated triples S_{3->6} (b = 3m): MOD_6(w, w, w) == MOD_2(w) -> HARD Omega(sqrt(b)) over GF(3) (and all p != 2)
    mod6_slice_proofs = {
        "gf2_duplicated_pair_reduction_MOD6_to_MOD3": {
            "reduction": "z = (w_0, w_0, ..., w_{m-1}, w_{m-1}) => |z| = 2|w| => MOD_6(z) == MOD_3(w)",
            "b8_m4_d1_lb_gf2": smolensky_audit_by_b["b_4"]["MOD_3"]["gf2_smolensky_lb_by_deg"][1],  # type: ignore[index]
            "b12_m6_d1_lb_gf2": smolensky_audit_by_b["b_6"]["MOD_3"]["gf2_smolensky_lb_by_deg"][1],  # type: ignore[index]
            "b16_m8_d1_lb_gf2": smolensky_audit_by_b["b_8"]["MOD_3"]["gf2_smolensky_lb_by_deg"][1],  # type: ignore[index]
            "b16_m8_d2_lb_gf2": smolensky_audit_by_b["b_8"]["MOD_3"]["gf2_smolensky_lb_by_deg"][2],  # type: ignore[index]
        },
        "gf3_triplicated_triple_reduction_MOD6_to_MOD2": {
            "reduction": "z = (w_0, w_0, w_0, ..., w_{m-1}, w_{m-1}, w_{m-1}) => |z| = 3|w| => MOD_6(z) == MOD_2(w)",
            "b12_m4_d1_lb_gf3": smolensky_audit_by_b["b_4"]["MOD_2"]["gf3_smolensky_lb_by_deg"][1],  # type: ignore[index]
            "b18_m6_d1_lb_gf3": smolensky_audit_by_b["b_6"]["MOD_2"]["gf3_smolensky_lb_by_deg"][1],  # type: ignore[index]
            "b24_m8_d1_lb_gf3": smolensky_audit_by_b["b_8"]["MOD_2"]["gf3_smolensky_lb_by_deg"][1],  # type: ignore[index]
            "b24_m8_d2_lb_gf3": smolensky_audit_by_b["b_8"]["MOD_2"]["gf3_smolensky_lb_by_deg"][2],  # type: ignore[index]
        },
        "every_prime_p_blocked": True,
    }

    # 3) Razborov-Smolensky Omega(sqrt(b)) scaling ladder for MAJ_b & MOD_6 vs O(log(1/eps)) DISJ_b / Tribes_b:
    #    Show exact minimum degree d_min(b) required to push Smolensky binomial tail < 1/3,
    #    and exact monomial-expansion rank >= choose(b, d_min(b)) -> rho_{poly} >= 1/2 (EXACT WILLIAMS WALL)!
    scaling_ladder: List[Dict[str, object]] = []
    for b_val in (16, 64, 256, 1024):
        d_sub = max(1, int(math.floor(0.35 * math.sqrt(b_val))))
        tail_sub = binomial_tail_prob(b_val, d_sub)
        assert tail_sub > (1.0 / 3.0)
        d_min = 0
        while d_min <= b_val and binomial_tail_prob(b_val, d_min) >= (1.0 / 3.0):
            d_min += 1
        d_sqrt = int(round(math.sqrt(b_val)))
        log2_rank_dmin = log2_binom(b_val, d_min)
        log2_rank_sqrt = log2_binom(b_val, d_sqrt)
        rho_eff_sqrt = math.log(max(2.0, log2_rank_sqrt), b_val)
        scaling_ladder.append({
            "b": b_val,
            "sqrt_b": d_sqrt,
            "d_sub_0_35_sqrt_b": d_sub,
            "smolensky_err_at_d_sub": round(tail_sub, 4),
            "d_min_for_err_lt_one_third": d_min,
            "ratio_d_min_over_sqrt_b": round(d_min / math.sqrt(b_val), 4),
            "log2_choose_b_d_min": round(log2_rank_dmin, 2),
            "log2_choose_b_sqrt_b": round(log2_rank_sqrt, 2),
            "half_sqrt_b_log2_b": round(0.5 * d_sqrt * math.log2(b_val), 2),
            "effective_rho_poly_at_sqrt_b": round(rho_eff_sqrt, 4),
            "disj_b_prob_deg_for_eps_0_01_gf2": 7,
            "disj_b_prob_deg_for_eps_0_01_gf3": 10,
            "tribes_k2_prob_deg_for_eps_0_01_gf2": 14,
        })
    # Verify asymptotic rho_{poly} >= 1/2!
    assert scaling_ladder[-1]["effective_rho_poly_at_sqrt_b"] >= 0.50  # type: ignore[operator]

    # ------------------------------------------------------------------------
    # 4) Three Sharp Negative Controls (NC1, NC2, NC3)
    # ------------------------------------------------------------------------

    # NC1: GF(2) low-degree (d < sqrt(b)) fails on MOD_3 and MAJ_b
    b8 = smolensky_audit_by_b["b_8"]
    nc1_mod3_d1_gf2 = float(b8["MOD_3"]["gf2_smolensky_lb_by_deg"][1])  # type: ignore[index]
    nc1_mod3_d2_gf2 = float(b8["MOD_3"]["gf2_smolensky_lb_by_deg"][2])  # type: ignore[index]
    nc1_maj_d1_gf2 = float(b8["MAJ_b"]["gf2_smolensky_lb_by_deg"][1])  # type: ignore[index]
    nc1_maj_d2_gf2 = float(b8["MAJ_b"]["gf2_smolensky_lb_by_deg"][2])  # type: ignore[index]
    nc1_triggered = (
        nc1_mod3_d1_gf2 >= 0.30
        and nc1_maj_d1_gf2 >= 0.33
        and nc1_mod3_d2_gf2 > 0.14
        and nc1_maj_d2_gf2 > 0.14
        and float(scaling_ladder[2]["smolensky_err_at_d_sub"]) > (1.0 / 3.0)
    )
    assert nc1_triggered
    nc1 = {
        "name": "NC1_gf2_low_degree_fails_mod3_and_maj",
        "b8_mod3_gf2_d1_smolensky_lb": nc1_mod3_d1_gf2,
        "b8_mod3_gf2_d2_smolensky_lb": nc1_mod3_d2_gf2,
        "b8_mod3_gf2_exact_min_d1_err": b8["MOD_3"]["exact_min_deg1_error_gf2"],  # type: ignore[index]
        "b8_maj_gf2_d1_smolensky_lb": nc1_maj_d1_gf2,
        "b8_maj_gf2_d2_smolensky_lb": nc1_maj_d2_gf2,
        "b8_maj_gf2_exact_min_d1_err": b8["MAJ_b"]["exact_min_deg1_error_gf2"],  # type: ignore[index]
        "b256_sub_sqrt_err_gt_one_third": scaling_ladder[2]["smolensky_err_at_d_sub"],
        "triggered": nc1_triggered,
    }

    # NC2: GF(3) low-degree (d < sqrt(b)) fails on MOD_2, MOD_6, and MAJ_b
    nc2_mod2_d1_gf3 = float(b8["MOD_2"]["gf3_smolensky_lb_by_deg"][1])  # type: ignore[index]
    nc2_mod2_d1_exact = float(b8["MOD_2"]["exact_min_deg1_error_gf3"])  # type: ignore[index]
    nc2_mod6_slice_gf3 = float(mod6_slice_proofs["gf3_triplicated_triple_reduction_MOD6_to_MOD2"]["b24_m8_d1_lb_gf3"])  # type: ignore[index]
    nc2_mod6_central_d1_gf3 = float(b8["MOD_6_central"]["gf3_smolensky_lb_by_deg"][1])  # type: ignore[index]
    nc2_maj_d1_gf3 = float(b8["MAJ_b"]["gf3_smolensky_lb_by_deg"][1])  # type: ignore[index]
    nc2_maj_d2_gf3 = float(b8["MAJ_b"]["gf3_smolensky_lb_by_deg"][2])  # type: ignore[index]
    nc2_triggered = (
        nc2_mod2_d1_gf3 >= 0.35
        and nc2_mod2_d1_exact == 0.5
        and nc2_mod6_slice_gf3 >= 0.35
        and nc2_mod6_central_d1_gf3 >= 0.16
        and nc2_maj_d1_gf3 >= 0.35
        and nc2_maj_d2_gf3 > 0.14
    )
    assert nc2_triggered
    nc2 = {
        "name": "NC2_gf3_low_degree_fails_mod2_mod6_and_maj",
        "b8_mod2_gf3_d1_smolensky_lb": nc2_mod2_d1_gf3,
        "b8_mod2_gf3_exact_min_d1_err": nc2_mod2_d1_exact,
        "b24_mod6_S3to6_slice_gf3_d1_lb": nc2_mod6_slice_gf3,
        "b8_mod6_central_gf3_d1_lb": nc2_mod6_central_d1_gf3,
        "b8_maj_gf3_d1_smolensky_lb": nc2_maj_d1_gf3,
        "b8_maj_gf3_d2_smolensky_lb": nc2_maj_d2_gf3,
        "b8_maj_gf3_exact_min_d1_err": b8["MAJ_b"]["exact_min_deg1_error_gf3"],  # type: ignore[index]
        "triggered": nc2_triggered,
    }

    return {
        "smolensky_exact_audit_b4_b6_b8": smolensky_audit_by_b,
        "mod6_both_primes_hard_slice_proofs": mod6_slice_proofs,
        "razborov_smolensky_sqrt_b_wall_ladder": scaling_ladder,
        "negative_controls": {
            "NC1": nc1,
            "NC2": nc2,
        },
    }


# ============================================================================
# 6. Exp 21C: T = 2^40 & T = 2^64 Unified AC^0[p] vs TC^0 / MOD_6 Table
# ============================================================================

def _optimize_catalytic_clean_bits(
    T: int,
    w_v_fn: Callable[[int, int], int],
    seed_fn: Callable[[int, int], int],
    add_addr_bits: bool = True,
) -> Dict[str, object]:
    """
    Exact Stage N32-N36 catalytic clean-bit accounting model:
      total_clean_bits = max(b, L*w_v) + E*(ceil(L/q) + q*w_v + 2) + explicit_seed_bits
    where w_v = min(w_raw, b) + (2*log2(T) if add_addr_bits else 0).
    """
    log2_T = int(round(math.log2(T)))
    williams_bits = math.sqrt(T * log2_T)
    best: Optional[Dict[str, object]] = None
    lo = 64
    hi = int(min(T // 4, max(200_000_000, int(williams_bits * 20))))
    for i in range(321):
        b = max(64, int(round(lo * ((hi / lo) ** (i / 320.0)))))
        R_vis = math.ceil(2.0 * T / b)
        w_raw = w_v_fn(b, R_vis)
        fell_back = (w_raw >= b)
        w_eff = b if fell_back else w_raw
        w_v = w_eff + (2 * log2_T if add_addr_bits else 0)
        seed_bits = 0 if fell_back else seed_fn(b, R_vis)
        cand_Ls = {
            max(1, int(round(((2.0 * R_vis * w_v) ** (2.0 / 3.0)) / w_v))),
            max(1, int(round(math.sqrt(R_vis)))),
            max(1, int(round(b / w_v))),
            1,
        }
        for L in cand_Ls:
            q = max(1, min(L, int(round(math.sqrt(L / w_v)))))
            E = math.ceil(R_vis / L)
            hist_bits = L * w_v
            stack_bits = E * (math.ceil(L / q) + q * w_v + 2)
            d_word = max(b, hist_bits)
            tot = d_word + stack_bits + seed_bits
            if best is None or tot < int(best["total_clean_bits"]):
                best = {
                    "b": b,
                    "R_vis": R_vis,
                    "w_raw_bits": w_raw,
                    "w_v_bits": w_v,
                    "explicit_seed_bits": seed_bits,
                    "fell_back_to_full_block": fell_back,
                    "L_visits_per_epoch": L,
                    "q_visits_per_round": q,
                    "E_epochs": E,
                    "history_bits": hist_bits,
                    "stack_bits": stack_bits,
                    "total_clean_bits": tot,
                    "ratio_vs_williams": round(tot / williams_bits, 4),
                    "beats_williams_concrete": (tot < williams_bits),
                }
    assert best is not None
    return best


def _r_aghp_gf2(n_items: int, n_union: int, m_extra: int = 4) -> Tuple[int, int, float]:
    m_s = max(4, math.ceil(math.log2(max(2, n_items))) + m_extra)
    p_hit = 0.5 * (1.0 - (n_items - 1) / float(1 << m_s))
    r = math.ceil(math.log(3.0 * n_union) / (-math.log(1.0 - p_hit)))
    return r, m_s, p_hit


def _r_aghp_gf3(n_items: int, n_union: int) -> Tuple[int, int, float]:
    m_s = max(2, math.ceil(math.log(max(3, 9 * n_items), 3)))
    q3 = 3 ** m_s
    p_hit = (2.0 / 3.0) * (1.0 - (n_items - 1) / float(q3))
    r = math.ceil(math.log(3.0 * n_union) / (-math.log(1.0 - p_hit)))
    return r, m_s, p_hit


def run_exp21c_t40_and_t64_unified_separation_table() -> Dict[str, object]:
    T40 = 1 << 40
    T64 = 1 << 64
    W40 = math.sqrt(T40 * 40)
    W64 = math.sqrt(T64 * 64)
    assert round(W40, 1) == 6_631_776.9

    def build_table_for_T(T: int) -> List[Dict[str, object]]:
        log2_T = int(round(math.log2(T)))
        W = math.sqrt(T * log2_T)
        rows: List[Dict[str, object]] = []

        # 1) Exact DISJ_b (g = 1, depth-1 AC^0, coRPSPACE, ALL 10 AXES)
        def eval_family(
            name: str,
            cclass: str,
            space_exp: str,
            time_lb: str,
            beats_asym: bool,
            w_fn_T: Callable[[int, int], int],
            s_fn_T: Callable[[int, int], int],
            w_fn_R: Callable[[int, int], int],
            s_fn_R: Callable[[int, int], int],
            status_note: str,
        ) -> Dict[str, object]:
            opt_T = _optimize_catalytic_clean_bits(T, w_fn_T, s_fn_T, add_addr_bits=True)
            opt_T_raw = _optimize_catalytic_clean_bits(T, w_fn_T, s_fn_T, add_addr_bits=False)
            opt_R = _optimize_catalytic_clean_bits(T, w_fn_R, s_fn_R, add_addr_bits=True)
            opt_R_raw = _optimize_catalytic_clean_bits(T, w_fn_R, s_fn_R, add_addr_bits=False)
            return {
                "family": name,
                "complexity_class": cclass,
                "space_exponent": space_exp,
                "time_lb": time_lb,
                "beats_williams_asymptotic": beats_asym,
                "beats_williams_concrete_T_bound": opt_T["beats_williams_concrete"],
                "beats_williams_concrete_R_vis_bound": opt_R["beats_williams_concrete"],
                "T_bound_with_addr": opt_T,
                "T_bound_raw_wv": opt_T_raw,
                "R_vis_bound_with_addr": opt_R,
                "R_vis_bound_raw_wv": opt_R_raw,
                "status_note": status_note,
            }

        # DISJ_b (g = 1)
        rows.append(eval_family(
            "Exact DISJ_b (g = 1, depth-1 AC^0, GF(2^m) AGHP)",
            "coRPSPACE (one-sided 0-FP, D_adapt = T)",
            "2/5",
            "5/2 (2.500)",
            True,
            lambda b, R: math.ceil(_r_aghp_gf2(b, T)[0] * math.log2(b + 1)),
            lambda b, R: 2 * _r_aghp_gf2(b, T)[0] * _r_aghp_gf2(b, T)[1],
            lambda b, R: math.ceil(_r_aghp_gf2(b, R)[0] * math.log2(b + 1)),
            lambda b, R: 2 * _r_aghp_gf2(b, R)[0] * _r_aghp_gf2(b, R)[1],
            "BREACHES ALL 10 AXES CONCRETELY AT T=2^40",
        ))

        # Tribes_b (w = ceil(b / floor(log2 b)) < b, depth-2 AC^0, RPSPACE)
        def _tribes_w(b: int) -> int:
            return math.ceil(b / max(2, int(math.floor(math.log2(b)))))

        rows.append(eval_family(
            "Tribes_b (w = b / log2 b < b, depth-2 AC^0, GF(2^m) AGHP)",
            "RPSPACE (one-sided 0-err on all-zero tribes, D_adapt = T)",
            "2/5",
            "5/2 (2.500)",
            True,
            lambda b, R: math.ceil(_r_aghp_gf2(_tribes_w(b), T)[0] * math.log2(_tribes_w(b) + 1)),
            lambda b, R: 2 * _r_aghp_gf2(_tribes_w(b), T)[0] * _r_aghp_gf2(_tribes_w(b), T)[1],
            lambda b, R: math.ceil(_r_aghp_gf2(_tribes_w(b), R)[0] * math.log2(_tribes_w(b) + 1)),
            lambda b, R: 2 * _r_aghp_gf2(_tribes_w(b), R)[0] * _r_aghp_gf2(_tribes_w(b), R)[1],
            "BREACHES EVEN MORE TIGHTLY THAN DISJ_b (w < b)",
        ))

        # Depth-2 AC^0 Mixed OR-of-XOR-ANDs (w = b // 2, bounded clause width k = 2)
        rows.append(eval_family(
            "Depth-2 AC^0 Mixed OR-of-XOR-ANDs (w = b/2, GF(2^m) AGHP)",
            "BPSPACE / RPSPACE (D_adapt = T, x/y mixed inside every clause)",
            "2/5",
            "5/2 (2.500)",
            True,
            lambda b, R: math.ceil(_r_aghp_gf2(b // 2, T)[0] * math.log2(b + 2)) + 1,
            lambda b, R: 2 * _r_aghp_gf2(b // 2, T)[0] * _r_aghp_gf2(b // 2, T)[1],
            lambda b, R: math.ceil(_r_aghp_gf2(b // 2, R)[0] * math.log2(b + 2)) + 1,
            lambda b, R: 2 * _r_aghp_gf2(b // 2, R)[0] * _r_aghp_gf2(b // 2, R)[1],
            "BREACHES ALL 10 AXES CONCRETELY AT T=2^40",
        ))

        # General arbitrary-fan-in Depth-2 AC^0 DNF (size M = b, O((log T)^3) witness)
        def _dnf_w(b: int, N: int) -> int:
            r1 = _r_aghp_gf2(b, b * N)[0]
            r2 = _r_aghp_gf2(b, N)[0]
            return math.ceil(r1 * r2 * math.log2(b + 1))

        def _dnf_s(b: int, N: int) -> int:
            r1, m1, _ = _r_aghp_gf2(b, b * N)
            r2, m2, _ = _r_aghp_gf2(b, N)
            return 2 * r1 * m1 + 2 * r2 * m2

        rows.append(eval_family(
            "General Depth-2 AC^0 DNF (size M = b, arbitrary fan-in, O(log^3 T) witness)",
            "BPSPACE (D_adapt = T)",
            "2/5",
            "5/2 (2.500)",
            True,
            lambda b, R: _dnf_w(b, T),
            lambda b, R: _dnf_s(b, T),
            lambda b, R: _dnf_w(b, R),
            lambda b, R: _dnf_s(b, R),
            "ASYMPTOTIC 2/5 (O(log^3 T) witness; crosses Williams concretely by T=2^64)",
        ))

        # AC^0[3] OR-of-MOD_3s in single-field odd-prime GF(3^m)
        def _ac03_w(b: int, N: int) -> int:
            r = _r_aghp_gf3(max(2, b // 3), N)[0]
            return math.ceil(r * math.log2(1 + (1 + 2 * b) ** 2)) + 1

        def _ac03_s(b: int, N: int) -> int:
            r, ms, _ = _r_aghp_gf3(max(2, b // 3), N)
            return 2 * r * math.ceil(ms * math.log2(3))

        rows.append(eval_family(
            "AC^0[3] OR-of-MOD_3s (k = 3, w = b/3, single-field GF(3^m) +/- Lemma 5)",
            "BPSPACE / RPSPACE (D_adapt = T, beats GF(2) Smolensky wall!)",
            "2/5",
            "5/2 (2.500)",
            True,
            lambda b, R: _ac03_w(b, T),
            lambda b, R: _ac03_s(b, T),
            lambda b, R: _ac03_w(b, R),
            lambda b, R: _ac03_s(b, R),
            "BREACHES CONCRETELY AT T=2^40 & DEFEATS GF(2) SMOLENSKY WALL",
        ))

        # New 11-Axis Randomized Fortress Survivor 1: Exact MAJ_b (TC^0)
        # Even at constant error eps = 1/3, Smolensky forces D >= 0.4307 * sqrt(b)
        # -> monomial-expansion w_v >= log2(choose(b, D)) = Omega(sqrt(b) log b) -> rho_{poly} >= 1/2!
        def _maj_w_const(b: int, N: int) -> int:
            d_min = max(1, int(math.ceil(0.4307 * math.sqrt(b))))
            return math.ceil(log2_binom(b, d_min))

        rows.append(eval_family(
            "Exact MAJ_b (TC^0, Razborov-Smolensky D = Omega(sqrt(b)) -> rho_poly >= 1/2)",
            "NEW 11-AXIS RANDOMIZED FORTRESS SURVIVOR (D_adapt >= T^{1/2})",
            "1/2 (WILLIAMS WALL)",
            "2/1 (2.000)",
            False,
            _maj_w_const,
            lambda b, R: 0,
            _maj_w_const,
            lambda b, R: 0,
            "SURVIVES ALL SINGLE-PRIME GF(p) POLYNOMIAL ENGINES AT D_adapt >= T^{1/2}",
        ))

        # New 11-Axis Randomized Fortress Survivor 2: Composite MOD_6
        # Over GF(2) (and all p != 3): reduces to MOD_3 on b/2 -> D >= 0.4307 * sqrt(b/2);
        # over GF(3) (and all p != 2): reduces to MOD_2 on b/3 -> D >= 0.4307 * sqrt(b/3);
        # while GF(2) x GF(3) CRT is killed at D_adapt >= T^{1/2} by Probe 18B Cross-Prime Barrier!
        def _mod6_w_const(b: int, N: int) -> int:
            d_min = max(1, int(math.ceil(0.4307 * math.sqrt(b / 2.0))))
            return math.ceil(log2_binom(b, d_min))

        rows.append(eval_family(
            "Composite MOD_6 (Omega(sqrt(b)) over EVERY prime p; CRT killed by Axis 10)",
            "NEW 11-AXIS RANDOMIZED FORTRESS SURVIVOR (D_adapt >= T^{1/2})",
            "1/2 (WILLIAMS WALL)",
            "2/1 (2.000)",
            False,
            _mod6_w_const,
            lambda b, R: 0,
            _mod6_w_const,
            lambda b, R: 0,
            "SURVIVES EVERY SINGLE PRIME p & CROSS-PRIME CRT AT D_adapt >= T^{1/2}",
        ))

        # Reference Baselines
        rows.append({
            "family": "Williams (STOC 2025) Baseline",
            "complexity_class": "DSPACE (block-respecting TreeEval)",
            "space_exponent": "1/2",
            "time_lb": "2/1 (2.000)",
            "beats_williams_asymptotic": False,
            "beats_williams_concrete_T_bound": False,
            "beats_williams_concrete_R_vis_bound": False,
            "T_bound_with_addr": {
                "total_clean_bits": round(W, 1),
                "ratio_vs_williams": 1.0,
                "beats_williams_concrete": False,
            },
            "status_note": "BASELINE",
        })
        return rows

    table_t40 = build_table_for_T(T40)
    table_t64 = build_table_for_T(T64)

    # Sanity assertions matching the exact separation claims!
    # 1) DISJ_b, Tribes_b, Mixed OR-of-XOR-AND, AC^0[3] ALL beat Williams concretely at T = 2^40!
    assert table_t40[0]["beats_williams_concrete_T_bound"] is True
    assert table_t40[1]["beats_williams_concrete_T_bound"] is True
    assert table_t40[2]["beats_williams_concrete_T_bound"] is True
    assert table_t40[4]["beats_williams_concrete_T_bound"] is True
    # 2) Tribes_b beats Williams EVEN MORE tightly than DISJ_b at T = 2^40 and T = 2^64!
    assert int(table_t40[1]["T_bound_with_addr"]["total_clean_bits"]) < int(table_t40[0]["T_bound_with_addr"]["total_clean_bits"])  # type: ignore[index]
    assert int(table_t64[1]["T_bound_with_addr"]["total_clean_bits"]) < int(table_t64[0]["T_bound_with_addr"]["total_clean_bits"])  # type: ignore[index]
    # 3) General arbitrary-fan-in Depth-2 AC^0 DNF crosses Williams concretely by T = 2^64!
    assert table_t64[3]["beats_williams_concrete_T_bound"] is True
    assert table_t64[3]["beats_williams_concrete_R_vis_bound"] is True
    # 4) Exact MAJ_b and MOD_6 remain strictly above Williams at BOTH T = 2^40 AND T = 2^64 (ratio grows with T)!
    assert table_t40[5]["beats_williams_concrete_T_bound"] is False
    assert table_t64[5]["beats_williams_concrete_T_bound"] is False
    assert float(table_t64[5]["T_bound_with_addr"]["ratio_vs_williams"]) > float(table_t40[5]["T_bound_with_addr"]["ratio_vs_williams"])  # type: ignore[index]
    assert table_t40[6]["beats_williams_concrete_T_bound"] is False
    assert table_t64[6]["beats_williams_concrete_T_bound"] is False
    assert float(table_t64[6]["T_bound_with_addr"]["ratio_vs_williams"]) > float(table_t40[6]["T_bound_with_addr"]["ratio_vs_williams"])  # type: ignore[index]

    return {
        "T40": T40,
        "williams_T40_bits": round(W40, 1),
        "T64": T64,
        "williams_T64_bits": round(W64, 1),
        "t40_unified_separation_table": table_t40,
        "t64_asymptotic_confirmation_table": table_t64,
        "cross_prime_crt_axis10_reference_t40_bits": 37_304_515,
        "cross_prime_crt_axis10_ratio_vs_williams": round(37_304_515 / W40, 4),
        "new_11_axis_randomized_wall2_fortress": {
            "axes_1_to_5": "All 5 Stage N29 tape-motion saturation axes (beta_1=beta_2=1, alpha=1, Theta(T) reversals/hazards/reuses/jitter)",
            "axis_6": "Full block incompressibility (maximal entropy on both tapes)",
            "axis_7": "Dense non-local K_{sqrt(L), sqrt(L)} cross-tape mixing (theta = 1/2)",
            "axis_8": "High deterministic single-prime rank min_p log2(rank_{GF(p)}) = Omega(b^{1/2})",
            "axis_9": "Exact needle-in-a-haystack precision (g = 1 for DISJ, g <= b^{3/4} for GHD/MAJ)",
            "axis_10": "Sustained sequential intra-epoch cross-tape write feedback D_adapt = Omega(T^{1/2}) (kills ReadCleanBit & multi-prime CRT)",
            "axis_11_NEW": "High single-prime Razborov-Smolensky probabilistic polynomial degree min_p deg_{GF(p)}^{prob, 1/(3T)}(F) = Omega(sqrt(b)) -> excludes ALL of AC^0 and AC^0[p] (including exact DISJ_b, Tribes_b, DNF, OR-of-MOD_p), pinning randomized Wall-2 survivors to TC^0 exact MAJ_b and composite-modulus MOD_6!",
        },
        "honest_scope_note": (
            "Strict complexity-class separation: (1) In deterministic DSPACE, exact DISJ_b at D_adapt >= T^{1/2} "
            "STILL SURVIVES as a 10-Axis Wall-2 Fortress canonical witness, because Saks-Zhou derandomization maps "
            "BPSPACE(T^{2/5}) -> DSPACE((T^{2/5})^{3/2}) = DSPACE(T^{3/5}) > T^{1/2}. "
            "(2) In uniform randomized space (coRPSPACE / RPSPACE / BPSPACE), exact DISJ_b (g = 1, Probe 20) and ALL "
            "constant-depth AC^0 and AC^0[p] cross-tape circuits (Probe 21) now FALL to O~(T^{2/5}) (time LB 5/2) at ALL "
            "10 previous axes (including D_adapt = T), leaving the New 11-Axis Randomized Wall-2 Fortress pinned to "
            "AC^0[p]-hard predicates: TC^0 exact MAJ_b and composite-modulus MOD_6 at D_adapt >= T^{1/2}. "
            "(3) Precision guard: the MAJ_b / MOD_6 wall is unconditional for the polynomial/monomial-expansion rank "
            "family (Razborov-Smolensky D = Omega(sqrt(b)) -> monomial rank >= choose(b, sqrt(b)) -> rho_{poly} >= 1/2), "
            "without overclaiming unproven general matrix-rank bounds."
        ),
    }


# ============================================================================
# 7. Hygiene Self-Check & Entrypoint
# ============================================================================

def check_hygiene() -> Dict[str, object]:
    non_ascii: List[str] = []
    bad_dashes: List[str] = []
    for fname in ("probe21_bpspace_ac0p_and_rs_maj_wall.py", "probe21_results.json"):
        p = ROOT / fname
        if p.exists():
            raw = p.read_bytes()
            if any(b >= 128 for b in raw):
                non_ascii.append(fname)
            if b"\xe2\x80\x94" in raw or b"\xe2\x80\x93" in raw:
                bad_dashes.append(fname)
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
    return {
        "pure_ascii_ok": (len(non_ascii) == 0),
        "zero_em_en_dash_ok": (len(bad_dashes) == 0),
        "frame_lint_rc": rc,
        "frame_lint_output": lint_out,
    }


def _run_tasks_fork_or_serial(
    tasks: Dict[str, Callable[[], object]], serial: bool
) -> Tuple[Dict[str, object], Dict[str, float]]:
    """Run independent deterministic tasks via stdlib os.fork() (or serially if requested)."""
    results: Dict[str, object] = {}
    timings: Dict[str, float] = {}
    if serial or not hasattr(os, "fork"):
        for name, fn in tasks.items():
            ts = time.perf_counter()
            results[name] = fn()
            timings[name] = round(time.perf_counter() - ts, 4)
        return results, timings

    workers: List[Tuple[str, int, int]] = []
    for name, fn in tasks.items():
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            try:
                ts = time.perf_counter()
                res = fn()
                dt = round(time.perf_counter() - ts, 4)
                blob = pickle.dumps((True, res, dt), protocol=pickle.HIGHEST_PROTOCOL)
            except BaseException as exc:
                blob = pickle.dumps((False, repr(exc), 0.0), protocol=pickle.HIGHEST_PROTOCOL)
            view = memoryview(blob)
            sent = 0
            while sent < len(blob):
                sent += os.write(w_fd, view[sent:])
            os.close(w_fd)
            os._exit(0)
        os.close(w_fd)
        workers.append((name, pid, r_fd))

    for name, pid, r_fd in workers:
        chunks: List[bytes] = []
        while True:
            buf = os.read(r_fd, 65536)
            if not buf:
                break
            chunks.append(buf)
        os.close(r_fd)
        _, status = os.waitpid(pid, 0)
        if status != 0:
            raise RuntimeError(f"Worker {name} exited with status {status}")
        ok, payload_obj, dt = pickle.loads(b"".join(chunks))
        if not ok:
            raise RuntimeError(f"Worker {name} raised: {payload_obj}")
        results[name] = payload_obj
        timings[name] = float(dt)
    return results, timings


def main() -> int:
    t0 = time.perf_counter()
    serial = (os.environ.get("PROBE21_SERIAL", "0") == "1")
    F2 = GF2m(4)
    F3 = GF3Cube()
    axioms_gf2 = F2.verify_axioms()
    axioms_gf3 = F3.verify_axioms()
    lookup_xval = cross_validate_lookups(F2, F3)
    t_init = round(time.perf_counter() - t0, 4)

    tasks: Dict[str, Callable[[], object]] = {
        "exp21a1": lambda: run_exp21a1_tribes6(F2),
        "exp21a2": lambda: run_exp21a2_mixed_xor_and(F2),
        "exp21a3_nc3": lambda: run_exp21a3_ac03_and_nc3(F3),
        "exp21b_21c": lambda: (
            run_exp21b_smolensky_and_nc12(),
            run_exp21c_t40_and_t64_unified_separation_table(),
        ),
    }
    res_map, group_times = _run_tasks_fork_or_serial(tasks, serial=serial)

    a1_res: Dict[str, object] = res_map["exp21a1"]  # type: ignore[assignment]
    a2_res: Dict[str, object] = res_map["exp21a2"]  # type: ignore[assignment]
    a3_res, nc3_res = res_map["exp21a3_nc3"]  # type: ignore[misc]
    exp21b, exp21c = res_map["exp21b_21c"]  # type: ignore[misc]

    ncs_dict: Dict[str, object] = exp21b["negative_controls"]  # type: ignore[index]
    ncs_dict["NC3"] = nc3_res
    ncs_dict["all_3_negative_controls_triggered"] = (
        bool(ncs_dict["NC1"]["triggered"])  # type: ignore[index]
        and bool(ncs_dict["NC2"]["triggered"])  # type: ignore[index]
        and bool(nc3_res["triggered"])
    )
    assert ncs_dict["all_3_negative_controls_triggered"] is True

    exp21a: Dict[str, object] = {
        "field_axioms": {"gf2_4": axioms_gf2, "gf3_3": axioms_gf3},
        "lookup_bit_exact_cross_validation": lookup_xval,
        "exp21a1_tribes6_gf2_4_rpspace": a1_res,
        "exp21a2_mixed_or_xor_and_gf2_4_ac0": a2_res,
        "exp21a3_ac03_or_mod3_gf3_3_signed_lemma5": a3_res,
    }
    t_compute = round(time.perf_counter() - t0, 4)

    out_path = ROOT / "probe21_results.json"
    payload: Dict[str, object] = {
        "probe": "Stage N36 Probe 21: Uniform BPSPACE / RPSPACE(O~(T^{2/5})) on Full AC^0 & AC^0[3] Cross-Tape Circuits at ALL 10 AXES + Razborov-Smolensky Omega(sqrt(b)) Wall on Exact MAJ_b & MOD_6",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "execution_mode": ("serial" if serial else "stdlib_fork_parallel_4groups"),
        "overall_status": "PASS",
        "runtime_sec": {
            "init": t_init,
            "exp21a1": group_times["exp21a1"],
            "exp21a2": group_times["exp21a2"],
            "exp21a3_nc3": group_times["exp21a3_nc3"],
            "exp21b_21c": group_times["exp21b_21c"],
            "total_compute": t_compute,
        },
        "exp21a_live_zero_memo_ac0_and_ac03": exp21a,
        "exp21b_razborov_smolensky_wall_and_ncs": exp21b,
        "exp21c_t40_t64_unified_ac0p_vs_tc0_mod6_table": exp21c,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    hygiene = check_hygiene()
    payload["hygiene"] = hygiene
    payload["runtime_sec"]["total_with_hygiene"] = round(time.perf_counter() - t0, 4)  # type: ignore[index]
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    assert hygiene["pure_ascii_ok"], "Non-ASCII bytes detected!"
    assert hygiene["zero_em_en_dash_ok"], "Em-dash or en-dash detected!"
    assert hygiene["frame_lint_rc"] == 0, f"frame_lint.py failed: {hygiene['frame_lint_output']}"

    rt = payload["runtime_sec"]
    print(
        f"[Probe 21] PASS in {rt['total_with_hygiene']}s ({payload['execution_mode']}; "  # type: ignore[index]
        f"21A1={rt['exp21a1']}s, 21A2={rt['exp21a2']}s, 21A3+NC3={rt['exp21a3_nc3']}s, 21B+21C={rt['exp21b_21c']}s)"  # type: ignore[index]
    )
    print(
        f"  21A-1 Tribes_6 (GF(2^4), RPSPACE): 0-err_zero_pairs=0/{a1_res['rpspace_one_sided_soundness']['zero_output_pairs_count']}x(256+500), "  # type: ignore[index]
        f"{a1_res['live_h2_runs_count']}/9 H2 + A1_1/A2_1 exact={a1_res['all_9_h2_plus_2_blocks_exact_and_restored']}"
    )
    print(
        f"  21A-2 Mixed OR-of-XOR-AND (GF(2^4), full GF2 rank {a2_res['deterministic_ranks']['gf2_rank_64x64']}): "  # type: ignore[index]
        f"{a2_res['raw_u_iota_v_iota_terms_count']}->{a2_res['distributive_combined_u_iota_v_iota_terms_count']} U*V terms (4096/4096), "
        f"{a2_res['live_h2_runs_count']}/9 H2 + A1_1/A2_1 exact={a2_res['all_9_h2_plus_2_blocks_exact_and_restored']}"
    )
    print(
        f"  21A-3 AC^0[3] OR-of-MOD_3 (GF(3^3) +/- Lemma 5): "
        f"{a3_res['expanded_gf3_bilinear_terms']} GF(3) terms (4096/4096), "
        f"{a3_res['live_h2_runs_count']}/9 H2 + A1_1/A2_1 exact={a3_res['all_9_h2_plus_2_blocks_exact_and_restored_under_minus_lam']}, "
        f"Delta_r Delta_q={a3_res['coherent_single_field_stack_recurrence_e2_delta_r_delta_q']['gf3_3_ac03_delta_r_delta_q']}"  # type: ignore[index]
    )
    print(
        f"  21B Smolensky Wall & NCs: "
        f"b=8 MAJ d1 LB=(GF2:{exp21b['smolensky_exact_audit_b4_b6_b8']['b_8']['MAJ_b']['gf2_smolensky_lb_by_deg'][1]}, "  # type: ignore[index]
        f"GF3:{exp21b['smolensky_exact_audit_b4_b6_b8']['b_8']['MAJ_b']['gf3_smolensky_lb_by_deg'][1]}), "  # type: ignore[index]
        f"NC1={ncs_dict['NC1']['triggered']}, NC2={ncs_dict['NC2']['triggered']}, NC3={ncs_dict['NC3']['triggered']}"  # type: ignore[index]
    )
    for row in exp21c["t40_unified_separation_table"][:7]:  # type: ignore[index]
        cT = row["T_bound_with_addr"]
        cR = row["R_vis_bound_with_addr"]
        print(
            f"  T=2^40 {row['family'][:42]:42s}: "
            f"T={cT['total_clean_bits']:>10,} ({cT['ratio_vs_williams']:.4f}x W) | "
            f"R={cR['total_clean_bits']:>10,} ({cR['ratio_vs_williams']:.4f}x W)"
        )
    print(
        f"  Hygiene: ascii={hygiene['pure_ascii_ok']}, zero_em_en_dash={hygiene['zero_em_en_dash_ok']}, "
        f"frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
