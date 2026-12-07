#!/usr/bin/env python3
"""
probe17_odd_prime_gfp_and_crt_lemma5.py

Stage N32 Exploration Probe 17: Odd-Prime GF(p^m) (char 3, +/- Uncomputation)
and Multi-Prime CRT GF(2^4) x GF(3^3) Deterministic Additive Lemma 5 --
Double-Sided Exponential Separation From Probe 15 (GF(2)) in Unconditional
DSPACE(O~(T^{2/5}))!

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Exact odd-prime finite field GF(3^3) (order = 27, irreducible x^3 + 2x + 1
    over GF(3)) with full add/sub/neg/mul/inv tables, Lemma 3 homogeneous basis
    B_u(z) = prod_{ell=0..d-1} (z_ell if u_ell == 1 else z_* - z_ell), Lemma 4
    Lagrange top-coefficient extraction weights omega_D(s) for D < 27, and a
    ZERO-MEMOIZATION shared 3-register dirty-pool Lemma 5 evaluator with
    explicit +lam / -lam uncomputation (mandatory in odd characteristic!).
  - Exact characteristic-2 finite field GF(2^4) (order = 16, x^4 + x + 1) and
    parallel zero-memoization Multi-Prime CRT GF(2^4) x GF(3^3) Lemma 5 engine
    evaluating F_mix(A1, A2) = (IP_4(Phi_1(A1), Phi_2(A2)) mod 2) XOR
    1[<Psi_1(A1), Psi_2(A2)> == 0 mod 3] by deterministically checking the 4
    component guesses (y_2, y_3) in {0, 1}^2 via parallel GF(2^4) (rank 5) and
    GF(3^3) (rank 11) Fermat equality indicators.
  - Exact bit-sliced Gaussian elimination over GF(2), GF(3), and GF(5) on
    2^b x 2^b truth-table matrices (b in {4, 5, 6, 7, 8}), cross-validated
    against textbook O(n^3) Gaussian elimination, plus exact RREF minimal-rank
    factorizers over GF(2) and GF(3) and exact Z/6Z Barrington-Beigel-Rudich
    (BBR) monomial audit on DISJ_b.
VERIFICATION INPUTS:
  - Exp 17A: Exhaustive GF(3^3) field-axiom, Lemma 3 partition-of-unity, and
    Lemma 4 extraction verification; live Fermat equality indicator
    1[<x, y> == r mod 3] = 1 - (<x, y> - r)^2 across all residues r in {0,1,2};
    and live E = 2 balanced nonlinear 2-tape MOD_3(<Phi_1(A1), Phi_2(A2)> == 0)
    TM executed through real zero-memoization GF(3^3) Lemma 5 (+/- uncompute)
    across all 5 firing counts c in {0, 1, 2, 3, 4} (including genuine mod-3
    additive cancellation at c = 3 and c = 4) x 3 random nonzero dirty seeds,
    plus full A1_2/A2_2 output-block verification.
  - Exp 17B: Live zero-memoization Multi-Prime CRT GF(2^4) x GF(3^3) execution
    of F_mix across all 4 (y_2, y_3) in {00, 01, 10, 11} cases x 3 random dirty
    seeds = 12/12 exact ground-truth match, unique guess detection, genuine
    mid-run SHA-256 mutation, and 100% bit-exact SHA-256 restoration of BOTH
    dirty pools.
  - Exp 17C: Exact (rank_GF2, rank_GF3, rank_GF5) table across b = 4..8 for
    IP_b, MOD_3, MOD_5, F_mix, DISJ_b, EQ_b, GT_b proving double-sided
    exponential separation on F_mix (with analytic Hadamard lower bound) plus
    honest Z/6Z BBR monomial audit on DISJ_b confirming rho_{Z/6Z} -> 1/2
    (exact Williams T^{1/2} barrier).
  - Exp 17D: Sharp negative controls (NC1 wrong-sign char-2 +lam uncomputation
    in GF(3^3) corrupting both output and dirty-pool SHA-256; NC2 truncating
    GF(3) symmetric bilinear rank from 11 to 10 corrupting MOD_3 Lemma 5;
    NC3 truncated GF(2)-only and GF(3)-only rank approximations failing on
    F_mix while CRT GF(2^4) x GF(3^3) gets 100%) and T = 2^40 parameter table.
"""

from __future__ import annotations

import hashlib
import json
import math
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


def pool_sha256(pool: Sequence[Sequence[int]]) -> str:
    raw = bytes(x & 0xFF for reg in pool for x in reg)
    return hashlib.sha256(raw).hexdigest()


def int_to_aug_vec(val: int, d: int) -> List[int]:
    """Augmented Boolean vector v_hat = (v_0, ..., v_{d-1}, 1)."""
    return [((val >> ell) & 1) for ell in range(d)] + [1]


def bit_width_for_count(n: int) -> int:
    if n <= 1:
        return 0
    return (n - 1).bit_length()


def popcount_ip(x: int, y: int) -> int:
    return (x & y).bit_count()


def ip_mod2(x: int, y: int) -> int:
    return (x & y).bit_count() & 1


def mod3_eq0(x: int, y: int) -> int:
    return 1 if ((x & y).bit_count() % 3 == 0) else 0


def mod5_eq0(x: int, y: int) -> int:
    return 1 if ((x & y).bit_count() % 5 == 0) else 0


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


# ============================================================================
# 1. Exact Finite Fields: GF(3^3) (char 3) and GF(2^4) (char 2)
# ============================================================================

class GF3Cube:
    """
    Exact odd-prime finite field GF(3^3) (order = 27) modulo the irreducible
    polynomial p(x) = x^3 + 2x + 1 over GF(3).
    Element encoding: a = c0 + 3*c1 + 9*c2 <-> c0 + c1*x + c2*x^2.
    Prime subfield GF(3) = {0, 1, 2} embeds directly as integers 0, 1, 2.
    """

    def __init__(self) -> None:
        self.p = 3
        self.m = 3
        self.order = 27
        self.bits_per_elem = 5  # ceil(log2(27)) = 5
        self.poly_str = "x^3 + 2x + 1 over GF(3)"

        # Decode base-3 digits once
        digits = [(a % 3, (a // 3) % 3, (a // 9) % 3) for a in range(27)]
        self.add_tbl: List[List[int]] = [[0] * 27 for _ in range(27)]
        self.sub_tbl: List[List[int]] = [[0] * 27 for _ in range(27)]
        self.neg_tbl: List[int] = [0] * 27
        self.mul_tbl: List[List[int]] = [[0] * 27 for _ in range(27)]

        for a in range(27):
            a0, a1, a2 = digits[a]
            self.neg_tbl[a] = ((-a0) % 3) + 3 * ((-a1) % 3) + 9 * ((-a2) % 3)
            for b in range(27):
                b0, b1, b2 = digits[b]
                self.add_tbl[a][b] = ((a0 + b0) % 3) + 3 * ((a1 + b1) % 3) + 9 * ((a2 + b2) % 3)
                self.sub_tbl[a][b] = ((a0 - b0) % 3) + 3 * ((a1 - b1) % 3) + 9 * ((a2 - b2) % 3)
                # Raw degree <= 4 product over GF(3)
                c0 = (a0 * b0) % 3
                c1 = (a0 * b1 + a1 * b0) % 3
                c2 = (a0 * b2 + a1 * b1 + a2 * b0) % 3
                c3 = (a1 * b2 + a2 * b1) % 3
                c4 = (a2 * b2) % 3
                # Reduce modulo x^3 + 2x + 1 = 0 => x^3 = x + 2, x^4 = x^2 + 2x
                # Eliminate c4*x^4 -> c4*(x^2 + 2x)
                c2 = (c2 + c4) % 3
                c1 = (c1 + 2 * c4) % 3
                # Eliminate c3*x^3 -> c3*(x + 2)
                c1 = (c1 + c3) % 3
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

    def top_coeff_weights(self, degree: int) -> List[int]:
        """Lemma 4 weights omega_D(s) = (prod_{t != s} (s - t))^{-1} over S_D = [0..D]."""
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
        """Unrolled Lemma 3 homogeneous basis B_u(z) for d = 4 over GF(3^3)."""
        mul_tbl = self.mul_tbl
        sub_row = self.sub_tbl[z_vec[4]]
        z0_1 = z_vec[0]
        z0_0 = sub_row[z0_1]
        z1_1 = z_vec[1]
        z1_0 = sub_row[z1_1]
        z2_1 = z_vec[2]
        z2_0 = sub_row[z2_1]
        z3_1 = z_vec[3]
        z3_0 = sub_row[z3_1]

        # Layer 0..1 (4 values)
        m10 = mul_tbl[z1_0]
        m11 = mul_tbl[z1_1]
        v00 = m10[z0_0]
        v01 = m10[z0_1]
        v10 = m11[z0_0]
        v11 = m11[z0_1]

        # Layer 2 (8 values)
        m20 = mul_tbl[z2_0]
        m21 = mul_tbl[z2_1]
        w0 = m20[v00]
        w1 = m20[v01]
        w2 = m20[v10]
        w3 = m20[v11]
        w4 = m21[v00]
        w5 = m21[v01]
        w6 = m21[v10]
        w7 = m21[v11]

        # Layer 3 (16 values)
        m30 = mul_tbl[z3_0]
        m31 = mul_tbl[z3_1]
        return [
            m30[w0], m30[w1], m30[w2], m30[w3],
            m30[w4], m30[w5], m30[w6], m30[w7],
            m31[w0], m31[w1], m31[w2], m31[w3],
            m31[w4], m31[w5], m31[w6], m31[w7],
        ]

    def basis_values(self, z_vec: Sequence[int], d: int) -> List[int]:
        """Lemma 3 Eq. (1): B_u(z) = prod_{ell=0..d-1} (z_ell if u_ell else z_* - z_ell)."""
        if d == 4:
            return self.basis_values_d4(z_vec)
        z_star = z_vec[d]
        sub_row = self.sub_tbl[z_star]
        mul_tbl = self.mul_tbl
        vals = [1]
        for ell in range(d):
            z1 = z_vec[ell]
            z0 = sub_row[z1]
            nxt: List[int] = [0] * (len(vals) * 2)
            row0 = mul_tbl[z0]
            row1 = mul_tbl[z1]
            bit = 1 << ell
            for idx, v in enumerate(vals):
                nxt[idx] = row0[v]
                nxt[idx | bit] = row1[v]
            vals = nxt
        return vals

    def verify_axioms(self) -> Dict[str, object]:
        # 1. Exhaustive field axioms on all 27 elements
        for a in range(27):
            assert self.add(a, 0) == a
            assert self.add(a, self.neg(a)) == 0
            assert self.add(self.add(a, a), a) == 0  # characteristic 3
            if a != 0:
                assert self.neg(a) != a  # strictly non-char-2!
                assert self.mul(a, self.inv(a)) == 1
                assert self.pow(a, 26) == 1  # multiplicative group order 26
            for b in range(27):
                assert self.add(a, b) == self.add(b, a)
                assert self.mul(a, b) == self.mul(b, a)
                assert self.sub(a, b) == self.add(a, self.neg(b))
        # Spot-check associativity & distributivity across 200 triples
        rng = random.Random(1703)
        for _ in range(200):
            a = rng.randrange(27)
            b = rng.randrange(27)
            c = rng.randrange(27)
            assert self.add(self.add(a, b), c) == self.add(a, self.add(b, c))
            assert self.mul(self.mul(a, b), c) == self.mul(a, self.mul(b, c))
            assert self.mul(a, self.add(b, c)) == self.add(self.mul(a, b), self.mul(a, c))

        # 2. Lemma 3 Kronecker delta on all 16 Boolean inputs + partition of unity
        for v in range(16):
            bv = self.basis_values(int_to_aug_vec(v, 4), 4)
            for u in range(16):
                assert bv[u] == (1 if u == v else 0)
        pou_checks = 0
        for _ in range(25):
            z_vec = [rng.randrange(27) for _ in range(5)]
            bvals = self.basis_values(z_vec, 4)
            bsum = 0
            for val in bvals:
                bsum = self.add(bsum, val)
            assert bsum == self.pow(z_vec[4], 4)
            pou_checks += 1

        # 3. Lemma 4 Lagrange top-coefficient extraction across D in {1, 2, 4, 8, 12, 26}
        tested_degrees = [1, 2, 4, 8, 12, 26]
        for deg in tested_degrees:
            weights = self.top_coeff_weights(deg)
            for _ in range(5):
                a_val = rng.randrange(27)
                v_val = rng.randrange(1, 27)
                acc = 0
                for s in range(deg + 1):
                    x = self.add(a_val, self.mul(s, v_val))
                    acc = self.add(acc, self.mul(weights[s], self.pow(x, deg)))
                assert acc == self.pow(v_val, deg)
                # Also verify degree < deg vanishes!
                if deg >= 2:
                    acc_low = 0
                    for s in range(deg + 1):
                        x = self.add(a_val, self.mul(s, v_val))
                        acc_low = self.add(acc_low, self.mul(weights[s], self.pow(x, deg - 1)))
                    assert acc_low == 0

        return {
            "field": "GF(3^3)",
            "characteristic": 3,
            "order": 27,
            "poly": self.poly_str,
            "exhaustive_axioms_ok": True,
            "lemma3_kronecker_16x16_ok": True,
            "lemma3_partition_of_unity_checks": pou_checks,
            "lemma4_degrees_verified": tested_degrees,
        }


class GF2m:
    """Exact characteristic-2 finite field GF(2^m) (used for GF(2^4) CRT channel)."""

    IRREDUCIBLE_POLYS: Dict[int, int] = {
        4: 0x13,  # x^4 + x + 1
        5: 0x25,  # x^5 + x^2 + 1
    }

    def __init__(self, m: int) -> None:
        if m not in self.IRREDUCIBLE_POLYS:
            raise ValueError(f"Unsupported GF(2^m) degree m={m}")
        self.p = 2
        self.m = m
        self.order = 1 << m
        self.poly = self.IRREDUCIBLE_POLYS[m]
        self.mul_tbl: List[List[int]] = [[0] * self.order for _ in range(self.order)]
        for a in range(self.order):
            for b in range(self.order):
                self.mul_tbl[a][b] = self._raw_mul(a, b)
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

    def top_coeff_weights(self, degree: int) -> List[int]:
        if degree >= self.order:
            raise ValueError(f"Degree {degree} >= |GF(2^{self.m})| = {self.order}")
        if degree not in self._omega_cache:
            weights: List[int] = []
            for s in range(degree + 1):
                denom = 1
                for t in range(degree + 1):
                    if t != s:
                        denom = self.mul_tbl[denom][s ^ t]
                weights.append(self.inv_tbl[denom])
            self._omega_cache[degree] = weights
        return self._omega_cache[degree]

    def basis_values(self, z_vec: Sequence[int], d: int) -> List[int]:
        z_star = z_vec[d]
        mul_tbl = self.mul_tbl
        vals = [1]
        for ell in range(d):
            z1 = z_vec[ell]
            z0 = z_star ^ z1
            nxt: List[int] = [0] * (len(vals) * 2)
            row0 = mul_tbl[z0]
            row1 = mul_tbl[z1]
            bit = 1 << ell
            for idx, v in enumerate(vals):
                nxt[idx] = row0[v]
                nxt[idx | bit] = row1[v]
            vals = nxt
        return vals

    def verify_axioms(self) -> Dict[str, object]:
        for a in range(1, self.order):
            assert self.mul(a, self.inv(a)) == 1
        rng = random.Random(1702 + self.m)
        z_vec = [rng.randrange(self.order) for _ in range(5)]
        bvals = self.basis_values(z_vec, 4)
        bsum = 0
        for v in bvals:
            bsum ^= v
        assert bsum == self.pow(z_vec[4], 4)
        weights = self.top_coeff_weights(4)
        a_val = rng.randrange(self.order)
        v_val = rng.randrange(1, self.order)
        acc = 0
        for s in range(5):
            acc ^= self.mul(weights[s], self.pow(a_val ^ self.mul(s, v_val), 4))
        assert acc == self.pow(v_val, 4)
        return {
            "field": f"GF(2^{self.m})",
            "characteristic": 2,
            "order": self.order,
            "poly_hex": hex(self.poly),
            "axioms_ok": True,
        }


# ============================================================================
# 2. Zero-Memoization Shared 3-Register Lemma 5 Evaluators (GF(3^3) & GF(2^4))
# ============================================================================

class DAGVertex:
    def __init__(self, kind: str, **kwargs: object) -> None:
        self.kind = kind
        self.data = kwargs


class GF3AdditiveLemma5Evaluator:
    """
    Exact ZERO-MEMOIZATION Family 137 Lemma 5 shared 3-register dirty-pool
    evaluator over odd-prime GF(3^3) with explicit +lam / -lam uncomputation!
    Setting wrong_char2_uncompute=True deliberately replaces -s uncomputation
    with char-2 +s uncomputation for sharp negative control NC1.
    """

    def __init__(
        self,
        field: GF3Cube,
        d: int,
        vertices: Dict[str, DAGVertex],
        initial_pool: List[List[int]],
        wrong_char2_uncompute: bool = False,
    ) -> None:
        assert len(initial_pool) == 3
        for reg in initial_pool:
            assert len(reg) == d + 1
        self.F = field
        self.d = d
        self.vertices = vertices
        self.wrong_char2_uncompute = wrong_char2_uncompute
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

    def _uncompute_sign(self, s: int) -> int:
        if self.wrong_char2_uncompute:
            return s
        return self.F.neg_tbl[s]

    def _get_nz_terms(
        self, vtx: DAGVertex
    ) -> List[Tuple[int, Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]]:
        cached = vtx.data.get("_ones_terms")
        if cached is not None:
            return cached  # type: ignore[return-value]
        raw_terms: List[Tuple[int, Optional[List[int]], Optional[List[int]]]] = vtx.data["terms"]  # type: ignore[assignment]
        out: List[Tuple[int, Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]] = []
        for coeff_r, p1_tbl, p2_tbl in raw_terms:
            if p1_tbl is None:
                p1_ones: Optional[Tuple[int, ...]] = None
            else:
                assert all(tv in (0, 1) for tv in p1_tbl)
                p1_ones = tuple(u for u, tv in enumerate(p1_tbl) if tv)
            if p2_tbl is None:
                p2_ones: Optional[Tuple[int, ...]] = None
            else:
                assert all(tv in (0, 1) for tv in p2_tbl)
                p2_ones = tuple(u for u, tv in enumerate(p2_tbl) if tv)
            out.append((coeff_r, p1_ones, p2_ones))
        vtx.data["_ones_terms"] = out
        return out

    def _record_mutation(self) -> None:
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

    def _eval_lookup1_scalar(self, ones_u: Sequence[int], z_vec: Sequence[int]) -> int:
        """Evaluate homogeneous polynomial sum_{u in ones_u} B_u(z) in GF(3^3)."""
        bvals = self.F.basis_values(z_vec, self.d)
        add_tbl = self.F.add_tbl
        acc = 0
        for u in ones_u:
            acc = add_tbl[acc][bvals[u]]
        return acc

    def _eval_lookup1_vec(self, truth_words: Sequence[int], z_vec: Sequence[int]) -> List[int]:
        d = self.d
        bvals = self.F.basis_values(z_vec, d)
        add_tbl = self.F.add_tbl
        out = [0] * (d + 1)
        for u, bu in enumerate(bvals):
            if bu == 0:
                continue
            w = truth_words[u]
            for ell in range(d):
                if (w >> ell) & 1:
                    out[ell] = add_tbl[out[ell]][bu]
            out[d] = add_tbl[out[d]][bu]
        return out

    def _precompute_lookup2_left(
        self, truth_2d: Sequence[Sequence[int]], z1: Sequence[int]
    ) -> List[List[int]]:
        """
        Factor out the z1 sum inside ordinary(deps=[q1, q2]):
          M[ell][v] = sum_u B_u(z1) * ((truth_2d[u][v] >> ell) & 1),  M[d][v] = sum_u B_u(z1).
        Algebraically identical to double sum over (u, v) with zero cross-call memoization.
        """
        d = self.d
        n = 1 << d
        b1 = self.F.basis_values(z1, d)
        add_tbl = self.F.add_tbl
        M: List[List[int]] = [[0] * n for _ in range(d + 1)]
        b1_sum = 0
        for u, b1u in enumerate(b1):
            if b1u == 0:
                continue
            b1_sum = add_tbl[b1_sum][b1u]
            row = truth_2d[u]
            for v in range(n):
                w = row[v]
                if w:
                    if w & 1:
                        M[0][v] = add_tbl[M[0][v]][b1u]
                    if w & 2:
                        M[1][v] = add_tbl[M[1][v]][b1u]
                    if w & 4:
                        M[2][v] = add_tbl[M[2][v]][b1u]
                    if w & 8:
                        M[3][v] = add_tbl[M[3][v]][b1u]
                    for ell in range(4, d):
                        if (w >> ell) & 1:
                            M[ell][v] = add_tbl[M[ell][v]][b1u]
        M[d] = [b1_sum] * n
        return M

    def _eval_lookup2_right(self, M: Sequence[Sequence[int]], z2: Sequence[int]) -> List[int]:
        d = self.d
        b2 = self.F.basis_values(z2, d)
        add_tbl = self.F.add_tbl
        mul_tbl = self.F.mul_tbl
        out = [0] * (d + 1)
        for v, b2v in enumerate(b2):
            if b2v == 0:
                continue
            m2 = mul_tbl[b2v]
            for ell in range(d + 1):
                mv = M[ell][v]
                if mv:
                    out[ell] = add_tbl[out[ell]][m2[mv]]
        return out

    def _eval_bilinear_scalar(
        self,
        a1_dep: str,
        a2_dep: str,
        terms: Sequence[Tuple[int, Optional[Tuple[int, ...]], Optional[Tuple[int, ...]]]],
        qA: int,
        rank_limit: int,
        frame_bits: int,
    ) -> int:
        """
        Evaluate sum_{r=0..rank_limit-1} coeff_r * P1_r(A1) * P2_r(A2) in GF(3^3)
        using Lemma 4 extraction and +/- uncomputation on dirty register qA.
        """
        F = self.F
        d = self.d
        w_d = F.top_coeff_weights(d)
        add_tbl = F.add_tbl
        mul_tbl = F.mul_tbl
        acc = 0
        for r in range(rank_limit):
            coeff_r, p1_nz, p2_nz = terms[r]
            if coeff_r == 0:
                continue
            if p1_nz is None:
                b1 = 1
            else:
                b1 = 0
                for sp in range(d + 1):
                    self.add(a1_dep, sp, qA, pushed_bits=frame_bits)
                    c1 = self._eval_lookup1_scalar(p1_nz, self.pool[qA])
                    self.add(a1_dep, self._uncompute_sign(sp), qA, pushed_bits=frame_bits)
                    b1 = add_tbl[b1][mul_tbl[w_d[sp]][c1]]
            if p2_nz is None:
                b2 = 1
            else:
                b2 = 0
                for sp in range(d + 1):
                    self.add(a2_dep, sp, qA, pushed_bits=frame_bits)
                    c2 = self._eval_lookup1_scalar(p2_nz, self.pool[qA])
                    self.add(a2_dep, self._uncompute_sign(sp), qA, pushed_bits=frame_bits)
                    b2 = add_tbl[b2][mul_tbl[w_d[sp]][c2]]
            if not self.wrong_char2_uncompute:
                assert b1 in (0, 1, 2) and b2 in (0, 1, 2), f"Non-GF(3) extract: {b1}, {b2}"
            acc = add_tbl[acc][mul_tbl[coeff_r][mul_tbl[b1][b2]]]
        return acc

    def add(self, vid: str, lam: int, target: int, pushed_bits: int = 0) -> None:
        """Execute Add(vid, lam, target): pool[target] += lam * v_hat(vid) in GF(3^3)."""
        self.total_add_calls += 1
        self._cur_depth += 1
        self._cur_stack_bits += pushed_bits
        if self._cur_depth > self.max_depth:
            self.max_depth = self._cur_depth
        if self._cur_stack_bits > self.max_clean_stack_bits:
            self.max_clean_stack_bits = self._cur_stack_bits

        if lam != 0:
            vtx = self.vertices[vid]
            kind = vtx.kind
            F = self.F
            d = self.d
            add_tbl = F.add_tbl
            mul_tbl = F.mul_tbl
            elem_bits = F.bits_per_elem

            if kind == "base":
                val = int(vtx.data["value"])
                tgt = self.pool[target]
                for ell in range(d):
                    if (val >> ell) & 1:
                        tgt[ell] = add_tbl[tgt[ell]][lam]
                tgt[d] = add_tbl[tgt[d]][lam]
                self._record_mutation()

            elif kind == "ordinary":
                deps: List[str] = vtx.data["deps"]  # type: ignore[assignment]
                truth_2d: List[List[int]] = vtx.data["truth_2d"]  # type: ignore[assignment]
                assert len(deps) == 2
                others = [idx for idx in range(3) if idx != target]
                q1, q2 = others[0], others[1]
                w_d = F.top_coeff_weights(d)
                tgt = self.pool[target]
                s_bits = bit_width_for_count(d + 1)
                frame_outer = s_bits + elem_bits
                frame_inner = 2 * s_bits + elem_bits
                self._record_stack(frame_inner)
                for s1 in range(d + 1):
                    self.add(deps[0], s1, q1, pushed_bits=frame_outer)
                    c1 = mul_tbl[lam][w_d[s1]]
                    M_left = self._precompute_lookup2_left(truth_2d, self.pool[q1])
                    for s2 in range(d + 1):
                        self.add(deps[1], s2, q2, pushed_bits=frame_inner)
                        c12 = mul_tbl[c1][w_d[s2]]
                        fval = self._eval_lookup2_right(M_left, self.pool[q2])
                        for ell in range(d + 1):
                            tgt[ell] = add_tbl[tgt[ell]][mul_tbl[c12][fval[ell]]]
                        self.add(deps[1], self._uncompute_sign(s2), q2, pushed_bits=frame_inner)
                    self.add(deps[0], self._uncompute_sign(s1), q1, pushed_bits=frame_outer)

            elif kind == "rank_gf3_indicator":
                # Evaluates a scalar Boolean indicator G(A1, A2) in {0, 1} subset GF(3)
                # given as a rank-R bilinear sum over GF(3), placing G into bit 0 of
                # target and 1 into augmented coordinate d: pool[target] += lam * (G, 0, ..., 0, 1).
                a1_dep = str(vtx.data["A1"])
                a2_dep = str(vtx.data["A2"])
                terms_nz = self._get_nz_terms(vtx)
                rank_limit = int(vtx.data.get("rank_limit", len(terms_nz)))
                others = [idx for idx in range(3) if idx != target]
                qA = others[0]
                tgt = self.pool[target]
                r_bits = bit_width_for_count(len(terms_nz))
                s_bits = bit_width_for_count(d + 1)
                frame_bits = r_bits + s_bits + elem_bits + 4
                self._record_stack(frame_bits)

                g_val = self._eval_bilinear_scalar(a1_dep, a2_dep, terms_nz, qA, rank_limit, frame_bits)
                if not self.wrong_char2_uncompute:
                    assert g_val in (0, 1), f"Non-Boolean indicator value: {g_val}"
                tgt[0] = add_tbl[tgt[0]][mul_tbl[lam][g_val]]
                tgt[d] = add_tbl[tgt[d]][lam]
                self._record_mutation()

            elif kind == "rank_gf3_history":
                # Evaluates Boolean coupling bit s_bit = G(A1, A2) in {0, 1} via
                # GF(3) rank-R bilinear loop, then H' = Psi_H[s_bit][H] via Lemma 4!
                h_dep = str(vtx.data["H"])
                a1_dep = str(vtx.data["A1"])
                a2_dep = str(vtx.data["A2"])
                terms_nz = self._get_nz_terms(vtx)
                psi_h: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
                rank_limit = int(vtx.data.get("rank_limit", len(terms_nz)))
                apply_fermat_sq = bool(vtx.data.get("apply_fermat_sq", False))

                others = [idx for idx in range(3) if idx != target]
                qH, qA = others[0], others[1]
                w_d = F.top_coeff_weights(d)
                tgt = self.pool[target]
                r_bits = bit_width_for_count(len(terms_nz))
                s_bits = bit_width_for_count(d + 1)
                frame_rank = r_bits + s_bits + elem_bits + 4
                frame_h = s_bits + 1 + elem_bits
                self._record_stack(max(frame_rank, frame_h))

                raw_val = self._eval_bilinear_scalar(a1_dep, a2_dep, terms_nz, qA, rank_limit, frame_rank)
                if apply_fermat_sq:
                    # Fermat indicator 1 - F^2 in GF(3^3) directly on rank-b F!
                    s_bit = F.sub_tbl[1][mul_tbl[raw_val][raw_val]]
                else:
                    s_bit = raw_val
                if not self.wrong_char2_uncompute:
                    assert s_bit in (0, 1), f"Non-Boolean MOD_3 history bit: {s_bit}"
                # If wrong_char2_uncompute produces an out-of-range GF(3^3) element,
                # route into corrupted table / raw field scaling so the failure is unmistakable!
                if s_bit in (0, 1):
                    psi_table = psi_h[s_bit]
                    for s in range(d + 1):
                        self.add(h_dep, s, qH, pushed_bits=frame_h)
                        self._record_mutation()
                        g_vec = self._eval_lookup1_vec(psi_table, self.pool[qH])
                        coeff = mul_tbl[lam][w_d[s]]
                        for z in range(d + 1):
                            tgt[z] = add_tbl[tgt[z]][mul_tbl[coeff][g_vec[z]]]
                        self.add(h_dep, self._uncompute_sign(s), qH, pushed_bits=frame_h)
                else:
                    # Linear interpolation (1 - s_bit) * Psi_H[0](H) + s_bit * Psi_H[1](H)
                    # directly in GF(3^3) (agrees with Psi_H[s_bit] for s_bit in {0, 1},
                    # and cleanly exposes non-Boolean corruption when wrong_char2_uncompute=True!)
                    c0_sel = F.sub_tbl[1][s_bit]
                    c1_sel = s_bit
                    for s in range(d + 1):
                        self.add(h_dep, s, qH, pushed_bits=frame_h)
                        self._record_mutation()
                        g0 = self._eval_lookup1_vec(psi_h[0], self.pool[qH])
                        g1 = self._eval_lookup1_vec(psi_h[1], self.pool[qH])
                        coeff = mul_tbl[lam][w_d[s]]
                        for z in range(d + 1):
                            comb = add_tbl[mul_tbl[c0_sel][g0[z]]][mul_tbl[c1_sel][g1[z]]]
                            tgt[z] = add_tbl[tgt[z]][mul_tbl[coeff][comb]]
                        self.add(h_dep, self._uncompute_sign(s), qH, pushed_bits=frame_h)

            else:
                raise ValueError(f"Unknown GF(3^3) vertex kind: {kind}")

        self._cur_depth -= 1
        self._cur_stack_bits -= pushed_bits


class GF2AdditiveLemma5Evaluator:
    """Zero-memoization GF(2^4) shared 3-register Lemma 5 evaluator (CRT channel 1)."""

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
        self.init_pool: List[List[int]] = [list(r) for r in initial_pool]
        self.pool: List[List[int]] = [list(r) for r in initial_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.mid_pool_mutations = 0
        self.max_depth = 0
        self.max_clean_stack_bits = 0
        self._cur_depth = 0
        self._cur_stack_bits = 0

    def _record_mutation(self) -> None:
        if self.first_mid_hash is None:
            if self.pool != self.init_pool:
                self.mid_pool_mutations += 1
                self.first_mid_hash = pool_sha256(self.pool)
        else:
            self.mid_pool_mutations += 1

    def _eval_lookup1_scalar(self, truth_bits: Sequence[int], z_vec: Sequence[int]) -> int:
        bvals = self.F.basis_values(z_vec, self.d)
        acc = 0
        for u, bu in enumerate(bvals):
            if truth_bits[u]:
                acc ^= bu
        return acc

    def _precompute_lookup2_left(
        self, truth_2d: Sequence[Sequence[int]], z1: Sequence[int]
    ) -> List[List[int]]:
        d = self.d
        n = 1 << d
        b1 = self.F.basis_values(z1, d)
        M: List[List[int]] = [[0] * n for _ in range(d + 1)]
        b1_sum = 0
        for u, b1u in enumerate(b1):
            if b1u == 0:
                continue
            b1_sum ^= b1u
            row = truth_2d[u]
            for v in range(n):
                w = row[v]
                if w:
                    if w & 1:
                        M[0][v] ^= b1u
                    if w & 2:
                        M[1][v] ^= b1u
                    if w & 4:
                        M[2][v] ^= b1u
                    if w & 8:
                        M[3][v] ^= b1u
                    for ell in range(4, d):
                        if (w >> ell) & 1:
                            M[ell][v] ^= b1u
        M[d] = [b1_sum] * n
        return M

    def _eval_lookup2_right(self, M: Sequence[Sequence[int]], z2: Sequence[int]) -> List[int]:
        d = self.d
        b2 = self.F.basis_values(z2, d)
        mul_tbl = self.F.mul_tbl
        out = [0] * (d + 1)
        for v, b2v in enumerate(b2):
            if b2v == 0:
                continue
            m2 = mul_tbl[b2v]
            for ell in range(d + 1):
                mv = M[ell][v]
                if mv:
                    out[ell] ^= m2[mv]
        return out

    def add(self, vid: str, lam: int, target: int, pushed_bits: int = 0) -> None:
        self.total_add_calls += 1
        self._cur_depth += 1
        self._cur_stack_bits += pushed_bits
        if self._cur_depth > self.max_depth:
            self.max_depth = self._cur_depth
        if self._cur_stack_bits > self.max_clean_stack_bits:
            self.max_clean_stack_bits = self._cur_stack_bits

        if lam != 0:
            vtx = self.vertices[vid]
            kind = vtx.kind
            F = self.F
            d = self.d
            mul_tbl = F.mul_tbl

            if kind == "base":
                val = int(vtx.data["value"])
                tgt = self.pool[target]
                for ell in range(d):
                    if (val >> ell) & 1:
                        tgt[ell] ^= lam
                tgt[d] ^= lam
                self._record_mutation()

            elif kind == "ordinary":
                deps: List[str] = vtx.data["deps"]  # type: ignore[assignment]
                truth_2d: List[List[int]] = vtx.data["truth_2d"]  # type: ignore[assignment]
                others = [idx for idx in range(3) if idx != target]
                q1, q2 = others[0], others[1]
                w_d = F.top_coeff_weights(d)
                tgt = self.pool[target]
                s_bits = bit_width_for_count(d + 1)
                frame_outer = s_bits + F.m
                frame_inner = 2 * s_bits + F.m
                for s1 in range(d + 1):
                    self.add(deps[0], s1, q1, pushed_bits=frame_outer)
                    c1 = mul_tbl[lam][w_d[s1]]
                    M_left = self._precompute_lookup2_left(truth_2d, self.pool[q1])
                    for s2 in range(d + 1):
                        self.add(deps[1], s2, q2, pushed_bits=frame_inner)
                        c12 = mul_tbl[c1][w_d[s2]]
                        fval = self._eval_lookup2_right(M_left, self.pool[q2])
                        for ell in range(d + 1):
                            tgt[ell] ^= mul_tbl[c12][fval[ell]]
                        self.add(deps[1], s2, q2, pushed_bits=frame_inner)
                    self.add(deps[0], s1, q1, pushed_bits=frame_outer)

            elif kind == "rank_gf2_indicator":
                a1_dep = str(vtx.data["A1"])
                a2_dep = str(vtx.data["A2"])
                terms: List[Tuple[Optional[List[int]], Optional[List[int]]]] = vtx.data["terms"]  # type: ignore[assignment]
                rank_limit = int(vtx.data.get("rank_limit", len(terms)))
                others = [idx for idx in range(3) if idx != target]
                qA = others[0]
                w_d = F.top_coeff_weights(d)
                tgt = self.pool[target]
                frame_bits = bit_width_for_count(len(terms)) + bit_width_for_count(d + 1) + F.m + 2

                acc = 0
                for r in range(rank_limit):
                    p1_tbl, p2_tbl = terms[r]
                    if p1_tbl is None:
                        b1 = 1
                    else:
                        b1 = 0
                        for sp in range(d + 1):
                            self.add(a1_dep, sp, qA, pushed_bits=frame_bits)
                            c1 = self._eval_lookup1_scalar(p1_tbl, self.pool[qA])
                            self.add(a1_dep, sp, qA, pushed_bits=frame_bits)
                            b1 ^= mul_tbl[w_d[sp]][c1]
                    if p2_tbl is None:
                        b2 = 1
                    else:
                        b2 = 0
                        for sp in range(d + 1):
                            self.add(a2_dep, sp, qA, pushed_bits=frame_bits)
                            c2 = self._eval_lookup1_scalar(p2_tbl, self.pool[qA])
                            self.add(a2_dep, sp, qA, pushed_bits=frame_bits)
                            b2 ^= mul_tbl[w_d[sp]][c2]
                    assert b1 in (0, 1) and b2 in (0, 1)
                    acc ^= (b1 & b2)
                if acc:
                    tgt[0] ^= lam
                tgt[d] ^= lam
                self._record_mutation()

            else:
                raise ValueError(f"Unknown GF(2^4) vertex kind: {kind}")

        self._cur_depth -= 1
        self._cur_stack_bits -= pushed_bits


def run_gf3_dirty_pool_trial(
    field: GF3Cube,
    d: int,
    vertices: Dict[str, DAGVertex],
    root_vid: str,
    expected_word: int,
    seed: int,
    target_slot: int = 0,
    lam: int = 1,
    wrong_char2_uncompute: bool = False,
    wrong_outer_undo: bool = False,
) -> Dict[str, object]:
    """Run forward Add(root, lam, target) + reverse Add(root, -lam, target) on GF(3^3) dirty pool."""
    rng = random.Random(seed)
    init_pool = [[rng.randrange(1, field.order) for _ in range(d + 1)] for _ in range(3)]
    ev = GF3AdditiveLemma5Evaluator(
        field, d, vertices, init_pool, wrong_char2_uncompute=wrong_char2_uncompute
    )
    init_h = ev.init_hash

    ev.add(root_vid, lam, target_slot)
    after_pool = [list(r) for r in ev.pool]
    after_h = pool_sha256(after_pool)

    non_target_restored = all(
        after_pool[j] == init_pool[j] for j in range(3) if j != target_slot
    )

    # Decode via exact field subtraction delta = after - init, then divide by lam
    delta = [field.sub(after_pool[target_slot][ell], init_pool[target_slot][ell]) for ell in range(d + 1)]
    expected_aug = [field.mul(lam, bit) for bit in int_to_aug_vec(expected_word, d)]
    output_exact = (delta == expected_aug)

    inv_lam = field.inv(lam)
    decoded_elems = [field.mul(x, inv_lam) for x in delta]
    decoded_all_bool = all(x in (0, 1) for x in decoded_elems[:d])
    decoded_word: Optional[int] = 0
    if decoded_all_bool:
        w = 0
        for ell in range(d):
            if decoded_elems[ell] == 1:
                w |= (1 << ell)
        decoded_word = w
    else:
        decoded_word = None

    # Reverse uncomputation: -lam (or erroneously +lam if wrong_outer_undo=True)
    undo_lam = lam if wrong_outer_undo else field.neg(lam)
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
        "aug_bit_exact": (decoded_elems[d] == 1),
        "output_exact": output_exact,
        "total_add_calls": ev.total_add_calls,
        "max_depth": ev.max_depth,
        "max_clean_stack_bits": ev.max_clean_stack_bits,
        "max_per_level_stack_bits": ev.max_per_level_stack_bits,
    }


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
    ev = GF2AdditiveLemma5Evaluator(field, d, vertices, init_pool)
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
    decoded_word = 0
    for ell in range(d):
        if decoded_elems[ell] == 1:
            decoded_word |= (1 << ell)

    # Char 2 reverse undo: +lam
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
        "aug_bit_exact": (decoded_elems[d] == 1),
        "output_exact": output_exact,
        "total_add_calls": ev.total_add_calls,
        "max_depth": ev.max_depth,
        "max_clean_stack_bits": ev.max_clean_stack_bits,
    }


# ============================================================================
# 3. Fermat Mod-3 Bilinear Builders & Nonlinear 2-Tape MOD_3 TM
# ============================================================================

def build_fermat_mod3_eq_terms(
    phi1: Sequence[int], phi2: Sequence[int], b: int, target_res: int
) -> List[Tuple[int, Optional[List[int]], Optional[List[int]]]]:
    """
    Exact symmetric bilinear GF(3) factorization of the Fermat equality indicator:
      1[<Phi_1(a1), Phi_2(a2)> == target_res mod 3]
        = 1 - (F - target_res)^2 mod 3
        = (1 - r^2) + 2*r*F - F^2 mod 3
    where F = sum_{i=0..b-1} x_i y_i and F^2 = sum_i x_i y_i + 2 * sum_{i<j} (x_i x_j)(y_i y_j).
    Therefore:
      coeff_const = (1 - r^2) mod 3
      coeff_diag  = (2*r - 1) mod 3   (for each i in 0..b-1)
      coeff_pair  = 1                 (for each 0 <= i < j < b, since -2 == 1 mod 3)
    Exact rank <= b(b+1)/2 + 1 (at most 11 terms for b = 4; only 10 terms for r in {1, 2}!).
    """
    n = 1 << b
    r = target_res % 3
    c_const = (1 - r * r) % 3
    c_diag = (2 * r - 1) % 3
    c_pair = 1  # -2 mod 3 == 1

    terms: List[Tuple[int, Optional[List[int]], Optional[List[int]]]] = []
    if c_const != 0:
        terms.append((c_const, None, None))
    if c_diag != 0:
        for i in range(b):
            p1 = [((phi1[a] >> i) & 1) for a in range(n)]
            p2 = [((phi2[a] >> i) & 1) for a in range(n)]
            terms.append((c_diag, p1, p2))
    for i in range(b):
        for j in range(i + 1, b):
            p1 = [(((phi1[a] >> i) & 1) & ((phi1[a] >> j) & 1)) for a in range(n)]
            p2 = [(((phi2[a] >> i) & 1) & ((phi2[a] >> j) & 1)) for a in range(n)]
            terms.append((c_pair, p1, p2))
    return terms


def build_boolean_eq_of_mod3_eq0_terms(
    psi1: Sequence[int], psi2: Sequence[int], b: int, y3_guess: int
) -> List[Tuple[int, Optional[List[int]], Optional[List[int]]]]:
    """
    Exact GF(3) bilinear factorization of 1[y3_guess == G(A1, A2)] where
      G(A1, A2) = 1[<Psi_1(A1), Psi_2(A2)> == 0 mod 3] in {0, 1}.
    Since y3_guess, G in {0, 1}:
      1[y3 == G] = (1 - y3) + (2*y3 - 1) * G mod 3
    - For y3 == 1: returns G (11 terms for b=4).
    - For y3 == 0: returns 1 - G = F^2 = sum_i x_i y_i + 2 * sum_{i<j} (x_i x_j)(y_i y_j) (10 terms for b=4!).
    """
    assert y3_guess in (0, 1)
    n = 1 << b
    if y3_guess == 1:
        return build_fermat_mod3_eq_terms(psi1, psi2, b, target_res=0)
    # y3 == 0: 1 - (1 - F^2) = F^2 mod 3
    terms: List[Tuple[int, Optional[List[int]], Optional[List[int]]]] = []
    for i in range(b):
        p1 = [((psi1[a] >> i) & 1) for a in range(n)]
        p2 = [((psi2[a] >> i) & 1) for a in range(n)]
        terms.append((1, p1, p2))
    for i in range(b):
        for j in range(i + 1, b):
            p1 = [(((psi1[a] >> i) & 1) & ((psi1[a] >> j) & 1)) for a in range(n)]
            p2 = [(((psi2[a] >> i) & 1) & ((psi2[a] >> j) & 1)) for a in range(n)]
            terms.append((2, p1, p2))
    return terms


def make_aes_style_sbox_4(salt: int = 0) -> List[int]:
    """Bijective degree-3 nonlinear S-box on {0,1}^4 via GF(2^4) inversion + affine mix."""
    F = GF2m(4)
    c_const = (0x5 ^ (salt * 3 + 1)) & 0xF
    out: List[int] = []
    for x in range(16):
        xs = x ^ ((salt * 5 + 3) & 0xF)
        inv_x = 0 if xs == 0 else F.inv(xs)
        y = ((inv_x << 1) | (inv_x >> 3)) & 0xF
        y ^= ((y & 1) << 2) ^ (((y >> 1) & 1) << 3)
        out.append((y ^ c_const) & 0xF)
    assert len(set(out)) == 16
    return out


class BalancedTwoEpochMod3TM:
    """
    Genuine E = 2 balanced nonlinear 2-tape TM (b = 4 on both tapes, beta = 1,
    alpha = 1, 12-step reversible zig-zag local sub-TMs on BOTH tapes) coupled
    across tapes by MOD_3(<Phi_1^{(e)}(A1_e), Phi_2^{(e)}(A2_e)> == 0)!
    Has exponential GF(2)-rank (kills Probe 15) yet exact GF(3)-rank 11!
    """

    def __init__(self) -> None:
        self.b = 4
        self.E = 2
        self.local_steps_per_epoch = 12
        self.phi1: List[List[int]] = []
        self.phi2: List[List[int]] = []
        self.local_telemetry: List[Dict[str, object]] = []
        for e in range(self.E):
            t1 = [self._reversible_zigzag_tm(a, e, 1)[0] for a in range(16)]
            t2 = [self._reversible_zigzag_tm(a, e, 2)[0] for a in range(16)]
            assert len(set(t1)) == 16 and len(set(t2)) == 16
            self.phi1.append(t1)
            self.phi2.append(t2)
            deg1 = [anf_degree([(x >> ell) & 1 for x in t1], 4) for ell in range(4)]
            deg2 = [anf_degree([(x >> ell) & 1 for x in t2], 4) for ell in range(4)]
            self.local_telemetry.append({
                "epoch": e,
                "local_steps_each_tape": self.local_steps_per_epoch,
                "reversals_tape1": self._reversible_zigzag_tm(0, e, 1)[1]["reversals"],
                "reversals_tape2": self._reversible_zigzag_tm(0, e, 2)[1]["reversals"],
                "phi1_bijective": True,
                "phi2_bijective": True,
                "phi1_anf_degrees": deg1,
                "phi2_anf_degrees": deg2,
            })

        self.psi_h: List[List[List[int]]] = []
        self.psi1: List[List[List[int]]] = []
        self.psi2: List[List[List[int]]] = []
        for e in range(self.E):
            self.psi_h.append([
                make_aes_style_sbox_4(salt=140 + 2 * e),
                make_aes_style_sbox_4(salt=141 + 2 * e),
            ])
            s1 = make_aes_style_sbox_4(salt=160 + 2 * e)
            s2 = make_aes_style_sbox_4(salt=170 + 2 * e)
            self.psi1.append([
                [s1[(a1 ^ h ^ ((a1 & h) << 1)) & 0xF] ^ ((h >> 1) & 0xF) for a1 in range(16)]
                for h in range(16)
            ])
            self.psi2.append([
                [s2[(a2 ^ ((h << 1) | (h >> 3)) ^ (a2 & (h ^ 5))) & 0xF] ^ (h & 0xF) for a2 in range(16)]
                for h in range(16)
            ])

    def _reversible_zigzag_tm(self, block_word: int, epoch: int, tape_id: int) -> Tuple[int, Dict[str, int]]:
        c = [(block_word >> i) & 1 for i in range(4)]
        pos = 0
        direction = 1
        reversals = 0
        for t in range(self.local_steps_per_epoch):
            i0 = (pos + 1) & 3
            i1 = (pos + 2) & 3
            i2 = (pos + 3) & 3
            salt_bit = ((t + 3 * epoch + 5 * tape_id) >> 1) & 1
            nl_update = (
                (c[i0] & c[i1] & c[i2])
                ^ (c[i0] & (c[i1] ^ salt_bit))
                ^ (c[i2] & ((t + epoch) & 1))
                ^ ((t ^ tape_id) & 1)
            )
            c[pos] ^= nl_update
            nxt = pos + direction
            if nxt < 0 or nxt >= 4:
                direction = -direction
                reversals += 1
                nxt = pos + direction
            pos = nxt
        out = 0
        for i in range(4):
            if c[i]:
                out |= (1 << i)
        return out, {"steps": self.local_steps_per_epoch, "reversals": reversals}

    def run_direct(self, h0: int, a1_0: int, a2_0: int) -> Dict[str, object]:
        h, a1, a2 = h0, a1_0, a2_0
        trace: List[Dict[str, int]] = []
        for e in range(self.E):
            x = self.phi1[e][a1]
            y = self.phi2[e][a2]
            firing = popcount_ip(x, y)
            res3 = firing % 3
            s_bit = 1 if res3 == 0 else 0
            h_next = self.psi_h[e][s_bit][h]
            a1_next = self.psi1[e][h_next][a1]
            a2_next = self.psi2[e][h_next][a2]
            trace.append({
                "epoch": e,
                "h_in": h,
                "a1_in": a1,
                "a2_in": a2,
                "phi1_out": x,
                "phi2_out": y,
                "firing_terms": firing,
                "residue_mod3": res3,
                "s_bit_mod3_eq0": s_bit,
                "h_out": h_next,
                "a1_out": a1_next,
                "a2_out": a2_next,
            })
            h, a1, a2 = h_next, a1_next, a2_next
        return {
            "h0": h0,
            "a1_0": a1_0,
            "a2_0": a2_0,
            "h2": h,
            "a1_2": a1,
            "a2_2": a2,
            "epochs": trace,
        }

    def build_lemma5_dag(
        self,
        h0: int,
        a1_0: int,
        a2_0: int,
        truncate_epoch1_terms: int = 0,
        use_factored_rank4_fermat: bool = False,
    ) -> Dict[str, DAGVertex]:
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        for e in range(self.E):
            if use_factored_rank4_fermat:
                terms: List[Tuple[int, Optional[List[int]], Optional[List[int]]]] = [
                    (
                        1,
                        [((self.phi1[e][a] >> i) & 1) for a in range(16)],
                        [((self.phi2[e][a] >> i) & 1) for a in range(16)],
                    )
                    for i in range(4)
                ]
            else:
                terms = build_fermat_mod3_eq_terms(self.phi1[e], self.phi2[e], 4, target_res=0)
                assert len(terms) == 11
            r_lim = len(terms) - (truncate_epoch1_terms if e == 1 else 0)
            verts[f"H{e + 1}"] = DAGVertex(
                "rank_gf3_history",
                H=f"H{e}",
                A1=f"A1_{e}",
                A2=f"A2_{e}",
                terms=terms,
                Psi_H=self.psi_h[e],
                rank_limit=r_lim,
                apply_fermat_sq=use_factored_rank4_fermat,
            )
            verts[f"A1_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A1_{e}"], truth_2d=self.psi1[e])
            verts[f"A2_{e + 1}"] = DAGVertex("ordinary", deps=[f"H{e + 1}", f"A2_{e}"], truth_2d=self.psi2[e])
        return verts


# ============================================================================
# 4. Exact Fast Bit-Sliced Gaussian Elimination over GF(2), GF(3), GF(5)
#    + Textbook O(n^3) Cross-Validator & RREF Factorizers
# ============================================================================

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
    """Bit-sliced exact GF(3) vector addition: 0=(0,0), 1=(1,0), 2=(0,1)."""
    a_nz = a_lo | a_hi
    b_nz = b_lo | b_hi
    r_lo = (a_lo & ~b_nz) | (b_lo & ~a_nz) | (a_hi & b_hi)
    r_hi = (a_hi & ~b_nz) | (b_hi & ~a_nz) | (a_lo & b_lo)
    return r_lo, r_hi


def gf3_rank_from_binary_rows(rows: Sequence[int]) -> int:
    """
    Exact GF(3) rank of a {0, 1}-valued matrix given as integer row bitsets!
    Uses 2-bitset one-hot encoding (lo, hi) for ~50x speedup over triple loops.
    """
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
                # Normalize pivot so entry at msb is 1: if entry is 2 (hi bit set), negate (swap)
                if (hi >> msb) & 1:
                    lo, hi = hi, lo
                basis[msb] = (lo, hi)
                break
            p_lo, p_hi = piv
            if (lo >> msb) & 1:
                # Entry is 1: subtract normalized pivot (add negated pivot)
                lo, hi = _gf3_add_sliced(lo, hi, p_hi, p_lo)
            else:
                # Entry is 2: add normalized pivot (2 + 1 == 0 mod 3)
                lo, hi = _gf3_add_sliced(lo, hi, p_lo, p_hi)
    return len(basis)


def _gf5_add_sliced(
    a0: int, a1: int, a2: int, b0: int, b1: int, b2: int
) -> Tuple[int, int, int]:
    """Bit-sliced exact GF(5) vector addition in 3-bit binary (b0, b1, b2) in 0..4."""
    s0 = a0 ^ b0
    c0 = a0 & b0
    axb1 = a1 ^ b1
    s1 = axb1 ^ c0
    c1 = (a1 & b1) | (c0 & axb1)
    axb2 = a2 ^ b2
    s2 = axb2 ^ c1
    s3 = (a2 & b2) | (c1 & axb2)
    ge5 = s3 | (s2 & (s1 | s0))
    # Subtract 5 mod 8 == add 3 (011) when ge5 == 1
    r0 = s0 ^ ge5
    k0 = s0 & ge5
    s1x = s1 ^ ge5
    r1 = s1x ^ k0
    k1 = (s1 & ge5) | (k0 & s1x)
    r2 = s2 ^ k1
    return r0, r1, r2


def _gf5_scale_sliced(a0: int, a1: int, a2: int, mult: int) -> Tuple[int, int, int]:
    """Exact GF(5) scalar multiply of bit-sliced vector by mult in {1, 2, 3, 4}."""
    if mult == 1:
        return a0, a1, a2
    t2 = _gf5_add_sliced(a0, a1, a2, a0, a1, a2)
    if mult == 2:
        return t2
    if mult == 3:
        return _gf5_add_sliced(a0, a1, a2, t2[0], t2[1], t2[2])
    if mult == 4:
        return _gf5_add_sliced(t2[0], t2[1], t2[2], t2[0], t2[1], t2[2])
    raise ValueError(f"Invalid GF(5) nonzero multiplier: {mult}")


def gf5_rank_from_binary_rows(rows: Sequence[int]) -> int:
    """Exact GF(5) rank of a {0, 1}-valued matrix given as integer row bitsets."""
    # Precompute modular inverses in GF(5): inv[1]=1, inv[2]=3, inv[3]=2, inv[4]=4
    inv5 = (0, 1, 3, 2, 4)
    # Pivot cache: msb -> (piv_x1, piv_x2, piv_x3, piv_x4) so elimination needs 1 add!
    basis: Dict[int, Tuple[Tuple[int, int, int], ...]] = {}
    for r in rows:
        b0, b1, b2 = r, 0, 0
        while True:
            nz = b0 | b1 | b2
            if nz == 0:
                break
            msb = nz.bit_length() - 1
            val = ((b0 >> msb) & 1) | (((b1 >> msb) & 1) << 1) | (((b2 >> msb) & 1) << 2)
            piv = basis.get(msb)
            if piv is None:
                # Normalize pivot row so entry at msb is 1
                p1 = _gf5_scale_sliced(b0, b1, b2, inv5[val])
                p2 = _gf5_add_sliced(p1[0], p1[1], p1[2], p1[0], p1[1], p1[2])
                p3 = _gf5_add_sliced(p1[0], p1[1], p1[2], p2[0], p2[1], p2[2])
                p4 = _gf5_add_sliced(p2[0], p2[1], p2[2], p2[0], p2[1], p2[2])
                basis[msb] = (p1, p2, p3, p4)
                break
            # Want val + mult*1 == 0 mod 5 => mult = (5 - val) in {1,2,3,4}
            mult = 5 - val
            pm = piv[mult - 1]
            b0, b1, b2 = _gf5_add_sliced(b0, b1, b2, pm[0], pm[1], pm[2])
    return len(basis)


def textbook_gfp_rank(mat: Sequence[Sequence[int]], p: int) -> int:
    """Reference textbook O(n^3) Gaussian elimination over GF(p) for cross-validation."""
    A = [[x % p for x in row] for row in mat]
    n_rows = len(A)
    n_cols = len(A[0]) if n_rows else 0
    rank = 0
    for col in range(n_cols):
        piv = -1
        for r in range(rank, n_rows):
            if A[r][col] != 0:
                piv = r
                break
        if piv == -1:
            continue
        A[rank], A[piv] = A[piv], A[rank]
        inv_p = pow(A[rank][col], p - 2, p)
        row_r = A[rank]
        for c in range(col, n_cols):
            row_r[c] = (row_r[c] * inv_p) % p
        for r in range(rank + 1, n_rows):
            factor = A[r][col]
            if factor != 0:
                row_i = A[r]
                for c in range(col, n_cols):
                    row_i[c] = (row_i[c] - factor * row_r[c]) % p
        rank += 1
    return rank


def gfp_factorize_exact(
    mat: Sequence[Sequence[int]], p: int
) -> Tuple[int, List[List[int]], List[List[int]]]:
    """
    Exact minimal-rank bilinear factorization over GF(p):
      mat[x][y] = sum_{r=0..R-1} U[r][x] * V[r][y] mod p
    """
    n_rows = len(mat)
    n_cols = len(mat[0])
    pivots: List[Tuple[int, List[int], List[int]]] = []
    basis_orig_rows: List[List[int]] = []
    row_coeffs: List[List[int]] = []

    for i in range(n_rows):
        cur = [x % p for x in mat[i]]
        # coeff[k] = coefficient on basis_orig_rows[k]
        coeff: List[int] = [0] * len(basis_orig_rows)
        for piv_col, red_row, comb in pivots:
            f = cur[piv_col]
            if f != 0:
                for c in range(n_cols):
                    cur[c] = (cur[c] - f * red_row[c]) % p
                for k in range(len(comb)):
                    coeff[k] = (coeff[k] + f * comb[k]) % p
        piv_col = -1
        for c in range(n_cols):
            if cur[c] != 0:
                piv_col = c
                break
        if piv_col != -1:
            inv_v = pow(cur[piv_col], p - 2, p)
            red_norm = [(x * inv_v) % p for x in cur]
            # cur = orig_i - sum_k coeff[k] * basis[k]
            # => red_norm = inv_v * orig_i + sum_k (-inv_v * coeff[k]) * basis[k]
            new_idx = len(basis_orig_rows)
            comb_new = [((-inv_v * c) % p) for c in coeff] + [inv_v]
            pivots.append((piv_col, red_norm, comb_new))
            basis_orig_rows.append([x % p for x in mat[i]])
            rc = [0] * (new_idx + 1)
            rc[new_idx] = 1
            row_coeffs.append(rc)
        else:
            row_coeffs.append(coeff)

    rank = len(basis_orig_rows)
    U: List[List[int]] = [
        [(row_coeffs[x][r] if r < len(row_coeffs[x]) else 0) for x in range(n_rows)]
        for r in range(rank)
    ]
    V: List[List[int]] = [[basis_orig_rows[r][y] for y in range(n_cols)] for r in range(rank)]

    # Exact verification on all entries
    for x in range(n_rows):
        for y in range(n_cols):
            val = 0
            for r in range(rank):
                val += U[r][x] * V[r][y]
            assert (val % p) == (mat[x][y] % p), f"GF({p}) factorization mismatch at ({x},{y})"
    return rank, U, V


def build_binary_matrix_rows(n: int, fn: Callable[[int, int], int]) -> List[int]:
    rows: List[int] = []
    for x in range(n):
        row = 0
        for y in range(n):
            if fn(x, y):
                row |= (1 << y)
        rows.append(row)
    return rows


# ============================================================================
# 5. Exp 17A: Zero-Memoization GF(3^3) Odd-Prime Lemma 5 Experiments
# ============================================================================

def run_exp17a_gf3_odd_prime_lemma5() -> Dict[str, object]:
    F3 = GF3Cube()
    axioms = F3.verify_axioms()

    # ------------------------------------------------------------------------
    # 17A-1: Fermat Equality Indicator 1[<x, y> == r mod 3] = 1 - (<x, y> - r)^2
    # Exhaustive 256 x 3 = 768 algebraic verification + 9 live GF(3^3) dirty-pool runs
    # ------------------------------------------------------------------------
    ident = list(range(16))
    fermat_terms_by_r = {
        r: build_fermat_mod3_eq_terms(ident, ident, 4, target_res=r) for r in (0, 1, 2)
    }
    alg_matches = 0
    for r in (0, 1, 2):
        terms = fermat_terms_by_r[r]
        for x in range(16):
            for y in range(16):
                acc = 0
                for coeff, p1, p2 in terms:
                    v1 = 1 if p1 is None else p1[x]
                    v2 = 1 if p2 is None else p2[y]
                    acc = (acc + coeff * v1 * v2) % 3
                gt = 1 if (popcount_ip(x, y) % 3 == r) else 0
                assert acc == gt
                alg_matches += 1
    assert alg_matches == 768

    # Live dirty-pool tests across all 3 residues r in {0, 1, 2} and firing counts c in {0, 1, 2, 3, 4}
    # Pairs: (0x0, 0x0)->c=0 (0 mod 3), (0x7, 0x7)->c=3 (0 mod 3, cancellation!),
    #        (0xF, 0xF)->c=4 (1 mod 3, cancellation!), (0x3, 0x3)->c=2 (2 mod 3)
    fermat_live_runs: List[Dict[str, object]] = []
    fermat_test_pairs = [
        (0x7, 0x7, 3),  # 3 firing terms -> 0 mod 3 (cancellation!)
        (0xF, 0xF, 4),  # 4 firing terms -> 1 mod 3 (cancellation!)
        (0x3, 0x3, 2),  # 2 firing terms -> 2 mod 3
    ]
    for r in (0, 1, 2):
        terms = fermat_terms_by_r[r]
        for idx, (x_in, y_in, c_exp) in enumerate(fermat_test_pairs):
            assert popcount_ip(x_in, y_in) == c_exp
            gt_bit = 1 if (c_exp % 3 == r) else 0
            dag = {
                "A1": DAGVertex("base", value=x_in),
                "A2": DAGVertex("base", value=y_in),
                "IND": DAGVertex("rank_gf3_indicator", A1="A1", A2="A2", terms=terms),
            }
            res = run_gf3_dirty_pool_trial(
                F3, 4, dag, "IND", gt_bit, seed=1710 + 10 * r + idx, lam=[1, 8, 17][idx]
            )
            assert res["output_exact"] and res["full_pool_restored"] and res["mid_mutated"]
            assert res["aug_bit_exact"] and res["non_target_restored"]
            fermat_live_runs.append({
                "target_residue_r": r,
                "inputs": {"x": x_in, "y": y_in},
                "firing_count": c_exp,
                "actual_residue_mod3": c_exp % 3,
                "rank_terms": len(terms),
                "expected_indicator": gt_bit,
                "trial": res,
            })

    # ------------------------------------------------------------------------
    # 17A-2: Genuine E = 2 Balanced Nonlinear 2-Tape MOD_3 TM through GF(3^3) Lemma 5
    # Hit ALL 5 firing counts c in {0, 1, 2, 3, 4} (residues 0, 1, 2 + cancellations 3, 4!)
    # x 3 random nonzero dirty seeds = 15/15 H2 runs + A1_2/A2_2 full block verification!
    # ------------------------------------------------------------------------
    tm = BalancedTwoEpochMod3TM()
    chosen_by_firing: Dict[int, Tuple[int, int, int]] = {}
    for a1 in range(16):
        for a2 in range(16):
            f0 = popcount_ip(tm.phi1[0][a1], tm.phi2[0][a2])
            if f0 not in chosen_by_firing:
                for cand_h0 in range(1, 16):
                    tr = tm.run_direct(cand_h0, a1, a2)
                    f1 = tr["epochs"][1]["firing_terms"]  # type: ignore[index]
                    if tr["h2"] != 0 and (f0 < 3 or f1 >= 2):
                        chosen_by_firing[f0] = (cand_h0, a1, a2)
                        break
        if len(chosen_by_firing) == 5:
            break
    assert len(chosen_by_firing) == 5

    mod3_tm_cases: List[Dict[str, object]] = []
    for f0 in range(5):
        h0, a1_0, a2_0 = chosen_by_firing[f0]
        gt = tm.run_direct(h0, a1_0, a2_0)
        dag = tm.build_lemma5_dag(h0, a1_0, a2_0)
        runs: List[Dict[str, object]] = []
        for idx, seed in enumerate((1750 + 10 * f0, 1751 + 10 * f0, 1752 + 10 * f0)):
            lam = [1, 7, 19][idx]
            res = run_gf3_dirty_pool_trial(F3, 4, dag, "H2", int(gt["h2"]), seed=seed, lam=lam)
            assert res["output_exact"] and res["full_pool_restored"] and res["mid_mutated"]
            assert res["aug_bit_exact"] and res["non_target_restored"]
            runs.append(res)

        full_block_checks: Dict[str, object] = {}
        # Verify full output blocks A1_2 and A2_2 on the c = 3 (mod-3 cancellation to 0) case!
        # Uses factored rank-4 F + Fermat 1 - F^2 over GF(3^3) (and cross-checks H2 == flat rank-11 H2!)
        if f0 == 3:
            dag_f4 = tm.build_lemma5_dag(h0, a1_0, a2_0, use_factored_rank4_fermat=True)
            res_h2_f4 = run_gf3_dirty_pool_trial(F3, 4, dag_f4, "H2", int(gt["h2"]), seed=1792, lam=19)
            res_a1 = run_gf3_dirty_pool_trial(F3, 4, dag_f4, "A1_2", int(gt["a1_2"]), seed=1793, lam=11)
            res_a2 = run_gf3_dirty_pool_trial(F3, 4, dag_f4, "A2_2", int(gt["a2_2"]), seed=1794, lam=23)
            assert res_h2_f4["output_exact"] and res_h2_f4["full_pool_restored"] and res_h2_f4["mid_mutated"]
            assert res_a1["output_exact"] and res_a1["full_pool_restored"] and res_a1["mid_mutated"]
            assert res_a2["output_exact"] and res_a2["full_pool_restored"] and res_a2["mid_mutated"]
            full_block_checks = {"H2_rank4_fermat": res_h2_f4, "A1_2": res_a1, "A2_2": res_a2}

        mod3_tm_cases.append({
            "epoch0_firing_terms": f0,
            "epoch0_residue_mod3": f0 % 3,
            "epoch0_s_bit": gt["epochs"][0]["s_bit_mod3_eq0"],  # type: ignore[index]
            "epoch1_firing_terms": gt["epochs"][1]["firing_terms"],  # type: ignore[index]
            "epoch1_residue_mod3": gt["epochs"][1]["residue_mod3"],  # type: ignore[index]
            "epoch1_s_bit": gt["epochs"][1]["s_bit_mod3_eq0"],  # type: ignore[index]
            "inputs": {"H0": h0, "A1_0": a1_0, "A2_0": a2_0},
            "expected": {"H2": gt["h2"], "A1_2": gt["a1_2"], "A2_2": gt["a2_2"]},
            "H2_dirty_pool_runs": runs,
            "full_output_block_checks": full_block_checks,
        })

    return {
        "status": "PASS",
        "gf3_cube_axioms": axioms,
        "exp17a1_fermat_equality_indicator": {
            "exhaustive_768_algebraic_exact": (alg_matches == 768),
            "rank_terms_by_residue": {str(r): len(fermat_terms_by_r[r]) for r in (0, 1, 2)},
            "live_dirty_pool_runs_count": len(fermat_live_runs),
            "all_exact_and_restored": all(
                bool(x["trial"]["output_exact"]) and bool(x["trial"]["full_pool_restored"])
                for x in fermat_live_runs
            ),
            "live_runs": fermat_live_runs,
        },
        "exp17a2_balanced_2epoch_mod3_tm": {
            "tm_local_telemetry": tm.local_telemetry,
            "gf3_symmetric_bilinear_rank": 11,
            "firing_counts_tested": [0, 1, 2, 3, 4],
            "total_H2_runs": 15,
            "all_exact_and_restored": all(
                all(
                    bool(r["output_exact"]) and bool(r["full_pool_restored"]) and bool(r["mid_mutated"]) and bool(r["aug_bit_exact"])
                    for r in c["H2_dirty_pool_runs"]  # type: ignore[index]
                )
                for c in mod3_tm_cases
            ),
            "cases_0_to_4_firing_terms": mod3_tm_cases,
        },
    }


# ============================================================================
# 6. Exp 17B: Live Multi-Prime CRT GF(2^4) x GF(3^3) Execution of F_mix
# ============================================================================

def run_exp17b_crt_fmix_lemma5() -> Dict[str, object]:
    """
    Run F_mix(A1, A2) = (IP_4(Phi_1(A1), Phi_2(A2)) mod 2) XOR
    1[<Psi_1(A1), Psi_2(A2)> == 0 mod 3] LIVE through BOTH parallel
    zero-memoization dirty pools (GF(2^4) and GF(3^3)) across all 4
    (y_2, y_3) in {00, 01, 10, 11} cases x 3 random dirty seeds = 12/12 runs!
    """
    F2 = GF2m(4)
    F3 = GF3Cube()
    f2_axioms = F2.verify_axioms()

    # Nonlinear degree-3 S-boxes for both channels + 1-step nonlinear upstream DAG layer
    phi1 = make_aes_style_sbox_4(salt=201)
    phi2 = make_aes_style_sbox_4(salt=202)
    psi1 = make_aes_style_sbox_4(salt=203)
    psi2 = make_aes_style_sbox_4(salt=204)

    # Upstream nonlinear 2D state updates A1 = Up1(H0, A1_0), A2 = Up2(H0, A2_0)
    # so BOTH pools genuinely recurse through multi-level Lemma 5 DAGs!
    s_u1 = make_aes_style_sbox_4(salt=211)
    s_u2 = make_aes_style_sbox_4(salt=212)
    up1_2d = [[s_u1[(a ^ h) & 0xF] ^ ((h >> 1) & 0xF) for a in range(16)] for h in range(16)]
    up2_2d = [[s_u2[(a ^ ((h << 1) | (h >> 3))) & 0xF] ^ (h & 0xF) for a in range(16)] for h in range(16)]

    # Measure exact GF(2) and GF(3) ranks of this concrete S-box F_mix truth table
    fmix_sbox_rows = build_binary_matrix_rows(
        16, lambda a1, a2: ip_mod2(phi1[a1], phi2[a2]) ^ mod3_eq0(psi1[a1], psi2[a2])
    )
    rk_sbox_gf2 = gf2_rank_bits(fmix_sbox_rows)
    rk_sbox_gf3 = gf3_rank_from_binary_rows(fmix_sbox_rows)

    # Prebuild GF(2) indicator terms for g2 in {0, 1}: 1[g2 == IP_4(phi1(A1), phi2(A2))]
    # = (1 ^ g2) ^ XOR_{r=0..3} phi1_r(A1) * phi2_r(A2)
    gf2_ind_terms: Dict[int, List[Tuple[Optional[List[int]], Optional[List[int]]]]] = {}
    for g2 in (0, 1):
        t2: List[Tuple[Optional[List[int]], Optional[List[int]]]] = []
        if g2 == 0:
            t2.append((None, None))  # constant 1 term
        for r in range(4):
            p1_r = [((phi1[a] >> r) & 1) for a in range(16)]
            p2_r = [((phi2[a] >> r) & 1) for a in range(16)]
            t2.append((p1_r, p2_r))
        gf2_ind_terms[g2] = t2

    # Prebuild GF(3) indicator terms for g3 in {0, 1}: 1[g3 == 1[<psi1(A1), psi2(A2)> == 0 mod 3]]
    gf3_ind_terms: Dict[int, List[Tuple[int, Optional[List[int]], Optional[List[int]]]]] = {
        g3: build_boolean_eq_of_mod3_eq0_terms(psi1, psi2, 4, g3) for g3 in (0, 1)
    }

    # Select 4 concrete inputs covering all (y_2, y_3) in {(0,0), (0,1), (1,0), (1,1)}
    # preferring nontrivial multi-term cancellation (ip_c >= 2 when y2 == 0, mod3_c == 3 when y3 == 1)!
    chosen_cases: Dict[Tuple[int, int], Tuple[int, int, int, int, int, int, int]] = {}
    for h0 in range(1, 16):
        for a1_0 in range(16):
            a1 = up1_2d[h0][a1_0]
            for a2_0 in range(16):
                a2 = up2_2d[h0][a2_0]
                ip_c = popcount_ip(phi1[a1], phi2[a2])
                m3_c = popcount_ip(psi1[a1], psi2[a2])
                y2 = ip_c & 1
                y3 = 1 if (m3_c % 3 == 0) else 0
                key = (y2, y3)
                if key in chosen_cases:
                    continue
                # Enforce nontrivial cancellation cases!
                if y2 == 0 and ip_c < 2:
                    continue
                if y2 == 1 and ip_c < 3:
                    continue
                if y3 == 1 and m3_c != 3:
                    continue
                if y3 == 0 and m3_c < 2:
                    continue
                chosen_cases[key] = (h0, a1_0, a2_0, a1, a2, ip_c, m3_c)
        if len(chosen_cases) == 4:
            break
    assert len(chosen_cases) == 4, f"Missing CRT cases: {chosen_cases.keys()}"

    crt_results: List[Dict[str, object]] = []
    total_runs = 0
    for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
        y2_true, y3_true = key
        h0, a1_0, a2_0, a1, a2, ip_c, m3_c = chosen_cases[key]
        fmix_true = y2_true ^ y3_true

        seed_trials: List[Dict[str, object]] = []
        for s_idx in range(3):
            total_runs += 1
            seed_gf2 = 2700 + 20 * (2 * y2_true + y3_true) + s_idx
            seed_gf3 = 3700 + 20 * (2 * y2_true + y3_true) + s_idx
            lam2 = [3, 9, 14][s_idx]
            lam3 = [5, 13, 25][s_idx]

            # Deterministic CRT loop over all 4 guesses (g2, g3) in {0, 1}^2!
            # We reuse ONE persistent GF(2^4) dirty pool and ONE persistent GF(3^3) dirty pool
            # across all 4 guesses and verify bit-exact restoration at every guess AND at the end!
            rng2 = random.Random(seed_gf2)
            rng3 = random.Random(seed_gf3)
            pool2_init = [[rng2.randrange(1, F2.order) for _ in range(5)] for _ in range(3)]
            pool3_init = [[rng3.randrange(1, F3.order) for _ in range(5)] for _ in range(3)]
            pool2_cur = [list(r) for r in pool2_init]
            pool3_cur = [list(r) for r in pool3_init]
            init_h2 = pool_sha256(pool2_init)
            init_h3 = pool_sha256(pool3_init)

            matched_guesses: List[Tuple[int, int]] = []
            mid_mutated_2 = False
            mid_mutated_3 = False
            first_mid_h2: Optional[str] = None
            first_mid_h3: Optional[str] = None
            calls_gf2 = 0
            calls_gf3 = 0
            guess_telemetry: List[Dict[str, object]] = []

            ind2_by_g2: Dict[int, int] = {}
            for g2 in (0, 1):
                dag2 = {
                    "H0": DAGVertex("base", value=h0),
                    "A1_0": DAGVertex("base", value=a1_0),
                    "A2_0": DAGVertex("base", value=a2_0),
                    "A1": DAGVertex("ordinary", deps=["H0", "A1_0"], truth_2d=up1_2d),
                    "A2": DAGVertex("ordinary", deps=["H0", "A2_0"], truth_2d=up2_2d),
                    "IND2": DAGVertex("rank_gf2_indicator", A1="A1", A2="A2", terms=gf2_ind_terms[g2]),
                }
                ev2 = GF2AdditiveLemma5Evaluator(F2, 4, dag2, pool2_cur)
                ev2.add("IND2", lam2, 0)
                d2 = [ev2.pool[0][ell] ^ pool2_cur[0][ell] for ell in range(5)]
                dec2 = [F2.mul(x, F2.inv(lam2)) for x in d2]
                assert dec2[4] == 1 and dec2[0] in (0, 1) and all(dec2[ell] == 0 for ell in range(1, 4))
                assert ev2.pool[1] == pool2_cur[1] and ev2.pool[2] == pool2_cur[2]
                ind2_by_g2[g2] = dec2[0]
                ev2.add("IND2", lam2, 0)  # char-2 undo
                assert ev2.pool == pool2_cur
                calls_gf2 += ev2.total_add_calls
                if ev2.mid_pool_mutations > 0 and ev2.first_mid_hash != init_h2:
                    mid_mutated_2 = True
                    if first_mid_h2 is None:
                        first_mid_h2 = ev2.first_mid_hash

            ind3_by_g3: Dict[int, int] = {}
            for g3 in (0, 1):
                dag3 = {
                    "H0": DAGVertex("base", value=h0),
                    "A1_0": DAGVertex("base", value=a1_0),
                    "A2_0": DAGVertex("base", value=a2_0),
                    "A1": DAGVertex("ordinary", deps=["H0", "A1_0"], truth_2d=up1_2d),
                    "A2": DAGVertex("ordinary", deps=["H0", "A2_0"], truth_2d=up2_2d),
                    "IND3": DAGVertex("rank_gf3_indicator", A1="A1", A2="A2", terms=gf3_ind_terms[g3]),
                }
                ev3 = GF3AdditiveLemma5Evaluator(F3, 4, dag3, pool3_cur)
                ev3.add("IND3", lam3, 0)
                d3 = [F3.sub(ev3.pool[0][ell], pool3_cur[0][ell]) for ell in range(5)]
                dec3 = [F3.mul(x, F3.inv(lam3)) for x in d3]
                assert dec3[4] == 1 and dec3[0] in (0, 1) and all(dec3[ell] == 0 for ell in range(1, 4))
                assert ev3.pool[1] == pool3_cur[1] and ev3.pool[2] == pool3_cur[2]
                ind3_by_g3[g3] = dec3[0]
                ev3.add("IND3", F3.neg(lam3), 0)  # char-3 -lam undo!
                assert ev3.pool == pool3_cur
                calls_gf3 += ev3.total_add_calls
                if ev3.mid_pool_mutations > 0 and ev3.first_mid_hash != init_h3:
                    mid_mutated_3 = True
                    if first_mid_h3 is None:
                        first_mid_h3 = ev3.first_mid_hash

            for g2 in (0, 1):
                for g3 in (0, 1):
                    ind2_val = ind2_by_g2[g2]
                    ind3_val = ind3_by_g3[g3]
                    crt_hit = (ind2_val == 1 and ind3_val == 1)
                    if crt_hit:
                        matched_guesses.append((g2, g3))
                    guess_telemetry.append({
                        "guess": [g2, g3],
                        "ind2_gf2": ind2_val,
                        "ind3_gf3": ind3_val,
                        "crt_hit": crt_hit,
                    })

            final_h2 = pool_sha256(pool2_cur)
            final_h3 = pool_sha256(pool3_cur)
            assert len(matched_guesses) == 1
            decoded_pair = matched_guesses[0]
            decoded_fmix = decoded_pair[0] ^ decoded_pair[1]
            assert decoded_pair == (y2_true, y3_true)
            assert decoded_fmix == fmix_true
            assert final_h2 == init_h2 and final_h3 == init_h3
            assert mid_mutated_2 and mid_mutated_3

            seed_trials.append({
                "seed_gf2": seed_gf2,
                "seed_gf3": seed_gf3,
                "lam_gf2": lam2,
                "lam_gf3": lam3,
                "decoded_pair": list(decoded_pair),
                "decoded_fmix": decoded_fmix,
                "expected_fmix": fmix_true,
                "output_exact": (decoded_fmix == fmix_true and decoded_pair == (y2_true, y3_true)),
                "unique_crt_match": (len(matched_guesses) == 1),
                "gf2_pool_init_hash": init_h2[:16],
                "gf2_pool_mid_hash": (first_mid_h2[:16] if first_mid_h2 else init_h2[:16]),
                "gf2_pool_final_hash": final_h2[:16],
                "gf2_pool_restored": (final_h2 == init_h2),
                "gf2_mid_mutated": mid_mutated_2,
                "gf2_total_add_calls": calls_gf2,
                "gf3_pool_init_hash": init_h3[:16],
                "gf3_pool_mid_hash": (first_mid_h3[:16] if first_mid_h3 else init_h3[:16]),
                "gf3_pool_final_hash": final_h3[:16],
                "gf3_pool_restored": (final_h3 == init_h3),
                "gf3_mid_mutated": mid_mutated_3,
                "gf3_total_add_calls": calls_gf3,
                "guess_matrix_4": guess_telemetry,
            })

        crt_results.append({
            "case_y2_y3": [y2_true, y3_true],
            "expected_fmix": fmix_true,
            "inputs": {"H0": h0, "A1_0": a1_0, "A2_0": a2_0, "A1": a1, "A2": a2},
            "ip4_firing_terms": ip_c,
            "mod3_firing_terms": m3_c,
            "trials": seed_trials,
        })

    return {
        "status": "PASS",
        "gf2_4_axioms": f2_axioms,
        "concrete_sbox_fmix_16x16_ranks": {
            "dim": 16,
            "rank_GF2": rk_sbox_gf2,
            "rank_GF3": rk_sbox_gf3,
            "crt_gf2_channel_terms": [len(gf2_ind_terms[0]), len(gf2_ind_terms[1])],
            "crt_gf3_channel_terms": [len(gf3_ind_terms[0]), len(gf3_ind_terms[1])],
        },
        "total_crt_runs": total_runs,
        "all_12_runs_exact_and_both_pools_restored": (
            total_runs == 12
            and all(
                all(
                    bool(t["output_exact"])
                    and bool(t["unique_crt_match"])
                    and bool(t["gf2_pool_restored"])
                    and bool(t["gf3_pool_restored"])
                    and bool(t["gf2_mid_mutated"])
                    and bool(t["gf3_mid_mutated"])
                    for t in case["trials"]  # type: ignore[index]
                )
                for case in crt_results
            )
        ),
        "cases": crt_results,
    }


# ============================================================================
# 7. Exp 17C: Exact GF(2), GF(3), GF(5) Gaussian Elimination Rank Audit
#    + Honest Z/6Z BBR Monomial Audit on DISJ_b
# ============================================================================

def log2_sum_binom_exact(b: int, d: int) -> Tuple[int, float]:
    """Exact integer sum_{k=0..d} binom(b, k) and its log2 for moderate b."""
    total = 0
    for k in range(min(b, d) + 1):
        total += math.comb(b, k)
    return total, math.log2(total)


def log2_sum_binom_large(b: int, d: int) -> float:
    """High-precision log2(sum_{k=0..d} binom(b, k)) using lgamma for arbitrarily large b."""
    d = min(b, d)
    if b <= 128:
        return log2_sum_binom_exact(b, d)[1]
    # Dominant term is k = d (since d <= sqrt(b) << b/2); sum top 80 terms in log-space
    ln2 = math.log(2.0)
    log_terms: List[float] = []
    lb = math.lgamma(b + 1)
    lo = max(0, d - 80)
    for k in range(lo, d + 1):
        lt = lb - math.lgamma(k + 1) - math.lgamma(b - k + 1)
        log_terms.append(lt)
    m = max(log_terms)
    s = sum(math.exp(x - m) for x in log_terms)
    return (m + math.log(s)) / ln2


def run_exp17c_rank_and_bbr_audit() -> Dict[str, object]:
    # ------------------------------------------------------------------------
    # 17C-0: Cross-validate bit-sliced GF(3) & GF(5) rank against textbook O(n^3)
    # ------------------------------------------------------------------------
    rng = random.Random(1799)
    xval_ok = 0
    for trial in range(20):
        dim = 12 + (trial % 7)
        rows_bits = [rng.randrange(1 << dim) for _ in range(dim)]
        mat = [[(r >> c) & 1 for c in range(dim)] for r in rows_bits]
        r2_fast = gf2_rank_bits(rows_bits)
        r2_ref = textbook_gfp_rank(mat, 2)
        r3_fast = gf3_rank_from_binary_rows(rows_bits)
        r3_ref = textbook_gfp_rank(mat, 3)
        r5_fast = gf5_rank_from_binary_rows(rows_bits)
        r5_ref = textbook_gfp_rank(mat, 5)
        assert r2_fast == r2_ref and r3_fast == r3_ref and r5_fast == r5_ref
        xval_ok += 1

    # ------------------------------------------------------------------------
    # 17C-1: Exact (rank_GF2, rank_GF3, rank_GF5) across b = 4, 5, 6, 7, 8
    # ------------------------------------------------------------------------
    functions: List[Tuple[str, Callable[[int, int], int]]] = [
        ("IP_b_mod2", lambda x, y: ip_mod2(x, y)),
        ("MOD3_eq0", lambda x, y: mod3_eq0(x, y)),
        ("MOD5_eq0", lambda x, y: mod5_eq0(x, y)),
        ("F_mix_IP2_xor_MOD3", lambda x, y: ip_mod2(x, y) ^ mod3_eq0(x, y)),
        ("DISJ_b", lambda x, y: 1 if (x & y) == 0 else 0),
        ("EQ_b", lambda x, y: 1 if x == y else 0),
        ("GT_b", lambda x, y: 1 if x > y else 0),
    ]

    rank_table: List[Dict[str, object]] = []
    for b in (4, 5, 6, 7, 8):
        dim = 1 << b
        entry: Dict[str, object] = {
            "b": b,
            "dim_2pb": dim,
            "exact_mod3_gf3_formula": b * (b + 1) // 2 + 1,
            "exact_mod5_gf5_deg4_ub": sum(math.comb(b, k) for k in range(min(b, 4) + 1)),
            "functions": {},
        }
        funcs_out: Dict[str, object] = {}
        for name, fn in functions:
            rows = build_binary_matrix_rows(dim, fn)
            r2 = gf2_rank_bits(rows)
            r3 = gf3_rank_from_binary_rows(rows)
            r5 = gf5_rank_from_binary_rows(rows)

            # Cross-validate all 7 functions at b = 4 against textbook O(n^3)
            if b == 4:
                mat = [[(row >> c) & 1 for c in range(dim)] for row in rows]
                assert r2 == textbook_gfp_rank(mat, 2)
                assert r3 == textbook_gfp_rank(mat, 3)
                assert r5 == textbook_gfp_rank(mat, 5)

            f_rec: Dict[str, object] = {
                "rank_GF2": r2,
                "rank_GF3": r3,
                "rank_GF5": r5,
                "log2_GF2_over_b": round(math.log2(r2) / b, 4),
                "log2_GF3_over_b": round(math.log2(r3) / b, 4),
                "log2_GF5_over_b": round(math.log2(r5) / b, 4),
                "min_single_prime_rank": min(r2, r3, r5),
            }
            if name == "MOD3_eq0":
                # Exact closed-form GF(2) rank theorem:
                # 1[c == 0 mod 3] = 1 + sum_{1 <= k <= b, 3 !| k} binom(c, k) mod 2
                # => rank_GF2 = 2^b - sum_{1 <= k <= b, 3 | k} binom(b, k) = (2/3)*2^b + O(1)!
                exact_r2_mod3 = dim - sum(math.comb(b, k) for k in range(3, b + 1, 3))
                f_rec["exact_closed_form_GF2"] = exact_r2_mod3
                assert r2 == exact_r2_mod3
            if name == "F_mix_IP2_xor_MOD3":
                # Exact GF(2) rank: IP_b cancels only the b degree-1 terms binom(c, 1)!
                exact_r2_fmix = dim - b - sum(math.comb(b, k) for k in range(3, b + 1, 3))
                # Analytic Hadamard lower bound over GF(3):
                # rank_GF3(F_mix) >= ceil((2^b - 1) / (b(b+1)/2 + 1)) - (b(b+1)/2 + 1)
                r_m3 = b * (b + 1) // 2 + 1
                hadamard_lb_gf3 = math.ceil((dim - 1) / r_m3) - r_m3
                f_rec["exact_closed_form_GF2"] = exact_r2_fmix
                f_rec["crt_gf2_terms"] = b + 1
                f_rec["crt_gf3_terms"] = r_m3
                f_rec["crt_max_channel_log2_bits"] = round(math.log2(max(b + 1, r_m3)), 4)
                f_rec["analytic_hadamard_lb_GF3"] = hadamard_lb_gf3
                assert r2 == exact_r2_fmix
                assert r3 >= hadamard_lb_gf3
            funcs_out[name] = f_rec

        # Hard algebraic assertions verifying the separation theorems
        assert funcs_out["IP_b_mod2"]["rank_GF2"] == b
        assert funcs_out["IP_b_mod2"]["rank_GF3"] == dim - 1
        assert funcs_out["IP_b_mod2"]["rank_GF5"] == dim - 1
        assert funcs_out["MOD3_eq0"]["rank_GF3"] == b * (b + 1) // 2 + 1
        assert funcs_out["MOD5_eq0"]["rank_GF5"] <= sum(math.comb(b, k) for k in range(min(b, 4) + 1))
        assert funcs_out["DISJ_b"]["rank_GF2"] == dim
        assert funcs_out["DISJ_b"]["rank_GF3"] == dim
        assert funcs_out["DISJ_b"]["rank_GF5"] == dim
        assert funcs_out["EQ_b"]["rank_GF2"] == dim
        assert funcs_out["EQ_b"]["rank_GF3"] == dim
        assert funcs_out["EQ_b"]["rank_GF5"] == dim
        assert funcs_out["GT_b"]["rank_GF2"] == dim - 1
        assert funcs_out["GT_b"]["rank_GF3"] == dim - 1
        assert funcs_out["GT_b"]["rank_GF5"] == dim - 1

        entry["functions"] = funcs_out
        rank_table.append(entry)

    # ------------------------------------------------------------------------
    # 17C-2: Honest Z/6Z BBR Monomial Audit on DISJ_b
    # First verify exact Lucas-CRT BBR identity at b = 5: DISJ_5 == P2 * P3!
    # ------------------------------------------------------------------------
    disj5_bbr_matches = 0
    for x in range(32):
        for y in range(32):
            c = popcount_ip(x, y)
            p2 = (1 + c) % 2  # checks 2 | c (degree 1 over GF(2))
            p3 = (1 - (c * c)) % 3  # checks 3 | c (degree 2 over GF(3))
            gt = 1 if (x & y) == 0 else 0
            assert (p2 * p3) == gt
            disj5_bbr_matches += 1
    assert disj5_bbr_matches == 1024

    bbr_rows: List[Dict[str, object]] = []
    for b in (4, 5, 6, 8, 12, 16, 24, 32, 48, 64, 256, 1024, 4096, 65536):
        d_sqrt = math.ceil(math.sqrt(b))
        # Exact optimal Lucas-CRT pair (2^r, 3^s) with 2^r * 3^s > b minimizing max(2^r - 1, 3^s - 1)
        best_pair: Optional[Tuple[int, int, int, int, int]] = None
        for r in range(1, 20):
            p2_pow = 1 << r
            for s in range(1, 14):
                p3_pow = 3 ** s
                if p2_pow * p3_pow > b:
                    d2 = p2_pow - 1
                    d3 = p3_pow - 1
                    d_max = max(d2, d3)
                    cand = (d_max, d2 + d3, r, s, d2, d3)
                    if best_pair is None or cand < best_pair:
                        best_pair = cand
                    break
        assert best_pair is not None
        d_crt_max, _, r_opt, s_opt, d2_opt, d3_opt = best_pair

        if b <= 64:
            m_sqrt_int, log2_m_sqrt = log2_sum_binom_exact(b, d_sqrt)
            m2_int, log2_m2 = log2_sum_binom_exact(b, d2_opt)
            m3_int, log2_m3 = log2_sum_binom_exact(b, d3_opt)
            log2_m_crt_total = math.log2(m2_int + m3_int)
        else:
            m_sqrt_int = -1
            log2_m_sqrt = log2_sum_binom_large(b, d_sqrt)
            log2_m2 = log2_sum_binom_large(b, d2_opt)
            log2_m3 = log2_sum_binom_large(b, d3_opt)
            hi = max(log2_m2, log2_m3)
            lo = min(log2_m2, log2_m3)
            log2_m_crt_total = hi + math.log2(1.0 + 2.0 ** (lo - hi))

        rho_sqrt = math.log(log2_m_sqrt) / math.log(b)
        rho_crt = math.log(log2_m_crt_total) / math.log(b)
        bbr_rows.append({
            "b": b,
            "d_sqrt_ceil": d_sqrt,
            "monomials_sqrt_exact": (m_sqrt_int if b <= 64 else "large_exact_log2"),
            "log2_M_sqrt": round(log2_m_sqrt, 4),
            "log2_M_sqrt_over_b": round(log2_m_sqrt / b, 6),
            "log2_M_sqrt_over_sqrtb_log2b": round(log2_m_sqrt / (math.sqrt(b) * math.log2(b)), 4),
            "effective_rho_sqrt": round(rho_sqrt, 4),
            "lucas_crt_optimal_2r_3s": f"2^{r_opt} * 3^{s_opt} = {(1 << r_opt) * (3 ** s_opt)} > {b}",
            "lucas_crt_degrees_d2_d3": [d2_opt, d3_opt],
            "log2_M_crt_total": round(log2_m_crt_total, 4),
            "effective_rho_crt": round(rho_crt, 4),
            "beats_rho_half_barrier": (log2_m_sqrt < math.sqrt(b)),
        })

    return {
        "status": "PASS",
        "bitsliced_vs_textbook_cross_validation_passed": xval_ok,
        "exact_gfp_rank_table_b4_to_b8": rank_table,
        "honest_z6_bbr_disj_audit": {
            "disj5_lucas_crt_1024_exact_verified": (disj5_bbr_matches == 1024),
            "asymptotic_log2_monomials": "Theta(sqrt(b) * log2(b))",
            "asymptotic_rho_Z6": "1/2 (EXACT Williams T^{1/2} barrier; does NOT break DISJ_b below T^{1/2}!)",
            "table": bbr_rows,
        },
    }


# ============================================================================
# 8. Exp 17D: Sharp Negative Controls (NC1, NC2, NC3) & T = 2^40 Table
# ============================================================================

def run_exp17d_negative_controls_and_table() -> Dict[str, object]:
    F2 = GF2m(4)
    F3 = GF3Cube()
    tm = BalancedTwoEpochMod3TM()

    # ------------------------------------------------------------------------
    # NC1: Using char-2 +lam uncomputation instead of -lam in GF(3^3)!
    # Corrupts BOTH decoded output AND dirty-pool SHA-256 restoration!
    # ------------------------------------------------------------------------
    # Pick a clean case from our E=2 MOD_3 TM (e.g. f0 == 3)
    nc1_in: Optional[Tuple[int, int, int]] = None
    for a1 in range(16):
        for a2 in range(16):
            if popcount_ip(tm.phi1[0][a1], tm.phi2[0][a2]) == 3:
                for h0 in range(1, 16):
                    gt = tm.run_direct(h0, a1, a2)
                    if gt["h2"] != 0:
                        nc1_in = (h0, a1, a2)
                        break
            if nc1_in is not None:
                break
        if nc1_in is not None:
            break
    assert nc1_in is not None
    h0_1, a1_1, a2_1 = nc1_in
    gt_nc1 = tm.run_direct(h0_1, a1_1, a2_1)
    dag_nc1 = tm.build_lemma5_dag(h0_1, a1_1, a2_1)

    res_nc1_good = run_gf3_dirty_pool_trial(
        F3, 4, dag_nc1, "H2", int(gt_nc1["h2"]), seed=7101, lam=7,
        wrong_char2_uncompute=False, wrong_outer_undo=False,
    )
    res_nc1_bad_inner = run_gf3_dirty_pool_trial(
        F3, 4, dag_nc1, "H2", int(gt_nc1["h2"]), seed=7101, lam=7,
        wrong_char2_uncompute=True, wrong_outer_undo=False,
    )
    res_nc1_bad_both = run_gf3_dirty_pool_trial(
        F3, 4, dag_nc1, "H2", int(gt_nc1["h2"]), seed=7101, lam=7,
        wrong_char2_uncompute=True, wrong_outer_undo=True,
    )
    assert res_nc1_good["output_exact"] and res_nc1_good["full_pool_restored"]
    assert (not res_nc1_bad_inner["output_exact"]) and (not res_nc1_bad_inner["full_pool_restored"])
    assert (not res_nc1_bad_inner["non_target_restored"])
    assert (not res_nc1_bad_both["output_exact"]) and (not res_nc1_bad_both["full_pool_restored"])

    # ------------------------------------------------------------------------
    # NC2: Truncating GF(3) symmetric bilinear rank by 1 term (10 instead of 11)!
    # Term 10 (0-indexed) is pair (i=2, j=3): (x_2 x_3)(y_2 y_3).
    # Pick an input where phi1[1][a1_1] and phi2[1][a2_1] BOTH have bits 2 & 3 set!
    # ------------------------------------------------------------------------
    nc2_in: Optional[Tuple[int, int, int]] = None
    for h0 in range(1, 16):
        for a1 in range(16):
            for a2 in range(16):
                gt = tm.run_direct(h0, a1, a2)
                ep1 = gt["epochs"][1]  # type: ignore[index]
                x1 = ep1["phi1_out"]
                y1 = ep1["phi2_out"]
                if (((x1 >> 2) & 1) and ((x1 >> 3) & 1) and ((y1 >> 2) & 1) and ((y1 >> 3) & 1)):
                    # Also check flipping s_bit changes h2
                    h1 = ep1["h_in"]
                    if tm.psi_h[1][0][h1] != tm.psi_h[1][1][h1]:
                        nc2_in = (h0, a1, a2)
                        break
            if nc2_in is not None:
                break
        if nc2_in is not None:
            break
    assert nc2_in is not None
    h0_2, a1_2, a2_2 = nc2_in
    gt_nc2 = tm.run_direct(h0_2, a1_2, a2_2)
    dag_nc2_full = tm.build_lemma5_dag(h0_2, a1_2, a2_2, truncate_epoch1_terms=0)
    dag_nc2_trunc = tm.build_lemma5_dag(h0_2, a1_2, a2_2, truncate_epoch1_terms=1)
    # Note: dropping term (2,3) when it fires shifts acc by -1 mod 3:
    # if true acc was 1, truncated acc becomes 0 (Boolean, flips branch);
    # if true acc was 0, truncated acc becomes 2 (non-Boolean in GF(3)!).
    # Run with wrong_char2_uncompute=False on a case where true s_bit == 1 (c=3 -> acc=1 -> trunc=0)
    # OR let's pick specifically s_bit == 1 in Epoch 1 so truncated acc == 0 (cleanly flips branch without assertion)!
    nc2_flip_in: Optional[Tuple[int, int, int]] = None
    for h0 in range(1, 16):
        for a1 in range(16):
            for a2 in range(16):
                gt = tm.run_direct(h0, a1, a2)
                ep1 = gt["epochs"][1]  # type: ignore[index]
                x1 = ep1["phi1_out"]
                y1 = ep1["phi2_out"]
                if (
                    ep1["s_bit_mod3_eq0"] == 1
                    and ((x1 >> 2) & 1) and ((x1 >> 3) & 1)
                    and ((y1 >> 2) & 1) and ((y1 >> 3) & 1)
                ):
                    nc2_flip_in = (h0, a1, a2)
                    break
            if nc2_flip_in is not None:
                break
        if nc2_flip_in is not None:
            break
    assert nc2_flip_in is not None
    h0_2, a1_2, a2_2 = nc2_flip_in
    gt_nc2 = tm.run_direct(h0_2, a1_2, a2_2)
    dag_nc2_full = tm.build_lemma5_dag(h0_2, a1_2, a2_2, truncate_epoch1_terms=0)
    dag_nc2_trunc = tm.build_lemma5_dag(h0_2, a1_2, a2_2, truncate_epoch1_terms=1)

    res_nc2_full = run_gf3_dirty_pool_trial(F3, 4, dag_nc2_full, "H2", int(gt_nc2["h2"]), seed=7201, lam=5)
    res_nc2_trunc = run_gf3_dirty_pool_trial(F3, 4, dag_nc2_trunc, "H2", int(gt_nc2["h2"]), seed=7201, lam=5)
    assert res_nc2_full["output_exact"] and res_nc2_full["full_pool_restored"]
    assert (not res_nc2_trunc["output_exact"]) and res_nc2_trunc["full_pool_restored"]

    # Algebraic corruption count on all 256 pairs of raw MOD_3 when dropping 1 term (10 of 11)
    raw_terms_11 = build_fermat_mod3_eq_terms(list(range(16)), list(range(16)), 4, 0)
    trunc10_errors_256 = 0
    for x in range(16):
        for y in range(16):
            val = 0
            for coeff, p1, p2 in raw_terms_11[:10]:
                v1 = 1 if p1 is None else p1[x]
                v2 = 1 if p2 is None else p2[y]
                val = (val + coeff * v1 * v2) % 3
            if val != mod3_eq0(x, y):
                trunc10_errors_256 += 1
    assert trunc10_errors_256 == 16  # exact 4 x 4 pairs where bits 2 & 3 fire on both x, y

    # ------------------------------------------------------------------------
    # NC3: Evaluating F_mix using GF(2)-only truncated rank (and GF(3)-only)
    # vs Multi-Prime CRT GF(2^4) x GF(3^3) (100% exact!)
    # ------------------------------------------------------------------------
    fmix_mat_4 = [
        [ip_mod2(x, y) ^ mod3_eq0(x, y) for y in range(16)] for x in range(16)
    ]
    r2_fmix4, U2_4, V2_4 = gfp_factorize_exact(fmix_mat_4, 2)
    r3_fmix4, U3_4, V3_4 = gfp_factorize_exact(fmix_mat_4, 3)

    gf2_trunc_errors_b4: Dict[int, int] = {}
    for rk in (4, 5, r2_fmix4 - 1, r2_fmix4):
        errs = 0
        for x in range(16):
            for y in range(16):
                pred = 0
                for r in range(rk):
                    pred ^= (U2_4[r][x] & V2_4[r][y])
                if pred != fmix_mat_4[x][y]:
                    errs += 1
        gf2_trunc_errors_b4[rk] = errs

    gf3_trunc_errors_b4: Dict[int, int] = {}
    for rk in (4, 5, 8, r3_fmix4 - 1, r3_fmix4):
        errs = 0
        for x in range(16):
            for y in range(16):
                pred = 0
                for r in range(rk):
                    pred += U3_4[r][x] * V3_4[r][y]
                if (pred % 3) != fmix_mat_4[x][y]:
                    errs += 1
        gf3_trunc_errors_b4[rk] = errs

    assert r2_fmix4 == 8 and r3_fmix4 == 11
    assert gf2_trunc_errors_b4[r2_fmix4] == 0 and gf2_trunc_errors_b4[5] > 0
    assert gf3_trunc_errors_b4[r3_fmix4] == 0 and gf3_trunc_errors_b4[8] > 0

    # Also measure b = 6 (64 x 64 = 4096 entries!) truncated GF(2) and GF(3) errors at CRT budget!
    # At b = 6: CRT uses GF(2) rank 7 + GF(3) rank 22 (max 22!), while F_mix has rank 37 (GF2) and 43 (GF3)!
    fmix_mat_6 = [
        [ip_mod2(x, y) ^ mod3_eq0(x, y) for y in range(64)] for x in range(64)
    ]
    r2_fmix6, U2_6, V2_6 = gfp_factorize_exact(fmix_mat_6, 2)
    r3_fmix6, U3_6, V3_6 = gfp_factorize_exact(fmix_mat_6, 3)

    gf2_trunc_errors_b6: Dict[int, int] = {}
    for rk in (7, 22, 32, r2_fmix6 - 1, r2_fmix6):
        errs = 0
        for x in range(64):
            for y in range(64):
                pred = 0
                for r in range(rk):
                    pred ^= (U2_6[r][x] & V2_6[r][y])
                if pred != fmix_mat_6[x][y]:
                    errs += 1
        gf2_trunc_errors_b6[rk] = errs

    gf3_trunc_errors_b6: Dict[int, int] = {}
    for rk in (7, 22, 32, r3_fmix6 - 1, r3_fmix6):
        errs = 0
        for x in range(64):
            for y in range(64):
                pred = 0
                for r in range(rk):
                    pred += U3_6[r][x] * V3_6[r][y]
                if (pred % 3) != fmix_mat_6[x][y]:
                    errs += 1
        gf3_trunc_errors_b6[rk] = errs

    assert gf2_trunc_errors_b6[22] > 0 and gf3_trunc_errors_b6[22] > 0

    # Live dirty-pool NC3 check at b = 4: pick a witness (wx, wy) where GF(2)-only rank-5
    # (the exact CRT GF(2)-channel rank b+1 = 5!) fails on F_mix, and run BOTH truncated
    # GF(2)-only rank-5 AND exact CRT GF(2^4) x GF(3^3) live on dirty pools!
    nc3_witness: Optional[Tuple[int, int, int, int]] = None
    for x in range(16):
        for y in range(16):
            pred5 = 0
            for r in range(5):
                pred5 ^= (U2_4[r][x] & V2_4[r][y])
            if pred5 != fmix_mat_4[x][y]:
                nc3_witness = (x, y, fmix_mat_4[x][y], pred5)
                break
        if nc3_witness is not None:
            break
    assert nc3_witness is not None
    wx, wy, w_true, w_pred5 = nc3_witness

    # Live truncated GF(2)-only rank-5 Lemma 5 run
    trunc5_terms: List[Tuple[Optional[List[int]], Optional[List[int]]]] = [
        (U2_4[r], V2_4[r]) for r in range(5)
    ]
    dag_nc3_gf2_trunc5 = {
        "A1": DAGVertex("base", value=wx),
        "A2": DAGVertex("base", value=wy),
        "F_trunc5": DAGVertex("rank_gf2_indicator", A1="A1", A2="A2", terms=trunc5_terms),
    }
    res_nc3_gf2_trunc5 = run_gf2_dirty_pool_trial(
        F2, 4, dag_nc3_gf2_trunc5, "F_trunc5", w_true, seed=7301, lam=11
    )
    assert (not res_nc3_gf2_trunc5["output_exact"]) and res_nc3_gf2_trunc5["decoded_word"] == w_pred5
    assert res_nc3_gf2_trunc5["full_pool_restored"]

    # Live CRT GF(2^4) x GF(3^3) run on the exact same witness (wx, wy) -> 100% exact!
    ident = list(range(16))
    crt_hits_nc3: List[Tuple[int, int]] = []
    for g2 in (0, 1):
        t2: List[Tuple[Optional[List[int]], Optional[List[int]]]] = []
        if g2 == 0:
            t2.append((None, None))
        for r in range(4):
            t2.append(([((x >> r) & 1) for x in range(16)], [((y >> r) & 1) for y in range(16)]))
        dag_c2 = {
            "A1": DAGVertex("base", value=wx),
            "A2": DAGVertex("base", value=wy),
            "I2": DAGVertex("rank_gf2_indicator", A1="A1", A2="A2", terms=t2),
        }
        r2_tr = run_gf2_dirty_pool_trial(
            F2, 4, dag_c2, "I2", 1 if (g2 == ip_mod2(wx, wy)) else 0, seed=7310 + g2, lam=7
        )
        assert r2_tr["output_exact"] and r2_tr["full_pool_restored"]
        for g3 in (0, 1):
            t3 = build_boolean_eq_of_mod3_eq0_terms(ident, ident, 4, g3)
            dag_c3 = {
                "A1": DAGVertex("base", value=wx),
                "A2": DAGVertex("base", value=wy),
                "I3": DAGVertex("rank_gf3_indicator", A1="A1", A2="A2", terms=t3),
            }
            r3_tr = run_gf3_dirty_pool_trial(
                F3, 4, dag_c3, "I3", 1 if (g3 == mod3_eq0(wx, wy)) else 0, seed=7320 + 2 * g2 + g3, lam=13
            )
            assert r3_tr["output_exact"] and r3_tr["full_pool_restored"]
            if r2_tr["decoded_word"] == 1 and r3_tr["decoded_word"] == 1:
                crt_hits_nc3.append((g2, g3))
    assert len(crt_hits_nc3) == 1 and (crt_hits_nc3[0][0] ^ crt_hits_nc3[0][1]) == w_true

    # ------------------------------------------------------------------------
    # T = 2^40 Parameter Comparison Table
    # Same single-level clean-bit + dirty-pool model as Probe 15!
    # ------------------------------------------------------------------------
    T40 = 1 << 40
    log2_T40 = 40
    sqrt_T40 = math.sqrt(T40)  # 1,048,576.0
    williams_bits = math.sqrt(T40 * log2_T40)  # 6,631,776.92

    def optimize_t40_clean_bits(
        wv_fn: Callable[[int], int],
        dirty_bits_fn: Callable[[int], int],
        exp_hint: float,
    ) -> Dict[str, object]:
        """Global log-grid optimizer over b in [64, 2*10^8] and balanced/q=1 epoch sizes L."""
        best: Optional[Dict[str, object]] = None
        lo = 64
        hi = 200_000_000
        for i in range(145):
            b = max(64, int(round(lo * ((hi / lo) ** (i / 144.0)))))
            w_v = max(1, wv_fn(b))
            R_vis = math.ceil(2.0 * T40 / b)
            cand_Ls = {
                max(1, int(round(((2.0 * R_vis * w_v) ** (2.0 / 3.0)) / w_v))),
                max(1, int(round(math.sqrt(R_vis)))),
                max(1, int(round(b / w_v))),
                max(1, int(round(math.sqrt(2.0 * T40 / b)))),
                1,
            }
            for L in cand_Ls:
                q = max(1, min(L, int(round(math.sqrt(L / w_v)))))
                E_ep = math.ceil(R_vis / L)
                hist_bits = L * w_v
                stack_bits = E_ep * (math.ceil(L / q) + q * w_v + 2)
                d_word = max(b, hist_bits)
                dirty_bits = dirty_bits_fn(d_word)
                total_clean = d_word + stack_bits
                cand = {
                    "b": b,
                    "w_v_bits": w_v,
                    "L_visits_per_epoch": L,
                    "q_visits_per_round": q,
                    "E_epochs": E_ep,
                    "history_bits": hist_bits,
                    "stack_bits": stack_bits,
                    "total_clean_bits": total_clean,
                    "dirty_pool_bits": dirty_bits,
                    "total_with_dirty_bits": total_clean + dirty_bits,
                }
                if best is None or int(cand["total_clean_bits"]) < int(best["total_clean_bits"]):
                    best = cand
        assert best is not None
        return best

    def dirty_gf2(d_word: int) -> int:
        m = math.ceil(math.log2(3 * d_word + 2))
        return 3 * (d_word + 1) * m

    def dirty_gf3(d_word: int) -> int:
        m = math.ceil(math.log(3 * d_word + 2) / math.log(3.0))
        return 3 * (d_word + 1) * math.ceil(m * math.log2(3.0))

    def dirty_gf5(d_word: int) -> int:
        m = math.ceil(math.log(3 * d_word + 2) / math.log(5.0))
        return 3 * (d_word + 1) * math.ceil(m * math.log2(5.0))

    def dirty_crt_gf2_gf3(d_word: int) -> int:
        return dirty_gf2(d_word) + dirty_gf3(d_word)

    def wv_mod5(b: int) -> int:
        # 1 guess bit + ceil(log2(sum_{k=0..4} binom(b, k))) + 2*log2(T)
        r5 = 1 + b + b * (b - 1) // 2 + b * (b - 1) * (b - 2) // 6 + b * (b - 1) * (b - 2) * (b - 3) // 24
        return 1 + math.ceil(math.log2(r5)) + 2 * log2_T40

    def wv_bbr_z6(b: int) -> int:
        d_sqrt = math.ceil(math.sqrt(b))
        return math.ceil(log2_sum_binom_large(b, d_sqrt)) + 2 * log2_T40

    regimes = [
        (
            "Probe 15 (GF(2)) on IP_b mod 2",
            "GF(2)",
            "b",
            Fraction(0, 1),
            lambda b: 1 + math.ceil(math.log2(b + 1)) + 2 * log2_T40,
            dirty_gf2,
        ),
        (
            "Probe 15 (GF(2)-only) on MOD_3",
            "GF(2)",
            "2^{Omega(b)} (COLLAPSES)",
            Fraction(1, 1),
            lambda b: b + 2 * log2_T40,
            dirty_gf2,
        ),
        (
            "Probe 17 (GF(3) odd-prime) on MOD_3",
            "GF(3^m)",
            "b(b+1)/2 + 1",
            Fraction(0, 1),
            lambda b: 1 + math.ceil(math.log2(b * (b + 1) // 2 + 1)) + 2 * log2_T40,
            dirty_gf3,
        ),
        (
            "Probe 17 (GF(5) odd-prime) on MOD_5",
            "GF(5^m)",
            "sum_{k<=4} binom(b, k) = O(b^4)",
            Fraction(0, 1),
            wv_mod5,
            dirty_gf5,
        ),
        (
            "Probe 15 (GF(2)-only) on F_mix",
            "GF(2)",
            "2^{Omega(b)} (COLLAPSES)",
            Fraction(1, 1),
            lambda b: b + 2 * log2_T40,
            dirty_gf2,
        ),
        (
            "Single-prime GF(3)-only on F_mix",
            "GF(3^m)",
            "Omega(2^b / b^2) (COLLAPSES)",
            Fraction(1, 1),
            lambda b: max(1, b - 2 * math.ceil(math.log2(b))) + 2 * log2_T40,
            dirty_gf3,
        ),
        (
            "Probe 17 CRT GF(2^m) x GF(3^m) on F_mix",
            "GF(2^m) x GF(3^m)",
            "max(b+1, b(b+1)/2+1) per channel",
            Fraction(0, 1),
            lambda b: 2 + math.ceil(math.log2(b + 1)) + math.ceil(math.log2(b * (b + 1) // 2 + 1)) + 2 * log2_T40,
            dirty_crt_gf2_gf3,
        ),
        (
            "Honest Z/6Z BBR on DISJ_b (hits wall!)",
            "Z/6Z BBR",
            "2^{Theta(sqrt(b) log b)} (WALL)",
            Fraction(1, 2),
            wv_bbr_z6,
            dirty_crt_gf2_gf3,
        ),
        (
            "Single-prime GF(p) on DISJ_b / EQ_b / GT_b",
            "Any GF(p)",
            "2^b or 2^b - 1 (FAILS)",
            Fraction(1, 1),
            lambda b: b + 2 * log2_T40,
            dirty_gf2,
        ),
    ]

    t40_table: List[Dict[str, object]] = []
    for label, engine, rank_str, rho, wv_fn, dirty_fn in regimes:
        exp_frac = Fraction(2, 1) / (Fraction(5, 1) - 2 * rho)
        lb_frac = Fraction(1, 1) / exp_frac
        asymp_scale = T40 ** float(exp_frac)
        concrete = optimize_t40_clean_bits(wv_fn, dirty_fn, float(exp_frac))
        beats_asymp = (exp_frac < Fraction(1, 2))
        beats_concrete = (int(concrete["total_clean_bits"]) < williams_bits)
        t40_table.append({
            "regime": label,
            "engine": engine,
            "effective_rank": rank_str,
            "rho_exact": f"{rho.numerator}/{rho.denominator}",
            "dspace_exponent_exact": f"{exp_frac.numerator}/{exp_frac.denominator}",
            "dspace_exponent_dec": round(float(exp_frac), 6),
            "dspace_lb_exact": f"{lb_frac.numerator}/{lb_frac.denominator}",
            "dspace_lb_dec": round(float(lb_frac), 4),
            "beats_williams_asymptotic": beats_asymp,
            "T_2p40_asymptotic_T_pow_exp": round(asymp_scale, 1),
            "T_2p40_asymptotic_ratio_vs_sqrtT": round(asymp_scale / sqrt_T40, 6),
            "T_2p40_concrete": concrete,
            "T_2p40_williams_sqrt_TlogT": round(williams_bits, 1),
            "T_2p40_concrete_clean_beats_williams": beats_concrete,
            "T_2p40_concrete_ratio_vs_williams": round(int(concrete["total_clean_bits"]) / williams_bits, 4),
        })

    return {
        "status": "PASS",
        "negative_controls": {
            "NC1_wrong_char2_plus_uncompute_in_GF3": {
                "inputs": {"H0": h0_1, "A1_0": a1_1, "A2_0": a2_1},
                "expected_H2": int(gt_nc1["h2"]),
                "correct_minus_uncompute": res_nc1_good,
                "wrong_plus_inner_uncompute": res_nc1_bad_inner,
                "wrong_plus_both_inner_and_outer": res_nc1_bad_both,
                "corrupted_output_and_pool_as_expected": (
                    bool(res_nc1_good["output_exact"])
                    and bool(res_nc1_good["full_pool_restored"])
                    and (not bool(res_nc1_bad_inner["output_exact"]))
                    and (not bool(res_nc1_bad_inner["non_target_restored"]))
                    and (not bool(res_nc1_bad_inner["full_pool_restored"]))
                    and (not bool(res_nc1_bad_both["output_exact"]))
                    and (not bool(res_nc1_bad_both["full_pool_restored"]))
                ),
            },
            "NC2_truncate_gf3_symmetric_rank_11_to_10": {
                "inputs": {"H0": h0_2, "A1_0": a1_2, "A2_0": a2_2},
                "expected_H2": int(gt_nc2["h2"]),
                "raw_mod3_b4_trunc10_errors_out_of_256": trunc10_errors_256,
                "full_rank11_trial": res_nc2_full,
                "trunc_rank10_trial": res_nc2_trunc,
                "corrupted_as_expected": (
                    bool(res_nc2_full["output_exact"])
                    and bool(res_nc2_full["full_pool_restored"])
                    and (not bool(res_nc2_trunc["output_exact"]))
                    and bool(res_nc2_trunc["full_pool_restored"])
                    and trunc10_errors_256 == 16
                ),
            },
            "NC3_fmix_truncated_single_prime_vs_crt": {
                "b4_exact_ranks": {"rank_GF2": r2_fmix4, "rank_GF3": r3_fmix4},
                "b4_gf2_trunc_errors_out_of_256": gf2_trunc_errors_b4,
                "b4_gf3_trunc_errors_out_of_256": gf3_trunc_errors_b4,
                "b6_exact_ranks": {"rank_GF2": r2_fmix6, "rank_GF3": r3_fmix6},
                "b6_gf2_trunc_errors_out_of_4096": gf2_trunc_errors_b6,
                "b6_gf3_trunc_errors_out_of_4096": gf3_trunc_errors_b6,
                "b6_crt_channel_ranks": {"gf2_terms": 7, "gf3_terms": 22},
                "live_witness_b4": {"x": wx, "y": wy, "true_fmix": w_true, "gf2_trunc5_pred": w_pred5},
                "live_gf2_trunc5_trial": res_nc3_gf2_trunc5,
                "live_crt_exact_hit": list(crt_hits_nc3[0]),
                "live_crt_exact_output": (crt_hits_nc3[0][0] ^ crt_hits_nc3[0][1]),
                "separation_verified": (
                    (not bool(res_nc3_gf2_trunc5["output_exact"]))
                    and (crt_hits_nc3[0][0] ^ crt_hits_nc3[0][1]) == w_true
                    and gf2_trunc_errors_b6[22] > 0
                    and gf3_trunc_errors_b6[22] > 0
                ),
            },
        },
        "T_2p40_comparison_table": t40_table,
    }


# ============================================================================
# 9. Hygiene Gate & Main Entrypoint
# ============================================================================

def check_hygiene() -> Dict[str, object]:
    non_ascii: List[str] = []
    em_dashes: List[str] = []
    for fname in ("probe17_odd_prime_gfp_and_crt_lemma5.py", "probe17_results.json"):
        p = ROOT / fname
        if p.exists():
            raw = p.read_bytes()
            if any(byte >= 128 for byte in raw):
                non_ascii.append(fname)
            if b"\xe2\x80\x94" in raw:
                em_dashes.append(fname)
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
        "zero_em_dash_ok": (len(em_dashes) == 0),
        "frame_lint_rc": rc,
        "frame_lint_output": lint_out,
    }


def main() -> int:
    t0 = time.perf_counter()
    exp17a = run_exp17a_gf3_odd_prime_lemma5()
    t1 = time.perf_counter()
    exp17b = run_exp17b_crt_fmix_lemma5()
    t2 = time.perf_counter()
    exp17c = run_exp17c_rank_and_bbr_audit()
    t3 = time.perf_counter()
    exp17d = run_exp17d_negative_controls_and_table()
    t4 = time.perf_counter()

    out_path = ROOT / "probe17_results.json"
    payload: Dict[str, object] = {
        "probe": "Stage N32 Probe 17: Odd-Prime GF(3^3) & Multi-Prime CRT GF(2^4) x GF(3^3) Additive Lemma 5",
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "runtime_sec": {
            "exp17a": round(t1 - t0, 4),
            "exp17b": round(t2 - t1, 4),
            "exp17c": round(t3 - t2, 4),
            "exp17d": round(t4 - t3, 4),
            "total": round(t4 - t0, 4),
        },
        "exp17a_gf3_odd_prime_lemma5": exp17a,
        "exp17b_crt_gf2_gf3_fmix_lemma5": exp17b,
        "exp17c_exact_gfp_rank_and_bbr_audit": exp17c,
        "exp17d_negative_controls_and_t40_table": exp17d,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    hygiene = check_hygiene()
    payload["hygiene"] = hygiene
    payload["runtime_sec"]["total_with_hygiene"] = round(time.perf_counter() - t0, 4)  # type: ignore[index]
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    assert hygiene["pure_ascii_ok"], "Non-ASCII bytes detected!"
    assert hygiene["zero_em_dash_ok"], "Em-dash detected!"
    assert hygiene["frame_lint_rc"] == 0, f"frame_lint.py failed: {hygiene['frame_lint_output']}"

    print(f"[Probe 17] PASS in {payload['runtime_sec']['total_with_hygiene']}s "
          f"(17A={payload['runtime_sec']['exp17a']}s, 17B={payload['runtime_sec']['exp17b']}s, "
          f"17C={payload['runtime_sec']['exp17c']}s, 17D={payload['runtime_sec']['exp17d']}s)")

    a2 = exp17a["exp17a2_balanced_2epoch_mod3_tm"]
    c3 = a2["cases_0_to_4_firing_terms"][3]
    print(
        f"  Exp 17A (GF(3^3) +/- Lemma 5): axioms=OK, Fermat_768=OK (9/9 live), "
        f"E=2 MOD_3 TM 15/15 H2 + A1_2/A2_2 exact={a2['all_exact_and_restored']}, "
        f"H2_calls={c3['H2_dirty_pool_runs'][0]['total_add_calls']}, "
        f"A1_2_calls={c3['full_output_block_checks']['A1_2']['total_add_calls']}"
    )
    print(
        f"  Exp 17B (CRT GF(2^4)xGF(3^3) F_mix): 12/12 exact+both_restored="
        f"{exp17b['all_12_runs_exact_and_both_pools_restored']}, "
        f"sbox_F_mix_16x16=(GF2:{exp17b['concrete_sbox_fmix_16x16_ranks']['rank_GF2']}, "
        f"GF3:{exp17b['concrete_sbox_fmix_16x16_ranks']['rank_GF3']})"
    )
    b8 = exp17c["exact_gfp_rank_table_b4_to_b8"][-1]["functions"]
    print(
        f"  Exp 17C (b=8, dim=256 exact ranks GF2/GF3/GF5): "
        f"IP=({b8['IP_b_mod2']['rank_GF2']},{b8['IP_b_mod2']['rank_GF3']},{b8['IP_b_mod2']['rank_GF5']}), "
        f"MOD3=({b8['MOD3_eq0']['rank_GF2']},{b8['MOD3_eq0']['rank_GF3']},{b8['MOD3_eq0']['rank_GF5']}), "
        f"MOD5=({b8['MOD5_eq0']['rank_GF2']},{b8['MOD5_eq0']['rank_GF3']},{b8['MOD5_eq0']['rank_GF5']}), "
        f"F_mix=({b8['F_mix_IP2_xor_MOD3']['rank_GF2']},{b8['F_mix_IP2_xor_MOD3']['rank_GF3']},{b8['F_mix_IP2_xor_MOD3']['rank_GF5']}), "
        f"DISJ=({b8['DISJ_b']['rank_GF2']},{b8['DISJ_b']['rank_GF3']},{b8['DISJ_b']['rank_GF5']}), "
        f"EQ=({b8['EQ_b']['rank_GF2']},{b8['EQ_b']['rank_GF3']},{b8['EQ_b']['rank_GF5']}), "
        f"GT=({b8['GT_b']['rank_GF2']},{b8['GT_b']['rank_GF3']},{b8['GT_b']['rank_GF5']})"
    )
    nc = exp17d["negative_controls"]
    print(
        f"  Exp 17D (NCs): NC1_wrong_sign={nc['NC1_wrong_char2_plus_uncompute_in_GF3']['corrupted_output_and_pool_as_expected']}, "
        f"NC2_trunc10={nc['NC2_truncate_gf3_symmetric_rank_11_to_10']['corrupted_as_expected']}, "
        f"NC3_fmix_trunc_vs_crt={nc['NC3_fmix_truncated_single_prime_vs_crt']['separation_verified']} "
        f"(b=6@rk22 errs: GF2={nc['NC3_fmix_truncated_single_prime_vs_crt']['b6_gf2_trunc_errors_out_of_4096'][22]}/4096, "
        f"GF3={nc['NC3_fmix_truncated_single_prime_vs_crt']['b6_gf3_trunc_errors_out_of_4096'][22]}/4096)"
    )
    print(
        f"  Hygiene: ascii={hygiene['pure_ascii_ok']}, zero_em_dash={hygiene['zero_em_dash_ok']}, "
        f"frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
