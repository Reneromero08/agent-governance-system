#!/usr/bin/env python3
"""
verify_n35_dadapt_crossprime_and_gapdisj.py

Stage N35 Verification Mode: Unified Executable Verification Suite for
The D_adapt Adaptive-Depth Dichotomy via Single-Field ReadCleanBit Streaming
Lemma 5, the Multi-Epoch Cross-Prime Barrier (Probe 18), and Full Intra-Epoch
Adaptive Single-Field GF(2^m) Subsampling on Dense Incompressible GapDISJ,
GapMAJ, and GHD (Probe 19) -- Establishing Axis 10 of the Wall-2 Fortress
(Python 3 stdlib only, pure 7-bit ASCII, zero DAG-vertex memoization).

FRAME: bridge
CARRIER: catalytic_tape
REPRO: systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n35_dadapt_crossprime_and_gapdisj.py
CONSTRUCTION INPUTS:
  - Exact characteristic-2 finite fields GF(2^m) (m in {4, 5, 6, 7, 8}) with
    Rabin irreducibility verification, Lemma 3 homogeneous lookup extensions,
    Lemma 4 top-coefficient extraction weights omega_D(s), bitplane-packed
    lookup2 (using GF(2)[x] parity-XOR polynomial reduction tables) and sparse
    grouped-3+3 / bitplane lookup1 evaluators (cross-validated bit-for-bit
    against naive references), plus exact odd-prime finite field GF(3^3)
    (order 27, x^3 + 2x + 1 over GF(3)) with signed +lam / -lam uncomputation.
  - ZERO-MEMOIZATION shared 3-register dirty-pool GF(2^4) ReadCleanBit
    Streaming Lemma 5 evaluator (Exp 1A) executing genuine E = 2 adaptive-layer
    K_{2,2} (L_eff = 4 = m_sub * q_sub, m_sub = 2, q_sub = 2) dense
    incompressible b = 6 nonlinear 2-tape TMs with bijective degree-5 S-box
    layer-boundary updates on DISJ_6 and MAJ_6, using O(log b) clean scratch
    (9 bits for DISJ_6, 11 bits for MAJ_6) and bit-for-bit pool restoration
    after every ReadCleanBit call.
  - Pure-Nat positive-difference coprime Bezout verifier, exhaustive additive
    and unital zero-homomorphism verifier Hom(GF(2^4), GF(3^3)) = {0} and
    Hom(GF(3^3), GF(2^4)) = {0}, Z/6Z orthogonal idempotents e2 * e3 = 0,
    GF(2^4) x GF(3^3) componentwise polynomial splitting with explicit (0, 0)
    vs (0, 1) witness, and 4 live zero-memo intra-epoch feedback engines
    (IP_4 over GF(2^4), MOD_3 over GF(3^3), ReadCleanBit DISJ_6, and tandem
    CRT GF(2^4) x GF(3^3) F_mix) with subtraction-free Delta_r Delta_q audits.
  - ZERO-MEMOIZATION shared 3-register dirty-pool single-field GF(2^4) /
    GF(2^5) explicit-seed subsampling unique-witness (u = x_S in Fin(2^s))
    Lemma 5 evaluator (Exp 1C) on genuine E = 2 fully intra-epoch adaptive
    (D_adapt = T, all 5 Stage N29 axes saturated) dense balanced b = 12 blocks
    (|x| = |y| = 6 = b/2) for GapDISJ_{12, 3} (one-sided coRPSPACE),
    GapMAJ_{12, 3}, and GHD_{12, 3} (two-sided BPSPACE), guaranteeing count == 1
    ALWAYS, 0 mod-2 cancellations, and z_* == 1.
  - Exact pure-Nat Binomial-Square Chernoff and Bernoulli amplification
    verifier (zero reals, zero exp), adaptive multi-epoch first-divergence
    coupling simulator, GF(2^7) k-wise independent seed compressor, 5 sharp
    negative controls (NC1..NC5), and T = 2^40 10-Axis phase-transition
    optimizer cross-checked bit-for-bit against Probe 18 and Probe 19 JSONs.
VERIFICATION INPUTS:
  - Exp 1 (Live Zero-Memo Catalytic Dirty-Pool Lemma 5 Cross-Verification):
      (1A) DSPACE ReadCleanBit GF(2^4) streaming on DISJ_6 (GF2/GF3 rank 64/64)
           and MAJ_6 (GF2/GF3 rank 35/21): 9/9 live E = 2 H2 runs + 4 output
           blocks (A1_1, A2_1) for DISJ_6 and 9/9 live E = 2 H2 runs + 4 output
           blocks for MAJ_6, rcb_scratch = 9b (DISJ_6), 100% exact, z_* == 1,
           mid-run SHA-256 mutation, 100% SHA-256 restoration, b-sweep
           O(log b) scratch, and non-adaptive Delta_m Delta_q = [0,0,0,0,0,0].
      (1B) Multi-Epoch Cross-Prime Barrier & Live 4-Engine Delta_r Delta_q
           Dichotomy: pure-Nat Bezout, Hom(GF(2^4), GF(3^3)) = {0}, Z/6Z
           e2 * e3 = 0, (0, 0) vs (0, 1) componentwise splitting witness, plus
           live E = 1 (48 runs) + E = 2 (grid + 3 seeds on flagship E=2,r=2,q=2
           across all 4 engines) verifying exact subtraction-free Delta_r Delta_q:
           IP_4 [0,0,0,0,0,0], MOD_3 [0,0,0,0,0,0], ReadCleanBit [2,2,2,2,2,2],
           and CRT F_mix [4,4,4,4,4,4].
      (1C) Full Intra-Epoch Adaptive D_adapt = T Single-Field GF(2^4)/GF(2^5)
           u = x_S Subsampling on Dense GapDISJ, GapMAJ, GHD: GapDISJ_{12,3}
           0/45,760 + 0/2,000 FP (true one-sided coRPSPACE), 9/9 live E=2 H2
           + A1_1/A2_1 + q=2 (4,096/4,096 + 12/12 live); GapMAJ_{12,3} (GF(2^4))
           & GHD_{12,3} (GF(2^5)) 12/12 live E=2 H2 (6+6) + 4 blocks; all exact,
           count == 1, 0 cancellations, z_* == 1, 100% SHA-256 restored.
  - Exp 2 (Pure-Nat Binomial-Square Chernoff, First-Divergence Coupling,
           k-Wise Seeds & 5 Sharp Negative Controls):
      (2A) Exhaustive pure-Nat Binomial-Square Chernoff & Bernoulli audit
           (BadCount(2m) <= (b^2 - 4g^2)^m, BadCount(2m+1) <= b_0*(b^2 - 4g^2)^m,
           (A+d)^r >= 2*A^r, 3*T*BadCount <= b^s) + adaptive multi-epoch audit
           (T in {32,64,128,256}, b=128, g=32, 500 seeds: 0/10,000 all-disjoint
           FP, 0 first-divergence coupling violations) + GF(2^7) k-wise seeds
           (28-84 bits = O(log^2 T)).
      (2B) 5/5 Sharp Negative Controls (NC1..NC5), all triggering cleanly and
           deterministically.
  - Exp 3 (T = 2^40 Unified 10-Axis Phase-Transition Table vs Williams
           6,631,776.9 bits -- 100% Bit-Exact Probe 18 & Probe 19 Parity):
      Exact D_adapt curve (RCB, CRT F_mix, IP_b, MOD_3), exact GapDISJ
      (coRPSPACE) & GapMAJ/GHD (BPSPACE) curves, Saks-Zhou T^{3/5} non-DSPACE
      boundary, N18 T^{2/3}, Williams 6,631,776.9 baseline, and 10-Axis
      Wall-2 Fortress shrinkage verification.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import multiprocessing
import os
import random
import subprocess
import sys
import time
import traceback
from fractions import Fraction
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)

IRREDUCIBLE_POLYS_GF2: Dict[int, int] = {
    4: 0x13,   # x^4 + x + 1
    5: 0x25,   # x^5 + x^2 + 1
    6: 0x43,   # x^6 + x + 1
    7: 0x83,   # x^7 + x + 1
    8: 0x11B,  # x^8 + x^4 + x^3 + x + 1
}


# ============================================================================
# 0. Shared Pure-Stdlib Primitives, Finite Fields GF(2^m) & GF(3^3), S-Boxes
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


def popcount_ip(x: int, y: int) -> int:
    return (x & y).bit_count()


def disj_pred(x: int, y: int) -> int:
    return 1 if (x & y) == 0 else 0


def maj_pred(x: int, y: int, threshold: int = 3) -> int:
    return 1 if (x & y).bit_count() >= threshold else 0


def ip_mod2(x: int, y: int) -> int:
    return (x & y).bit_count() & 1


def mod3_eq0(x: int, y: int) -> int:
    return 1 if ((x & y).bit_count() % 3 == 0) else 0


def fmix_pred(x: int, y: int) -> int:
    return ip_mod2(x, y) ^ mod3_eq0(x, y)


def anf_degree(truth: Sequence[int], n_bits: int) -> int:
    """Exact Algebraic Normal Form (ANF) degree over GF(2)."""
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


def gf3_rank_from_binary_rows(rows: Sequence[int]) -> int:
    """Exact bit-sliced GF(3) rank of a 0/1 matrix given as integer row bitsets."""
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
    """Exact characteristic-2 finite field GF(2^m) with Rabin check and fast tables."""

    def __init__(self, m: int) -> None:
        if m not in IRREDUCIBLE_POLYS_GF2:
            raise ValueError(f"Unsupported GF(2^m) degree m={m}")
        self.p = 2
        self.m = m
        self.order = 1 << m
        self.bits_per_elem = m
        self.poly = IRREDUCIBLE_POLYS_GF2[m]
        assert verify_irreducible_gf2(self.poly, m), f"Poly {hex(self.poly)} not irreducible for m={m}"
        self.mul_tbl: List[List[int]] = [
            [poly_mul_mod_gf2(a, b, self.poly) for b in range(self.order)]
            for a in range(self.order)
        ]
        self.inv_tbl: List[int] = [0] * self.order
        for a in range(1, self.order):
            inv_a = 0
            for b in range(1, self.order):
                if self.mul_tbl[a][b] == 1:
                    inv_a = b
                    break
            assert inv_a != 0
            self.inv_tbl[a] = inv_a
        self.basis_prod: List[List[int]] = [
            [poly_mul_mod_gf2(1 << p1, 1 << p2, self.poly) for p2 in range(m)]
            for p1 in range(m)
        ]
        # Exact polynomial reduction table for degree <= 2m - 2 (used by bitplane lookup2!)
        self.red_tbl: List[int] = [poly_mod_gf2(c, self.poly) for c in range(1 << (2 * m - 1))]
        self.pow6_tbl: List[int] = [self.pow(a, 6) for a in range(self.order)]
        self.pair_to_planes: Optional[List[int]] = None
        if m in (4, 5):
            # Pack pair (v0, v1) into m 64-bit bitplanes at bit positions 0 and 1
            p2p: List[int] = [0] * (self.order * self.order)
            for v0 in range(self.order):
                b0 = 0
                for p_i in range(m):
                    if (v0 >> p_i) & 1:
                        b0 |= (1 << (64 * p_i))
                base_idx = v0 << m
                for v1 in range(self.order):
                    val = b0
                    for p_i in range(m):
                        if (v1 >> p_i) & 1:
                            val |= (2 << (64 * p_i))
                    p2p[base_idx | v1] = val
            self.pair_to_planes = p2p
        self._omega_cache: Dict[int, List[int]] = {}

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
        """Lemma 4 weights omega_D(s) = (prod_{u != s} (s - u))^{-1} over S_D = [0..D]."""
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

    def basis_values_prefix(self, z_vec: Sequence[int], n_bits: int, z_star_idx: int) -> List[int]:
        """Lemma 3 Eq. (1): B_u(z) = prod_{ell=0..n_bits-1} (z_ell if u_ell else z_* - z_ell)."""
        z_star = z_vec[z_star_idx]
        mul_tbl = self.mul_tbl
        if n_bits == 1:
            z1 = z_vec[0]
            return [z_star ^ z1, z1]
        if n_bits == 2:
            z0_1 = z_vec[0]; z0_0 = z_star ^ z0_1
            z1_1 = z_vec[1]; z1_0 = z_star ^ z1_1
            m0 = mul_tbl[z1_0]; m1 = mul_tbl[z1_1]
            return [m0[z0_0], m0[z0_1], m1[z0_0], m1[z0_1]]
        if n_bits == 4:
            z0_1 = z_vec[0]; z0_0 = z_star ^ z0_1
            z1_1 = z_vec[1]; z1_0 = z_star ^ z1_1
            z2_1 = z_vec[2]; z2_0 = z_star ^ z2_1
            z3_1 = z_vec[3]; z3_0 = z_star ^ z3_1
            r0 = mul_tbl[z1_0]; r1 = mul_tbl[z1_1]
            l0, l1, l2, l3 = r0[z0_0], r0[z0_1], r1[z0_0], r1[z0_1]
            s0 = mul_tbl[z3_0]; s1 = mul_tbl[z3_1]
            h0, h1, h2, h3 = s0[z2_0], s0[z2_1], s1[z2_0], s1[z2_1]
            mh0, mh1, mh2, mh3 = mul_tbl[h0], mul_tbl[h1], mul_tbl[h2], mul_tbl[h3]
            return [
                mh0[l0], mh0[l1], mh0[l2], mh0[l3],
                mh1[l0], mh1[l1], mh1[l2], mh1[l3],
                mh2[l0], mh2[l1], mh2[l2], mh2[l3],
                mh3[l0], mh3[l1], mh3[l2], mh3[l3],
            ]
        if n_bits == 6:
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
        for ell in range(n_bits):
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

    def basis_values(self, z_vec: Sequence[int], d: int) -> List[int]:
        return self.basis_values_prefix(z_vec, d, d)

    def basis_planes6(self, z_vec: Sequence[int]) -> Tuple[int, ...]:
        """Compute m 64-bit bitplanes of basis_values(z_vec, 6) directly via pair_to_planes."""
        mul_tbl = self.mul_tbl
        p2p = self.pair_to_planes
        assert p2p is not None
        sh = self.m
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
        P = 0
        for hi_idx, hv in enumerate(hi):
            row = mul_tbl[hv]
            chunk = (
                p2p[(row[l0] << sh) | row[l1]]
                | (p2p[(row[l2] << sh) | row[l3]] << 2)
                | (p2p[(row[l4] << sh) | row[l5]] << 4)
                | (p2p[(row[l6] << sh) | row[l7]] << 6)
            )
            P |= (chunk << (hi_idx << 3))
        mask64 = 0xFFFFFFFFFFFFFFFF
        if sh == 4:
            return (P & mask64, (P >> 64) & mask64, (P >> 128) & mask64, P >> 192)
        return (
            P & mask64,
            (P >> 64) & mask64,
            (P >> 128) & mask64,
            (P >> 192) & mask64,
            P >> 256,
        )

    def verify_axioms(self) -> Dict[str, object]:
        for a in range(1, self.order):
            assert self.mul_tbl[a][self.inv_tbl[a]] == 1
        rng = random.Random(3500 + self.m)
        z_vec = [rng.randrange(self.order) for _ in range(7)]
        for nb in (1, 2, 4, 6):
            if nb < self.order:
                bv = self.basis_values_prefix(z_vec, nb, 6)
                s = 0
                for v in bv:
                    s ^= v
                assert s == self.pow(z_vec[6], nb)
        for deg in (1, 2, 4, 6):
            if deg < self.order:
                w = self.top_coeff_weights(deg)
                a_v = rng.randrange(self.order)
                v_v = rng.randrange(1, self.order)
                acc = 0
                for s in range(deg + 1):
                    acc ^= self.mul(w[s], self.pow(a_v ^ self.mul(s, v_v), deg))
                assert acc == self.pow(v_v, deg)
        return {
            "field": f"GF(2^{self.m})",
            "m": self.m,
            "order": self.order,
            "poly_hex": hex(self.poly),
            "irreducible_verified": True,
            "lemma3_pou_verified": True,
            "lemma4_top_coeff_verified": True,
            "axioms_ok": True,
        }


class GF3Cube:
    """Exact odd-prime finite field GF(3^3) (order 27, x^3 + 2x + 1 over GF(3))."""

    def __init__(self) -> None:
        self.p = 3
        self.m = 3
        self.order = 27
        self.bits_per_elem = 5
        self.poly_str = "x^3 + 2x + 1 over GF(3)"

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
                c0 = (a0 * b0) % 3
                c1 = (a0 * b1 + a1 * b0) % 3
                c2 = (a0 * b2 + a1 * b1 + a2 * b0) % 3
                c3 = (a1 * b2 + a2 * b1) % 3
                c4 = (a2 * b2) % 3
                c2 = (c2 + c4) % 3
                c1 = (c1 + 2 * c4) % 3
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
            assert inv_a != 0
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

    def basis_values_prefix(self, z_vec: Sequence[int], n_bits: int, z_star_idx: int) -> List[int]:
        z_star = z_vec[z_star_idx]
        sub_row = self.sub_tbl[z_star]
        mul_tbl = self.mul_tbl
        if n_bits == 1:
            z1 = z_vec[0]
            return [sub_row[z1], z1]
        if n_bits == 4:
            z0_1 = z_vec[0]; z0_0 = sub_row[z0_1]
            z1_1 = z_vec[1]; z1_0 = sub_row[z1_1]
            z2_1 = z_vec[2]; z2_0 = sub_row[z2_1]
            z3_1 = z_vec[3]; z3_0 = sub_row[z3_1]
            r0 = mul_tbl[z1_0]; r1 = mul_tbl[z1_1]
            l0, l1, l2, l3 = r0[z0_0], r0[z0_1], r1[z0_0], r1[z0_1]
            s0 = mul_tbl[z3_0]; s1 = mul_tbl[z3_1]
            h0, h1, h2, h3 = s0[z2_0], s0[z2_1], s1[z2_0], s1[z2_1]
            mh0, mh1, mh2, mh3 = mul_tbl[h0], mul_tbl[h1], mul_tbl[h2], mul_tbl[h3]
            return [
                mh0[l0], mh0[l1], mh0[l2], mh0[l3],
                mh1[l0], mh1[l1], mh1[l2], mh1[l3],
                mh2[l0], mh2[l1], mh2[l2], mh2[l3],
                mh3[l0], mh3[l1], mh3[l2], mh3[l3],
            ]
        vals = [1]
        for ell in range(n_bits):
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
        for a in range(27):
            assert self.add(a, self.neg(a)) == 0
            assert self.add(self.add(a, a), a) == 0
            if a != 0:
                assert self.neg(a) != a
                assert self.mul(a, self.inv(a)) == 1
        rng = random.Random(3503)
        for deg in (1, 2, 3, 5, 7, 13):
            w = self.top_coeff_weights(deg)
            a_v = rng.randrange(27)
            v_v = rng.randrange(1, 27)
            acc = 0
            for s in range(deg + 1):
                acc = self.add(acc, self.mul(w[s], self.pow(self.add(a_v, self.mul(s, v_v)), deg)))
            assert acc == self.pow(v_v, deg)
        return {
            "field": "GF(3^3)",
            "order": 27,
            "poly": self.poly_str,
            "axioms_ok": True,
        }


# Singleton shared field instances (pure mathematical constants)
GF2_4 = GF2m(4)
GF2_5 = GF2m(5)
GF2_6 = GF2m(6)
GF2_7 = GF2m(7)
GF3_3 = GF3Cube()


def make_aes_sbox_6(salt: int) -> List[int]:
    """Bijective degree-5 (b - 1 = 5) nonlinear S-box on {0,1}^6 via GF(2^6) inverse."""
    c_in = ((salt * 19 + 11) & 0x3F)
    c_out = ((salt * 29 + 21) & 0x3F)
    out: List[int] = []
    for x in range(64):
        xs = x ^ c_in
        inv_x = 0 if xs == 0 else GF2_6.inv_tbl[xs]
        r1 = ((inv_x << 1) | (inv_x >> 5)) & 0x3F
        r2 = ((inv_x << 2) | (inv_x >> 4)) & 0x3F
        r3 = ((inv_x << 3) | (inv_x >> 3)) & 0x3F
        r4 = ((inv_x << 4) | (inv_x >> 2)) & 0x3F
        y = (inv_x ^ r1 ^ r2 ^ r3 ^ r4 ^ c_out) & 0x3F
        out.append(y)
    assert len(set(out)) == 64
    for ell in range(6):
        deg = anf_degree([(v >> ell) & 1 for v in out], 6)
        assert deg == 5, f"Expected ANF degree 5 for b=6 S-box, got {deg}"
    return out


def make_aes_sbox_4(salt: int) -> List[int]:
    """Bijective degree-3 (b - 1 = 3) nonlinear S-box on {0,1}^4 via GF(2^4) inverse."""
    c_in = ((salt * 5 + 3) & 0xF)
    c_out = ((salt * 7 + 5) & 0xF)
    out: List[int] = []
    for x in range(16):
        xs = x ^ c_in
        inv_x = 0 if xs == 0 else GF2_4.inv_tbl[xs]
        y = ((inv_x << 1) | (inv_x >> 3)) & 0xF
        y ^= ((y & 1) << 2) ^ (((y >> 1) & 1) << 3)
        out.append((y ^ c_out) & 0xF)
    assert len(set(out)) == 16
    for ell in range(4):
        deg = anf_degree([(v >> ell) & 1 for v in out], 4)
        assert deg == 3, f"Expected ANF degree 3 for b=4 S-box, got {deg}"
    return out


def make_aes_style_sbox(b: int, salt: int = 0) -> List[int]:
    """Deterministic bijective nonlinear S-box on {0,1}^b (Probe 19 convention)."""
    F = GF2_6 if b == 6 else (GF2_4 if b == 4 else GF2m(b))
    mask = (1 << b) - 1
    out: List[int] = []
    shift1 = 1
    shift2 = 2 if b >= 5 else 1
    c_const = (0x5 ^ (salt * 3 + 1)) & mask
    for x in range(1 << b):
        xs = x ^ ((salt * 5 + 3) & mask)
        inv_x = 0 if xs == 0 else F.inv_tbl[xs]
        rot = ((inv_x << shift1) | (inv_x >> (b - shift1))) & mask
        y = rot ^ ((rot << shift2) & mask)
        out.append((y ^ c_const) & mask)
    assert len(set(out)) == (1 << b), f"S-box not bijective for b={b}, salt={salt}"
    return out


# Static bitplane & sparse truth-table packers (pure static table views, ZERO runtime memo!)

def precompute_truth2d_packed_rows(
    truth_2d: Sequence[Sequence[int]], d1: int, d2: int, d_out: int
) -> List[int]:
    """Pack row_mask[u][ell] (ell = 0..d_out-1) into ONE (d_out * 2^d2)-bit int per u."""
    n1 = 1 << d1
    n2 = 1 << d2
    packed_rows: List[int] = [0] * n1
    for u in range(n1):
        row = truth_2d[u]
        val = 0
        for ell in range(d_out):
            shift_base = ell * n2
            rm = 0
            for v in range(n2):
                if (row[v] >> ell) & 1:
                    rm |= (1 << v)
            val |= (rm << shift_base)
        packed_rows[u] = val
    return packed_rows


def precompute_truth1d_bitmasks(truth_words: Sequence[int], d_out: int) -> Tuple[int, ...]:
    """Pack 1D truth table into d_out integer bitmasks (bit u = (truth_words[u] >> ell) & 1)."""
    masks: List[int] = []
    for ell in range(d_out):
        rm = 0
        for u, w in enumerate(truth_words):
            if (w >> ell) & 1:
                rm |= (1 << u)
        masks.append(rm)
    return tuple(masks)


def precompute_truth1d_nibbles6(truth_words: Sequence[int]) -> Tuple[Tuple[Tuple[int, int], ...], ...]:
    """Pack 64-entry 6-bit 1D truth table into 6x8 nibble pairs (m_lo, m_hi) for 4+4 lookup1_vec."""
    out: List[Tuple[Tuple[int, int], ...]] = []
    for ell in range(6):
        row: List[Tuple[int, int]] = []
        for h in range(8):
            m_lo = 0
            m_hi = 0
            base = h << 3
            for j in range(4):
                if (truth_words[base + j] >> ell) & 1:
                    m_lo |= (1 << j)
                if (truth_words[base + 4 + j] >> ell) & 1:
                    m_hi |= (1 << j)
            row.append((m_lo, m_hi))
        out.append(tuple(row))
    return tuple(out)


def eval_lookup1_vec_nibbles6_gf2(
    field: GF2m,
    nibs: Tuple[Tuple[Tuple[int, int], ...], ...],
    z_vec: Sequence[int],
) -> List[int]:
    """Exact 4+4 nibble algebraic lookup1_vec for d = 6 (3x faster than bitplane, ZERO memo!)."""
    mul_tbl = field.mul_tbl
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
    l01 = l0 ^ l1; l23 = l2 ^ l3
    la = (
        0, l0, l1, l01, l2, l0 ^ l2, l1 ^ l2, l01 ^ l2,
        l3, l0 ^ l3, l1 ^ l3, l01 ^ l3, l23, l0 ^ l23, l1 ^ l23, l01 ^ l23,
    )
    l45 = l4 ^ l5; l67 = l6 ^ l7
    lb = (
        0, l4, l5, l45, l6, l4 ^ l6, l5 ^ l6, l45 ^ l6,
        l7, l4 ^ l7, l5 ^ l7, l45 ^ l7, l67, l4 ^ l67, l5 ^ l67, l45 ^ l67,
    )
    r0_4 = mul_tbl[z0_4]; r1_4 = mul_tbl[z1_4]
    w0, w1, w2, w3 = r0_4[z0_3], r0_4[z1_3], r1_4[z0_3], r1_4[z1_3]
    r0_5 = mul_tbl[z0_5]; r1_5 = mul_tbl[z1_5]
    mh0 = mul_tbl[r0_5[w0]]; mh1 = mul_tbl[r0_5[w1]]
    mh2 = mul_tbl[r0_5[w2]]; mh3 = mul_tbl[r0_5[w3]]
    mh4 = mul_tbl[r1_5[w0]]; mh5 = mul_tbl[r1_5[w1]]
    mh6 = mul_tbl[r1_5[w2]]; mh7 = mul_tbl[r1_5[w3]]

    out = [0] * 7
    for ell in range(6):
        n0, n1, n2, n3, n4, n5, n6, n7 = nibs[ell]
        out[ell] = (
            mh0[la[n0[0]] ^ lb[n0[1]]]
            ^ mh1[la[n1[0]] ^ lb[n1[1]]]
            ^ mh2[la[n2[0]] ^ lb[n2[1]]]
            ^ mh3[la[n3[0]] ^ lb[n3[1]]]
            ^ mh4[la[n4[0]] ^ lb[n4[1]]]
            ^ mh5[la[n5[0]] ^ lb[n5[1]]]
            ^ mh6[la[n6[0]] ^ lb[n6[1]]]
            ^ mh7[la[n7[0]] ^ lb[n7[1]]]
        )
    out[6] = field.pow6_tbl[zs]
    return out


def truth_bits_to_ones(truth_bits: Sequence[int]) -> Tuple[int, ...]:
    return tuple(u for u, bit in enumerate(truth_bits) if bit)


def group_ones_by_hi3(ones_idx: Sequence[int]) -> Tuple[Tuple[int, Tuple[int, ...]], ...]:
    """Group 6-bit indices u = (hi << 3) | lo by hi in 0..7 for exact 3+3 sparse lookup1."""
    buckets: List[List[int]] = [[] for _ in range(8)]
    for u in ones_idx:
        buckets[u >> 3].append(u & 7)
    return tuple((h, tuple(ls)) for h, ls in enumerate(buckets) if ls)


def vec_to_bitplanes_gf2(vals: Sequence[int], m: int) -> List[int]:
    if m == 4:
        p0 = p1 = p2 = p3 = 0
        bit = 1
        for v in vals:
            if v:
                if v & 1:
                    p0 |= bit
                if v & 2:
                    p1 |= bit
                if v & 4:
                    p2 |= bit
                if v & 8:
                    p3 |= bit
            bit <<= 1
        return [p0, p1, p2, p3]
    if m == 5:
        p0 = p1 = p2 = p3 = p4 = 0
        bit = 1
        for v in vals:
            if v:
                if v & 1:
                    p0 |= bit
                if v & 2:
                    p1 |= bit
                if v & 4:
                    p2 |= bit
                if v & 8:
                    p3 |= bit
                if v & 16:
                    p4 |= bit
            bit <<= 1
        return [p0, p1, p2, p3, p4]
    planes = [0] * m
    bit = 1
    for v in vals:
        if v:
            for p in range(m):
                if (v >> p) & 1:
                    planes[p] |= bit
        bit <<= 1
    return planes


def eval_lookup2_bitplane_gf2(
    field: GF2m,
    packed_rows: Sequence[int],
    z1: Sequence[int],
    z2: Sequence[int],
    d1: int,
    d2: int,
    d_out: int,
    d_pool: int,
) -> List[int]:
    """Exact bitplane-packed lookup2 using parity-XOR polynomial reduction (ZERO memo!)."""
    m = field.m
    n2 = 1 << d2
    mask_n2 = (1 << n2) - 1
    b1 = field.basis_values_prefix(z1, d1, d_pool)
    b2 = field.basis_values_prefix(z2, d2, d_pool)
    b1_sum = field.pow(z1[d_pool], d1)
    b2_sum = field.pow(z2[d_pool], d2)
    red_tbl = field.red_tbl
    out = [0] * (d_pool + 1)

    if m == 4:
        tp0 = tp1 = tp2 = tp3 = 0
        for u, b1u in enumerate(b1):
            if b1u:
                pr = packed_rows[u]
                if b1u & 1:
                    tp0 ^= pr
                if b1u & 2:
                    tp1 ^= pr
                if b1u & 4:
                    tp2 ^= pr
                if b1u & 8:
                    tp3 ^= pr
        p0, p1, p2, p3 = vec_to_bitplanes_gf2(b2, 4)
        for ell in range(d_out):
            sh = ell * n2
            t0 = (tp0 >> sh) & mask_n2
            t1 = (tp1 >> sh) & mask_n2
            t2 = (tp2 >> sh) & mask_n2
            t3 = (tp3 >> sh) & mask_n2
            c0 = (t0 & p0).bit_count() & 1
            c1 = ((t0 & p1) ^ (t1 & p0)).bit_count() & 1
            c2 = ((t0 & p2) ^ (t1 & p1) ^ (t2 & p0)).bit_count() & 1
            c3 = ((t0 & p3) ^ (t1 & p2) ^ (t2 & p1) ^ (t3 & p0)).bit_count() & 1
            c4 = ((t1 & p3) ^ (t2 & p2) ^ (t3 & p1)).bit_count() & 1
            c5 = ((t2 & p3) ^ (t3 & p2)).bit_count() & 1
            c6 = (t3 & p3).bit_count() & 1
            out[ell] = red_tbl[c0 | (c1 << 1) | (c2 << 2) | (c3 << 3) | (c4 << 4) | (c5 << 5) | (c6 << 6)]
    elif m == 5:
        tp0 = tp1 = tp2 = tp3 = tp4 = 0
        for u, b1u in enumerate(b1):
            if b1u:
                pr = packed_rows[u]
                if b1u & 1:
                    tp0 ^= pr
                if b1u & 2:
                    tp1 ^= pr
                if b1u & 4:
                    tp2 ^= pr
                if b1u & 8:
                    tp3 ^= pr
                if b1u & 16:
                    tp4 ^= pr
        p0, p1, p2, p3, p4 = vec_to_bitplanes_gf2(b2, 5)
        for ell in range(d_out):
            sh = ell * n2
            t0 = (tp0 >> sh) & mask_n2
            t1 = (tp1 >> sh) & mask_n2
            t2 = (tp2 >> sh) & mask_n2
            t3 = (tp3 >> sh) & mask_n2
            t4 = (tp4 >> sh) & mask_n2
            c0 = (t0 & p0).bit_count() & 1
            c1 = ((t0 & p1) ^ (t1 & p0)).bit_count() & 1
            c2 = ((t0 & p2) ^ (t1 & p1) ^ (t2 & p0)).bit_count() & 1
            c3 = ((t0 & p3) ^ (t1 & p2) ^ (t2 & p1) ^ (t3 & p0)).bit_count() & 1
            c4 = ((t0 & p4) ^ (t1 & p3) ^ (t2 & p2) ^ (t3 & p1) ^ (t4 & p0)).bit_count() & 1
            c5 = ((t1 & p4) ^ (t2 & p3) ^ (t3 & p2) ^ (t4 & p1)).bit_count() & 1
            c6 = ((t2 & p4) ^ (t3 & p3) ^ (t4 & p2)).bit_count() & 1
            c7 = ((t3 & p4) ^ (t4 & p3)).bit_count() & 1
            c8 = (t4 & p4).bit_count() & 1
            out[ell] = red_tbl[
                c0 | (c1 << 1) | (c2 << 2) | (c3 << 3) | (c4 << 4)
                | (c5 << 5) | (c6 << 6) | (c7 << 7) | (c8 << 8)
            ]
    else:
        raise ValueError(f"Unsupported bitplane field degree m={m}")

    out[d_pool] = field.mul_tbl[b1_sum][b2_sum]
    return out


def eval_lookup2_naive_gf2(
    field: GF2m,
    truth_2d: Sequence[Sequence[int]],
    z1: Sequence[int],
    z2: Sequence[int],
    d1: int,
    d2: int,
    d_out: int,
    d_pool: int,
) -> List[int]:
    b1 = field.basis_values_prefix(z1, d1, d_pool)
    b2 = field.basis_values_prefix(z2, d2, d_pool)
    mul_tbl = field.mul_tbl
    out = [0] * (d_pool + 1)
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
            for ell in range(d_out):
                if (w >> ell) & 1:
                    out[ell] ^= prod_uv
            out[d_pool] ^= prod_uv
    return out


def eval_lookup1_vec_bitplane_gf2(
    field: GF2m,
    out_bitmasks: Sequence[int],
    z_vec: Sequence[int],
    d_in: int,
    d_out: int,
    d_pool: int,
) -> List[int]:
    """Bit-exact bitplane lookup1_vec for GF(2^4) and GF(2^5)."""
    bvals = field.basis_values_prefix(z_vec, d_in, d_pool)
    out = [0] * (d_pool + 1)
    if field.m == 4:
        p0, p1, p2, p3 = vec_to_bitplanes_gf2(bvals, 4)
        for ell in range(d_out):
            rm = out_bitmasks[ell]
            out[ell] = (
                ((rm & p0).bit_count() & 1)
                | (((rm & p1).bit_count() & 1) << 1)
                | (((rm & p2).bit_count() & 1) << 2)
                | (((rm & p3).bit_count() & 1) << 3)
            )
    elif field.m == 5:
        p0, p1, p2, p3, p4 = vec_to_bitplanes_gf2(bvals, 5)
        for ell in range(d_out):
            rm = out_bitmasks[ell]
            out[ell] = (
                ((rm & p0).bit_count() & 1)
                | (((rm & p1).bit_count() & 1) << 1)
                | (((rm & p2).bit_count() & 1) << 2)
                | (((rm & p3).bit_count() & 1) << 3)
                | (((rm & p4).bit_count() & 1) << 4)
            )
    else:
        raise ValueError(f"Unsupported m={field.m}")
    out[d_pool] = field.pow(z_vec[d_pool], d_in)
    return out


def eval_lookup1_vec_naive_gf2(
    field: GF2m,
    truth_words: Sequence[int],
    z_vec: Sequence[int],
    d_in: int,
    d_out: int,
    d_pool: int,
) -> List[int]:
    bvals = field.basis_values_prefix(z_vec, d_in, d_pool)
    out = [0] * (d_pool + 1)
    for u, bu in enumerate(bvals):
        if bu == 0:
            continue
        w = truth_words[u]
        for ell in range(d_out):
            if (w >> ell) & 1:
                out[ell] ^= bu
        out[d_pool] ^= bu
    return out


def eval_lookup1_scalar_grouped6_gf2(
    field: GF2m,
    groups: Tuple[Tuple[int, Tuple[int, ...]], ...],
    z_vec: Sequence[int],
) -> int:
    """Bit-exact 3+3 algebraic sparse lookup1 scalar for d = 6."""
    if not groups:
        return 0
    mul_tbl = field.mul_tbl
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


def eval_lookup1_scalar_naive_gf2(field: GF2m, truth_bits: Sequence[int], z_vec: Sequence[int], d: int) -> int:
    bvals = field.basis_values(z_vec, d)
    acc = 0
    for u, bu in enumerate(bvals):
        if truth_bits[u]:
            acc ^= bu
    return acc


def cross_validate_fast_lookups() -> Dict[str, object]:
    """Cross-validate bitplane lookup2, bitplane lookup1_vec, and sparse grouped6 lookup1 vs naive."""
    rng = random.Random(35019)
    checks_done = 0
    for field in (GF2_4, GF2_5):
        # 1) d1=1, d2=6, d_out=6 (Exp 1A ReadCleanBit boundary S-box shape)
        t_1x6 = [[rng.randrange(64) for _ in range(64)] for _ in range(2)]
        pr_1x6 = precompute_truth2d_packed_rows(t_1x6, 1, 6, 6)
        # 2) d1=6, d2=6, d_out=6 (Exp 1C Subsampling boundary shape)
        t_6x6 = [[rng.randrange(64) for _ in range(64)] for _ in range(64)]
        pr_6x6 = precompute_truth2d_packed_rows(t_6x6, 6, 6, 6)
        # 3) lookup1_vec (d=6 -> d=6) and sparse grouped6 scalar
        w_1d = [rng.randrange(64) for _ in range(64)]
        bm_1d = precompute_truth1d_bitmasks(w_1d, 6)
        nib_1d = precompute_truth1d_nibbles6(w_1d)
        bits_1d = [rng.randint(0, 1) for _ in range(64)]
        grp_1d = group_ones_by_hi3(truth_bits_to_ones(bits_1d))

        for _ in range(8):
            z1 = [rng.randrange(field.order) for _ in range(7)]
            z2 = [rng.randrange(field.order) for _ in range(7)]
            assert list(field.basis_planes6(z1)) == vec_to_bitplanes_gf2(field.basis_values(z1, 6), field.m)
            assert eval_lookup2_bitplane_gf2(field, pr_1x6, z1, z2, 1, 6, 6, 6) == eval_lookup2_naive_gf2(field, t_1x6, z1, z2, 1, 6, 6, 6)
            assert eval_lookup2_bitplane_gf2(field, pr_6x6, z1, z2, 6, 6, 6, 6) == eval_lookup2_naive_gf2(field, t_6x6, z1, z2, 6, 6, 6, 6)
            naive_1d = eval_lookup1_vec_naive_gf2(field, w_1d, z1, 6, 6, 6)
            assert eval_lookup1_vec_bitplane_gf2(field, bm_1d, z1, 6, 6, 6) == naive_1d
            assert eval_lookup1_vec_nibbles6_gf2(field, nib_1d, z1) == naive_1d
            assert eval_lookup1_scalar_grouped6_gf2(field, grp_1d, z1) == eval_lookup1_scalar_naive_gf2(field, bits_1d, z1, 6)
            checks_done += 6

    return {
        "fields_cross_validated": ["GF(2^4)", "GF(2^5)"],
        "basis_planes6_exact_vs_naive": True,
        "bitplane_lookup2_1x6_and_6x6_exact_vs_naive": True,
        "bitplane_and_nibble4x4_lookup1_vec_exact_vs_naive": True,
        "sparse_grouped6_lookup1_scalar_exact_vs_naive": True,
        "total_randomized_exactness_checks": checks_done,
    }


# ============================================================================
# 1. Exp 1A: Zero-Memo Single-Field GF(2^4) ReadCleanBit Streaming Lemma 5
#    on Dense Incompressible E = 2 K_{2,2} DISJ_6 & MAJ_6 2-Tape TMs
# ============================================================================

class DAGVertex:
    __slots__ = ("kind", "data")

    def __init__(self, kind: str, **kwargs: object) -> None:
        self.kind = kind
        self.data = kwargs


class GF2ReadCleanBitLemma5Evaluator:
    """
    Exact ZERO-MEMOIZATION single-field GF(2^4) shared 3-register dirty-pool
    Lemma 5 evaluator with genuine bit-by-bit ReadCleanBit streaming and
    bitplane-packed lookup2 (100% cross-validated against naive reference).
    """

    KIND_BASE = 0
    KIND_ORD2 = 1
    KIND_RCB = 2

    def __init__(
        self,
        field: GF2m,
        d_pool: int,
        vertices: Dict[str, DAGVertex],
        initial_pool: List[List[int]],
        skip_rcb_uncompute_on_one: bool = False,
        skip_rcb_uncompute_call_idx: int = -1,
        verify_every_rcb_restore: bool = False,
    ) -> None:
        assert len(initial_pool) == 3
        for reg in initial_pool:
            assert len(reg) == d_pool + 1
        self.F = field
        self.d_pool = d_pool
        self.skip_rcb_uncompute_on_one = skip_rcb_uncompute_on_one
        self.skip_rcb_uncompute_call_idx = skip_rcb_uncompute_call_idx
        self.verify_every_rcb_restore = verify_every_rcb_restore
        self.init_pool: List[List[int]] = [list(r) for r in initial_pool]
        self.pool: List[List[int]] = [list(r) for r in initial_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.total_readcleanbit_calls = 0
        self.readcleanbit_restore_checks = 0
        self.mid_pool_mutations = 0
        self.max_depth = 0
        self.max_clean_stack_bits = 0
        self.max_step1_stack_bits = 0
        self.max_step2_stack_bits = 0
        self.max_rcb_scratch_bits = 0
        self._cur_depth = 0
        self._cur_stack_bits = 0

        self.name_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(vertices.keys())}
        n_v = len(vertices)
        self.v_kind: List[int] = [0] * n_v
        self.v_spec: List[Tuple[object, ...]] = [()] * n_v
        for name, idx in self.name_to_id.items():
            vtx = vertices[name]
            if vtx.kind == "base":
                val = int(vtx.data["value"])
                d_val = int(vtx.data["d_val"])
                bits_set = tuple(ell for ell in range(d_val) if (val >> ell) & 1)
                bit_flags = tuple((val >> ell) & 1 for ell in range(d_val))
                self.v_kind[idx] = self.KIND_BASE
                self.v_spec[idx] = (bits_set, bit_flags)
            elif vtx.kind == "ordinary2":
                deps: List[str] = vtx.data["deps"]  # type: ignore[assignment]
                d1 = int(vtx.data["d1"])
                d2 = int(vtx.data["d2"])
                d_out = int(vtx.data["d_out"])
                packed_rows = vtx.data.get("packed_rows")
                if packed_rows is None:
                    packed_rows = precompute_truth2d_packed_rows(vtx.data["truth_2d"], d1, d2, d_out)  # type: ignore[arg-type]
                w1 = field.top_coeff_weights(d1)
                w2 = field.top_coeff_weights(d2)
                s1_bits = bit_width_for_count(d1 + 1)
                s2_bits = bit_width_for_count(d2 + 1)
                self.v_kind[idx] = self.KIND_ORD2
                self.v_spec[idx] = (
                    self.name_to_id[deps[0]],
                    self.name_to_id[deps[1]],
                    d1, d2, d_out, packed_rows, w1, w2,
                    s1_bits + field.m,
                    s1_bits + s2_bits + field.m,
                )
            elif vtx.kind == "readcleanbit_subround":
                h_prev = self.name_to_id[str(vtx.data["H_prev"])]
                d_H = int(vtx.data["d_H"])
                raw_vis: List[Tuple[str, str]] = vtx.data["visits"]  # type: ignore[assignment]
                visits_idx = tuple((self.name_to_id[a1], self.name_to_id[a2]) for a1, a2 in raw_vis)
                b_width = int(vtx.data["b_width"])
                pred_is_disj = (str(vtx.data["pred_kind"]) == "disj")
                threshold = int(vtx.data.get("threshold", 3))
                psi_h = vtx.data["Psi_H"]
                w_H = field.top_coeff_weights(d_H)
                q_sub = len(visits_idx)
                sH_bits = bit_width_for_count(d_H + 1)
                t_bits = bit_width_for_count(b_width)
                acc_bits = 1 if pred_is_disj else bit_width_for_count(b_width + 1)
                rcb_scratch = t_bits + acc_bits + field.m + 1
                frame_step1 = sH_bits + field.m
                frame_step2 = sH_bits + field.m + q_sub + bit_width_for_count(q_sub) + rcb_scratch
                self.v_kind[idx] = self.KIND_RCB
                self.v_spec[idx] = (
                    h_prev, d_H, visits_idx, b_width, pred_is_disj, threshold,
                    psi_h, w_H, frame_step1, frame_step2, rcb_scratch,
                )
            else:
                raise ValueError(f"Unknown vertex kind: {vtx.kind}")

        self._others: Tuple[Tuple[int, int], ...] = ((1, 2), (0, 2), (0, 1))

    def add_by_name(self, vid_name: str, lam: int, target: int) -> None:
        v_kind = self.v_kind
        v_spec = self.v_spec
        pool = self.pool
        init_pool = self.init_pool
        others = self._others
        F = self.F
        mul_tbl = F.mul_tbl
        red_tbl = F.red_tbl
        pow6_tbl = F.pow6_tbl
        basis_planes6 = F.basis_planes6
        d_pool = self.d_pool
        skip_uncomp = self.skip_rcb_uncompute_on_one
        skip_idx = self.skip_rcb_uncompute_call_idx
        chk_restore = self.verify_every_rcb_restore
        fast_mode = (not skip_uncomp) and (skip_idx < 0) and (not chk_restore)

        total_add_calls = self.total_add_calls
        total_readcleanbit_calls = self.total_readcleanbit_calls
        readcleanbit_restore_checks = self.readcleanbit_restore_checks
        mid_pool_mutations = self.mid_pool_mutations
        first_mid_hash = self.first_mid_hash
        max_depth = self.max_depth
        max_clean_stack_bits = self.max_clean_stack_bits
        max_step1_stack_bits = self.max_step1_stack_bits
        max_step2_stack_bits = self.max_step2_stack_bits
        max_rcb_scratch_bits = self.max_rcb_scratch_bits
        cur_depth = self._cur_depth
        cur_stack = self._cur_stack_bits

        def add_rec(vid: int, lam_v: int, tgt_slot: int, pushed_bits: int) -> None:
            nonlocal total_add_calls, total_readcleanbit_calls, readcleanbit_restore_checks
            nonlocal mid_pool_mutations, first_mid_hash, max_depth, max_clean_stack_bits
            nonlocal max_step1_stack_bits, max_step2_stack_bits, max_rcb_scratch_bits
            nonlocal cur_depth, cur_stack

            total_add_calls += 1
            kind = v_kind[vid]
            if kind == 0:  # KIND_BASE fast leaf path
                d1 = cur_depth + 1
                if d1 > max_depth:
                    max_depth = d1
                s1 = cur_stack + pushed_bits
                if s1 > max_clean_stack_bits:
                    max_clean_stack_bits = s1
                if lam_v:
                    tgt = pool[tgt_slot]
                    for ell in v_spec[vid][0]:  # type: ignore[attr-defined]
                        tgt[ell] ^= lam_v
                    tgt[d_pool] ^= lam_v
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return

            cur_d = cur_depth + 1
            cur_depth = cur_d
            cur_sb = cur_stack + pushed_bits
            cur_stack = cur_sb
            if cur_d > max_depth:
                max_depth = cur_d
            if cur_sb > max_clean_stack_bits:
                max_clean_stack_bits = cur_sb

            if lam_v != 0:
                if kind == 1:  # KIND_ORD2 (bitplane-packed lookup2, GF(2^4))
                    dep0, dep1, d1_w, d2_w, d_out, packed_rows, w1, w2, frame_outer, frame_inner = v_spec[vid]  # type: ignore[misc]
                    q1, q2 = others[tgt_slot]
                    tgt = pool[tgt_slot]
                    n2 = 1 << d2_w
                    mask_n2 = (1 << n2) - 1
                    q1_reg = pool[q1]
                    q2_reg = pool[q2]
                    use_planes6 = (d2_w == 6 and d_pool == 6)
                    dep1_is_base = (v_kind[dep1] == 0)
                    dep1_bits = v_spec[dep1][0] if dep1_is_base else ()
                    if dep1_is_base:
                        if cur_d + 1 > max_depth:
                            max_depth = cur_d + 1
                        if cur_sb + frame_inner > max_clean_stack_bits:
                            max_clean_stack_bits = cur_sb + frame_inner

                    for s1 in range(d1_w + 1):
                        if s1:
                            add_rec(dep0, s1, q1, frame_outer)
                        c1 = mul_tbl[lam_v][w1[s1]]
                        if d1_w == 1:
                            zs1 = q1_reg[d_pool]
                            b1 = (zs1 ^ q1_reg[0], q1_reg[0])
                            b1_sum = zs1
                        else:
                            b1 = F.basis_values_prefix(q1_reg, d1_w, d_pool)
                            b1_sum = F.pow(q1_reg[d_pool], d1_w)
                        tp0 = tp1 = tp2 = tp3 = 0
                        for u, b1u in enumerate(b1):
                            if b1u:
                                pr = packed_rows[u]
                                if b1u & 1:
                                    tp0 ^= pr
                                if b1u & 2:
                                    tp1 ^= pr
                                if b1u & 4:
                                    tp2 ^= pr
                                if b1u & 8:
                                    tp3 ^= pr
                        if d_out == 6 and n2 == 64:
                            t_planes = (
                                (tp0 & mask_n2, tp1 & mask_n2, tp2 & mask_n2, tp3 & mask_n2),
                                ((tp0 >> 64) & mask_n2, (tp1 >> 64) & mask_n2, (tp2 >> 64) & mask_n2, (tp3 >> 64) & mask_n2),
                                ((tp0 >> 128) & mask_n2, (tp1 >> 128) & mask_n2, (tp2 >> 128) & mask_n2, (tp3 >> 128) & mask_n2),
                                ((tp0 >> 192) & mask_n2, (tp1 >> 192) & mask_n2, (tp2 >> 192) & mask_n2, (tp3 >> 192) & mask_n2),
                                ((tp0 >> 256) & mask_n2, (tp1 >> 256) & mask_n2, (tp2 >> 256) & mask_n2, (tp3 >> 256) & mask_n2),
                                ((tp0 >> 320) & mask_n2, (tp1 >> 320) & mask_n2, (tp2 >> 320) & mask_n2, (tp3 >> 320) & mask_n2),
                            )
                        else:
                            t_planes = tuple(
                                (
                                    (tp0 >> (ell * n2)) & mask_n2,
                                    (tp1 >> (ell * n2)) & mask_n2,
                                    (tp2 >> (ell * n2)) & mask_n2,
                                    (tp3 >> (ell * n2)) & mask_n2,
                                )
                                for ell in range(d_out)
                            )

                        for s2 in range(d2_w + 1):
                            if s2:
                                if dep1_is_base:
                                    for ell in dep1_bits:  # type: ignore[attr-defined]
                                        q2_reg[ell] ^= s2
                                    q2_reg[d_pool] ^= s2
                                    if first_mid_hash is None and pool != init_pool:
                                        first_mid_hash = pool_sha256(pool)
                                else:
                                    add_rec(dep1, s2, q2, frame_inner)
                            m12 = mul_tbl[mul_tbl[c1][w2[s2]]]
                            if use_planes6:
                                p0, p1, p2, p3 = basis_planes6(q2_reg)
                                b2_sum = pow6_tbl[q2_reg[6]]
                            else:
                                b2 = F.basis_values_prefix(q2_reg, d2_w, d_pool)
                                b2_sum = F.pow(q2_reg[d_pool], d2_w)
                                p0 = p1 = p2 = p3 = 0
                                bit = 1
                                for v in b2:
                                    if v:
                                        if v & 1:
                                            p0 |= bit
                                        if v & 2:
                                            p1 |= bit
                                        if v & 4:
                                            p2 |= bit
                                        if v & 8:
                                            p3 |= bit
                                    bit <<= 1
                            for ell in range(d_out):
                                t0, t1, t2, t3 = t_planes[ell]
                                c0_b = (t0 & p0).bit_count() & 1
                                c1_b = ((t0 & p1) ^ (t1 & p0)).bit_count() & 1
                                c2_b = ((t0 & p2) ^ (t1 & p1) ^ (t2 & p0)).bit_count() & 1
                                c3_b = ((t0 & p3) ^ (t1 & p2) ^ (t2 & p1) ^ (t3 & p0)).bit_count() & 1
                                c4_b = ((t1 & p3) ^ (t2 & p2) ^ (t3 & p1)).bit_count() & 1
                                c5_b = ((t2 & p3) ^ (t3 & p2)).bit_count() & 1
                                c6_b = (t3 & p3).bit_count() & 1
                                acc = red_tbl[
                                    c0_b | (c1_b << 1) | (c2_b << 2) | (c3_b << 3)
                                    | (c4_b << 4) | (c5_b << 5) | (c6_b << 6)
                                ]
                                if acc:
                                    tgt[ell] ^= m12[acc]
                            tgt[d_pool] ^= m12[mul_tbl[b1_sum][b2_sum]]
                            if s2:
                                if dep1_is_base:
                                    for ell in dep1_bits:  # type: ignore[attr-defined]
                                        q2_reg[ell] ^= s2
                                    q2_reg[d_pool] ^= s2
                                else:
                                    add_rec(dep1, s2, q2, frame_inner)
                        if dep1_is_base:
                            total_add_calls += 2 * d2_w
                            mid_pool_mutations += 2 * d2_w
                        if s1:
                            add_rec(dep0, s1, q1, frame_outer)

                else:  # KIND_RCB
                    (
                        h_prev, d_H, visits_idx, b_width, pred_is_disj, threshold,
                        psi_h, w_H, frame_step1, frame_step2, rcb_scratch,
                    ) = v_spec[vid]  # type: ignore[misc]
                    qH, qS = others[tgt_slot]
                    tgt = pool[tgt_slot]
                    if rcb_scratch > max_rcb_scratch_bits:
                        max_rcb_scratch_bits = rcb_scratch
                    if cur_sb + frame_step1 > max_step1_stack_bits:
                        max_step1_stack_bits = cur_sb + frame_step1
                    if cur_sb + frame_step2 > max_step2_stack_bits:
                        max_step2_stack_bits = cur_sb + frame_step2

                    qH_reg = pool[qH]
                    qS_reg = pool[qS]
                    hp_is_base = (fast_mode and v_kind[h_prev] == 0)
                    hp_bits = v_spec[h_prev][0] if hp_is_base else ()
                    if hp_is_base:
                        if cur_d + 1 > max_depth:
                            max_depth = cur_d + 1
                        if cur_sb + frame_step1 > max_clean_stack_bits:
                            max_clean_stack_bits = cur_sb + frame_step1
                    for s_H in range(d_H + 1):
                        if s_H:
                            if hp_is_base:
                                total_add_calls += 1
                                mid_pool_mutations += 1
                                for ell in hp_bits:  # type: ignore[attr-defined]
                                    qH_reg[ell] ^= s_H
                                qH_reg[d_pool] ^= s_H
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                            else:
                                add_rec(h_prev, s_H, qH, frame_step1)

                        out_bits = 0
                        if fast_mode:
                            for k, (a1_id, a2_id) in enumerate(visits_idx):
                                a1_is_base = (v_kind[a1_id] == 0)
                                a2_is_base = (v_kind[a2_id] == 0)
                                if a1_is_base and a2_is_base:
                                    a1_bits_t = v_spec[a1_id][0]
                                    a2_bits_t = v_spec[a2_id][0]
                                    d_leaf = cur_d + 1
                                    if d_leaf > max_depth:
                                        max_depth = d_leaf
                                    s_leaf = cur_sb + frame_step2
                                    if s_leaf > max_clean_stack_bits:
                                        max_clean_stack_bits = s_leaf
                                    total_readcleanbit_calls += 2 * b_width
                                    total_add_calls += 4 * b_width
                                    mid_pool_mutations += 4 * b_width
                                    if pred_is_disj:
                                        intersected = 0
                                        for t in range(b_width):
                                            old_v = qS_reg[t]
                                            for ell in a1_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1
                                            if first_mid_hash is None and pool != init_pool:
                                                first_mid_hash = pool_sha256(pool)
                                            x_t = qS_reg[t] ^ old_v
                                            for ell in a1_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1

                                            old_v = qS_reg[t]
                                            for ell in a2_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1
                                            y_t = qS_reg[t] ^ old_v
                                            for ell in a2_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1
                                            intersected |= (x_t & y_t)
                                        if not intersected:
                                            out_bits |= (1 << k)
                                    else:
                                        cnt = 0
                                        for t in range(b_width):
                                            old_v = qS_reg[t]
                                            for ell in a1_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1
                                            if first_mid_hash is None and pool != init_pool:
                                                first_mid_hash = pool_sha256(pool)
                                            x_t = qS_reg[t] ^ old_v
                                            for ell in a1_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1

                                            old_v = qS_reg[t]
                                            for ell in a2_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1
                                            y_t = qS_reg[t] ^ old_v
                                            for ell in a2_bits_t:  # type: ignore[attr-defined]
                                                qS_reg[ell] ^= 1
                                            qS_reg[d_pool] ^= 1
                                            cnt += (x_t & y_t)
                                        if cnt >= threshold:
                                            out_bits |= (1 << k)
                                elif pred_is_disj:
                                    intersected = 0
                                    for t in range(b_width):
                                        total_readcleanbit_calls += 2
                                        old_v = qS_reg[t]
                                        add_rec(a1_id, 1, qS, frame_step2)
                                        x_t = qS_reg[t] ^ old_v
                                        if x_t > 1:
                                            raise AssertionError(f"Non-Boolean ReadCleanBit: {x_t}")
                                        add_rec(a1_id, 1, qS, frame_step2)

                                        old_v = qS_reg[t]
                                        add_rec(a2_id, 1, qS, frame_step2)
                                        y_t = qS_reg[t] ^ old_v
                                        if y_t > 1:
                                            raise AssertionError(f"Non-Boolean ReadCleanBit: {y_t}")
                                        add_rec(a2_id, 1, qS, frame_step2)
                                        intersected |= (x_t & y_t)
                                    if not intersected:
                                        out_bits |= (1 << k)
                                else:
                                    cnt = 0
                                    for t in range(b_width):
                                        total_readcleanbit_calls += 2
                                        old_v = qS_reg[t]
                                        add_rec(a1_id, 1, qS, frame_step2)
                                        x_t = qS_reg[t] ^ old_v
                                        if x_t > 1:
                                            raise AssertionError(f"Non-Boolean ReadCleanBit: {x_t}")
                                        add_rec(a1_id, 1, qS, frame_step2)

                                        old_v = qS_reg[t]
                                        add_rec(a2_id, 1, qS, frame_step2)
                                        y_t = qS_reg[t] ^ old_v
                                        if y_t > 1:
                                            raise AssertionError(f"Non-Boolean ReadCleanBit: {y_t}")
                                        add_rec(a2_id, 1, qS, frame_step2)
                                        cnt += (x_t & y_t)
                                    if cnt >= threshold:
                                        out_bits |= (1 << k)
                        else:
                            for k, (a1_id, a2_id) in enumerate(visits_idx):
                                if pred_is_disj:
                                    intersected = 0
                                    for t in range(b_width):
                                        total_readcleanbit_calls += 1
                                        my_id = total_readcleanbit_calls
                                        snap = list(qS_reg) if chk_restore else None
                                        old_v = qS_reg[t]
                                        add_rec(a1_id, 1, qS, frame_step2)
                                        x_t = qS_reg[t] ^ old_v
                                        if skip_idx > 0 and my_id == skip_idx:
                                            pass  # NC1: omit uncompute on target call!
                                        elif not skip_uncomp:
                                            if x_t not in (0, 1):
                                                raise AssertionError(f"Non-Boolean ReadCleanBit: {x_t}")
                                            add_rec(a1_id, 1, qS, frame_step2)
                                        elif x_t == 0:
                                            add_rec(a1_id, 1, qS, frame_step2)
                                        if snap is not None and not skip_uncomp and skip_idx < 0:
                                            assert qS_reg == snap
                                            readcleanbit_restore_checks += 1

                                        total_readcleanbit_calls += 1
                                        my_id = total_readcleanbit_calls
                                        snap = list(qS_reg) if chk_restore else None
                                        old_v = qS_reg[t]
                                        add_rec(a2_id, 1, qS, frame_step2)
                                        y_t = qS_reg[t] ^ old_v
                                        if skip_idx > 0 and my_id == skip_idx:
                                            pass
                                        elif not skip_uncomp:
                                            if y_t not in (0, 1):
                                                raise AssertionError(f"Non-Boolean ReadCleanBit: {y_t}")
                                            add_rec(a2_id, 1, qS, frame_step2)
                                        elif y_t == 0:
                                            add_rec(a2_id, 1, qS, frame_step2)
                                        if snap is not None and not skip_uncomp and skip_idx < 0:
                                            assert qS_reg == snap
                                            readcleanbit_restore_checks += 1

                                        intersected |= ((x_t & 1) & (y_t & 1))
                                    if not intersected:
                                        out_bits |= (1 << k)
                                else:
                                    cnt = 0
                                    for t in range(b_width):
                                        total_readcleanbit_calls += 1
                                        snap = list(qS_reg) if chk_restore else None
                                        old_v = qS_reg[t]
                                        add_rec(a1_id, 1, qS, frame_step2)
                                        x_t = qS_reg[t] ^ old_v
                                        if not skip_uncomp:
                                            if x_t not in (0, 1):
                                                raise AssertionError(f"Non-Boolean ReadCleanBit: {x_t}")
                                            add_rec(a1_id, 1, qS, frame_step2)
                                        elif x_t == 0:
                                            add_rec(a1_id, 1, qS, frame_step2)
                                        if snap is not None and not skip_uncomp:
                                            assert qS_reg == snap
                                            readcleanbit_restore_checks += 1

                                        total_readcleanbit_calls += 1
                                        snap = list(qS_reg) if chk_restore else None
                                        old_v = qS_reg[t]
                                        add_rec(a2_id, 1, qS, frame_step2)
                                        y_t = qS_reg[t] ^ old_v
                                        if not skip_uncomp:
                                            if y_t not in (0, 1):
                                                raise AssertionError(f"Non-Boolean ReadCleanBit: {y_t}")
                                            add_rec(a2_id, 1, qS, frame_step2)
                                        elif y_t == 0:
                                            add_rec(a2_id, 1, qS, frame_step2)
                                        if snap is not None and not skip_uncomp:
                                            assert qS_reg == snap
                                            readcleanbit_restore_checks += 1

                                        cnt += ((x_t & 1) & (y_t & 1))
                                    if cnt >= threshold:
                                        out_bits |= (1 << k)

                        mc = mul_tbl[mul_tbl[lam_v][w_H[s_H]]]
                        row_psi = psi_h[out_bits]
                        if d_H == 1:
                            zs = qH_reg[d_pool]
                            b1_h = qH_reg[0]
                            b0_h = zs ^ b1_h
                            g0 = (b0_h if row_psi[0] else 0) ^ (b1_h if row_psi[1] else 0)
                            tgt[0] ^= mc[g0]
                            tgt[d_pool] ^= mc[zs]
                        else:
                            bvals = F.basis_values_prefix(qH_reg, d_H, d_pool)
                            g_aug = 0
                            for ell in range(d_H):
                                g_ell = 0
                                for u, bu in enumerate(bvals):
                                    if bu and ((row_psi[u] >> ell) & 1):
                                        g_ell ^= bu
                                tgt[ell] ^= mc[g_ell]
                            for bu in bvals:
                                g_aug ^= bu
                            tgt[d_pool] ^= mc[g_aug]

                        mid_pool_mutations += 1
                        if first_mid_hash is None and pool != init_pool:
                            first_mid_hash = pool_sha256(pool)

                        if s_H:
                            if hp_is_base:
                                total_add_calls += 1
                                mid_pool_mutations += 1
                                for ell in hp_bits:  # type: ignore[attr-defined]
                                    qH_reg[ell] ^= s_H
                                qH_reg[d_pool] ^= s_H
                            else:
                                add_rec(h_prev, s_H, qH, frame_step1)

            cur_depth = cur_d - 1
            cur_stack = cur_sb - pushed_bits

        add_rec(self.name_to_id[vid_name], lam, target, 0)
        self.total_add_calls = total_add_calls
        self.total_readcleanbit_calls = total_readcleanbit_calls
        self.readcleanbit_restore_checks = readcleanbit_restore_checks
        self.mid_pool_mutations = mid_pool_mutations
        self.first_mid_hash = first_mid_hash
        self.max_depth = max_depth
        self.max_clean_stack_bits = max_clean_stack_bits
        self.max_step1_stack_bits = max_step1_stack_bits
        self.max_step2_stack_bits = max_step2_stack_bits
        self.max_rcb_scratch_bits = max_rcb_scratch_bits
        self._cur_depth = cur_depth
        self._cur_stack_bits = cur_stack


class NonAdaptiveTwoLayerK22TM:
    """
    Genuine E = 2 adaptive-layer K_{2,2} (L_eff = 4 = m_sub * q_sub with
    m_sub = 2, q_sub = 2) nonlinear 2-tape TM on b = 6 dense incompressible
    blocks with bijective degree-5 S-box updates at every layer boundary.
    """

    def __init__(self, pred_kind: str = "disj", threshold: int = 3, d_H: int = 1) -> None:
        self.pred_kind = pred_kind
        self.threshold = threshold
        self.b = 6
        self.d_H = d_H
        self.n_H = 1 << d_H
        self.E = 2
        self.m_sub = 2
        self.q_sub = 2
        self.L_eff = 4

        self.psi_h: List[List[List[List[int]]]] = []
        for j in range(self.E):
            layer_tbls: List[List[List[int]]] = []
            for s in range(self.m_sub):
                sub_tbls: List[List[int]] = []
                for out_bits in range(1 << self.q_sub):
                    o0 = out_bits & 1
                    o1 = (out_bits >> 1) & 1
                    if d_H == 1:
                        flip = (o0 ^ o1 ^ (o0 & o1) ^ ((j + s) & 1)) & 1
                        perm = [flip, 1 ^ flip]
                    else:
                        perm = [((h ^ out_bits ^ ((h & 1) << 1) ^ ((j + 2 * s + 1) & 3)) & 3) for h in range(4)]
                    assert len(set(perm)) == self.n_H
                    sub_tbls.append(perm)
                layer_tbls.append(sub_tbls)
            self.psi_h.append(layer_tbls)

        self.s1_bdy: List[List[List[List[int]]]] = []
        self.s2_bdy: List[List[List[List[int]]]] = []
        self.s1_packed: List[List[List[int]]] = []
        self.s2_packed: List[List[List[int]]] = []
        for j in range(self.E):
            l1: List[List[List[int]]] = []
            l2: List[List[List[int]]] = []
            p1: List[List[int]] = []
            p2: List[List[int]] = []
            for u in range(2):
                t1 = [make_aes_sbox_6(salt=100 + 20 * j + 5 * u + h) for h in range(self.n_H)]
                t2 = [make_aes_sbox_6(salt=200 + 20 * j + 5 * u + h) for h in range(self.n_H)]
                l1.append(t1)
                l2.append(t2)
                p1.append(precompute_truth2d_packed_rows(t1, self.d_H, self.b, self.b))
                p2.append(precompute_truth2d_packed_rows(t2, self.d_H, self.b, self.b))
            self.s1_bdy.append(l1)
            self.s2_bdy.append(l2)
            self.s1_packed.append(p1)
            self.s2_packed.append(p2)

    def _eval_pred(self, x: int, y: int) -> int:
        if self.pred_kind == "disj":
            return disj_pred(x, y)
        return maj_pred(x, y, self.threshold)

    def run_direct(
        self, h0: int, a1_0: Tuple[int, int], a2_0: Tuple[int, int]
    ) -> Dict[str, object]:
        h = h0 & (self.n_H - 1)
        a1 = [a1_0[0], a1_0[1]]
        a2 = [a2_0[0], a2_0[1]]
        layers: List[Dict[str, object]] = []
        for j in range(self.E):
            p00 = self._eval_pred(a1[0], a2[0])
            p01 = self._eval_pred(a1[0], a2[1])
            out0 = p00 | (p01 << 1)
            h_mid = self.psi_h[j][0][out0][h]

            p10 = self._eval_pred(a1[1], a2[0])
            p11 = self._eval_pred(a1[1], a2[1])
            out1 = p10 | (p11 << 1)
            h_next = self.psi_h[j][1][out1][h_mid]

            a1_next = [self.s1_bdy[j][0][h_next][a1[0]], self.s1_bdy[j][1][h_next][a1[1]]]
            a2_next = [self.s2_bdy[j][0][h_next][a2[0]], self.s2_bdy[j][1][h_next][a2[1]]]

            layers.append({
                "layer": j,
                "h_in": h,
                "a1_in": list(a1),
                "a2_in": list(a2),
                "a1_weights": [a1[0].bit_count(), a1[1].bit_count()],
                "a2_weights": [a2[0].bit_count(), a2[1].bit_count()],
                "ip_counts_k22": [
                    popcount_ip(a1[0], a2[0]),
                    popcount_ip(a1[0], a2[1]),
                    popcount_ip(a1[1], a2[0]),
                    popcount_ip(a1[1], a2[1]),
                ],
                "pred_vec_k22": [p00, p01, p10, p11],
                "h_mid": h_mid,
                "h_out": h_next,
                "a1_out": list(a1_next),
                "a2_out": list(a2_next),
            })
            h, a1, a2 = h_next, a1_next, a2_next

        return {
            "h0": h0 & (self.n_H - 1),
            "a1_0": list(a1_0),
            "a2_0": list(a2_0),
            "h1": layers[0]["h_out"],
            "a1_1": layers[0]["a1_out"],
            "a2_1": layers[0]["a2_out"],
            "h2": h,
            "a1_2": a1,
            "a2_2": a2,
            "layers": layers,
        }

    def build_dag(
        self, h0: int, a1_0: Tuple[int, int], a2_0: Tuple[int, int]
    ) -> Dict[str, DAGVertex]:
        verts: Dict[str, DAGVertex] = {
            "H_0": DAGVertex("base", value=h0 & (self.n_H - 1), d_val=self.d_H),
            "A1_0_0": DAGVertex("base", value=a1_0[0], d_val=self.b),
            "A1_0_1": DAGVertex("base", value=a1_0[1], d_val=self.b),
            "A2_0_0": DAGVertex("base", value=a2_0[0], d_val=self.b),
            "A2_0_1": DAGVertex("base", value=a2_0[1], d_val=self.b),
        }
        for j in range(self.E):
            verts[f"H_{j}_1"] = DAGVertex(
                "readcleanbit_subround",
                H_prev=f"H_{j}",
                d_H=self.d_H,
                visits=[(f"A1_{j}_0", f"A2_{j}_0"), (f"A1_{j}_0", f"A2_{j}_1")],
                b_width=self.b,
                pred_kind=self.pred_kind,
                threshold=self.threshold,
                Psi_H=self.psi_h[j][0],
            )
            verts[f"H_{j + 1}"] = DAGVertex(
                "readcleanbit_subround",
                H_prev=f"H_{j}_1",
                d_H=self.d_H,
                visits=[(f"A1_{j}_1", f"A2_{j}_0"), (f"A1_{j}_1", f"A2_{j}_1")],
                b_width=self.b,
                pred_kind=self.pred_kind,
                threshold=self.threshold,
                Psi_H=self.psi_h[j][1],
            )
            for u in range(2):
                verts[f"A1_{j + 1}_{u}"] = DAGVertex(
                    "ordinary2",
                    deps=[f"H_{j + 1}", f"A1_{j}_{u}"],
                    d1=self.d_H,
                    d2=self.b,
                    d_out=self.b,
                    packed_rows=self.s1_packed[j][u],
                )
                verts[f"A2_{j + 1}_{u}"] = DAGVertex(
                    "ordinary2",
                    deps=[f"H_{j + 1}", f"A2_{j}_{u}"],
                    d1=self.d_H,
                    d2=self.b,
                    d_out=self.b,
                    packed_rows=self.s2_packed[j][u],
                )
        return verts


def run_readcleanbit_trial(
    field: GF2m,
    d_pool: int,
    d_out: int,
    vertices: Dict[str, DAGVertex],
    root_vid: str,
    expected_word: int,
    seed: int,
    target_slot: int = 0,
    lam: int = 7,
    skip_rcb_uncompute_on_one: bool = False,
    verify_every_rcb_restore: bool = False,
) -> Dict[str, object]:
    rng = random.Random(seed)
    init_pool = [[rng.randrange(1, field.order) for _ in range(d_pool + 1)] for _ in range(3)]
    ev = GF2ReadCleanBitLemma5Evaluator(
        field,
        d_pool,
        vertices,
        init_pool,
        skip_rcb_uncompute_on_one=skip_rcb_uncompute_on_one,
        verify_every_rcb_restore=verify_every_rcb_restore,
    )
    init_h = ev.init_hash

    ev.add_by_name(root_vid, lam, target_slot)
    after_pool = [list(r) for r in ev.pool]
    after_h = pool_sha256(after_pool)
    non_target_restored = all(after_pool[j] == init_pool[j] for j in range(3) if j != target_slot)

    delta = [after_pool[target_slot][ell] ^ init_pool[target_slot][ell] for ell in range(d_pool + 1)]
    expected_aug = [0] * (d_pool + 1)
    for ell in range(d_out):
        if (expected_word >> ell) & 1:
            expected_aug[ell] = lam
    expected_aug[d_pool] = lam
    output_exact = (delta == expected_aug)

    inv_lam = field.inv(lam)
    decoded_elems = [field.mul(x, inv_lam) for x in delta]
    decoded_bool = all(x in (0, 1) for x in decoded_elems[:d_out])
    decoded_word: Optional[int] = None
    if decoded_bool:
        w = 0
        for ell in range(d_out):
            if decoded_elems[ell] == 1:
                w |= (1 << ell)
        decoded_word = w

    ev.add_by_name(root_vid, lam, target_slot)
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
        "aug_bit_decoded": decoded_elems[d_pool],
        "aug_bit_exact": (decoded_elems[d_pool] == 1),
        "output_exact": output_exact,
        "total_add_calls": ev.total_add_calls,
        "total_readcleanbit_calls": ev.total_readcleanbit_calls,
        "readcleanbit_restore_checks": ev.readcleanbit_restore_checks,
        "max_depth": ev.max_depth,
        "max_clean_stack_bits": ev.max_clean_stack_bits,
        "max_step1_stack_bits": ev.max_step1_stack_bits,
        "max_step2_stack_bits": ev.max_step2_stack_bits,
        "max_rcb_scratch_bits": ev.max_rcb_scratch_bits,
    }


def select_diverse_dense_cases(
    tm: NonAdaptiveTwoLayerK22TM, want_count: int = 3
) -> List[Tuple[int, Tuple[int, int], Tuple[int, int], Dict[str, object]]]:
    dense_w3 = [x for x in range(64) if x.bit_count() == 3]
    dense_w34 = [x for x in range(64) if x.bit_count() in (3, 4)]
    pool_vals = dense_w3 if tm.pred_kind == "disj" else dense_w34

    rng = random.Random(18100 if tm.pred_kind == "disj" else 18200)
    picked: List[Tuple[int, Tuple[int, int], Tuple[int, int], Dict[str, object]]] = []
    seen_sigs: set = set()

    for attempt in range(4000):
        h0 = attempt % tm.n_H
        if tm.pred_kind == "disj" and len(picked) == 0:
            x0 = pool_vals[attempt % len(pool_vals)]
            x1 = pool_vals[(attempt * 7 + 3) % len(pool_vals)]
            y0 = (~x0) & 0x3F
            y1 = (~x1) & 0x3F
        elif tm.pred_kind == "disj" and len(picked) == 1:
            x0 = pool_vals[attempt % len(pool_vals)]
            x1 = pool_vals[(attempt * 5 + 1) % len(pool_vals)]
            y0 = (~x0) & 0x3F
            y1 = rng.choice(pool_vals)
        else:
            x0 = rng.choice(pool_vals)
            x1 = rng.choice(pool_vals)
            y0 = rng.choice(pool_vals)
            y1 = rng.choice(pool_vals)
        gt = tm.run_direct(h0, (x0, x1), (y0, y1))
        l0 = gt["layers"][0]  # type: ignore[index]
        l1 = gt["layers"][1]  # type: ignore[index]
        w_l1 = l1["a1_weights"] + l1["a2_weights"]
        if not all(2 <= w <= 4 for w in w_l1):
            continue
        v0 = tuple(l0["pred_vec_k22"])
        v1 = tuple(l1["pred_vec_k22"])
        s0, s1 = sum(v0), sum(v1)
        if len(picked) == 0 and (s0 == 0 or s1 == 0):
            continue
        if len(picked) == 1 and (s0 not in (1, 2, 3) or s1 == 0):
            continue
        if len(picked) == 2 and (s0 == 0 and s1 == 0):
            continue
        sig = (v0, v1)
        if sig in seen_sigs:
            continue
        if any(p[3]["layers"][0]["pred_vec_k22"] == list(v0) for p in picked):  # type: ignore[index]
            continue
        seen_sigs.add(sig)
        picked.append((h0, (x0, x1), (y0, y1), gt))
        if len(picked) >= want_count:
            break
    assert len(picked) == want_count
    return picked


def run_exp1a_readcleanbit_disj6_maj6(
    tm_disj: NonAdaptiveTwoLayerK22TM,
    tm_maj: NonAdaptiveTwoLayerK22TM,
) -> Dict[str, object]:
    """
    Exp 1A: DSPACE ReadCleanBit Single-Field GF(2^4) Streaming on DISJ_6 & MAJ_6
    (bounded D_adapt < T^{1/2}).
    """
    f4_axioms = GF2_4.verify_axioms()
    f5_axioms = GF2_5.verify_axioms()
    f6_axioms = GF2_6.verify_axioms()
    f7_axioms = GF2_7.verify_axioms()
    fast_lookup_audit = cross_validate_fast_lookups()

    # 1. Exact GF(2) and GF(3) rank audit of DISJ_6 and MAJ_6 (64 x 64)
    disj6_rows = build_predicate_rows(6, disj_pred)
    maj6_rows = build_predicate_rows(6, lambda x, y: maj_pred(x, y, 3))
    r2_disj6 = gf2_rank_bits(disj6_rows)
    r3_disj6 = gf3_rank_from_binary_rows(disj6_rows)
    r2_maj6 = gf2_rank_bits(maj6_rows)
    r3_maj6 = gf3_rank_from_binary_rows(maj6_rows)
    assert r2_disj6 == 64 and r3_disj6 == 64
    assert r2_maj6 == 35 and r3_maj6 == 21

    # 2. DISJ_6: 3 diverse dense cases x 3 seeds = 9/9 live E = 2 H2 runs + 4 output blocks
    disj_cases = select_diverse_dense_cases(tm_disj, want_count=3)
    disj_results: List[Dict[str, object]] = []
    disj_seeds = (18101, 18102, 18103)
    for c_idx, (h0, a1_0, a2_0, gt) in enumerate(disj_cases):
        dag = tm_disj.build_dag(h0, a1_0, a2_0)
        h2_runs: List[Dict[str, object]] = []
        for s_idx, seed in enumerate(disj_seeds):
            tr = run_readcleanbit_trial(
                GF2_4, d_pool=6, d_out=1, vertices=dag, root_vid="H_2",
                expected_word=int(gt["h2"]), seed=seed + 10 * c_idx,
                lam=(5 + 2 * s_idx),
                verify_every_rcb_restore=(c_idx == 0 and s_idx == 0),
            )
            assert tr["output_exact"] and tr["aug_bit_exact"]
            assert tr["mid_mutated"] and tr["non_target_restored"] and tr["full_pool_restored"]
            assert tr["max_rcb_scratch_bits"] == 9
            h2_runs.append(tr)

        block_checks: Dict[str, object] = {}
        if c_idx == 0:
            for b_vid, exp_val, b_seed in (
                ("A1_1_0", int(gt["a1_1"][0]), 18150),  # type: ignore[index]
                ("A1_1_1", int(gt["a1_1"][1]), 18151),  # type: ignore[index]
                ("A2_1_0", int(gt["a2_1"][0]), 18152),  # type: ignore[index]
                ("A2_1_1", int(gt["a2_1"][1]), 18153),  # type: ignore[index]
            ):
                btr = run_readcleanbit_trial(
                    GF2_4, d_pool=6, d_out=6, vertices=dag, root_vid=b_vid,
                    expected_word=exp_val, seed=b_seed, lam=9,
                    verify_every_rcb_restore=True,
                )
                assert btr["output_exact"] and btr["aug_bit_exact"]
                assert btr["mid_mutated"] and btr["non_target_restored"] and btr["full_pool_restored"]
                assert btr["max_rcb_scratch_bits"] == 9
                block_checks[b_vid] = btr

        disj_results.append({
            "case_index": c_idx,
            "inputs": {"H_0": h0, "A1_0": list(a1_0), "A2_0": list(a2_0)},
            "layer0_pred_vec": gt["layers"][0]["pred_vec_k22"],  # type: ignore[index]
            "layer1_pred_vec": gt["layers"][1]["pred_vec_k22"],  # type: ignore[index]
            "layer0_weights": {
                "A1": gt["layers"][0]["a1_weights"],  # type: ignore[index]
                "A2": gt["layers"][0]["a2_weights"],  # type: ignore[index]
            },
            "layer1_weights": {
                "A1": gt["layers"][1]["a1_weights"],  # type: ignore[index]
                "A2": gt["layers"][1]["a2_weights"],  # type: ignore[index]
            },
            "expected_H2": int(gt["h2"]),
            "H2_dirty_pool_runs": h2_runs,
            "output_block_checks": block_checks,
        })

    # 3. MAJ_6: 3 diverse dense cases x 3 seeds = 9/9 live E = 2 H2 runs + 4 output blocks
    maj_cases = select_diverse_dense_cases(tm_maj, want_count=3)
    maj_results: List[Dict[str, object]] = []
    maj_seeds = (18201, 18202, 18203)
    for c_idx, (h0, a1_0, a2_0, gt) in enumerate(maj_cases):
        dag = tm_maj.build_dag(h0, a1_0, a2_0)
        h2_runs = []
        for s_idx, seed in enumerate(maj_seeds):
            tr = run_readcleanbit_trial(
                GF2_4, d_pool=6, d_out=1, vertices=dag, root_vid="H_2",
                expected_word=int(gt["h2"]), seed=seed + 10 * c_idx,
                lam=(3 + 4 * s_idx),
                verify_every_rcb_restore=(c_idx == 0 and s_idx == 0),
            )
            assert tr["output_exact"] and tr["aug_bit_exact"]
            assert tr["mid_mutated"] and tr["non_target_restored"] and tr["full_pool_restored"]
            assert tr["max_rcb_scratch_bits"] == 11
            h2_runs.append(tr)

        block_checks = {}
        if c_idx == 0:
            for b_vid, exp_val, b_seed in (
                ("A1_1_0", int(gt["a1_1"][0]), 18250),  # type: ignore[index]
                ("A1_1_1", int(gt["a1_1"][1]), 18251),  # type: ignore[index]
                ("A2_1_0", int(gt["a2_1"][0]), 18252),  # type: ignore[index]
                ("A2_1_1", int(gt["a2_1"][1]), 18253),  # type: ignore[index]
            ):
                btr = run_readcleanbit_trial(
                    GF2_4, d_pool=6, d_out=6, vertices=dag, root_vid=b_vid,
                    expected_word=exp_val, seed=b_seed, lam=13,
                    verify_every_rcb_restore=True,
                )
                assert btr["output_exact"] and btr["aug_bit_exact"]
                assert btr["mid_mutated"] and btr["non_target_restored"] and btr["full_pool_restored"]
                assert btr["max_rcb_scratch_bits"] == 11
                block_checks[b_vid] = btr

        maj_results.append({
            "case_index": c_idx,
            "inputs": {"H_0": h0, "A1_0": list(a1_0), "A2_0": list(a2_0)},
            "layer0_ip_counts": gt["layers"][0]["ip_counts_k22"],  # type: ignore[index]
            "layer1_ip_counts": gt["layers"][1]["ip_counts_k22"],  # type: ignore[index]
            "layer0_pred_vec": gt["layers"][0]["pred_vec_k22"],  # type: ignore[index]
            "layer1_pred_vec": gt["layers"][1]["pred_vec_k22"],  # type: ignore[index]
            "expected_H2": int(gt["h2"]),
            "H2_dirty_pool_runs": h2_runs,
            "output_block_checks": block_checks,
        })

    # 4. Live instrumented stack b-independence (b in {4, 5, 6, 8}) + non-adaptive (m_sub, q_sub) grid
    b_sweep_rows: List[Dict[str, object]] = []
    for b_test in (4, 5, 6, 8):
        x_val = int("01010101"[:b_test], 2)
        y_val = int("10101010"[:b_test], 2)
        assert disj_pred(x_val, y_val) == 1
        psi_h_1 = [[(h ^ ob) & 3 for h in range(4)] for ob in range(2)]
        dag_b = {
            "H_0": DAGVertex("base", value=1, d_val=2),
            "A1_0": DAGVertex("base", value=x_val, d_val=b_test),
            "A2_0": DAGVertex("base", value=y_val, d_val=b_test),
            "H_0_1": DAGVertex(
                "readcleanbit_subround",
                H_prev="H_0", d_H=2, visits=[("A1_0", "A2_0")],
                b_width=b_test, pred_kind="disj", Psi_H=psi_h_1,
            ),
        }
        tr_b = run_readcleanbit_trial(
            GF2_4, d_pool=b_test, d_out=2, vertices=dag_b, root_vid="H_0_1",
            expected_word=psi_h_1[1][1], seed=18300 + b_test, lam=5,
            verify_every_rcb_restore=True,
        )
        assert tr_b["output_exact"] and tr_b["full_pool_restored"]
        expected_rcb_scratch = bit_width_for_count(b_test) + 1 + 4 + 1
        assert tr_b["max_rcb_scratch_bits"] == expected_rcb_scratch
        b_sweep_rows.append({
            "b": b_test,
            "measured_rcb_scratch_bits": tr_b["max_rcb_scratch_bits"],
            "expected_O_log_b_bits": expected_rcb_scratch,
            "naive_linear_b_buffer_bits": b_test + 4,
            "measured_peak_stack_bits": tr_b["max_clean_stack_bits"],
            "readcleanbit_calls": tr_b["total_readcleanbit_calls"],
            "all_restored": tr_b["full_pool_restored"],
        })

    mq_grid: Dict[str, Dict[str, int]] = {}
    for m_sub in (1, 2, 3, 4):
        mq_grid[f"m_sub_{m_sub}"] = {}
        for q_sub in (1, 2, 3):
            dag_mq: Dict[str, DAGVertex] = {
                "H_0": DAGVertex("base", value=1, d_val=2),
                "A1_0": DAGVertex("base", value=0b010101, d_val=6),
                "A2_0": DAGVertex("base", value=0b101010, d_val=6),
            }
            psi_q = [[(h ^ (ob & 3)) & 3 for h in range(4)] for ob in range(1 << q_sub)]
            h_cur = 1
            for s in range(1, m_sub + 1):
                prev_v = "H_0" if s == 1 else f"H_0_{s - 1}"
                dag_mq[f"H_0_{s}"] = DAGVertex(
                    "readcleanbit_subround",
                    H_prev=prev_v, d_H=2,
                    visits=[("A1_0", "A2_0")] * q_sub,
                    b_width=6, pred_kind="disj", Psi_H=psi_q,
                )
                h_cur = psi_q[(1 << q_sub) - 1][h_cur]
            tr_mq = run_readcleanbit_trial(
                GF2_4, d_pool=6, d_out=2, vertices=dag_mq, root_vid=f"H_0_{m_sub}",
                expected_word=h_cur, seed=18400 + 10 * m_sub + q_sub, lam=7,
            )
            assert tr_mq["output_exact"] and tr_mq["full_pool_restored"]
            mq_grid[f"m_sub_{m_sub}"][f"q_sub_{q_sub}"] = int(tr_mq["max_clean_stack_bits"])

    mq_cross_diffs: List[int] = []
    for m_sub in (1, 2, 3):
        for q_sub in (1, 2):
            v00 = mq_grid[f"m_sub_{m_sub}"][f"q_sub_{q_sub}"]
            v10 = mq_grid[f"m_sub_{m_sub + 1}"][f"q_sub_{q_sub}"]
            v01 = mq_grid[f"m_sub_{m_sub}"][f"q_sub_{q_sub + 1}"]
            v11 = mq_grid[f"m_sub_{m_sub + 1}"][f"q_sub_{q_sub + 1}"]
            # Subtraction-free verification: v11 + v00 == v10 + v01
            assert v11 + v00 == v10 + v01
            mq_cross_diffs.append((v11 + v00) - (v10 + v01))
    assert mq_cross_diffs == [0, 0, 0, 0, 0, 0]

    # 5. Piecewise D_adapt scaling law algebraic checks (Refinement 4 explicit positivity guards)
    scaling_checks: List[Dict[str, object]] = []
    for alpha in (
        Fraction(0, 1), Fraction(1, 10), Fraction(1, 5),
        Fraction(1, 4), Fraction(1, 3), Fraction(2, 5),
        Fraction(1, 2), Fraction(3, 5), Fraction(1, 1),
    ):
        if alpha <= Fraction(1, 5):
            e_exp, s_exp, b_exp = Fraction(1, 5), Fraction(2, 5), Fraction(2, 5)
            m_exp, q_exp = Fraction(1, 5), Fraction(1, 5)
            regime = "T^{2/5}_plateau"
        elif alpha <= Fraction(1, 2):
            e_exp = alpha
            s_exp = (Fraction(1, 1) + alpha) / 3
            b_exp = s_exp
            m_exp = s_exp - alpha
            q_exp = s_exp - alpha
            regime = "(T*D_adapt)^{1/3}_ramp" if alpha < Fraction(1, 2) else "exact_williams_T^{1/2}_wall"
        else:
            e_exp, s_exp, b_exp = Fraction(1, 2), Fraction(1, 2), Fraction(1, 2)
            m_exp, q_exp = Fraction(0, 1), Fraction(0, 1)
            regime = "saturated_williams_T^{1/2}_wall"

        assert b_exp <= s_exp and (m_exp + q_exp) <= s_exp
        assert (e_exp + m_exp) <= s_exp and (e_exp + q_exp) <= s_exp
        assert (b_exp + e_exp + m_exp + q_exp) == Fraction(1, 1)
        assert (s_exp < Fraction(1, 2)) == (alpha < Fraction(1, 2))
        scaling_checks.append({
            "alpha_adapt": f"{alpha.numerator}/{alpha.denominator}",
            "space_exp": f"{s_exp.numerator}/{s_exp.denominator}",
            "space_exp_dec": round(float(s_exp), 6),
            "b_exp": f"{b_exp.numerator}/{b_exp.denominator}",
            "E_eff_exp": f"{e_exp.numerator}/{e_exp.denominator}",
            "m_sub_exp": f"{m_exp.numerator}/{m_exp.denominator}",
            "q_sub_exp": f"{q_exp.numerator}/{q_exp.denominator}",
            "beats_sqrt_T": (s_exp < Fraction(1, 2)),
            "regime": regime,
        })

    return {
        "status": "PASS",
        "field_axioms": {
            "GF2_4": f4_axioms,
            "GF2_5": f5_axioms,
            "GF2_6": f6_axioms,
            "GF2_7": f7_axioms,
        },
        "fast_lookup_cross_validation_vs_naive": fast_lookup_audit,
        "exact_b6_predicate_ranks": {
            "DISJ_6": {"dim": 64, "rank_GF2": r2_disj6, "rank_GF3": r3_disj6},
            "MAJ_6_ge3": {"dim": 64, "rank_GF2": r2_maj6, "rank_GF3": r3_maj6},
        },
        "disj6_live_runs": {
            "E_layers": 2,
            "L_eff": 4,
            "m_sub": 2,
            "q_sub": 2,
            "b": 6,
            "boundary_sbox_anf_degree": 5,
            "rcb_scratch_bits": 9,
            "total_H2_runs": 9,
            "total_output_block_checks": 4,
            "all_9_H2_and_4_blocks_exact_and_restored": True,
            "cases_dH1": disj_results,
        },
        "maj6_live_runs": {
            "E_layers": 2,
            "L_eff": 4,
            "m_sub": 2,
            "q_sub": 2,
            "b": 6,
            "threshold": 3,
            "rcb_scratch_bits": 11,
            "total_H2_runs": 9,
            "total_output_block_checks": 4,
            "all_9_H2_and_4_blocks_exact_and_restored": True,
            "cases_dH1": maj_results,
        },
        "stack_b_independence_and_additive_mq": {
            "b_sweep_O_log_b_verified": b_sweep_rows,
            "non_adaptive_mq_peak_stack_bits": mq_grid,
            "non_adaptive_delta_m_delta_q_cross_diffs": mq_cross_diffs,
            "strictly_additive_zero_cross_term": True,
        },
        "piecewise_dadapt_scaling_law": {
            "formula": "S(T, D_adapt) = O~(max(T^{2/5}, (T * D_adapt)^{1/3})) < T^{1/2} iff D_adapt < T^{1/2}",
            "algebraic_checks": scaling_checks,
        },
    }


# ============================================================================
# 2. Exp 1B: Multi-Epoch Cross-Prime Barrier & Live 4-Engine Delta_r Delta_q
# ============================================================================

def nat_coprime_bezout_witness(p1: int, p2: int) -> Tuple[int, int, str]:
    """
    Pure-Nat positive-difference Bezout witness (Refinement 1):
    Given positive coprime p1, p2 (gcd(p1, p2) == 1), return (u, v, direction)
    with u, v >= 0 and either u * p1 == v * p2 + 1 or v * p2 == u * p1 + 1.
    """
    assert p1 > 0 and p2 > 0 and math.gcd(p1, p2) == 1
    u = pow(p1, -1, p2)
    v = (u * p1 - 1) // p2
    assert u >= 0 and v >= 0 and u * p1 == v * p2 + 1
    return u, v, "u*p1 = v*p2 + 1"


def verify_cross_prime_algebraic_obstruction() -> Dict[str, object]:
    """
    Refinement 1 algebraic barrier:
      1. Pure-Nat positive-difference Bezout across coprime prime pairs.
      2. Exhaustive zero-homomorphism Hom(GF(2^4), GF(3^3)) = {0} and
         Hom(GF(3^3), GF(2^4)) = {0} (both additive AND unital ring homs).
      3. Z/6Z orthogonal idempotents e2 = 3, e3 = 4 (e2 * e3 = 0 mod 6).
      4. Product ring GF(2^4) x GF(3^3) (432 elements) orthogonal idempotents
         and explicit componentwise polynomial splitting witness (0, 0) vs (0, 1).
    """
    bezout_witnesses: List[Dict[str, object]] = []
    for p1, p2 in ((2, 3), (3, 2), (2, 5), (3, 5), (2, 7), (3, 7), (5, 7), (2, 11), (3, 11)):
        u, v, form = nat_coprime_bezout_witness(p1, p2)
        assert u * p1 == v * p2 + 1
        bezout_witnesses.append({
            "p1": p1, "p2": p2, "gcd": 1, "u": u, "v": v, "identity": form, "verified": True,
        })

    # Additive homomorphisms: any f(x) in GF(3^3) with 2*f(x) = 0 must satisfy f(x) = 0
    # (and any g(y) in GF(2^4) with 3*g(y) = 0 must satisfy g(y) = 0)
    valid_add_f2_to_f3 = [y for y in range(27) if GF3_3.add(y, y) == 0]
    valid_ring_f2_to_f3 = [y for y in range(27) if GF3_3.add(y, y) == 0 and GF3_3.mul(y, y) == y]
    assert valid_add_f2_to_f3 == [0] and valid_ring_f2_to_f3 == [0]

    valid_add_f3_to_f2 = [x for x in range(16) if GF2_4.add(GF2_4.add(x, x), x) == 0]
    valid_ring_f3_to_f2 = [x for x in range(16) if GF2_4.add(GF2_4.add(x, x), x) == 0 and GF2_4.mul(x, x) == x]
    assert valid_add_f3_to_f2 == [0] and valid_ring_f3_to_f2 == [0]

    # Z/6Z orthogonal idempotents
    e2_z6, e3_z6 = 3, 4
    assert (e2_z6 * e2_z6) % 6 == e2_z6
    assert (e3_z6 * e3_z6) % 6 == e3_z6
    assert (e2_z6 + e3_z6) % 6 == 1
    assert (e2_z6 * e3_z6) % 6 == 0

    z6_cross_violations = 0
    for u2 in range(2):
        for v2 in range(2):
            for u3 in range(3):
                for v3 in range(3):
                    u_a = (e2_z6 * u2 + e3_z6 * u3) % 6
                    v_a = (e2_z6 * v2 + e3_z6 * v3) % 6
                    u_b = (e2_z6 * u2 + e3_z6 * ((u3 + 1) % 3)) % 6
                    v_b = (e2_z6 * v2 + e3_z6 * ((v3 + 2) % 3)) % 6
                    for i in range(4):
                        for j in range(4):
                            val_a = (pow(u_a, i, 6) * pow(v_a, j, 6)) % 6
                            val_b = (pow(u_b, i, 6) * pow(v_b, j, 6)) % 6
                            if (val_a % 2) != (val_b % 2):
                                z6_cross_violations += 1
    assert z6_cross_violations == 0

    # Product ring GF(2^4) x GF(3^3): 432 elements + componentwise polynomial splitting witness (0,0) vs (0,1)
    prod_ring_checked = 0
    for a in range(16):
        for b in range(27):
            p2 = (GF2_4.mul_tbl[1][a], GF3_3.mul_tbl[0][b])
            p3 = (GF2_4.mul_tbl[0][a], GF3_3.mul_tbl[1][b])
            assert p2 == (a, 0) and p3 == (0, b)
            assert (GF2_4.mul_tbl[p2[0]][p3[0]], GF3_3.mul_tbl[p2[1]][p3[1]]) == (0, 0)
            prod_ring_checked += 1
    assert prod_ring_checked == 432

    # Explicit polynomial splitting witness: evaluate 200 arbitrary degree-<=5 ring polynomials
    # over GF(2^4) x GF(3^3) at (0, 0) and (0, 1): first component ALWAYS matches c_0[0],
    # proving NO ring polynomial can separate (0, 0) from (0, 1) on component 1 (impossibility of I_1 * I_2)!
    rng_poly = random.Random(35180)
    splitting_witness_trials = 200
    first_comp_mismatches = 0
    for _ in range(splitting_witness_trials):
        deg = rng_poly.randint(1, 5)
        coeffs = [(rng_poly.randrange(16), rng_poly.randrange(27)) for _ in range(deg + 1)]
        # Evaluate P(x) = sum_k c_k * x^k at x0 = (0, 0) and x1 = (0, 1)
        def eval_prod_poly(x: Tuple[int, int]) -> Tuple[int, int]:
            acc2, acc3 = 0, 0
            pow2, pow3 = 1, 1
            for c2, c3 in coeffs:
                acc2 ^= GF2_4.mul_tbl[c2][pow2]
                acc3 = GF3_3.add_tbl[acc3][GF3_3.mul_tbl[c3][pow3]]
                pow2 = GF2_4.mul_tbl[pow2][x[0]]
                pow3 = GF3_3.mul_tbl[pow3][x[1]]
            return acc2, acc3

        p_00 = eval_prod_poly((0, 0))
        p_01 = eval_prod_poly((0, 1))
        if p_00[0] != p_01[0] or p_00[0] != coeffs[0][0]:
            first_comp_mismatches += 1
        # Verify general point splitting: P(a, b) == (P_2(a), P_3(b))
        xa, xb = rng_poly.randrange(16), rng_poly.randrange(27)
        p_ab = eval_prod_poly((xa, xb))
        p_a0 = eval_prod_poly((xa, 0))
        p_0b = eval_prod_poly((0, xb))
        assert p_ab == (p_a0[0], p_0b[1])
    assert first_comp_mismatches == 0

    return {
        "nat_coprime_bezout_witnesses": bezout_witnesses,
        "Hom_add_GF2p4_to_GF3p3": valid_add_f2_to_f3,
        "Hom_ring_GF2p4_to_GF3p3": valid_ring_f2_to_f3,
        "Hom_add_GF3p3_to_GF2p4": valid_add_f3_to_f2,
        "Hom_ring_GF3p3_to_GF2p4": valid_ring_f3_to_f2,
        "zero_homomorphism_both_directions": True,
        "no_unital_ring_hom_both_directions": True,
        "z6_orthogonal_idempotents": {
            "e2": e2_z6, "e3": e3_z6,
            "e2_sq_mod6": (e2_z6 * e2_z6) % 6,
            "e3_sq_mod6": (e3_z6 * e3_z6) % 6,
            "e2_plus_e3_mod6": (e2_z6 + e3_z6) % 6,
            "e2_mul_e3_mod6": (e2_z6 * e3_z6) % 6,
        },
        "z6_monomial_cross_channel_violations": z6_cross_violations,
        "product_ring_GF2p4_x_GF3p3_elements_verified": prod_ring_checked,
        "componentwise_poly_splitting_witness_00_vs_01": {
            "trials": splitting_witness_trials,
            "first_component_mismatches": first_comp_mismatches,
            "splitting_exact": True,
        },
        "cross_characteristic_polynomial_composition_impossible": True,
    }


class IntraEpochAdaptiveTM:
    """
    Unified multi-round (E in {1, 2}, r_max in {1, 2, 3, 4}, q_r in {1, 2, 3})
    intra-epoch adaptive 2-tape TM family with true intra-epoch write feedback
    (x_{r, i} depends on H_{e, r-1}) and bijective degree-(b-1) boundary S-boxes.
    """

    def __init__(self, b: int, E: int, r_max: int, q_r: int, pred_kind: str) -> None:
        self.b = b
        self.E = E
        self.r_max = r_max
        self.q_r = q_r
        self.pred_kind = pred_kind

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
                    rot_y = (e + r + 2 * i) % b
                    mask_y = (3 * e + 5 * r + 7 * i + 1) & ((1 << b) - 1)
                    yr.append(tuple(((k + rot_y) % b, (mask_y >> k) & 1) for k in range(b)))
                    xh: List[Tuple[Tuple[int, int], ...]] = []
                    for h in (0, 1):
                        rot_x = (2 * e + r + i + (2 if h else 0)) % b
                        mask_x = (5 * e + 3 * r + 11 * i + (0x15 if h else 0x0A)) & ((1 << b) - 1)
                        xh.append(tuple(((k + rot_x) % b, (mask_x >> k) & 1) for k in range(b)))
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

        if b == 4:
            self.s1_bdy = [make_aes_sbox_4(salt=310), make_aes_sbox_4(salt=311)]
            self.s2_bdy = [make_aes_sbox_4(salt=320), make_aes_sbox_4(salt=321)]
            self.s1_packed: Optional[List[int]] = None
            self.s2_packed: Optional[List[int]] = None
        elif b == 6:
            self.s1_bdy = [make_aes_sbox_6(salt=330), make_aes_sbox_6(salt=331)]
            self.s2_bdy = [make_aes_sbox_6(salt=340), make_aes_sbox_6(salt=341)]
            self.s1_packed = precompute_truth2d_packed_rows(self.s1_bdy, 1, 6, 6)
            self.s2_packed = precompute_truth2d_packed_rows(self.s2_bdy, 1, 6, 6)
        else:
            raise ValueError(f"Unsupported b={b}")

        # Precompute static per-k flat tuples (zero runtime memo, eliminates nested tuple indexing)
        self.x_spec_flat: List[List[Tuple[Tuple[Tuple[int, int, int, int], ...], ...]]] = []
        self.y_spec_flat: List[List[Tuple[Tuple[Tuple[int, int], ...], ...]]] = []
        self.xy_flat2: List[List[Tuple[Tuple[int, ...], ...]]] = []
        for e in range(E):
            xfe: List[Tuple[Tuple[Tuple[int, int, int, int], ...], ...]] = [()]
            yfe: List[Tuple[Tuple[Tuple[int, int], ...], ...]] = [()]
            xy2e: List[Tuple[Tuple[int, ...], ...]] = [()]
            for r in range(1, r_max + 1):
                xr = self.x_spec[e][r]
                yr = self.y_spec[e][r]
                xf_cur = tuple(
                    tuple((xr[i][0][k][0], xr[i][0][k][1], xr[i][1][k][0], xr[i][1][k][1]) for i in range(q_r))
                    for k in range(b)
                )
                yf_cur = tuple(
                    tuple(yr[i][k] for i in range(q_r))
                    for k in range(b)
                )
                xfe.append(xf_cur)
                yfe.append(yf_cur)
                if q_r == 2:
                    xy2e.append(tuple(
                        (
                            xf_cur[k][0][0], xf_cur[k][0][1], xf_cur[k][0][2], xf_cur[k][0][3],
                            xf_cur[k][1][0], xf_cur[k][1][1], xf_cur[k][1][2], xf_cur[k][1][3],
                            yf_cur[k][0][0], yf_cur[k][0][1], yf_cur[k][1][0], yf_cur[k][1][1],
                        )
                        for k in range(b)
                    ))
                else:
                    xy2e.append(())
            self.x_spec_flat.append(xfe)
            self.y_spec_flat.append(yfe)
            self.xy_flat2.append(xy2e)

    def apply_perm_mask(self, word: int, spec: Sequence[Tuple[int, int]]) -> int:
        out = 0
        for k, (src_bit, m_bit) in enumerate(spec):
            if (((word >> src_bit) & 1) ^ m_bit):
                out |= (1 << k)
        return out

    def eval_pred(self, x: int, y: int) -> int:
        if self.pred_kind == "ip4":
            return ip_mod2(x, y)
        if self.pred_kind == "mod3":
            return mod3_eq0(x, y)
        if self.pred_kind == "disj6":
            return disj_pred(x, y)
        if self.pred_kind == "fmix":
            return fmix_pred(x, y)
        raise ValueError(f"Unknown pred_kind: {self.pred_kind}")

    def run_direct(self, h0: int, a1_0: int, a2_0: int) -> Dict[str, object]:
        h, a1, a2 = h0 & 1, a1_0, a2_0
        h_epochs: List[int] = [h]
        for e in range(self.E):
            for r in range(1, self.r_max + 1):
                g_r = 0
                for i in range(self.q_r):
                    x = self.apply_perm_mask(a1, self.x_spec[e][r][i][h])
                    y = self.apply_perm_mask(a2, self.y_spec[e][r][i])
                    if self.eval_pred(x, y):
                        g_r |= (1 << i)
                h = self.psi_h[e][r][g_r][h]
            h_epochs.append(h)
            if e + 1 < self.E:
                a1 = self.s1_bdy[h][a1]
                a2 = self.s2_bdy[h][a2]
        return {"h0": h0 & 1, "h_final": h, "h_epochs": h_epochs, "a1_final": a1, "a2_final": a2}


# Integer node codes for fast zero-memo dispatch across all 4 engines:
#   kind 0 = H_{0,0}, kind 1 = A1_0, kind 2 = A2_0, kind 3 = A1_1, kind 4 = A2_1, kind 5 = H_{e,r}

class AdaptiveEngine1GF2IP4:
    """Engine 1: Single-field GF(2^4) IP_4 coherent s_H interpolation (ADDITIVE stack)."""

    def __init__(self, field: GF2m, tm: IntraEpochAdaptiveTM, h0: int, a1_0: int, a2_0: int, init_pool: List[List[int]]) -> None:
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

    def _add(self, kind_root: int, e_root: int, r_root: int, lam_root: int, target_root: int, pushed_root: int) -> None:
        F = self.F
        b = self.b
        h0 = self.h0
        a1_bits = self.a1_bits
        a2_bits = self.a2_bits
        pool = self.pool
        init_pool = self.init_pool
        others = self._others
        mul_tbl = F.mul_tbl
        basis_pref = F.basis_values_prefix
        w_b = self.w_b
        w_D = self.w_D
        D_H = self.D_H
        tm = self.tm
        r_max_tm = tm.r_max
        q_r_tm = tm.q_r
        s1_bdy = tm.s1_bdy
        s2_bdy = tm.s2_bdy
        psi_h_all = tm.psi_h
        x_flat_all = tm.x_spec_flat
        y_flat_all = tm.y_spec_flat

        total_add_calls = self.total_add_calls
        mid_pool_mutations = self.mid_pool_mutations
        first_mid_hash = self.first_mid_hash
        max_clean_stack_bits = self.max_clean_stack_bits
        cur_stack = self._cur_stack_bits
        frame_step1 = 7
        frame_step2 = 12 + 12 * q_r_tm

        def add_rec(kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
            nonlocal total_add_calls, mid_pool_mutations, first_mid_hash, max_clean_stack_bits, cur_stack
            total_add_calls += 1
            cur_sb = cur_stack + pushed_bits
            if cur_sb > max_clean_stack_bits:
                max_clean_stack_bits = cur_sb

            if kind == 1 or kind == 2:
                if lam:
                    tgt = pool[target]
                    for ell in (a1_bits if kind == 1 else a2_bits):
                        tgt[ell] ^= lam
                    tgt[b] ^= lam
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return
            if kind == 0:
                if lam:
                    tgt = pool[target]
                    if h0:
                        tgt[0] ^= lam
                    tgt[b] ^= lam
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return

            if lam == 0:
                return
            cur_stack = cur_sb
            if kind == 3 or kind == 4:
                sbox = s1_bdy if kind == 3 else s2_bdy
                a_bits = a1_bits if kind == 3 else a2_bits
                q1, q2 = others[target]
                tgt = pool[target]
                q1_reg = pool[q1]
                q2_reg = pool[q2]
                if cur_sb + 8 > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + 8
                for s1 in (0, 1):
                    if s1:
                        add_rec(5, 0, r_max_tm, s1, q1, 5)
                    b1 = (q1_reg[b] ^ q1_reg[0], q1_reg[0])
                    for s2 in range(b + 1):
                        if s2:
                            total_add_calls += 2
                            mid_pool_mutations += 2
                            for ell in a_bits:
                                q2_reg[ell] ^= s2
                            q2_reg[b] ^= s2
                            if first_mid_hash is None and pool != init_pool:
                                first_mid_hash = pool_sha256(pool)
                        b2 = basis_pref(q2_reg, b, b)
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
                                if w & 1:
                                    tgt[0] ^= prod
                                if w & 2:
                                    tgt[1] ^= prod
                                if w & 4:
                                    tgt[2] ^= prod
                                if w & 8:
                                    tgt[3] ^= prod
                                tgt[b] ^= prod
                        if s2:
                            for ell in a_bits:
                                q2_reg[ell] ^= s2
                            q2_reg[b] ^= s2
                    if s1:
                        add_rec(5, 0, r_max_tm, s1, q1, 5)
                mid_pool_mutations += 1
            else:  # kind == 5: H_{e, r}
                if r > 1:
                    pk, pe, pr = 5, e, r - 1
                elif e > 0:
                    pk, pe, pr = 5, e - 1, r_max_tm
                else:
                    pk, pe, pr = 0, 0, 0
                a1_k = 1 if e == 0 else 3
                a2_k = 2 if e == 0 else 4
                qH, qA = others[target]
                tgt = pool[target]
                qH_reg = pool[qH]
                qA_reg = pool[qA]
                psi_tbl = psi_h_all[e][r]
                xf_r = x_flat_all[e][r]
                yf_r = y_flat_all[e][r]
                pk_is_base = (pk == 0)
                if pk_is_base and cur_sb + frame_step1 > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + frame_step1
                if e == 0 and cur_sb + frame_step2 > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + frame_step2

                if e == 0 and q_r_tm == 2 and len(a1_bits) == 3 and len(a2_bits) == 3:
                    a1_0, a1_1, a1_2 = a1_bits
                    a2_0, a2_1, a2_2 = a2_bits
                    xy2_r = tm.xy_flat2[e][r]
                    p0_0, p0_1 = psi_tbl[0][0], psi_tbl[0][1]
                    p1_0, p1_1 = psi_tbl[1][0], psi_tbl[1][1]
                    p2_0, p2_1 = psi_tbl[2][0], psi_tbl[2][1]
                    p3_0, p3_1 = psi_tbl[3][0], psi_tbl[3][1]
                    for s_H in range(D_H + 1):
                        if s_H:
                            if pk_is_base:
                                if h0:
                                    qH_reg[0] ^= s_H
                                qH_reg[b] ^= s_H
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                            else:
                                add_rec(pk, pe, pr, s_H, qH, frame_step1)
                        zH_0 = qH_reg[0]
                        zH_star = qH_reg[b]
                        bh0 = zH_star ^ zH_0
                        mbh0 = mul_tbl[bh0]
                        mbh1 = mul_tbl[zH_0]

                        qb = qA_reg[b]
                        qb1 = qb ^ 1
                        f0 = 0
                        f1 = 0
                        for s0_0, m0_0, s1_0, m1_0, s0_1, m0_1, s1_1, m1_1, sb_0, mb_0, sb_1, mb_1 in xy2_r:
                            v00_0 = (qb ^ qA_reg[s0_0]) if m0_0 else qA_reg[s0_0]
                            v01_0 = (qb ^ qA_reg[s1_0]) if m1_0 else qA_reg[s1_0]
                            v00_1 = (qb ^ qA_reg[s0_1]) if m0_1 else qA_reg[s0_1]
                            v01_1 = (qb ^ qA_reg[s1_1]) if m1_1 else qA_reg[s1_1]
                            qA_reg[a1_0] ^= 1; qA_reg[a1_1] ^= 1; qA_reg[a1_2] ^= 1; qA_reg[b] = qb1
                            if first_mid_hash is None and pool != init_pool:
                                first_mid_hash = pool_sha256(pool)
                            v10_0 = (qb1 ^ qA_reg[s0_0]) if m0_0 else qA_reg[s0_0]
                            v11_0 = (qb1 ^ qA_reg[s1_0]) if m1_0 else qA_reg[s1_0]
                            v10_1 = (qb1 ^ qA_reg[s0_1]) if m0_1 else qA_reg[s0_1]
                            v11_1 = (qb1 ^ qA_reg[s1_1]) if m1_1 else qA_reg[s1_1]
                            xc0 = mbh0[v00_0 ^ v10_0] ^ mbh1[v01_0 ^ v11_0]
                            xc1 = mbh0[v00_1 ^ v10_1] ^ mbh1[v01_1 ^ v11_1]
                            qA_reg[a1_0] ^= 1; qA_reg[a1_1] ^= 1; qA_reg[a1_2] ^= 1; qA_reg[b] = qb

                            vy0_0 = (qb ^ qA_reg[sb_0]) if mb_0 else qA_reg[sb_0]
                            vy0_1 = (qb ^ qA_reg[sb_1]) if mb_1 else qA_reg[sb_1]
                            qA_reg[a2_0] ^= 1; qA_reg[a2_1] ^= 1; qA_reg[a2_2] ^= 1; qA_reg[b] = qb1
                            vy1_0 = (qb1 ^ qA_reg[sb_0]) if mb_0 else qA_reg[sb_0]
                            vy1_1 = (qb1 ^ qA_reg[sb_1]) if mb_1 else qA_reg[sb_1]
                            f0 ^= mul_tbl[xc0][vy0_0 ^ vy1_0]
                            f1 ^= mul_tbl[xc1][vy0_1 ^ vy1_1]
                            qA_reg[a2_0] ^= 1; qA_reg[a2_1] ^= 1; qA_reg[a2_2] ^= 1; qA_reg[b] = qb

                        mw = mul_tbl[mul_tbl[lam][w_D[s_H]]]
                        f0_0 = zH_star ^ f0
                        f1_0 = zH_star ^ f1
                        m_f0_0 = mul_tbl[f0_0]
                        m_f0_1 = mul_tbl[f0]
                        pr0 = m_f0_0[f1_0]
                        pr1 = m_f0_1[f1_0]
                        pr2 = m_f0_0[f1]
                        pr3 = m_f0_1[f1]
                        acc0 = (pr0 if p0_0 else 0) ^ (pr1 if p1_0 else 0) ^ (pr2 if p2_0 else 0) ^ (pr3 if p3_0 else 0)
                        acc1 = (pr0 if p0_1 else 0) ^ (pr1 if p1_1 else 0) ^ (pr2 if p2_1 else 0) ^ (pr3 if p3_1 else 0)
                        tgt[0] ^= mbh0[mw[acc0]] ^ mbh1[mw[acc1]]
                        tgt[b] ^= mul_tbl[mw[mul_tbl[zH_star][zH_star]]][zH_star]
                        if first_mid_hash is None and pool != init_pool:
                            first_mid_hash = pool_sha256(pool)

                        if s_H:
                            if pk_is_base:
                                if h0:
                                    qH_reg[0] ^= s_H
                                qH_reg[b] ^= s_H
                            else:
                                add_rec(pk, pe, pr, s_H, qH, frame_step1)
                    total_add_calls += (D_H + 1) * (4 * b) + (2 * D_H if pk_is_base else 0)
                    mid_pool_mutations += (D_H + 1) * (4 * b + 1) + (2 * D_H if pk_is_base else 0)
                else:
                    v0_0 = [0] * q_r_tm
                    v0_1 = [0] * q_r_tm
                    x_coh = [0] * q_r_tm
                    vy0 = [0] * q_r_tm
                    vals = [0] * q_r_tm
                    f_neg = [0] * q_r_tm
                    for s_H in range(D_H + 1):
                        if s_H:
                            if pk_is_base:
                                total_add_calls += 1
                                mid_pool_mutations += 1
                                if h0:
                                    qH_reg[0] ^= s_H
                                qH_reg[b] ^= s_H
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                            else:
                                add_rec(pk, pe, pr, s_H, qH, frame_step1)
                        zH_0 = qH_reg[0]
                        zH_star = qH_reg[b]
                        bh0 = zH_star ^ zH_0
                        bh1 = zH_0
                        mbh0 = mul_tbl[bh0]
                        mbh1 = mul_tbl[bh1]

                        for i in range(q_r_tm):
                            vals[i] = 0
                        for k in range(b):
                            xf_k = xf_r[k]
                            qb = qA_reg[b]
                            for i in range(q_r_tm):
                                s0, m0, s1, m1 = xf_k[i]
                                v0_0[i] = (qb ^ qA_reg[s0]) if m0 else qA_reg[s0]
                                v0_1[i] = (qb ^ qA_reg[s1]) if m1 else qA_reg[s1]
                            if e == 0:
                                total_add_calls += 2
                                mid_pool_mutations += 2
                                for ell in a1_bits:
                                    qA_reg[ell] ^= 1
                                qA_reg[b] ^= 1
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                                qb1 = qA_reg[b]
                                for i in range(q_r_tm):
                                    s0, m0, s1, m1 = xf_k[i]
                                    v1_0 = (qb1 ^ qA_reg[s0]) if m0 else qA_reg[s0]
                                    v1_1 = (qb1 ^ qA_reg[s1]) if m1 else qA_reg[s1]
                                    x_coh[i] = mbh0[v0_0[i] ^ v1_0] ^ mbh1[v0_1[i] ^ v1_1]
                                for ell in a1_bits:
                                    qA_reg[ell] ^= 1
                                qA_reg[b] ^= 1
                            else:
                                add_rec(a1_k, 0, 0, 1, qA, frame_step2)
                                qb1 = qA_reg[b]
                                for i in range(q_r_tm):
                                    s0, m0, s1, m1 = xf_k[i]
                                    v1_0 = (qb1 ^ qA_reg[s0]) if m0 else qA_reg[s0]
                                    v1_1 = (qb1 ^ qA_reg[s1]) if m1 else qA_reg[s1]
                                    x_coh[i] = mbh0[v0_0[i] ^ v1_0] ^ mbh1[v0_1[i] ^ v1_1]
                                add_rec(a1_k, 0, 0, 1, qA, frame_step2)

                            yf_k = yf_r[k]
                            qb = qA_reg[b]
                            for i in range(q_r_tm):
                                sb, mb = yf_k[i]
                                vy0[i] = (qb ^ qA_reg[sb]) if mb else qA_reg[sb]
                            if e == 0:
                                total_add_calls += 2
                                mid_pool_mutations += 2
                                for ell in a2_bits:
                                    qA_reg[ell] ^= 1
                                qA_reg[b] ^= 1
                                qb1 = qA_reg[b]
                                for i in range(q_r_tm):
                                    sb, mb = yf_k[i]
                                    vy1 = (qb1 ^ qA_reg[sb]) if mb else qA_reg[sb]
                                    vals[i] ^= mul_tbl[x_coh[i]][vy0[i] ^ vy1]
                                for ell in a2_bits:
                                    qA_reg[ell] ^= 1
                                qA_reg[b] ^= 1
                            else:
                                add_rec(a2_k, 0, 0, 1, qA, frame_step2)
                                qb1 = qA_reg[b]
                                for i in range(q_r_tm):
                                    sb, mb = yf_k[i]
                                    vy1 = (qb1 ^ qA_reg[sb]) if mb else qA_reg[sb]
                                    vals[i] ^= mul_tbl[x_coh[i]][vy0[i] ^ vy1]
                                add_rec(a2_k, 0, 0, 1, qA, frame_step2)

                        mw = mul_tbl[mul_tbl[lam][w_D[s_H]]]
                        for i in range(q_r_tm):
                            f_neg[i] = zH_star ^ vals[i]
                        for g in range(1 << q_r_tm):
                            prod_I = 1
                            for i in range(q_r_tm):
                                prod_I = mul_tbl[prod_I][vals[i] if ((g >> i) & 1) else f_neg[i]]
                            if prod_I:
                                c_g = mw[prod_I]
                                row_p = psi_tbl[g]
                                p0 = (bh0 if row_p[0] else 0) ^ (bh1 if row_p[1] else 0)
                                tgt[0] ^= mul_tbl[c_g][p0]
                                tgt[b] ^= mul_tbl[c_g][zH_star]
                        mid_pool_mutations += 1
                        if first_mid_hash is None and pool != init_pool:
                            first_mid_hash = pool_sha256(pool)

                        if s_H:
                            if pk_is_base:
                                total_add_calls += 1
                                mid_pool_mutations += 1
                                if h0:
                                    qH_reg[0] ^= s_H
                                qH_reg[b] ^= s_H
                            else:
                                add_rec(pk, pe, pr, s_H, qH, frame_step1)

            cur_stack = cur_sb - pushed_bits

        add_rec(kind_root, e_root, r_root, lam_root, target_root, pushed_root)
        self.total_add_calls = total_add_calls
        self.mid_pool_mutations = mid_pool_mutations
        self.first_mid_hash = first_mid_hash
        self.max_clean_stack_bits = max_clean_stack_bits
        self._cur_stack_bits = cur_stack


class AdaptiveEngine2GF3MOD3:
    """Engine 2: Single-field GF(3^3) MOD_3 coherent s_H interpolation (+/- undo, ADDITIVE stack)."""

    def __init__(self, field: GF3Cube, tm: IntraEpochAdaptiveTM, h0: int, a1_0: int, a2_0: int, init_pool: List[List[int]]) -> None:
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
        self.w1 = field.top_coeff_weights(1)
        self.w_b = field.top_coeff_weights(tm.b)
        self.D_H = 1 + 2 * tm.q_r
        self.w_D = field.top_coeff_weights(self.D_H)

    def _add(self, kind_root: int, e_root: int, r_root: int, lam_root: int, target_root: int, pushed_root: int) -> None:
        F = self.F
        b = self.b
        h0 = self.h0
        a1_bits = self.a1_bits
        a2_bits = self.a2_bits
        pool = self.pool
        init_pool = self.init_pool
        others = self._others
        add_tbl = F.add_tbl
        sub_tbl = F.sub_tbl
        neg_tbl = F.neg_tbl
        mul_tbl = F.mul_tbl
        neg1 = neg_tbl[1]
        w1 = self.w1
        w_b = self.w_b
        w_D = self.w_D
        D_H = self.D_H
        tm = self.tm
        r_max_tm = tm.r_max
        q_r_tm = tm.q_r
        s1_bdy = tm.s1_bdy
        s2_bdy = tm.s2_bdy
        psi_h_all = tm.psi_h
        x_flat_all = tm.x_spec_flat
        y_flat_all = tm.y_spec_flat
        basis_pref = F.basis_values_prefix
        add1_row = add_tbl[1]
        addn1_row = add_tbl[neg1]

        total_add_calls = self.total_add_calls
        mid_pool_mutations = self.mid_pool_mutations
        first_mid_hash = self.first_mid_hash
        max_clean_stack_bits = self.max_clean_stack_bits
        cur_stack = self._cur_stack_bits
        frame_step1 = 8
        frame_step2 = 13 + 15 * q_r_tm

        def add_rec(kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
            nonlocal total_add_calls, mid_pool_mutations, first_mid_hash, max_clean_stack_bits, cur_stack
            total_add_calls += 1
            cur_sb = cur_stack + pushed_bits
            if cur_sb > max_clean_stack_bits:
                max_clean_stack_bits = cur_sb

            if kind == 1 or kind == 2:
                if lam:
                    tgt = pool[target]
                    arow = add_tbl[lam]
                    for ell in (a1_bits if kind == 1 else a2_bits):
                        tgt[ell] = arow[tgt[ell]]
                    tgt[b] = arow[tgt[b]]
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return
            if kind == 0:
                if lam:
                    tgt = pool[target]
                    arow = add_tbl[lam]
                    if h0:
                        tgt[0] = arow[tgt[0]]
                    tgt[b] = arow[tgt[b]]
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return

            if lam == 0:
                return
            cur_stack = cur_sb
            if kind == 3 or kind == 4:
                sbox = s1_bdy if kind == 3 else s2_bdy
                a_bits = a1_bits if kind == 3 else a2_bits
                q1, q2 = others[target]
                tgt = pool[target]
                q1_reg = pool[q1]
                q2_reg = pool[q2]
                if cur_sb + 9 > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + 9
                for s1 in (0, 1):
                    if s1:
                        add_rec(5, 0, r_max_tm, s1, q1, 6)
                    b1 = (sub_tbl[q1_reg[b]][q1_reg[0]], q1_reg[0])
                    c1 = mul_tbl[lam][w1[s1]]
                    for s2 in range(b + 1):
                        if s2:
                            total_add_calls += 2
                            mid_pool_mutations += 2
                            arow_s2 = add_tbl[s2]
                            for ell in a_bits:
                                q2_reg[ell] = arow_s2[q2_reg[ell]]
                            q2_reg[b] = arow_s2[q2_reg[b]]
                            if first_mid_hash is None and pool != init_pool:
                                first_mid_hash = pool_sha256(pool)
                        b2 = basis_pref(q2_reg, b, b)
                        c12 = mul_tbl[c1][w_b[s2]]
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
                                prow = add_tbl[prod]
                                w = row[a_val]
                                if w & 1:
                                    tgt[0] = prow[tgt[0]]
                                if w & 2:
                                    tgt[1] = prow[tgt[1]]
                                if w & 4:
                                    tgt[2] = prow[tgt[2]]
                                if w & 8:
                                    tgt[3] = prow[tgt[3]]
                                tgt[b] = prow[tgt[b]]
                        if s2:
                            arow_ns2 = add_tbl[neg_tbl[s2]]
                            for ell in a_bits:
                                q2_reg[ell] = arow_ns2[q2_reg[ell]]
                            q2_reg[b] = arow_ns2[q2_reg[b]]
                    if s1:
                        add_rec(5, 0, r_max_tm, neg_tbl[s1], q1, 6)
                mid_pool_mutations += 1
            else:  # kind == 5: H_{e, r}
                if r > 1:
                    pk, pe, pr = 5, e, r - 1
                elif e > 0:
                    pk, pe, pr = 5, e - 1, r_max_tm
                else:
                    pk, pe, pr = 0, 0, 0
                a1_k = 1 if e == 0 else 3
                a2_k = 2 if e == 0 else 4
                qH, qA = others[target]
                tgt = pool[target]
                qH_reg = pool[qH]
                qA_reg = pool[qA]
                psi_tbl = psi_h_all[e][r]
                xf_r = x_flat_all[e][r]
                yf_r = y_flat_all[e][r]
                pk_is_base = (pk == 0)
                if pk_is_base and cur_sb + frame_step1 > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + frame_step1
                if e == 0 and cur_sb + frame_step2 > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + frame_step2

                if e == 0 and q_r_tm == 2 and len(a1_bits) == 3 and len(a2_bits) == 3:
                    a1_0, a1_1, a1_2 = a1_bits
                    a2_0, a2_1, a2_2 = a2_bits
                    xy2_r = tm.xy_flat2[e][r]
                    p0_0, p0_1 = psi_tbl[0][0], psi_tbl[0][1]
                    p1_0, p1_1 = psi_tbl[1][0], psi_tbl[1][1]
                    p2_0, p2_1 = psi_tbl[2][0], psi_tbl[2][1]
                    p3_0, p3_1 = psi_tbl[3][0], psi_tbl[3][1]
                    for s_H in range(D_H + 1):
                        if s_H:
                            if pk_is_base:
                                arow_s = add_tbl[s_H]
                                if h0:
                                    qH_reg[0] = arow_s[qH_reg[0]]
                                qH_reg[b] = arow_s[qH_reg[b]]
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                            else:
                                add_rec(pk, pe, pr, s_H, qH, frame_step1)
                        zH_0 = qH_reg[0]
                        zH_star = qH_reg[b]
                        bh0 = sub_tbl[zH_star][zH_0]
                        zstar_sq = mul_tbl[zH_star][zH_star]
                        mbh0 = mul_tbl[bh0]
                        mbh1 = mul_tbl[zH_0]

                        qb = qA_reg[b]
                        qb1 = add1_row[qb]
                        f0 = 0
                        f1 = 0
                        for s0_0, m0_0, s1_0, m1_0, s0_1, m0_1, s1_1, m1_1, sb_0, mb_0, sb_1, mb_1 in xy2_r:
                            o00 = qA_reg[s0_0]; o01 = qA_reg[s1_0]
                            o10 = qA_reg[s0_1]; o11 = qA_reg[s1_1]
                            qA_reg[a1_0] = add1_row[qA_reg[a1_0]]
                            qA_reg[a1_1] = add1_row[qA_reg[a1_1]]
                            qA_reg[a1_2] = add1_row[qA_reg[a1_2]]
                            qA_reg[b] = qb1
                            if first_mid_hash is None and pool != init_pool:
                                first_mid_hash = pool_sha256(pool)
                            d00 = sub_tbl[qA_reg[s0_0]][o00]
                            if m0_0:
                                d00 = 1 - d00
                            d01 = sub_tbl[qA_reg[s1_0]][o01]
                            if m1_0:
                                d01 = 1 - d01
                            d10 = sub_tbl[qA_reg[s0_1]][o10]
                            if m0_1:
                                d10 = 1 - d10
                            d11 = sub_tbl[qA_reg[s1_1]][o11]
                            if m1_1:
                                d11 = 1 - d11
                            qA_reg[a1_0] = addn1_row[qA_reg[a1_0]]
                            qA_reg[a1_1] = addn1_row[qA_reg[a1_1]]
                            qA_reg[a1_2] = addn1_row[qA_reg[a1_2]]
                            qA_reg[b] = addn1_row[qb1]
                            xc0 = (zH_star if d01 else bh0) if d00 else (zH_0 if d01 else 0)
                            xc1 = (zH_star if d11 else bh0) if d10 else (zH_0 if d11 else 0)

                            oy0 = qA_reg[sb_0]; oy1 = qA_reg[sb_1]
                            qA_reg[a2_0] = add1_row[qA_reg[a2_0]]
                            qA_reg[a2_1] = add1_row[qA_reg[a2_1]]
                            qA_reg[a2_2] = add1_row[qA_reg[a2_2]]
                            qA_reg[b] = qb1
                            dy0 = sub_tbl[qA_reg[sb_0]][oy0]
                            if mb_0:
                                dy0 = 1 - dy0
                            dy1 = sub_tbl[qA_reg[sb_1]][oy1]
                            if mb_1:
                                dy1 = 1 - dy1
                            qA_reg[a2_0] = addn1_row[qA_reg[a2_0]]
                            qA_reg[a2_1] = addn1_row[qA_reg[a2_1]]
                            qA_reg[a2_2] = addn1_row[qA_reg[a2_2]]
                            qA_reg[b] = addn1_row[qb1]
                            if dy0:
                                f0 = add_tbl[f0][xc0]
                            if dy1:
                                f1 = add_tbl[f1][xc1]

                        mw = mul_tbl[mul_tbl[lam][w_D[s_H]]]
                        f0_sq = mul_tbl[f0][f0]
                        f1_sq = mul_tbl[f1][f1]
                        g0_1 = sub_tbl[zstar_sq][f0_sq]
                        g1_1 = sub_tbl[zstar_sq][f1_sq]
                        mf0 = mul_tbl[f0_sq]
                        mg0 = mul_tbl[g0_1]
                        pr0 = mf0[f1_sq]
                        pr1 = mg0[f1_sq]
                        pr2 = mf0[g1_1]
                        pr3 = mg0[g1_1]
                        acc0 = 0
                        if p0_0:
                            acc0 = pr0
                        if p1_0:
                            acc0 = add_tbl[acc0][pr1]
                        if p2_0:
                            acc0 = add_tbl[acc0][pr2]
                        if p3_0:
                            acc0 = add_tbl[acc0][pr3]
                        acc1 = 0
                        if p0_1:
                            acc1 = pr0
                        if p1_1:
                            acc1 = add_tbl[acc1][pr1]
                        if p2_1:
                            acc1 = add_tbl[acc1][pr2]
                        if p3_1:
                            acc1 = add_tbl[acc1][pr3]
                        tgt[0] = add_tbl[tgt[0]][add_tbl[mbh0[mw[acc0]]][mbh1[mw[acc1]]]]
                        tgt[b] = add_tbl[tgt[b]][mul_tbl[mw[mul_tbl[zstar_sq][zstar_sq]]][zH_star]]
                        if first_mid_hash is None and pool != init_pool:
                            first_mid_hash = pool_sha256(pool)

                        if s_H:
                            if pk_is_base:
                                arow_ns = add_tbl[neg_tbl[s_H]]
                                if h0:
                                    qH_reg[0] = arow_ns[qH_reg[0]]
                                qH_reg[b] = arow_ns[qH_reg[b]]
                            else:
                                add_rec(pk, pe, pr, neg_tbl[s_H], qH, frame_step1)
                    total_add_calls += (D_H + 1) * (4 * b) + (2 * D_H if pk_is_base else 0)
                    mid_pool_mutations += (D_H + 1) * (4 * b + 1) + (2 * D_H if pk_is_base else 0)
                else:
                    f_vals = [0] * q_r_tm
                    v0_0 = [0] * q_r_tm
                    v0_1 = [0] * q_r_tm
                    x_coh = [0] * q_r_tm
                    vy0 = [0] * q_r_tm
                    f_sq = [0] * q_r_tm
                    f_inv = [0] * q_r_tm
                    for s_H in range(D_H + 1):
                        if s_H:
                            if pk_is_base:
                                total_add_calls += 1
                                mid_pool_mutations += 1
                                arow_s = add_tbl[s_H]
                                if h0:
                                    qH_reg[0] = arow_s[qH_reg[0]]
                                qH_reg[b] = arow_s[qH_reg[b]]
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                            else:
                                add_rec(pk, pe, pr, s_H, qH, frame_step1)
                        zH_0 = qH_reg[0]
                        zH_star = qH_reg[b]
                        bh0 = sub_tbl[zH_star][zH_0]
                        bh1 = zH_0
                        zstar_sq = mul_tbl[zH_star][zH_star]
                        mbh0 = mul_tbl[bh0]
                        mbh1 = mul_tbl[bh1]

                        for i in range(q_r_tm):
                            f_vals[i] = 0
                        for k in range(b):
                            xf_k = xf_r[k]
                            qb = qA_reg[b]
                            sqb = sub_tbl[qb]
                            for i in range(q_r_tm):
                                s0, m0, s1, m1 = xf_k[i]
                                v0_0[i] = sqb[qA_reg[s0]] if m0 else qA_reg[s0]
                                v0_1[i] = sqb[qA_reg[s1]] if m1 else qA_reg[s1]
                            if e == 0:
                                total_add_calls += 2
                                mid_pool_mutations += 2
                                for ell in a1_bits:
                                    qA_reg[ell] = add1_row[qA_reg[ell]]
                                qA_reg[b] = add1_row[qb]
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                                sqb1 = sub_tbl[qA_reg[b]]
                                for i in range(q_r_tm):
                                    s0, m0, s1, m1 = xf_k[i]
                                    v1_0 = sqb1[qA_reg[s0]] if m0 else qA_reg[s0]
                                    v1_1 = sqb1[qA_reg[s1]] if m1 else qA_reg[s1]
                                    x_coh[i] = add_tbl[mbh0[sub_tbl[v1_0][v0_0[i]]]][mbh1[sub_tbl[v1_1][v0_1[i]]]]
                                for ell in a1_bits:
                                    qA_reg[ell] = addn1_row[qA_reg[ell]]
                                qA_reg[b] = addn1_row[qA_reg[b]]
                            else:
                                add_rec(a1_k, 0, 0, 1, qA, frame_step2)
                                sqb1 = sub_tbl[qA_reg[b]]
                                for i in range(q_r_tm):
                                    s0, m0, s1, m1 = xf_k[i]
                                    v1_0 = sqb1[qA_reg[s0]] if m0 else qA_reg[s0]
                                    v1_1 = sqb1[qA_reg[s1]] if m1 else qA_reg[s1]
                                    x_coh[i] = add_tbl[mbh0[sub_tbl[v1_0][v0_0[i]]]][mbh1[sub_tbl[v1_1][v0_1[i]]]]
                                add_rec(a1_k, 0, 0, neg1, qA, frame_step2)

                            yf_k = yf_r[k]
                            qb = qA_reg[b]
                            sqb = sub_tbl[qb]
                            for i in range(q_r_tm):
                                sb, mb = yf_k[i]
                                vy0[i] = sqb[qA_reg[sb]] if mb else qA_reg[sb]
                            if e == 0:
                                total_add_calls += 2
                                mid_pool_mutations += 2
                                for ell in a2_bits:
                                    qA_reg[ell] = add1_row[qA_reg[ell]]
                                qA_reg[b] = add1_row[qb]
                                sqb1 = sub_tbl[qA_reg[b]]
                                for i in range(q_r_tm):
                                    sb, mb = yf_k[i]
                                    vy1 = sqb1[qA_reg[sb]] if mb else qA_reg[sb]
                                    f_vals[i] = add_tbl[f_vals[i]][mul_tbl[x_coh[i]][sub_tbl[vy1][vy0[i]]]]
                                for ell in a2_bits:
                                    qA_reg[ell] = addn1_row[qA_reg[ell]]
                                qA_reg[b] = addn1_row[qA_reg[b]]
                            else:
                                add_rec(a2_k, 0, 0, 1, qA, frame_step2)
                                sqb1 = sub_tbl[qA_reg[b]]
                                for i in range(q_r_tm):
                                    sb, mb = yf_k[i]
                                    vy1 = sqb1[qA_reg[sb]] if mb else qA_reg[sb]
                                    f_vals[i] = add_tbl[f_vals[i]][mul_tbl[x_coh[i]][sub_tbl[vy1][vy0[i]]]]
                                add_rec(a2_k, 0, 0, neg1, qA, frame_step2)

                        mw = mul_tbl[mul_tbl[lam][w_D[s_H]]]
                        for i in range(q_r_tm):
                            fsi = mul_tbl[f_vals[i]][f_vals[i]]
                            f_sq[i] = fsi
                            f_inv[i] = sub_tbl[zstar_sq][fsi]
                        for g in range(1 << q_r_tm):
                            prod_I = 1
                            for i in range(q_r_tm):
                                prod_I = mul_tbl[prod_I][f_inv[i] if ((g >> i) & 1) else f_sq[i]]
                            if prod_I:
                                c_g = mw[prod_I]
                                row_p = psi_tbl[g]
                                p0 = add_tbl[bh0 if row_p[0] else 0][bh1 if row_p[1] else 0]
                                tgt[0] = add_tbl[tgt[0]][mul_tbl[c_g][p0]]
                                tgt[b] = add_tbl[tgt[b]][mul_tbl[c_g][zH_star]]
                        mid_pool_mutations += 1
                        if first_mid_hash is None and pool != init_pool:
                            first_mid_hash = pool_sha256(pool)

                        if s_H:
                            if pk_is_base:
                                total_add_calls += 1
                                mid_pool_mutations += 1
                                arow_ns = add_tbl[neg_tbl[s_H]]
                                if h0:
                                    qH_reg[0] = arow_ns[qH_reg[0]]
                                qH_reg[b] = arow_ns[qH_reg[b]]
                            else:
                                add_rec(pk, pe, pr, neg_tbl[s_H], qH, frame_step1)

            cur_stack = cur_sb - pushed_bits

        add_rec(kind_root, e_root, r_root, lam_root, target_root, pushed_root)
        self.total_add_calls = total_add_calls
        self.mid_pool_mutations = mid_pool_mutations
        self.first_mid_hash = first_mid_hash
        self.max_clean_stack_bits = max_clean_stack_bits
        self._cur_stack_bits = cur_stack


class AdaptiveEngine3ReadCleanBitDISJ6:
    """Engine 3: ReadCleanBit DISJ_6 under intra-epoch feedback (MULTIPLICATIVE stack collapse!)."""

    def __init__(self, field: GF2m, tm: IntraEpochAdaptiveTM, h0: int, a1_0: int, a2_0: int, init_pool: List[List[int]]) -> None:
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

    def _add(self, kind_root: int, e_root: int, r_root: int, lam_root: int, target_root: int, pushed_root: int) -> None:
        F = self.F
        b = self.b
        h0 = self.h0
        a1_bits = self.a1_bits
        a2_bits = self.a2_bits
        pool = self.pool
        init_pool = self.init_pool
        others = self._others
        mul_tbl = F.mul_tbl
        red_tbl = F.red_tbl
        pow6_tbl = F.pow6_tbl
        basis_planes6 = F.basis_planes6
        w_b = self.w_b
        tm = self.tm
        r_max_tm = tm.r_max
        q_r_tm = tm.q_r
        s1_packed = tm.s1_packed
        s2_packed = tm.s2_packed
        assert s1_packed is not None and s2_packed is not None
        psi_h_all = tm.psi_h
        x_spec_all = tm.x_spec
        y_spec_all = tm.y_spec
        mask64 = 0xFFFFFFFFFFFFFFFF

        total_add_calls = self.total_add_calls
        mid_pool_mutations = self.mid_pool_mutations
        first_mid_hash = self.first_mid_hash
        max_clean_stack_bits = self.max_clean_stack_bits
        cur_stack = self._cur_stack_bits
        frame_rcb_visit = 14 + q_r_tm
        frame_with_gr = q_r_tm + 5

        def add_rec(kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
            nonlocal total_add_calls, mid_pool_mutations, first_mid_hash, max_clean_stack_bits, cur_stack
            total_add_calls += 1
            cur_sb = cur_stack + pushed_bits
            if cur_sb > max_clean_stack_bits:
                max_clean_stack_bits = cur_sb

            if kind == 1 or kind == 2:
                if lam:
                    tgt = pool[target]
                    for ell in (a1_bits if kind == 1 else a2_bits):
                        tgt[ell] ^= lam
                    tgt[b] ^= lam
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return
            if kind == 0:
                if lam:
                    tgt = pool[target]
                    if h0:
                        tgt[0] ^= lam
                    tgt[b] ^= lam
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return

            if lam == 0:
                return
            cur_stack = cur_sb
            if kind == 3 or kind == 4:
                packed_rows = s1_packed if kind == 3 else s2_packed
                a_bits = a1_bits if kind == 3 else a2_bits
                q1, q2 = others[target]
                tgt = pool[target]
                q1_reg = pool[q1]
                q2_reg = pool[q2]
                if cur_sb + 8 > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + 8
                pr0, pr1 = packed_rows[0], packed_rows[1]
                for s1 in (0, 1):
                    if s1:
                        add_rec(5, 0, r_max_tm, s1, q1, 5)
                    zs1 = q1_reg[6]
                    b1_1 = q1_reg[0]
                    b1_0 = zs1 ^ b1_1
                    tp0 = tp1 = tp2 = tp3 = 0
                    if b1_0:
                        if b1_0 & 1:
                            tp0 ^= pr0
                        if b1_0 & 2:
                            tp1 ^= pr0
                        if b1_0 & 4:
                            tp2 ^= pr0
                        if b1_0 & 8:
                            tp3 ^= pr0
                    if b1_1:
                        if b1_1 & 1:
                            tp0 ^= pr1
                        if b1_1 & 2:
                            tp1 ^= pr1
                        if b1_1 & 4:
                            tp2 ^= pr1
                        if b1_1 & 8:
                            tp3 ^= pr1
                    t_planes = (
                        (tp0 & mask64, tp1 & mask64, tp2 & mask64, tp3 & mask64),
                        ((tp0 >> 64) & mask64, (tp1 >> 64) & mask64, (tp2 >> 64) & mask64, (tp3 >> 64) & mask64),
                        ((tp0 >> 128) & mask64, (tp1 >> 128) & mask64, (tp2 >> 128) & mask64, (tp3 >> 128) & mask64),
                        ((tp0 >> 192) & mask64, (tp1 >> 192) & mask64, (tp2 >> 192) & mask64, (tp3 >> 192) & mask64),
                        ((tp0 >> 256) & mask64, (tp1 >> 256) & mask64, (tp2 >> 256) & mask64, (tp3 >> 256) & mask64),
                        ((tp0 >> 320) & mask64, (tp1 >> 320) & mask64, (tp2 >> 320) & mask64, (tp3 >> 320) & mask64),
                    )
                    for s2 in range(7):
                        if s2:
                            total_add_calls += 2
                            mid_pool_mutations += 2
                            for ell in a_bits:
                                q2_reg[ell] ^= s2
                            q2_reg[6] ^= s2
                            if first_mid_hash is None and pool != init_pool:
                                first_mid_hash = pool_sha256(pool)
                        m12 = mul_tbl[mul_tbl[lam][w_b[s2]]]
                        p0, p1, p2, p3 = basis_planes6(q2_reg)
                        for ell in range(6):
                            t0, t1, t2, t3 = t_planes[ell]
                            c0_b = (t0 & p0).bit_count() & 1
                            c1_b = ((t0 & p1) ^ (t1 & p0)).bit_count() & 1
                            c2_b = ((t0 & p2) ^ (t1 & p1) ^ (t2 & p0)).bit_count() & 1
                            c3_b = ((t0 & p3) ^ (t1 & p2) ^ (t2 & p1) ^ (t3 & p0)).bit_count() & 1
                            c4_b = ((t1 & p3) ^ (t2 & p2) ^ (t3 & p1)).bit_count() & 1
                            c5_b = ((t2 & p3) ^ (t3 & p2)).bit_count() & 1
                            c6_b = (t3 & p3).bit_count() & 1
                            acc = red_tbl[
                                c0_b | (c1_b << 1) | (c2_b << 2) | (c3_b << 3)
                                | (c4_b << 4) | (c5_b << 5) | (c6_b << 6)
                            ]
                            if acc:
                                tgt[ell] ^= m12[acc]
                        tgt[6] ^= m12[mul_tbl[zs1][pow6_tbl[q2_reg[6]]]]
                        if s2:
                            for ell in a_bits:
                                q2_reg[ell] ^= s2
                            q2_reg[6] ^= s2
                    if s1:
                        add_rec(5, 0, r_max_tm, s1, q1, 5)
                mid_pool_mutations += 1
            else:  # kind == 5: H_{e, r}
                if r > 1:
                    pk, pe, pr = 5, e, r - 1
                elif e > 0:
                    pk, pe, pr = 5, e - 1, r_max_tm
                else:
                    pk, pe, pr = 0, 0, 0
                a1_k = 1 if e == 0 else 3
                a2_k = 2 if e == 0 else 4
                qH, qS = others[target]
                tgt = pool[target]
                qH_reg = pool[qH]
                qS_reg = pool[qS]
                pk_is_base = (pk == 0)

                old_h = qS_reg[0]
                if pk_is_base:
                    if cur_sb + 5 > max_clean_stack_bits:
                        max_clean_stack_bits = cur_sb + 5
                    total_add_calls += 2
                    mid_pool_mutations += 2
                    if h0:
                        qS_reg[0] ^= 1
                    qS_reg[b] ^= 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                    h_clean = qS_reg[0] ^ old_h
                    if h0:
                        qS_reg[0] ^= 1
                    qS_reg[b] ^= 1
                else:
                    add_rec(pk, pe, pr, 1, qS, 5)
                    h_clean = qS_reg[0] ^ old_h
                    add_rec(pk, pe, pr, 1, qS, 5)

                g_r = 0
                x_spec_r = x_spec_all[e][r]
                y_spec_r = y_spec_all[e][r]
                if e == 0 and cur_sb + frame_rcb_visit > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + frame_rcb_visit
                for i in range(q_r_tm):
                    spec_x = x_spec_r[i][h_clean]
                    spec_y = y_spec_r[i]
                    intersected = 0
                    if e == 0:
                        for t in range(b):
                            total_add_calls += 4
                            mid_pool_mutations += 4
                            sx, mx = spec_x[t]
                            old_x = qS_reg[sx]
                            for ell in a1_bits:
                                qS_reg[ell] ^= 1
                            qS_reg[b] ^= 1
                            if first_mid_hash is None and pool != init_pool:
                                first_mid_hash = pool_sha256(pool)
                            x_t = (qS_reg[sx] ^ old_x) ^ mx
                            for ell in a1_bits:
                                qS_reg[ell] ^= 1
                            qS_reg[b] ^= 1

                            sy, my = spec_y[t]
                            old_y = qS_reg[sy]
                            for ell in a2_bits:
                                qS_reg[ell] ^= 1
                            qS_reg[b] ^= 1
                            y_t = (qS_reg[sy] ^ old_y) ^ my
                            for ell in a2_bits:
                                qS_reg[ell] ^= 1
                            qS_reg[b] ^= 1
                            intersected |= (x_t & y_t)
                    else:
                        for t in range(b):
                            sx, mx = spec_x[t]
                            old_x = qS_reg[sx]
                            add_rec(a1_k, 0, 0, 1, qS, frame_rcb_visit)
                            x_t = (qS_reg[sx] ^ old_x) ^ mx
                            add_rec(a1_k, 0, 0, 1, qS, frame_rcb_visit)

                            sy, my = spec_y[t]
                            old_y = qS_reg[sy]
                            add_rec(a2_k, 0, 0, 1, qS, frame_rcb_visit)
                            y_t = (qS_reg[sy] ^ old_y) ^ my
                            add_rec(a2_k, 0, 0, 1, qS, frame_rcb_visit)

                            intersected |= (x_t & y_t)
                    if not intersected:
                        g_r |= (1 << i)

                # Phase B: g_r (q_r clean bits!) sits LIVE across Add(H_{e, r-1}) -> Omega(E*r_max*q_r)!
                row_psi = psi_h_all[e][r][g_r]
                if pk_is_base and cur_sb + frame_with_gr > max_clean_stack_bits:
                    max_clean_stack_bits = cur_sb + frame_with_gr
                mlam = mul_tbl[lam]
                for s_H in (0, 1):
                    if s_H:
                        if pk_is_base:
                            total_add_calls += 1
                            mid_pool_mutations += 1
                            if h0:
                                qH_reg[0] ^= 1
                            qH_reg[b] ^= 1
                            if first_mid_hash is None and pool != init_pool:
                                first_mid_hash = pool_sha256(pool)
                        else:
                            add_rec(pk, pe, pr, s_H, qH, frame_with_gr)
                    zH_0 = qH_reg[0]
                    zH_star = qH_reg[b]
                    bh0 = zH_star ^ zH_0
                    bh1 = zH_0
                    p0 = (bh0 if row_psi[0] else 0) ^ (bh1 if row_psi[1] else 0)
                    tgt[0] ^= mlam[p0]
                    tgt[b] ^= mlam[zH_star]
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                    if s_H:
                        if pk_is_base:
                            total_add_calls += 1
                            mid_pool_mutations += 1
                            if h0:
                                qH_reg[0] ^= 1
                            qH_reg[b] ^= 1
                        else:
                            add_rec(pk, pe, pr, s_H, qH, frame_with_gr)

            cur_stack = cur_sb - pushed_bits

        add_rec(kind_root, e_root, r_root, lam_root, target_root, pushed_root)
        self.total_add_calls = total_add_calls
        self.mid_pool_mutations = mid_pool_mutations
        self.first_mid_hash = first_mid_hash
        self.max_clean_stack_bits = max_clean_stack_bits
        self._cur_stack_bits = cur_stack


class AdaptiveEngine4CRTFmix:
    """
    Engine 4: Live tandem Multi-Prime CRT GF(2^4) x GF(3^3) on intra-epoch
    adaptive F_mix = IP_4 mod 2 XOR MOD_3!
    Cross-prime handoff holds q_r clean bits LIVE across Add(H_{e, r-1}),
    producing exact subtraction-free Delta_r Delta_q = 2 at E = 1 and 4 at E = 2!
    """

    def __init__(
        self,
        f2: GF2m,
        f3: GF3Cube,
        tm: IntraEpochAdaptiveTM,
        h0: int,
        a1_0: int,
        a2_0: int,
        init_pool2: List[List[int]],
        init_pool3: List[List[int]],
    ) -> None:
        self.F2 = f2
        self.F3 = f3
        self.tm = tm
        self.b = tm.b
        self.h0 = h0 & 1
        self.a1_bits = tuple(ell for ell in range(tm.b) if (a1_0 >> ell) & 1)
        self.a2_bits = tuple(ell for ell in range(tm.b) if (a2_0 >> ell) & 1)
        self.init_pool2 = [list(r) for r in init_pool2]
        self.pool2 = [list(r) for r in init_pool2]
        self.init_pool3 = [list(r) for r in init_pool3]
        self.pool3 = [list(r) for r in init_pool3]
        self.init_hash2 = pool_sha256(self.pool2)
        self.init_hash3 = pool_sha256(self.pool3)
        self.first_mid_hash2: Optional[str] = None
        self.first_mid_hash3: Optional[str] = None
        self.total_add_calls_gf2 = 0
        self.total_add_calls_gf3 = 0
        self.mid_mutations_gf2 = 0
        self.mid_mutations_gf3 = 0
        self.cross_prime_handoffs = 0
        self.max_clean_stack_bits = 0
        self._cur_stack_bits = 0
        self._others = ((1, 2), (0, 2), (0, 1))
        self.w2_b = f2.top_coeff_weights(tm.b)
        self.w3_1 = f3.top_coeff_weights(1)
        self.w3_b = f3.top_coeff_weights(tm.b)

    def _add_gf2(self, kind_root: int, e_root: int, r_root: int, lam_root: int, target_root: int, pushed_root: int) -> None:
        F2 = self.F2
        F3 = self.F3
        b = self.b
        h0 = self.h0
        a1_bits = self.a1_bits
        a2_bits = self.a2_bits
        pool2 = self.pool2
        init_pool2 = self.init_pool2
        pool3 = self.pool3
        init_pool3 = self.init_pool3
        others = self._others

        mul2 = F2.mul_tbl
        basis2 = F2.basis_values_prefix
        w2_b = self.w2_b
        m2 = F2.m

        add3 = F3.add_tbl
        sub3 = F3.sub_tbl
        neg3 = F3.neg_tbl
        mul3 = F3.mul_tbl
        basis3 = F3.basis_values_prefix
        w3_1 = self.w3_1
        w3_b = self.w3_b
        bits3 = F3.bits_per_elem
        neg1_3 = neg3[1]
        add3_1 = add3[1]
        add3_n1 = add3[neg1_3]

        tm = self.tm
        r_max_tm = tm.r_max
        q_r_tm = tm.q_r
        s1_bdy = tm.s1_bdy
        s2_bdy = tm.s2_bdy
        psi_h_all = tm.psi_h
        xf_all = tm.x_spec_flat
        yf_all = tm.y_spec_flat

        total_add_gf2 = self.total_add_calls_gf2
        total_add_gf3 = self.total_add_calls_gf3
        mid_mut_gf2 = self.mid_mutations_gf2
        mid_mut_gf3 = self.mid_mutations_gf3
        first_mid2 = self.first_mid_hash2
        first_mid3 = self.first_mid_hash3
        handoffs = self.cross_prime_handoffs
        max_stack = self.max_clean_stack_bits
        cur_stack = self._cur_stack_bits

        def eval_g3(e: int, r: int, pk: int, pe: int, pr: int, pushed_base: int) -> int:
            nonlocal handoffs, max_stack, total_add_gf3, mid_mut_gf3, first_mid3
            handoffs += 1
            a1_k = 1 if e == 0 else 3
            a2_k = 2 if e == 0 else 4
            qH3, qA3 = 1, 2
            qH_reg = pool3[qH3]
            qA_reg = pool3[qA3]
            xf_r = xf_all[e][r]
            yf_r = yf_all[e][r]
            frame_s3 = pushed_base + q_r_tm + 1 + bits3
            frame_a3 = frame_s3 + 3 + 10 * q_r_tm
            pk_is_base = (pk == 0)
            if pk_is_base and cur_stack + frame_s3 > max_stack:
                max_stack = cur_stack + frame_s3
            if e == 0 and cur_stack + frame_a3 > max_stack:
                max_stack = cur_stack + frame_a3

            if e == 0 and q_r_tm == 2 and len(a1_bits) == 3 and len(a2_bits) == 3:
                a1_0, a1_1, a1_2 = a1_bits
                a2_0, a2_1, a2_2 = a2_bits
                xy2_r = tm.xy_flat2[e][r]
                f0 = 0
                f1 = 0
                for s3 in (0, 1):
                    if s3:
                        if pk_is_base:
                            if h0:
                                qH_reg[0] = add3_1[qH_reg[0]]
                            qH_reg[b] = add3_1[qH_reg[b]]
                            if first_mid3 is None and pool3 != init_pool3:
                                first_mid3 = pool_sha256(pool3)
                        else:
                            add_gf3(pk, pe, pr, s3, qH3, frame_s3)
                    zH_0 = qH_reg[0]
                    bh0 = sub3[qH_reg[b]][zH_0]
                    mbh0 = mul3[bh0]
                    mbh1 = mul3[zH_0]
                    ws = w3_1[s3]
                    qb = qA_reg[b]
                    sqb = sub3[qb]
                    qb1 = add3_1[qb]
                    sqb1 = sub3[qb1]
                    a0 = 0
                    a1 = 0
                    for s0_0, m0_0, s1_0, m1_0, s0_1, m0_1, s1_1, m1_1, sb_0, mb_0, sb_1, mb_1 in xy2_r:
                        v00_0 = sqb[qA_reg[s0_0]] if m0_0 else qA_reg[s0_0]
                        v01_0 = sqb[qA_reg[s1_0]] if m1_0 else qA_reg[s1_0]
                        v00_1 = sqb[qA_reg[s0_1]] if m0_1 else qA_reg[s0_1]
                        v01_1 = sqb[qA_reg[s1_1]] if m1_1 else qA_reg[s1_1]
                        qA_reg[a1_0] = add3_1[qA_reg[a1_0]]
                        qA_reg[a1_1] = add3_1[qA_reg[a1_1]]
                        qA_reg[a1_2] = add3_1[qA_reg[a1_2]]
                        qA_reg[b] = qb1
                        if first_mid3 is None and pool3 != init_pool3:
                            first_mid3 = pool_sha256(pool3)
                        v10_0 = sqb1[qA_reg[s0_0]] if m0_0 else qA_reg[s0_0]
                        v11_0 = sqb1[qA_reg[s1_0]] if m1_0 else qA_reg[s1_0]
                        v10_1 = sqb1[qA_reg[s0_1]] if m0_1 else qA_reg[s0_1]
                        v11_1 = sqb1[qA_reg[s1_1]] if m1_1 else qA_reg[s1_1]
                        xc0 = add3[mbh0[sub3[v10_0][v00_0]]][mbh1[sub3[v11_0][v01_0]]]
                        xc1 = add3[mbh0[sub3[v10_1][v00_1]]][mbh1[sub3[v11_1][v01_1]]]
                        qA_reg[a1_0] = add3_n1[qA_reg[a1_0]]
                        qA_reg[a1_1] = add3_n1[qA_reg[a1_1]]
                        qA_reg[a1_2] = add3_n1[qA_reg[a1_2]]
                        qA_reg[b] = add3_n1[qb1]

                        vy0_0 = sqb[qA_reg[sb_0]] if mb_0 else qA_reg[sb_0]
                        vy0_1 = sqb[qA_reg[sb_1]] if mb_1 else qA_reg[sb_1]
                        qA_reg[a2_0] = add3_1[qA_reg[a2_0]]
                        qA_reg[a2_1] = add3_1[qA_reg[a2_1]]
                        qA_reg[a2_2] = add3_1[qA_reg[a2_2]]
                        qA_reg[b] = qb1
                        vy1_0 = sqb1[qA_reg[sb_0]] if mb_0 else qA_reg[sb_0]
                        vy1_1 = sqb1[qA_reg[sb_1]] if mb_1 else qA_reg[sb_1]
                        a0 = add3[a0][mul3[xc0][sub3[vy1_0][vy0_0]]]
                        a1 = add3[a1][mul3[xc1][sub3[vy1_1][vy0_1]]]
                        qA_reg[a2_0] = add3_n1[qA_reg[a2_0]]
                        qA_reg[a2_1] = add3_n1[qA_reg[a2_1]]
                        qA_reg[a2_2] = add3_n1[qA_reg[a2_2]]
                        qA_reg[b] = add3_n1[qb1]
                    f0 = add3[f0][mul3[ws][a0]]
                    f1 = add3[f1][mul3[ws][a1]]
                    if s3:
                        if pk_is_base:
                            if h0:
                                qH_reg[0] = add3_n1[qH_reg[0]]
                            qH_reg[b] = add3_n1[qH_reg[b]]
                        else:
                            add_gf3(pk, pe, pr, neg1_3, qH3, frame_s3)
                total_add_gf3 += 2 * (4 * b) + (2 if pk_is_base else 0)
                mid_mut_gf3 += 2 * (4 * b) + (2 if pk_is_base else 0)
                assert f0 in (0, 1, 2) and f1 in (0, 1, 2)
                return (1 if f0 == 0 else 0) | (2 if f1 == 0 else 0)

            f_vals = [0] * q_r_tm
            v0_0 = [0] * q_r_tm
            v0_1 = [0] * q_r_tm
            x_coh = [0] * q_r_tm
            vy0 = [0] * q_r_tm
            acc_v = [0] * q_r_tm
            for s3 in (0, 1):
                if s3:
                    if pk_is_base:
                        total_add_gf3 += 1
                        mid_mut_gf3 += 1
                        if h0:
                            qH_reg[0] = add3_1[qH_reg[0]]
                        qH_reg[b] = add3_1[qH_reg[b]]
                        if first_mid3 is None and pool3 != init_pool3:
                            first_mid3 = pool_sha256(pool3)
                    else:
                        add_gf3(pk, pe, pr, s3, qH3, frame_s3)
                zH_0 = qH_reg[0]
                bh0 = sub3[qH_reg[b]][zH_0]
                mbh0 = mul3[bh0]
                mbh1 = mul3[zH_0]
                ws = w3_1[s3]
                for i in range(q_r_tm):
                    acc_v[i] = 0
                for k in range(b):
                    xf_k = xf_r[k]
                    qb = qA_reg[b]
                    sqb = sub3[qb]
                    for i in range(q_r_tm):
                        s0, m0, s1, m1 = xf_k[i]
                        v0_0[i] = sqb[qA_reg[s0]] if m0 else qA_reg[s0]
                        v0_1[i] = sqb[qA_reg[s1]] if m1 else qA_reg[s1]
                    if e == 0:
                        total_add_gf3 += 2
                        mid_mut_gf3 += 2
                        for ell in a1_bits:
                            qA_reg[ell] = add3_1[qA_reg[ell]]
                        qA_reg[b] = add3_1[qb]
                        if first_mid3 is None and pool3 != init_pool3:
                            first_mid3 = pool_sha256(pool3)
                        sqb1 = sub3[qA_reg[b]]
                        for i in range(q_r_tm):
                            s0, m0, s1, m1 = xf_k[i]
                            v1_0 = sqb1[qA_reg[s0]] if m0 else qA_reg[s0]
                            v1_1 = sqb1[qA_reg[s1]] if m1 else qA_reg[s1]
                            x_coh[i] = add3[mbh0[sub3[v1_0][v0_0[i]]]][mbh1[sub3[v1_1][v0_1[i]]]]
                        for ell in a1_bits:
                            qA_reg[ell] = add3_n1[qA_reg[ell]]
                        qA_reg[b] = add3_n1[qA_reg[b]]
                    else:
                        add_gf3(a1_k, 0, 0, 1, qA3, frame_a3)
                        sqb1 = sub3[qA_reg[b]]
                        for i in range(q_r_tm):
                            s0, m0, s1, m1 = xf_k[i]
                            v1_0 = sqb1[qA_reg[s0]] if m0 else qA_reg[s0]
                            v1_1 = sqb1[qA_reg[s1]] if m1 else qA_reg[s1]
                            x_coh[i] = add3[mbh0[sub3[v1_0][v0_0[i]]]][mbh1[sub3[v1_1][v0_1[i]]]]
                        add_gf3(a1_k, 0, 0, neg1_3, qA3, frame_a3)

                    yf_k = yf_r[k]
                    qb = qA_reg[b]
                    sqb = sub3[qb]
                    for i in range(q_r_tm):
                        sb, mb = yf_k[i]
                        vy0[i] = sqb[qA_reg[sb]] if mb else qA_reg[sb]
                    if e == 0:
                        total_add_gf3 += 2
                        mid_mut_gf3 += 2
                        for ell in a2_bits:
                            qA_reg[ell] = add3_1[qA_reg[ell]]
                        qA_reg[b] = add3_1[qb]
                        sqb1 = sub3[qA_reg[b]]
                        for i in range(q_r_tm):
                            sb, mb = yf_k[i]
                            vy1 = sqb1[qA_reg[sb]] if mb else qA_reg[sb]
                            acc_v[i] = add3[acc_v[i]][mul3[x_coh[i]][sub3[vy1][vy0[i]]]]
                        for ell in a2_bits:
                            qA_reg[ell] = add3_n1[qA_reg[ell]]
                        qA_reg[b] = add3_n1[qA_reg[b]]
                    else:
                        add_gf3(a2_k, 0, 0, 1, qA3, frame_a3)
                        sqb1 = sub3[qA_reg[b]]
                        for i in range(q_r_tm):
                            sb, mb = yf_k[i]
                            vy1 = sqb1[qA_reg[sb]] if mb else qA_reg[sb]
                            acc_v[i] = add3[acc_v[i]][mul3[x_coh[i]][sub3[vy1][vy0[i]]]]
                        add_gf3(a2_k, 0, 0, neg1_3, qA3, frame_a3)
                for i in range(q_r_tm):
                    f_vals[i] = add3[f_vals[i]][mul3[ws][acc_v[i]]]
                if s3:
                    if pk_is_base:
                        total_add_gf3 += 1
                        mid_mut_gf3 += 1
                        if h0:
                            qH_reg[0] = add3_n1[qH_reg[0]]
                        qH_reg[b] = add3_n1[qH_reg[b]]
                    else:
                        add_gf3(pk, pe, pr, neg1_3, qH3, frame_s3)

            g3 = 0
            for i in range(q_r_tm):
                assert f_vals[i] in (0, 1, 2)
                if f_vals[i] == 0:
                    g3 |= (1 << i)
            return g3

        def eval_g2(e: int, r: int, pk: int, pe: int, pr: int, pushed_base: int) -> int:
            nonlocal handoffs, max_stack, total_add_gf2, mid_mut_gf2, first_mid2
            handoffs += 1
            a1_k = 1 if e == 0 else 3
            a2_k = 2 if e == 0 else 4
            qH2, qA2 = 1, 2
            qH_reg = pool2[qH2]
            qA_reg = pool2[qA2]
            xf_r = xf_all[e][r]
            yf_r = yf_all[e][r]
            frame_s2 = pushed_base + q_r_tm + 1 + m2
            frame_a2 = frame_s2 + 3 + 8 * q_r_tm
            pk_is_base = (pk == 0)
            if pk_is_base and cur_stack + frame_s2 > max_stack:
                max_stack = cur_stack + frame_s2
            if e == 0 and cur_stack + frame_a2 > max_stack:
                max_stack = cur_stack + frame_a2

            if e == 0 and q_r_tm == 2 and len(a1_bits) == 3 and len(a2_bits) == 3:
                a1_0, a1_1, a1_2 = a1_bits
                a2_0, a2_1, a2_2 = a2_bits
                xy2_r = tm.xy_flat2[e][r]
                f0 = 0
                f1 = 0
                for s2 in (0, 1):
                    if s2:
                        if pk_is_base:
                            if h0:
                                qH_reg[0] ^= 1
                            qH_reg[b] ^= 1
                            if first_mid2 is None and pool2 != init_pool2:
                                first_mid2 = pool_sha256(pool2)
                        else:
                            add_gf2(pk, pe, pr, s2, qH2, frame_s2)
                    zH_0 = qH_reg[0]
                    mbh0 = mul2[qH_reg[b] ^ zH_0]
                    mbh1 = mul2[zH_0]
                    qb = qA_reg[b]
                    qb1 = qb ^ 1
                    for s0_0, m0_0, s1_0, m1_0, s0_1, m0_1, s1_1, m1_1, sb_0, mb_0, sb_1, mb_1 in xy2_r:
                        v00_0 = (qb ^ qA_reg[s0_0]) if m0_0 else qA_reg[s0_0]
                        v01_0 = (qb ^ qA_reg[s1_0]) if m1_0 else qA_reg[s1_0]
                        v00_1 = (qb ^ qA_reg[s0_1]) if m0_1 else qA_reg[s0_1]
                        v01_1 = (qb ^ qA_reg[s1_1]) if m1_1 else qA_reg[s1_1]
                        qA_reg[a1_0] ^= 1; qA_reg[a1_1] ^= 1; qA_reg[a1_2] ^= 1; qA_reg[b] = qb1
                        if first_mid2 is None and pool2 != init_pool2:
                            first_mid2 = pool_sha256(pool2)
                        v10_0 = (qb1 ^ qA_reg[s0_0]) if m0_0 else qA_reg[s0_0]
                        v11_0 = (qb1 ^ qA_reg[s1_0]) if m1_0 else qA_reg[s1_0]
                        v10_1 = (qb1 ^ qA_reg[s0_1]) if m0_1 else qA_reg[s0_1]
                        v11_1 = (qb1 ^ qA_reg[s1_1]) if m1_1 else qA_reg[s1_1]
                        xc0 = mbh0[v00_0 ^ v10_0] ^ mbh1[v01_0 ^ v11_0]
                        xc1 = mbh0[v00_1 ^ v10_1] ^ mbh1[v01_1 ^ v11_1]
                        qA_reg[a1_0] ^= 1; qA_reg[a1_1] ^= 1; qA_reg[a1_2] ^= 1; qA_reg[b] = qb

                        vy0_0 = (qb ^ qA_reg[sb_0]) if mb_0 else qA_reg[sb_0]
                        vy0_1 = (qb ^ qA_reg[sb_1]) if mb_1 else qA_reg[sb_1]
                        qA_reg[a2_0] ^= 1; qA_reg[a2_1] ^= 1; qA_reg[a2_2] ^= 1; qA_reg[b] = qb1
                        vy1_0 = (qb1 ^ qA_reg[sb_0]) if mb_0 else qA_reg[sb_0]
                        vy1_1 = (qb1 ^ qA_reg[sb_1]) if mb_1 else qA_reg[sb_1]
                        f0 ^= mul2[xc0][vy0_0 ^ vy1_0]
                        f1 ^= mul2[xc1][vy0_1 ^ vy1_1]
                        qA_reg[a2_0] ^= 1; qA_reg[a2_1] ^= 1; qA_reg[a2_2] ^= 1; qA_reg[b] = qb
                    if s2:
                        if pk_is_base:
                            if h0:
                                qH_reg[0] ^= 1
                            qH_reg[b] ^= 1
                        else:
                            add_gf2(pk, pe, pr, s2, qH2, frame_s2)
                total_add_gf2 += 2 * (4 * b) + (2 if pk_is_base else 0)
                mid_mut_gf2 += 2 * (4 * b) + (2 if pk_is_base else 0)
                assert f0 in (0, 1) and f1 in (0, 1)
                return f0 | (f1 << 1)

            f_vals = [0] * q_r_tm
            v0_0 = [0] * q_r_tm
            v0_1 = [0] * q_r_tm
            x_coh = [0] * q_r_tm
            vy0 = [0] * q_r_tm
            for s2 in (0, 1):
                if s2:
                    if pk_is_base:
                        total_add_gf2 += 1
                        mid_mut_gf2 += 1
                        if h0:
                            qH_reg[0] ^= 1
                        qH_reg[b] ^= 1
                        if first_mid2 is None and pool2 != init_pool2:
                            first_mid2 = pool_sha256(pool2)
                    else:
                        add_gf2(pk, pe, pr, s2, qH2, frame_s2)
                zH_0 = qH_reg[0]
                mbh0 = mul2[qH_reg[b] ^ zH_0]
                mbh1 = mul2[zH_0]
                for k in range(b):
                    xf_k = xf_r[k]
                    qb = qA_reg[b]
                    for i in range(q_r_tm):
                        s0, m0, s1, m1 = xf_k[i]
                        v0_0[i] = (qb ^ qA_reg[s0]) if m0 else qA_reg[s0]
                        v0_1[i] = (qb ^ qA_reg[s1]) if m1 else qA_reg[s1]
                    if e == 0:
                        total_add_gf2 += 2
                        mid_mut_gf2 += 2
                        for ell in a1_bits:
                            qA_reg[ell] ^= 1
                        qA_reg[b] ^= 1
                        if first_mid2 is None and pool2 != init_pool2:
                            first_mid2 = pool_sha256(pool2)
                        qb1 = qA_reg[b]
                        for i in range(q_r_tm):
                            s0, m0, s1, m1 = xf_k[i]
                            v1_0 = (qb1 ^ qA_reg[s0]) if m0 else qA_reg[s0]
                            v1_1 = (qb1 ^ qA_reg[s1]) if m1 else qA_reg[s1]
                            x_coh[i] = mbh0[v0_0[i] ^ v1_0] ^ mbh1[v0_1[i] ^ v1_1]
                        for ell in a1_bits:
                            qA_reg[ell] ^= 1
                        qA_reg[b] ^= 1
                    else:
                        add_gf2(a1_k, 0, 0, 1, qA2, frame_a2)
                        qb1 = qA_reg[b]
                        for i in range(q_r_tm):
                            s0, m0, s1, m1 = xf_k[i]
                            v1_0 = (qb1 ^ qA_reg[s0]) if m0 else qA_reg[s0]
                            v1_1 = (qb1 ^ qA_reg[s1]) if m1 else qA_reg[s1]
                            x_coh[i] = mbh0[v0_0[i] ^ v1_0] ^ mbh1[v0_1[i] ^ v1_1]
                        add_gf2(a1_k, 0, 0, 1, qA2, frame_a2)

                    yf_k = yf_r[k]
                    qb = qA_reg[b]
                    for i in range(q_r_tm):
                        sb, mb = yf_k[i]
                        vy0[i] = (qb ^ qA_reg[sb]) if mb else qA_reg[sb]
                    if e == 0:
                        total_add_gf2 += 2
                        mid_mut_gf2 += 2
                        for ell in a2_bits:
                            qA_reg[ell] ^= 1
                        qA_reg[b] ^= 1
                        qb1 = qA_reg[b]
                        for i in range(q_r_tm):
                            sb, mb = yf_k[i]
                            vy1 = (qb1 ^ qA_reg[sb]) if mb else qA_reg[sb]
                            f_vals[i] ^= mul2[x_coh[i]][vy0[i] ^ vy1]
                        for ell in a2_bits:
                            qA_reg[ell] ^= 1
                        qA_reg[b] ^= 1
                    else:
                        add_gf2(a2_k, 0, 0, 1, qA2, frame_a2)
                        qb1 = qA_reg[b]
                        for i in range(q_r_tm):
                            sb, mb = yf_k[i]
                            vy1 = (qb1 ^ qA_reg[sb]) if mb else qA_reg[sb]
                            f_vals[i] ^= mul2[x_coh[i]][vy0[i] ^ vy1]
                        add_gf2(a2_k, 0, 0, 1, qA2, frame_a2)
                if s2:
                    if pk_is_base:
                        total_add_gf2 += 1
                        mid_mut_gf2 += 1
                        if h0:
                            qH_reg[0] ^= 1
                        qH_reg[b] ^= 1
                    else:
                        add_gf2(pk, pe, pr, s2, qH2, frame_s2)

            g2 = 0
            for i in range(q_r_tm):
                assert f_vals[i] in (0, 1)
                if f_vals[i] == 1:
                    g2 |= (1 << i)
            return g2

        def add_gf2(kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
            nonlocal total_add_gf2, mid_mut_gf2, first_mid2, max_stack, cur_stack
            total_add_gf2 += 1
            cur_sb = cur_stack + pushed_bits
            if cur_sb > max_stack:
                max_stack = cur_sb

            if kind == 1 or kind == 2:
                if lam:
                    tgt = pool2[target]
                    for ell in (a1_bits if kind == 1 else a2_bits):
                        tgt[ell] ^= lam
                    tgt[b] ^= lam
                    mid_mut_gf2 += 1
                    if first_mid2 is None and pool2 != init_pool2:
                        first_mid2 = pool_sha256(pool2)
                return
            if kind == 0:
                if lam:
                    tgt = pool2[target]
                    if h0:
                        tgt[0] ^= lam
                    tgt[b] ^= lam
                    mid_mut_gf2 += 1
                    if first_mid2 is None and pool2 != init_pool2:
                        first_mid2 = pool_sha256(pool2)
                return
            if lam == 0:
                return

            cur_stack = cur_sb
            if kind == 3 or kind == 4:
                sbox = s1_bdy if kind == 3 else s2_bdy
                a_bits = a1_bits if kind == 3 else a2_bits
                q1, q2 = others[target]
                tgt = pool2[target]
                q1_reg = pool2[q1]
                q2_reg = pool2[q2]
                if cur_sb + 8 > max_stack:
                    max_stack = cur_sb + 8
                for s1 in (0, 1):
                    if s1:
                        add_gf2(5, 0, r_max_tm, s1, q1, 5)
                    b1 = (q1_reg[b] ^ q1_reg[0], q1_reg[0])
                    for s2 in range(b + 1):
                        if s2:
                            total_add_gf2 += 2
                            mid_mut_gf2 += 2
                            for ell in a_bits:
                                q2_reg[ell] ^= s2
                            q2_reg[b] ^= s2
                            if first_mid2 is None and pool2 != init_pool2:
                                first_mid2 = pool_sha256(pool2)
                        b2 = basis2(q2_reg, b, b)
                        c12 = mul2[lam][w2_b[s2]]
                        for h_val in (0, 1):
                            bh = b1[h_val]
                            if bh == 0:
                                continue
                            row = sbox[h_val]
                            mch = mul2[mul2[c12][bh]]
                            for a_val, ba in enumerate(b2):
                                if ba == 0:
                                    continue
                                prod = mch[ba]
                                w = row[a_val]
                                if w & 1:
                                    tgt[0] ^= prod
                                if w & 2:
                                    tgt[1] ^= prod
                                if w & 4:
                                    tgt[2] ^= prod
                                if w & 8:
                                    tgt[3] ^= prod
                                tgt[b] ^= prod
                        if s2:
                            for ell in a_bits:
                                q2_reg[ell] ^= s2
                            q2_reg[b] ^= s2
                    if s1:
                        add_gf2(5, 0, r_max_tm, s1, q1, 5)
                mid_mut_gf2 += 1
            else:
                if r > 1:
                    pk, pe, pr = 5, e, r - 1
                elif e > 0:
                    pk, pe, pr = 5, e - 1, r_max_tm
                else:
                    pk, pe, pr = 0, 0, 0
                g3 = eval_g3(e, r, pk, pe, pr, 4)
                g2 = eval_g2(e, r, pk, pe, pr, 4 + q_r_tm)
                g_mix = g2 ^ g3
                qH = others[target][0]
                tgt = pool2[target]
                qH_reg = pool2[qH]
                row_psi = psi_h_all[e][r][g_mix]
                frame_cross = q_r_tm + 5
                pk_is_base = (pk == 0)
                if pk_is_base and cur_sb + frame_cross > max_stack:
                    max_stack = cur_sb + frame_cross
                mlam = mul2[lam]
                for s_H in (0, 1):
                    if s_H:
                        if pk_is_base:
                            total_add_gf2 += 1
                            mid_mut_gf2 += 1
                            if h0:
                                qH_reg[0] ^= 1
                            qH_reg[b] ^= 1
                            if first_mid2 is None and pool2 != init_pool2:
                                first_mid2 = pool_sha256(pool2)
                        else:
                            add_gf2(pk, pe, pr, s_H, qH, frame_cross)
                    zH_0 = qH_reg[0]
                    zH_star = qH_reg[b]
                    bh0 = zH_star ^ zH_0
                    p0 = (bh0 if row_psi[0] else 0) ^ (zH_0 if row_psi[1] else 0)
                    tgt[0] ^= mlam[p0]
                    tgt[b] ^= mlam[zH_star]
                    mid_mut_gf2 += 1
                    if first_mid2 is None and pool2 != init_pool2:
                        first_mid2 = pool_sha256(pool2)
                    if s_H:
                        if pk_is_base:
                            total_add_gf2 += 1
                            mid_mut_gf2 += 1
                            if h0:
                                qH_reg[0] ^= 1
                            qH_reg[b] ^= 1
                        else:
                            add_gf2(pk, pe, pr, s_H, qH, frame_cross)

            cur_stack = cur_sb - pushed_bits

        def add_gf3(kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
            nonlocal total_add_gf3, mid_mut_gf3, first_mid3, max_stack, cur_stack
            total_add_gf3 += 1
            cur_sb = cur_stack + pushed_bits
            if cur_sb > max_stack:
                max_stack = cur_sb

            if kind == 1 or kind == 2:
                if lam:
                    tgt = pool3[target]
                    arow = add3[lam]
                    for ell in (a1_bits if kind == 1 else a2_bits):
                        tgt[ell] = arow[tgt[ell]]
                    tgt[b] = arow[tgt[b]]
                    mid_mut_gf3 += 1
                    if first_mid3 is None and pool3 != init_pool3:
                        first_mid3 = pool_sha256(pool3)
                return
            if kind == 0:
                if lam:
                    tgt = pool3[target]
                    arow = add3[lam]
                    if h0:
                        tgt[0] = arow[tgt[0]]
                    tgt[b] = arow[tgt[b]]
                    mid_mut_gf3 += 1
                    if first_mid3 is None and pool3 != init_pool3:
                        first_mid3 = pool_sha256(pool3)
                return
            if lam == 0:
                return

            cur_stack = cur_sb
            if kind == 3 or kind == 4:
                sbox = s1_bdy if kind == 3 else s2_bdy
                a_bits = a1_bits if kind == 3 else a2_bits
                q1, q2 = others[target]
                tgt = pool3[target]
                q1_reg = pool3[q1]
                q2_reg = pool3[q2]
                if cur_sb + 9 > max_stack:
                    max_stack = cur_sb + 9
                for s1 in (0, 1):
                    if s1:
                        add_gf3(5, 0, r_max_tm, s1, q1, 6)
                    b1 = (sub3[q1_reg[b]][q1_reg[0]], q1_reg[0])
                    c1 = mul3[lam][w3_1[s1]]
                    for s2 in range(b + 1):
                        if s2:
                            total_add_gf3 += 2
                            mid_mut_gf3 += 2
                            arow_s2 = add3[s2]
                            for ell in a_bits:
                                q2_reg[ell] = arow_s2[q2_reg[ell]]
                            q2_reg[b] = arow_s2[q2_reg[b]]
                            if first_mid3 is None and pool3 != init_pool3:
                                first_mid3 = pool_sha256(pool3)
                        b2 = basis3(q2_reg, b, b)
                        c12 = mul3[c1][w3_b[s2]]
                        for h_val in (0, 1):
                            bh = b1[h_val]
                            if bh == 0:
                                continue
                            row = sbox[h_val]
                            mch = mul3[mul3[c12][bh]]
                            for a_val, ba in enumerate(b2):
                                if ba == 0:
                                    continue
                                prod = mch[ba]
                                prow = add3[prod]
                                w = row[a_val]
                                if w & 1:
                                    tgt[0] = prow[tgt[0]]
                                if w & 2:
                                    tgt[1] = prow[tgt[1]]
                                if w & 4:
                                    tgt[2] = prow[tgt[2]]
                                if w & 8:
                                    tgt[3] = prow[tgt[3]]
                                tgt[b] = prow[tgt[b]]
                        if s2:
                            arow_ns2 = add3[neg3[s2]]
                            for ell in a_bits:
                                q2_reg[ell] = arow_ns2[q2_reg[ell]]
                            q2_reg[b] = arow_ns2[q2_reg[b]]
                    if s1:
                        add_gf3(5, 0, r_max_tm, neg3[s1], q1, 6)
                mid_mut_gf3 += 1
            else:
                if r > 1:
                    pk, pe, pr = 5, e, r - 1
                elif e > 0:
                    pk, pe, pr = 5, e - 1, r_max_tm
                else:
                    pk, pe, pr = 0, 0, 0
                g2 = eval_g2(e, r, pk, pe, pr, 5)
                g3 = eval_g3(e, r, pk, pe, pr, 5 + q_r_tm)
                g_mix = g2 ^ g3
                qH = others[target][0]
                tgt = pool3[target]
                qH_reg = pool3[qH]
                row_psi = psi_h_all[e][r][g_mix]
                frame_cross = q_r_tm + 6
                pk_is_base = (pk == 0)
                if pk_is_base and cur_sb + frame_cross > max_stack:
                    max_stack = cur_sb + frame_cross
                for s_H in (0, 1):
                    if s_H:
                        if pk_is_base:
                            total_add_gf3 += 1
                            mid_mut_gf3 += 1
                            if h0:
                                qH_reg[0] = add3_1[qH_reg[0]]
                            qH_reg[b] = add3_1[qH_reg[b]]
                            if first_mid3 is None and pool3 != init_pool3:
                                first_mid3 = pool_sha256(pool3)
                        else:
                            add_gf3(pk, pe, pr, s_H, qH, frame_cross)
                    zH_0 = qH_reg[0]
                    zH_star = qH_reg[b]
                    bh0 = sub3[zH_star][zH_0]
                    p0 = add3[bh0 if row_psi[0] else 0][zH_0 if row_psi[1] else 0]
                    mc = mul3[mul3[lam][w3_1[s_H]]]
                    tgt[0] = add3[tgt[0]][mc[p0]]
                    tgt[b] = add3[tgt[b]][mc[zH_star]]
                    mid_mut_gf3 += 1
                    if first_mid3 is None and pool3 != init_pool3:
                        first_mid3 = pool_sha256(pool3)
                    if s_H:
                        if pk_is_base:
                            total_add_gf3 += 1
                            mid_mut_gf3 += 1
                            if h0:
                                qH_reg[0] = add3_n1[qH_reg[0]]
                            qH_reg[b] = add3_n1[qH_reg[b]]
                        else:
                            add_gf3(pk, pe, pr, neg1_3, qH, frame_cross)

            cur_stack = cur_sb - pushed_bits

        add_gf2(kind_root, e_root, r_root, lam_root, target_root, pushed_root)
        self.total_add_calls_gf2 = total_add_gf2
        self.total_add_calls_gf3 = total_add_gf3
        self.mid_mutations_gf2 = mid_mut_gf2
        self.mid_mutations_gf3 = mid_mut_gf3
        self.first_mid_hash2 = first_mid2
        self.first_mid_hash3 = first_mid3
        self.cross_prime_handoffs = handoffs
        self.max_clean_stack_bits = max_stack
        self._cur_stack_bits = cur_stack


def run_adaptive_engine_trial(
    engine_name: str, E: int, r_max: int, q_r: int, seed: int
) -> Dict[str, object]:
    rng = random.Random(seed)
    h0 = 1
    if engine_name == "eng1_gf2_ip4":
        tm = IntraEpochAdaptiveTM(b=4, E=E, r_max=r_max, q_r=q_r, pred_kind="ip4")
        a1_0, a2_0 = 0b1011, 0b0111
        gt = tm.run_direct(h0, a1_0, a2_0)
        init_pool = [[rng.randrange(1, 16) for _ in range(5)] for _ in range(3)]
        ev = AdaptiveEngine1GF2IP4(GF2_4, tm, h0, a1_0, a2_0, init_pool)
        lam = 5
        ev._add(5, E - 1, r_max, lam, 0, 0)
        after = [list(r) for r in ev.pool]
        delta = [after[0][ell] ^ init_pool[0][ell] for ell in range(5)]
        exp = [lam if int(gt["h_final"]) else 0, 0, 0, 0, lam]
        non_tgt = all(after[j] == init_pool[j] for j in (1, 2))
        ev._add(5, E - 1, r_max, lam, 0, 0)
        restored = (ev.pool == init_pool and pool_sha256(ev.pool) == ev.init_hash)
        assert delta == exp and non_tgt and restored and ev.mid_pool_mutations > 0
        return {
            "engine": engine_name, "E": E, "r_max": r_max, "q_r": q_r, "seed": seed,
            "expected_h": int(gt["h_final"]), "exact": True, "restored": True,
            "mid_mutated": (ev.first_mid_hash is not None and ev.first_mid_hash != ev.init_hash),
            "peak_clean_stack_bits": ev.max_clean_stack_bits,
            "total_add_calls": ev.total_add_calls,
        }

    if engine_name == "eng2_gf3_mod3":
        tm = IntraEpochAdaptiveTM(b=4, E=E, r_max=r_max, q_r=q_r, pred_kind="mod3")
        a1_0, a2_0 = 0b1011, 0b0111
        gt = tm.run_direct(h0, a1_0, a2_0)
        init_pool = [[rng.randrange(1, 27) for _ in range(5)] for _ in range(3)]
        ev = AdaptiveEngine2GF3MOD3(GF3_3, tm, h0, a1_0, a2_0, init_pool)
        lam = 7
        ev._add(5, E - 1, r_max, lam, 0, 0)
        after = [list(r) for r in ev.pool]
        delta = [GF3_3.sub_tbl[after[0][ell]][init_pool[0][ell]] for ell in range(5)]
        exp = [lam if int(gt["h_final"]) else 0, 0, 0, 0, lam]
        non_tgt = all(after[j] == init_pool[j] for j in (1, 2))
        ev._add(5, E - 1, r_max, GF3_3.neg_tbl[lam], 0, 0)
        restored = (ev.pool == init_pool and pool_sha256(ev.pool) == ev.init_hash)
        assert delta == exp and non_tgt and restored and ev.mid_pool_mutations > 0
        return {
            "engine": engine_name, "E": E, "r_max": r_max, "q_r": q_r, "seed": seed,
            "expected_h": int(gt["h_final"]), "exact": True, "restored": True,
            "mid_mutated": (ev.first_mid_hash is not None and ev.first_mid_hash != ev.init_hash),
            "peak_clean_stack_bits": ev.max_clean_stack_bits,
            "total_add_calls": ev.total_add_calls,
        }

    if engine_name == "eng3_readcleanbit_disj6":
        tm = IntraEpochAdaptiveTM(b=6, E=E, r_max=r_max, q_r=q_r, pred_kind="disj6")
        a1_0, a2_0 = 0b101010, 0b010101
        gt = tm.run_direct(h0, a1_0, a2_0)
        init_pool = [[rng.randrange(1, 16) for _ in range(7)] for _ in range(3)]
        ev = AdaptiveEngine3ReadCleanBitDISJ6(GF2_4, tm, h0, a1_0, a2_0, init_pool)
        lam = 9
        ev._add(5, E - 1, r_max, lam, 0, 0)
        after = [list(r) for r in ev.pool]
        delta = [after[0][ell] ^ init_pool[0][ell] for ell in range(7)]
        exp = [lam if int(gt["h_final"]) else 0, 0, 0, 0, 0, 0, lam]
        non_tgt = all(after[j] == init_pool[j] for j in (1, 2))
        ev._add(5, E - 1, r_max, lam, 0, 0)
        restored = (ev.pool == init_pool and pool_sha256(ev.pool) == ev.init_hash)
        assert delta == exp and non_tgt and restored and ev.mid_pool_mutations > 0
        return {
            "engine": engine_name, "E": E, "r_max": r_max, "q_r": q_r, "seed": seed,
            "expected_h": int(gt["h_final"]), "exact": True, "restored": True,
            "mid_mutated": (ev.first_mid_hash is not None and ev.first_mid_hash != ev.init_hash),
            "peak_clean_stack_bits": ev.max_clean_stack_bits,
            "total_add_calls": ev.total_add_calls,
        }

    if engine_name == "eng4_crt_fmix":
        tm = IntraEpochAdaptiveTM(b=4, E=E, r_max=r_max, q_r=q_r, pred_kind="fmix")
        a1_0, a2_0 = 0b1011, 0b0111
        gt = tm.run_direct(h0, a1_0, a2_0)
        init_pool2 = [[rng.randrange(1, 16) for _ in range(5)] for _ in range(3)]
        init_pool3 = [[rng.randrange(1, 27) for _ in range(5)] for _ in range(3)]
        ev = AdaptiveEngine4CRTFmix(GF2_4, GF3_3, tm, h0, a1_0, a2_0, init_pool2, init_pool3)
        lam2 = 11
        ev._add_gf2(5, E - 1, r_max, lam2, 0, 0)
        after2 = [list(r) for r in ev.pool2]
        after3 = [list(r) for r in ev.pool3]
        delta2 = [after2[0][ell] ^ init_pool2[0][ell] for ell in range(5)]
        exp2 = [lam2 if int(gt["h_final"]) else 0, 0, 0, 0, lam2]
        non_tgt2 = all(after2[j] == init_pool2[j] for j in (1, 2))
        pool3_restored_mid = (after3 == init_pool3 and pool_sha256(after3) == ev.init_hash3)
        ev._add_gf2(5, E - 1, r_max, lam2, 0, 0)
        restored2 = (ev.pool2 == init_pool2 and pool_sha256(ev.pool2) == ev.init_hash2)
        restored3 = (ev.pool3 == init_pool3 and pool_sha256(ev.pool3) == ev.init_hash3)
        assert delta2 == exp2 and non_tgt2 and pool3_restored_mid and restored2 and restored3
        assert ev.mid_mutations_gf2 > 0 and ev.mid_mutations_gf3 > 0 and ev.cross_prime_handoffs > 0
        return {
            "engine": engine_name, "E": E, "r_max": r_max, "q_r": q_r, "seed": seed,
            "expected_h": int(gt["h_final"]), "exact": True,
            "both_pools_restored": True,
            "both_pools_mid_mutated": (
                ev.first_mid_hash2 is not None and ev.first_mid_hash2 != ev.init_hash2
                and ev.first_mid_hash3 is not None and ev.first_mid_hash3 != ev.init_hash3
            ),
            "cross_prime_handoffs": ev.cross_prime_handoffs,
            "peak_clean_stack_bits": ev.max_clean_stack_bits,
            "total_add_calls_gf2": ev.total_add_calls_gf2,
            "total_add_calls_gf3": ev.total_add_calls_gf3,
        }

    raise ValueError(f"Unknown engine: {engine_name}")


def exact_recurrence_peak_stack(engine_name: str, E: int, r_max: int, q_r: int) -> int:
    if engine_name == "eng1_gf2_ip4":
        f1, f2, fA = 7, 12 + 12 * q_r, 5
        s0 = (r_max - 1) * f1 + f2
        return s0 if E == 1 else ((r_max - 1) * f1 + f2 + fA + s0)

    if engine_name == "eng2_gf3_mod3":
        f1, f2, fA = 8, 13 + 15 * q_r, 6
        s0 = (r_max - 1) * f1 + f2
        return s0 if E == 1 else ((r_max - 1) * f1 + f2 + fA + s0)

    if engine_name == "eng3_readcleanbit_disj6":
        f_v, f_gr, fA = 14 + q_r, q_r + 5, 5
        s = 0
        for _ in range(r_max):
            s = max(f_v, f_gr + s)
        if E == 1:
            return s
        s_a1 = fA + s
        s1 = s
        for _ in range(r_max):
            s1 = max(f_v + s_a1, f_gr + s1)
        return s1

    if engine_name == "eng4_crt_fmix":
        s2, s3 = 0, 0
        s_a2, s_a3 = 0, 0
        for e in range(E):
            if e > 0:
                s_a2 = max(5 + s2, 8)
                s_a3 = max(6 + s3, 9)
            for _ in range(r_max):
                next_s2 = max(
                    (10 + q_r) + s3,
                    (13 + 11 * q_r) + s_a3,
                    (9 + 2 * q_r) + s2,
                    (12 + 10 * q_r) + s_a2,
                    (q_r + 5) + s2,
                )
                next_s3 = max(
                    (10 + q_r) + s2,
                    (13 + 9 * q_r) + s_a2,
                    (11 + 2 * q_r) + s3,
                    (14 + 12 * q_r) + s_a3,
                    (q_r + 6) + s3,
                )
                s2, s3 = next_s2, next_s3
        return s2

    raise ValueError(f"Unknown engine: {engine_name}")


def run_exp1b_crossprime_barrier_and_4engine_dichotomy() -> Dict[str, object]:
    """
    Exp 1B: Multi-Epoch Cross-Prime Barrier & Live 4-Engine Subtraction-Free
    Delta_r Delta_q Dichotomy (E = 1 full 48-run grid + E = 2 live sweep +
    3 seeds on flagship E = 2, r = 2, q = 2 across all 4 engines!).
    """
    f3_axioms = GF3_3.verify_axioms()
    alg_obstruction = verify_cross_prime_algebraic_obstruction()
    engines = ("eng1_gf2_ip4", "eng2_gf3_mod3", "eng3_readcleanbit_disj6", "eng4_crt_fmix")

    # 1. ALL 48 live zero-memo E = 1 grid runs (r_max = 1..4, q_r = 1..3 x 4 engines)
    e1_live_grid: Dict[str, Dict[str, Dict[str, object]]] = {eng: {} for eng in engines}
    for eng in engines:
        for r_max in (1, 2, 3, 4):
            e1_live_grid[eng][f"r_{r_max}"] = {}
            for q_r in (1, 2, 3):
                res = run_adaptive_engine_trial(eng, E=1, r_max=r_max, q_r=q_r, seed=18500 + 37 * r_max + q_r)
                pred_stack = exact_recurrence_peak_stack(eng, 1, r_max, q_r)
                assert res["peak_clean_stack_bits"] == pred_stack, (
                    f"E=1 mismatch {eng} ({r_max},{q_r}): {res['peak_clean_stack_bits']} != {pred_stack}"
                )
                e1_live_grid[eng][f"r_{r_max}"][f"q_{q_r}"] = res

    # 2. Live zero-memo E = 2 sweep (1 seed/sweep cell) + 3 seeds on flagship E = 2, r = 2, q = 2!
    #    (Seed 0 of flagship is reused as the (2, 2) sweep cell so no work is duplicated!)
    e2_live_points: Dict[str, List[Tuple[int, int]]] = {
        "eng1_gf2_ip4": [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)],
        "eng2_gf3_mod3": [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)],
        "eng3_readcleanbit_disj6": [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3), (3, 1)],
        "eng4_crt_fmix": [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2)],
    }
    e2_live_runs: Dict[str, List[Dict[str, object]]] = {eng: [] for eng in engines}
    e2_full_grid: Dict[str, Dict[str, Dict[str, Dict[str, object]]]] = {eng: {} for eng in engines}
    flagship_e2_r2_q2: Dict[str, List[Dict[str, object]]] = {eng: [] for eng in engines}

    for eng in engines:
        live_set = set(e2_live_points[eng])
        for r_max in (1, 2, 3, 4):
            e2_full_grid[eng][f"r_{r_max}"] = {}
            for q_r in (1, 2, 3):
                pred_stack = exact_recurrence_peak_stack(eng, 2, r_max, q_r)
                if (r_max, q_r) in live_set:
                    if (r_max, q_r) == (2, 2):
                        # Run 3 seeds on flagship E = 2, r = 2, q = 2 (seed 0 also populates sweep cell!)
                        for seed_idx in range(3):
                            res_f = run_adaptive_engine_trial(
                                eng, E=2, r_max=2, q_r=2, seed=35200 + 10 * seed_idx + len(eng)
                            )
                            assert res_f["peak_clean_stack_bits"] == pred_stack, (
                                f"E=2 flagship mismatch {eng}: {res_f['peak_clean_stack_bits']} != {pred_stack}"
                            )
                            flagship_e2_r2_q2[eng].append(res_f)
                        res = flagship_e2_r2_q2[eng][0]
                    else:
                        res = run_adaptive_engine_trial(eng, E=2, r_max=r_max, q_r=q_r, seed=18600 + 41 * r_max + q_r)
                        assert res["peak_clean_stack_bits"] == pred_stack, (
                            f"E=2 mismatch {eng} ({r_max},{q_r}): {res['peak_clean_stack_bits']} != {pred_stack}"
                        )
                    e2_live_runs[eng].append(res)
                    e2_full_grid[eng][f"r_{r_max}"][f"q_{q_r}"] = {
                        "peak_clean_stack_bits": int(res["peak_clean_stack_bits"]),
                        "mode": "live_zero_memo_E2_executed",
                        "total_add_calls": res.get(
                            "total_add_calls",
                            int(res.get("total_add_calls_gf2", 0)) + int(res.get("total_add_calls_gf3", 0)),
                        ),
                    }
                else:
                    e2_full_grid[eng][f"r_{r_max}"][f"q_{q_r}"] = {
                        "peak_clean_stack_bits": pred_stack,
                        "mode": "verified_exact_recurrence_from_live_E1_and_E2",
                    }

    # 3. Exact subtraction-free Delta_r Delta_q verification (Refinement 2!)
    expected_e1_delta = {
        "eng1_gf2_ip4": 0,
        "eng2_gf3_mod3": 0,
        "eng3_readcleanbit_disj6": 1,
        "eng4_crt_fmix": 2,
    }
    expected_e2_delta = {
        "eng1_gf2_ip4": 0,
        "eng2_gf3_mod3": 0,
        "eng3_readcleanbit_disj6": 2,
        "eng4_crt_fmix": 4,
    }
    cross_diff_summary: Dict[str, Dict[str, object]] = {}
    for eng in engines:
        e1_cds: List[int] = []
        e2_cds: List[int] = []
        e1_r_slopes: Dict[str, List[int]] = {}
        e2_r_slopes: Dict[str, List[int]] = {}
        for q_r in (1, 2, 3):
            e1_r_slopes[f"q_{q_r}"] = [
                int(e1_live_grid[eng][f"r_{r + 1}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                - int(e1_live_grid[eng][f"r_{r}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                for r in (1, 2, 3)
            ]
            e2_r_slopes[f"q_{q_r}"] = [
                int(e2_full_grid[eng][f"r_{r + 1}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                - int(e2_full_grid[eng][f"r_{r}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                for r in (1, 2, 3)
            ]
        exp1 = expected_e1_delta[eng]
        exp2 = expected_e2_delta[eng]
        for r_max in (1, 2, 3):
            for q_r in (1, 2):
                a00 = int(e1_live_grid[eng][f"r_{r_max}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                a10 = int(e1_live_grid[eng][f"r_{r_max + 1}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                a01 = int(e1_live_grid[eng][f"r_{r_max}"][f"q_{q_r + 1}"]["peak_clean_stack_bits"])
                a11 = int(e1_live_grid[eng][f"r_{r_max + 1}"][f"q_{q_r + 1}"]["peak_clean_stack_bits"])
                # Subtraction-free Nat identity: S(r+1, q+1) + S(r, q) == S(r+1, q) + S(r, q+1) + E*c_fb
                assert (a11 + a00) == (a10 + a01 + exp1), f"E1 sub-free fail {eng}"
                e1_cds.append((a11 + a00) - (a10 + a01))

                b00 = int(e2_full_grid[eng][f"r_{r_max}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                b10 = int(e2_full_grid[eng][f"r_{r_max + 1}"][f"q_{q_r}"]["peak_clean_stack_bits"])
                b01 = int(e2_full_grid[eng][f"r_{r_max}"][f"q_{q_r + 1}"]["peak_clean_stack_bits"])
                b11 = int(e2_full_grid[eng][f"r_{r_max + 1}"][f"q_{q_r + 1}"]["peak_clean_stack_bits"])
                assert (b11 + b00) == (b10 + b01 + exp2), f"E2 sub-free fail {eng}"
                e2_cds.append((b11 + b00) - (b10 + b01))

        assert e1_cds == [exp1] * 6 and e2_cds == [exp2] * 6
        scaling_verdict = (
            "ADDITIVE O(E*(r_max*log d + q_r*w_v)) -> STAYS SUB-sqrt(T)"
            if exp2 == 0
            else "MULTIPLICATIVE Omega(E * r_max * q_r) = Omega(T/b) -> COLLAPSES TO S >= sqrt(T)"
        )
        cross_diff_summary[eng] = {
            "E1_r_slopes_by_q": e1_r_slopes,
            "E2_r_slopes_by_q": e2_r_slopes,
            "E1_delta_r_delta_q_all_6_squares": e1_cds,
            "E2_delta_r_delta_q_all_6_squares": e2_cds,
            "subtraction_free_identity_verified": True,
            "scaling_verdict": scaling_verdict,
        }

    return {
        "status": "PASS",
        "GF3_3_axioms": f3_axioms,
        "algebraic_cross_prime_obstruction": alg_obstruction,
        "live_E1_full_48run_grid": e1_live_grid,
        "live_E2_sweep_runs_count": sum(len(v) for v in e2_live_runs.values()),
        "live_E2_sweep_runs": e2_live_runs,
        "flagship_E2_r2_q2_3seed_runs": flagship_e2_r2_q2,
        "E2_full_12pt_grid_by_engine": e2_full_grid,
        "exact_recurrence_parity_all_live_runs": True,
        "stack_collapse_cross_diff_summary": cross_diff_summary,
    }


# ============================================================================
# 3. Exp 1C: Full Intra-Epoch Adaptive D_adapt = T Single-Field GF(2^4)/GF(2^5)
#    Unique-Witness (u = x_S) Subsampling on Dense GapDISJ, GapMAJ, GHD
# ============================================================================

class SubsampleLemma5Evaluator:
    """
    Fast integer-indexed ZERO-MEMOIZATION shared 3-register GF(2^4) / GF(2^5)
    Lemma 5 evaluator with explicit-seed unique-witness u = x_S subsampling,
    bitplane red_tbl lookup2, bitplane lookup1_vec, and grouped-3+3 lookup1_scalar.
    """

    KIND_BASE = 0
    KIND_ORD = 1
    KIND_HIST = 2
    KIND_DIRECT = 3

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
        assert d == 6 and field.m in (4, 5)
        self.F = field
        self.d = d
        self.init_pool: List[List[int]] = [list(r) for r in initial_pool]
        self.pool: List[List[int]] = [list(r) for r in initial_pool]
        self.init_hash = pool_sha256(self.pool)
        self.first_mid_hash: Optional[str] = None
        self.total_add_calls = 0
        self.mid_pool_mutations = 0
        self.max_depth = 0
        self.max_clean_stack_bits = 0
        self.max_per_level_stack_bits = 0
        self.min_u_witness_hits = 10**9
        self.max_u_witness_hits = 0
        self.max_f_firing_observed = 0
        self.total_cancellations_observed = 0
        self._cur_depth = 0
        self._cur_stack_bits = 0
        self._others: Tuple[Tuple[int, int], ...] = ((1, 2), (0, 2), (0, 1))
        self.w_d = field.top_coeff_weights(d)

        self.name_to_id: Dict[str, int] = {name: idx for idx, name in enumerate(vertices.keys())}
        n_v = len(vertices)
        self.v_kind: List[int] = [0] * n_v
        self.v_spec: List[Tuple[object, ...]] = [()] * n_v
        s_bits = bit_width_for_count(d + 1)
        m = field.m
        for name, idx in self.name_to_id.items():
            vtx = vertices[name]
            if vtx.kind == "base":
                val = int(vtx.data["value"])
                self.v_kind[idx] = self.KIND_BASE
                w_deltas = tuple(
                    (
                        self.w_d[sp],
                        sp if ((val >> 0) & 1) else 0,
                        sp if ((val >> 1) & 1) else 0,
                        sp if ((val >> 2) & 1) else 0,
                        sp if ((val >> 3) & 1) else 0,
                        sp if ((val >> 4) & 1) else 0,
                        sp if ((val >> 5) & 1) else 0,
                        sp,
                    )
                    for sp in range(7)
                )
                self.v_spec[idx] = (tuple(ell for ell in range(d) if (val >> ell) & 1), w_deltas)
            elif vtx.kind == "ordinary":
                deps: List[str] = vtx.data["deps"]  # type: ignore[assignment]
                packed_rows: List[int] = vtx.data["packed_rows"]  # type: ignore[assignment]
                self.v_kind[idx] = self.KIND_ORD
                self.v_spec[idx] = (
                    self.name_to_id[deps[0]],
                    self.name_to_id[deps[1]],
                    packed_rows,
                    s_bits + m,
                    2 * s_bits + m,
                )
            elif vtx.kind == "subsample_unique_witness_history":
                h_id = self.name_to_id[str(vtx.data["H"])]
                a1_id = self.name_to_id[str(vtx.data["A1"])]
                a2_id = self.name_to_id[str(vtx.data["A2"])]
                raw_terms = vtx.data["terms_grp"]
                comp_terms = []
                for p1_g, p2_g in raw_terms:  # type: ignore[attr-defined]
                    p1_s = tuple((hi, lt[0]) for hi, lt in p1_g if len(lt) == 1)
                    p1_p = tuple((hi, lt[0], lt[1]) for hi, lt in p1_g if len(lt) == 2)
                    p1_m = tuple((hi, lt) for hi, lt in p1_g if len(lt) > 2)
                    p2_s = tuple((hi, lt[0]) for hi, lt in p2_g if len(lt) == 1)
                    p2_p = tuple((hi, lt[0], lt[1]) for hi, lt in p2_g if len(lt) == 2)
                    p2_m = tuple((hi, lt) for hi, lt in p2_g if len(lt) > 2)
                    comp_terms.append(((p1_s, p1_p, p1_m, bool(p1_g)), (p2_s, p2_p, p2_m, bool(p2_g))))
                psi_h: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
                psi_nibbles = (
                    tuple(tuple(x for pair in row for x in pair) for row in precompute_truth1d_nibbles6(psi_h[0])),
                    tuple(tuple(x for pair in row for x in pair) for row in precompute_truth1d_nibbles6(psi_h[1])),
                )
                loop_bits = int(vtx.data["loop_bits"])
                self.v_kind[idx] = self.KIND_HIST
                self.v_spec[idx] = (
                    h_id, a1_id, a2_id, tuple(comp_terms), psi_nibbles,
                    loop_bits + s_bits + m + 2,
                    s_bits + 1 + m,
                )
            elif vtx.kind == "subsample_direct_word_terms":
                a1_id = self.name_to_id[str(vtx.data["A1"])]
                a2_id = self.name_to_id[str(vtx.data["A2"])]
                raw_wterms = vtx.data["terms_grp"]
                comp_wterms = []
                for gw, p1_g, p2_g in raw_wterms:  # type: ignore[attr-defined]
                    p1_s = tuple((hi, lt[0]) for hi, lt in p1_g if len(lt) == 1)
                    p1_p = tuple((hi, lt[0], lt[1]) for hi, lt in p1_g if len(lt) == 2)
                    p1_m = tuple((hi, lt) for hi, lt in p1_g if len(lt) > 2)
                    if p2_g is None:
                        p2_c = None
                    else:
                        p2_s = tuple((hi, lt[0]) for hi, lt in p2_g if len(lt) == 1)
                        p2_p = tuple((hi, lt[0], lt[1]) for hi, lt in p2_g if len(lt) == 2)
                        p2_m = tuple((hi, lt) for hi, lt in p2_g if len(lt) > 2)
                        p2_c = (p2_s, p2_p, p2_m, bool(p2_g))
                    comp_wterms.append((gw, (p1_s, p1_p, p1_m, bool(p1_g)), p2_c))
                loop_bits = int(vtx.data["loop_bits"])
                self.v_kind[idx] = self.KIND_DIRECT
                self.v_spec[idx] = (
                    a1_id, a2_id, tuple(comp_wterms), loop_bits + s_bits + m + 1,
                )
            else:
                raise ValueError(f"Unknown vertex kind: {vtx.kind}")

    def add_by_name(self, vid_name: str, lam: int, target: int) -> None:
        v_kind = self.v_kind
        v_spec = self.v_spec
        pool = self.pool
        init_pool = self.init_pool
        others = self._others
        F = self.F
        m = F.m
        mul_tbl = F.mul_tbl
        red_tbl = F.red_tbl
        pow6_tbl = F.pow6_tbl
        basis_values = F.basis_values
        basis_planes6 = F.basis_planes6
        w_d = self.w_d
        w0 = w_d[0]
        w1, w2, w3, w4, w5, w6 = w_d[1], w_d[2], w_d[3], w_d[4], w_d[5], w_d[6]
        w_all = ((0, w0), (1, w1), (2, w2), (3, w3), (4, w4), (5, w5), (6, w6))
        mask64 = 0xFFFFFFFFFFFFFFFF

        total_add_calls = self.total_add_calls
        mid_pool_mutations = self.mid_pool_mutations
        first_mid_hash = self.first_mid_hash
        max_depth = self.max_depth
        max_clean_stack_bits = self.max_clean_stack_bits
        max_per_level_stack_bits = self.max_per_level_stack_bits
        min_u_witness_hits = self.min_u_witness_hits
        max_u_witness_hits = self.max_u_witness_hits
        max_f_firing_observed = self.max_f_firing_observed
        total_cancellations_observed = self.total_cancellations_observed
        cur_depth = self._cur_depth
        cur_stack = self._cur_stack_bits

        def eval_grp_fast(
            singles: Tuple[Tuple[int, int], ...],
            pairs: Tuple[Tuple[int, int, int], ...],
            multis: Tuple[Tuple[int, Tuple[int, ...]], ...],
            z_vec: Sequence[int],
        ) -> int:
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
            w0_v, w1_v, w2_v, w3_v = r0_4[z0_3], r0_4[z1_3], r1_4[z0_3], r1_4[z1_3]
            r0_5 = mul_tbl[z0_5]; r1_5 = mul_tbl[z1_5]
            hi = (r0_5[w0_v], r0_5[w1_v], r0_5[w2_v], r0_5[w3_v], r1_5[w0_v], r1_5[w1_v], r1_5[w2_v], r1_5[w3_v])
            acc = 0
            for h_idx, l_idx in singles:
                acc ^= mul_tbl[hi[h_idx]][lo[l_idx]]
            for h_idx, l0, l1 in pairs:
                acc ^= mul_tbl[hi[h_idx]][lo[l0] ^ lo[l1]]
            for h_idx, l_tup in multis:
                s_lo = 0
                for ell in l_tup:
                    s_lo ^= lo[ell]
                acc ^= mul_tbl[hi[h_idx]][s_lo]
            return acc

        def add_rec(vid: int, lam_v: int, tgt_slot: int, pushed_bits: int) -> None:
            nonlocal total_add_calls, mid_pool_mutations, first_mid_hash
            nonlocal max_depth, max_clean_stack_bits, max_per_level_stack_bits
            nonlocal min_u_witness_hits, max_u_witness_hits, max_f_firing_observed
            nonlocal total_cancellations_observed, cur_depth, cur_stack

            total_add_calls += 1
            kind = v_kind[vid]
            if kind == 0:  # KIND_BASE fast leaf path
                d1 = cur_depth + 1
                if d1 > max_depth:
                    max_depth = d1
                s1 = cur_stack + pushed_bits
                if s1 > max_clean_stack_bits:
                    max_clean_stack_bits = s1
                if lam_v:
                    tgt = pool[tgt_slot]
                    for ell in v_spec[vid][0]:  # type: ignore[attr-defined]
                        tgt[ell] ^= lam_v
                    tgt[6] ^= lam_v
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)
                return

            cur_d = cur_depth + 1
            cur_depth = cur_d
            cur_sb = cur_stack + pushed_bits
            cur_stack = cur_sb
            if cur_d > max_depth:
                max_depth = cur_d
            if cur_sb > max_clean_stack_bits:
                max_clean_stack_bits = cur_sb

            if lam_v != 0:
                if kind == 1:  # KIND_ORD (bitplane red_tbl lookup2 + pair_to_planes!)
                    dep0, dep1, packed_rows, frame_outer, frame_inner = v_spec[vid]  # type: ignore[misc]
                    q1, q2 = others[tgt_slot]
                    if frame_inner > max_per_level_stack_bits:
                        max_per_level_stack_bits = frame_inner
                    if cur_sb + frame_inner > max_clean_stack_bits:
                        max_clean_stack_bits = cur_sb + frame_inner
                    tgt = pool[tgt_slot]
                    q1_reg = pool[q1]
                    q2_reg = pool[q2]
                    dep1_is_base = (v_kind[dep1] == 0)
                    dep1_bits = v_spec[dep1][0] if dep1_is_base else ()
                    if dep1_is_base and cur_d + 1 > max_depth:
                        max_depth = cur_d + 1

                    for s1 in range(7):
                        if s1:
                            add_rec(dep0, s1, q1, frame_outer)
                        c1 = mul_tbl[lam_v][w_d[s1]]
                        b1 = basis_values(q1_reg, 6)
                        b1_sum = pow6_tbl[q1_reg[6]]
                        if m == 4:
                            tp0 = tp1 = tp2 = tp3 = 0
                            for u, b1u in enumerate(b1):
                                if b1u:
                                    pr = packed_rows[u]
                                    if b1u & 1:
                                        tp0 ^= pr
                                    if b1u & 2:
                                        tp1 ^= pr
                                    if b1u & 4:
                                        tp2 ^= pr
                                    if b1u & 8:
                                        tp3 ^= pr
                            t_planes4 = (
                                (tp0 & mask64, tp1 & mask64, tp2 & mask64, tp3 & mask64),
                                ((tp0 >> 64) & mask64, (tp1 >> 64) & mask64, (tp2 >> 64) & mask64, (tp3 >> 64) & mask64),
                                ((tp0 >> 128) & mask64, (tp1 >> 128) & mask64, (tp2 >> 128) & mask64, (tp3 >> 128) & mask64),
                                ((tp0 >> 192) & mask64, (tp1 >> 192) & mask64, (tp2 >> 192) & mask64, (tp3 >> 192) & mask64),
                                ((tp0 >> 256) & mask64, (tp1 >> 256) & mask64, (tp2 >> 256) & mask64, (tp3 >> 256) & mask64),
                                ((tp0 >> 320) & mask64, (tp1 >> 320) & mask64, (tp2 >> 320) & mask64, (tp3 >> 320) & mask64),
                            )
                            for s2 in range(7):
                                if s2:
                                    if dep1_is_base:
                                        total_add_calls += 1
                                        mid_pool_mutations += 1
                                        for ell in dep1_bits:  # type: ignore[attr-defined]
                                            q2_reg[ell] ^= s2
                                        q2_reg[6] ^= s2
                                        if first_mid_hash is None and pool != init_pool:
                                            first_mid_hash = pool_sha256(pool)
                                    else:
                                        add_rec(dep1, s2, q2, frame_inner)
                                mul_c12 = mul_tbl[mul_tbl[c1][w_d[s2]]]
                                p0, p1, p2, p3 = basis_planes6(q2_reg)
                                for ell in range(6):
                                    t0, t1, t2, t3 = t_planes4[ell]
                                    c0_b = (t0 & p0).bit_count() & 1
                                    c1_b = ((t0 & p1) ^ (t1 & p0)).bit_count() & 1
                                    c2_b = ((t0 & p2) ^ (t1 & p1) ^ (t2 & p0)).bit_count() & 1
                                    c3_b = ((t0 & p3) ^ (t1 & p2) ^ (t2 & p1) ^ (t3 & p0)).bit_count() & 1
                                    c4_b = ((t1 & p3) ^ (t2 & p2) ^ (t3 & p1)).bit_count() & 1
                                    c5_b = ((t2 & p3) ^ (t3 & p2)).bit_count() & 1
                                    c6_b = (t3 & p3).bit_count() & 1
                                    acc = red_tbl[
                                        c0_b | (c1_b << 1) | (c2_b << 2) | (c3_b << 3)
                                        | (c4_b << 4) | (c5_b << 5) | (c6_b << 6)
                                    ]
                                    if acc:
                                        tgt[ell] ^= mul_c12[acc]
                                tgt[6] ^= mul_c12[mul_tbl[b1_sum][pow6_tbl[q2_reg[6]]]]
                                if s2:
                                    if dep1_is_base:
                                        total_add_calls += 1
                                        mid_pool_mutations += 1
                                        for ell in dep1_bits:  # type: ignore[attr-defined]
                                            q2_reg[ell] ^= s2
                                        q2_reg[6] ^= s2
                                    else:
                                        add_rec(dep1, s2, q2, frame_inner)
                        else:  # m == 5
                            tp0 = tp1 = tp2 = tp3 = tp4 = 0
                            for u, b1u in enumerate(b1):
                                if b1u:
                                    pr = packed_rows[u]
                                    if b1u & 1:
                                        tp0 ^= pr
                                    if b1u & 2:
                                        tp1 ^= pr
                                    if b1u & 4:
                                        tp2 ^= pr
                                    if b1u & 8:
                                        tp3 ^= pr
                                    if b1u & 16:
                                        tp4 ^= pr
                            t_planes5 = (
                                (tp0 & mask64, tp1 & mask64, tp2 & mask64, tp3 & mask64, tp4 & mask64),
                                ((tp0 >> 64) & mask64, (tp1 >> 64) & mask64, (tp2 >> 64) & mask64, (tp3 >> 64) & mask64, (tp4 >> 64) & mask64),
                                ((tp0 >> 128) & mask64, (tp1 >> 128) & mask64, (tp2 >> 128) & mask64, (tp3 >> 128) & mask64, (tp4 >> 128) & mask64),
                                ((tp0 >> 192) & mask64, (tp1 >> 192) & mask64, (tp2 >> 192) & mask64, (tp3 >> 192) & mask64, (tp4 >> 192) & mask64),
                                ((tp0 >> 256) & mask64, (tp1 >> 256) & mask64, (tp2 >> 256) & mask64, (tp3 >> 256) & mask64, (tp4 >> 256) & mask64),
                                ((tp0 >> 320) & mask64, (tp1 >> 320) & mask64, (tp2 >> 320) & mask64, (tp3 >> 320) & mask64, (tp4 >> 320) & mask64),
                            )
                            for s2 in range(7):
                                if s2:
                                    if dep1_is_base:
                                        total_add_calls += 1
                                        mid_pool_mutations += 1
                                        for ell in dep1_bits:  # type: ignore[attr-defined]
                                            q2_reg[ell] ^= s2
                                        q2_reg[6] ^= s2
                                        if first_mid_hash is None and pool != init_pool:
                                            first_mid_hash = pool_sha256(pool)
                                    else:
                                        add_rec(dep1, s2, q2, frame_inner)
                                mul_c12 = mul_tbl[mul_tbl[c1][w_d[s2]]]
                                p0, p1, p2, p3, p4 = basis_planes6(q2_reg)
                                for ell in range(6):
                                    t0, t1, t2, t3, t4 = t_planes5[ell]
                                    c0_b = (t0 & p0).bit_count() & 1
                                    c1_b = ((t0 & p1) ^ (t1 & p0)).bit_count() & 1
                                    c2_b = ((t0 & p2) ^ (t1 & p1) ^ (t2 & p0)).bit_count() & 1
                                    c3_b = ((t0 & p3) ^ (t1 & p2) ^ (t2 & p1) ^ (t3 & p0)).bit_count() & 1
                                    c4_b = ((t0 & p4) ^ (t1 & p3) ^ (t2 & p2) ^ (t3 & p1) ^ (t4 & p0)).bit_count() & 1
                                    c5_b = ((t1 & p4) ^ (t2 & p3) ^ (t3 & p2) ^ (t4 & p1)).bit_count() & 1
                                    c6_b = ((t2 & p4) ^ (t3 & p3) ^ (t4 & p2)).bit_count() & 1
                                    c7_b = ((t3 & p4) ^ (t4 & p3)).bit_count() & 1
                                    c8_b = (t4 & p4).bit_count() & 1
                                    acc = red_tbl[
                                        c0_b | (c1_b << 1) | (c2_b << 2) | (c3_b << 3) | (c4_b << 4)
                                        | (c5_b << 5) | (c6_b << 6) | (c7_b << 7) | (c8_b << 8)
                                    ]
                                    if acc:
                                        tgt[ell] ^= mul_c12[acc]
                                tgt[6] ^= mul_c12[mul_tbl[b1_sum][pow6_tbl[q2_reg[6]]]]
                                if s2:
                                    if dep1_is_base:
                                        total_add_calls += 1
                                        mid_pool_mutations += 1
                                        for ell in dep1_bits:  # type: ignore[attr-defined]
                                            q2_reg[ell] ^= s2
                                        q2_reg[6] ^= s2
                                    else:
                                        add_rec(dep1, s2, q2, frame_inner)
                        if s1:
                            add_rec(dep0, s1, q1, frame_outer)

                elif kind == 2:  # KIND_HIST (unique-witness u = x_S + 4+4 nibble lookup1_vec!)
                    h_id, a1_id, a2_id, comp_terms, psi_nibbles, frame_wit, frame_h = v_spec[vid]  # type: ignore[misc]
                    qH, qA = others[tgt_slot]
                    lvl = frame_wit if frame_wit >= frame_h else frame_h
                    if lvl > max_per_level_stack_bits:
                        max_per_level_stack_bits = lvl
                    if cur_sb + lvl > max_clean_stack_bits:
                        max_clean_stack_bits = cur_sb + lvl

                    tgt = pool[tgt_slot]
                    qA_reg = pool[qA]
                    s_bit = 0
                    u_hits = 0
                    f_firing = 0

                    a1_is_base = (v_kind[a1_id] == 0)
                    a2_is_base = (v_kind[a2_id] == 0)
                    h_is_base = (v_kind[h_id] == 0)
                    a1_b = v_spec[a1_id][0] if a1_is_base else ()
                    a2_b = v_spec[a2_id][0] if a2_is_base else ()
                    h_b = v_spec[h_id][0] if h_is_base else ()
                    if (a1_is_base or h_is_base) and cur_d + 1 > max_depth:
                        max_depth = cur_d + 1

                    local_adds = 0
                    for (p1_s, p1_p, p1_m, p1_ne), (p2_s, p2_p, p2_m, p2_ne) in comp_terms:
                        if not p1_ne:
                            continue
                        if a1_is_base:
                            local_adds += 12
                            b1 = 0
                            for sp, wsp in w_all:
                                if sp:
                                    for ell in a1_b:  # type: ignore[attr-defined]
                                        qA_reg[ell] ^= sp
                                    qA_reg[6] ^= sp
                                    if first_mid_hash is None and pool != init_pool:
                                        first_mid_hash = pool_sha256(pool)
                                zs = qA_reg[6]
                                z1_0 = qA_reg[0]; z0_0 = zs ^ z1_0
                                z1_1 = qA_reg[1]; z0_1 = zs ^ z1_1
                                z1_2 = qA_reg[2]; z0_2 = zs ^ z1_2
                                z1_3 = qA_reg[3]; z0_3 = zs ^ z1_3
                                z1_4 = qA_reg[4]; z0_4 = zs ^ z1_4
                                z1_5 = qA_reg[5]; z0_5 = zs ^ z1_5
                                r0_1 = mul_tbl[z0_1]; r1_1 = mul_tbl[z1_1]
                                v0, v1, v2, v3 = r0_1[z0_0], r0_1[z1_0], r1_1[z0_0], r1_1[z1_0]
                                r0_2 = mul_tbl[z0_2]; r1_2 = mul_tbl[z1_2]
                                lo = (r0_2[v0], r0_2[v1], r0_2[v2], r0_2[v3], r1_2[v0], r1_2[v1], r1_2[v2], r1_2[v3])
                                r0_4 = mul_tbl[z0_4]; r1_4 = mul_tbl[z1_4]
                                w0_v, w1_v, w2_v, w3_v = r0_4[z0_3], r0_4[z1_3], r1_4[z0_3], r1_4[z1_3]
                                r0_5 = mul_tbl[z0_5]; r1_5 = mul_tbl[z1_5]
                                hi = (r0_5[w0_v], r0_5[w1_v], r0_5[w2_v], r0_5[w3_v], r1_5[w0_v], r1_5[w1_v], r1_5[w2_v], r1_5[w3_v])
                                c1 = 0
                                if p1_s:
                                    for h_idx, l_idx in p1_s:
                                        c1 ^= mul_tbl[hi[h_idx]][lo[l_idx]]
                                if p1_p:
                                    for h_idx, l0_i, l1_i in p1_p:
                                        c1 ^= mul_tbl[hi[h_idx]][lo[l0_i] ^ lo[l1_i]]
                                if p1_m:
                                    for h_idx, l_tup in p1_m:
                                        s_lo = 0
                                        for ell in l_tup:
                                            s_lo ^= lo[ell]
                                        c1 ^= mul_tbl[hi[h_idx]][s_lo]
                                if sp:
                                    for ell in a1_b:  # type: ignore[attr-defined]
                                        qA_reg[ell] ^= sp
                                    qA_reg[6] ^= sp
                                b1 ^= mul_tbl[wsp][c1]
                        else:
                            b1 = mul_tbl[w0][eval_grp_fast(p1_s, p1_p, p1_m, qA_reg)]
                            add_rec(a1_id, 1, qA, frame_wit); c1 = eval_grp_fast(p1_s, p1_p, p1_m, qA_reg); add_rec(a1_id, 1, qA, frame_wit); b1 ^= mul_tbl[w1][c1]
                            add_rec(a1_id, 2, qA, frame_wit); c1 = eval_grp_fast(p1_s, p1_p, p1_m, qA_reg); add_rec(a1_id, 2, qA, frame_wit); b1 ^= mul_tbl[w2][c1]
                            add_rec(a1_id, 3, qA, frame_wit); c1 = eval_grp_fast(p1_s, p1_p, p1_m, qA_reg); add_rec(a1_id, 3, qA, frame_wit); b1 ^= mul_tbl[w3][c1]
                            add_rec(a1_id, 4, qA, frame_wit); c1 = eval_grp_fast(p1_s, p1_p, p1_m, qA_reg); add_rec(a1_id, 4, qA, frame_wit); b1 ^= mul_tbl[w4][c1]
                            add_rec(a1_id, 5, qA, frame_wit); c1 = eval_grp_fast(p1_s, p1_p, p1_m, qA_reg); add_rec(a1_id, 5, qA, frame_wit); b1 ^= mul_tbl[w5][c1]
                            add_rec(a1_id, 6, qA, frame_wit); c1 = eval_grp_fast(p1_s, p1_p, p1_m, qA_reg); add_rec(a1_id, 6, qA, frame_wit); b1 ^= mul_tbl[w6][c1]
                        if b1 > 1:
                            raise AssertionError(f"Non-Boolean b1={b1}")
                        if b1 == 0:
                            continue
                        u_hits += 1
                        if not p2_ne:
                            b2 = 0
                        else:
                            if a2_is_base:
                                local_adds += 12
                                b2 = 0
                                for sp, wsp in w_all:
                                    if sp:
                                        for ell in a2_b:  # type: ignore[attr-defined]
                                            qA_reg[ell] ^= sp
                                        qA_reg[6] ^= sp
                                    zs = qA_reg[6]
                                    z1_0 = qA_reg[0]; z0_0 = zs ^ z1_0
                                    z1_1 = qA_reg[1]; z0_1 = zs ^ z1_1
                                    z1_2 = qA_reg[2]; z0_2 = zs ^ z1_2
                                    z1_3 = qA_reg[3]; z0_3 = zs ^ z1_3
                                    z1_4 = qA_reg[4]; z0_4 = zs ^ z1_4
                                    z1_5 = qA_reg[5]; z0_5 = zs ^ z1_5
                                    r0_1 = mul_tbl[z0_1]; r1_1 = mul_tbl[z1_1]
                                    v0, v1, v2, v3 = r0_1[z0_0], r0_1[z1_0], r1_1[z0_0], r1_1[z1_0]
                                    r0_2 = mul_tbl[z0_2]; r1_2 = mul_tbl[z1_2]
                                    lo = (r0_2[v0], r0_2[v1], r0_2[v2], r0_2[v3], r1_2[v0], r1_2[v1], r1_2[v2], r1_2[v3])
                                    r0_4 = mul_tbl[z0_4]; r1_4 = mul_tbl[z1_4]
                                    w0_v, w1_v, w2_v, w3_v = r0_4[z0_3], r0_4[z1_3], r1_4[z0_3], r1_4[z1_3]
                                    r0_5 = mul_tbl[z0_5]; r1_5 = mul_tbl[z1_5]
                                    hi = (r0_5[w0_v], r0_5[w1_v], r0_5[w2_v], r0_5[w3_v], r1_5[w0_v], r1_5[w1_v], r1_5[w2_v], r1_5[w3_v])
                                    c2 = 0
                                    if p2_s:
                                        for h_idx, l_idx in p2_s:
                                            c2 ^= mul_tbl[hi[h_idx]][lo[l_idx]]
                                    if p2_p:
                                        for h_idx, l0_i, l1_i in p2_p:
                                            c2 ^= mul_tbl[hi[h_idx]][lo[l0_i] ^ lo[l1_i]]
                                    if p2_m:
                                        for h_idx, l_tup in p2_m:
                                            s_lo = 0
                                            for ell in l_tup:
                                                s_lo ^= lo[ell]
                                            c2 ^= mul_tbl[hi[h_idx]][s_lo]
                                    if sp:
                                        for ell in a2_b:  # type: ignore[attr-defined]
                                            qA_reg[ell] ^= sp
                                        qA_reg[6] ^= sp
                                    b2 ^= mul_tbl[wsp][c2]
                            else:
                                b2 = mul_tbl[w0][eval_grp_fast(p2_s, p2_p, p2_m, qA_reg)]
                                add_rec(a2_id, 1, qA, frame_wit); c2 = eval_grp_fast(p2_s, p2_p, p2_m, qA_reg); add_rec(a2_id, 1, qA, frame_wit); b2 ^= mul_tbl[w1][c2]
                                add_rec(a2_id, 2, qA, frame_wit); c2 = eval_grp_fast(p2_s, p2_p, p2_m, qA_reg); add_rec(a2_id, 2, qA, frame_wit); b2 ^= mul_tbl[w2][c2]
                                add_rec(a2_id, 3, qA, frame_wit); c2 = eval_grp_fast(p2_s, p2_p, p2_m, qA_reg); add_rec(a2_id, 3, qA, frame_wit); b2 ^= mul_tbl[w3][c2]
                                add_rec(a2_id, 4, qA, frame_wit); c2 = eval_grp_fast(p2_s, p2_p, p2_m, qA_reg); add_rec(a2_id, 4, qA, frame_wit); b2 ^= mul_tbl[w4][c2]
                                add_rec(a2_id, 5, qA, frame_wit); c2 = eval_grp_fast(p2_s, p2_p, p2_m, qA_reg); add_rec(a2_id, 5, qA, frame_wit); b2 ^= mul_tbl[w5][c2]
                                add_rec(a2_id, 6, qA, frame_wit); c2 = eval_grp_fast(p2_s, p2_p, p2_m, qA_reg); add_rec(a2_id, 6, qA, frame_wit); b2 ^= mul_tbl[w6][c2]
                            if b2 > 1:
                                raise AssertionError(f"Non-Boolean b2={b2}")
                        if b2:
                            f_firing += 1
                            s_bit ^= 1
                    if local_adds:
                        total_add_calls += local_adds
                        mid_pool_mutations += local_adds

                    if u_hits < min_u_witness_hits:
                        min_u_witness_hits = u_hits
                    if u_hits > max_u_witness_hits:
                        max_u_witness_hits = u_hits
                    if f_firing > max_f_firing_observed:
                        max_f_firing_observed = f_firing
                    if f_firing >= 2:
                        total_cancellations_observed += (f_firing - 1)

                    nibs = psi_nibbles[s_bit]
                    qH_reg = pool[qH]
                    mul_lam = mul_tbl[lam_v]
                    for s in range(7):
                        if s:
                            if h_is_base:
                                for ell in h_b:  # type: ignore[attr-defined]
                                    qH_reg[ell] ^= s
                                qH_reg[6] ^= s
                                if first_mid_hash is None and pool != init_pool:
                                    first_mid_hash = pool_sha256(pool)
                            else:
                                add_rec(h_id, s, qH, frame_h)
                        cs = mul_lam[w_d[s]]
                        mul_cs = mul_tbl[cs]
                        zs = qH_reg[6]
                        z1_0 = qH_reg[0]; z0_0 = zs ^ z1_0
                        z1_1 = qH_reg[1]; z0_1 = zs ^ z1_1
                        z1_2 = qH_reg[2]; z0_2 = zs ^ z1_2
                        z1_3 = qH_reg[3]; z0_3 = zs ^ z1_3
                        z1_4 = qH_reg[4]; z0_4 = zs ^ z1_4
                        z1_5 = qH_reg[5]; z0_5 = zs ^ z1_5
                        r0_1 = mul_tbl[z0_1]; r1_1 = mul_tbl[z1_1]
                        v0, v1, v2, v3 = r0_1[z0_0], r0_1[z1_0], r1_1[z0_0], r1_1[z1_0]
                        r0_2 = mul_tbl[z0_2]; r1_2 = mul_tbl[z1_2]
                        l0, l1, l2, l3 = r0_2[v0], r0_2[v1], r0_2[v2], r0_2[v3]
                        l4, l5, l6, l7 = r1_2[v0], r1_2[v1], r1_2[v2], r1_2[v3]
                        l01 = l0 ^ l1; l23 = l2 ^ l3
                        la = (
                            0, l0, l1, l01, l2, l0 ^ l2, l1 ^ l2, l01 ^ l2,
                            l3, l0 ^ l3, l1 ^ l3, l01 ^ l3, l23, l0 ^ l23, l1 ^ l23, l01 ^ l23,
                        )
                        l45 = l4 ^ l5; l67 = l6 ^ l7
                        lb = (
                            0, l4, l5, l45, l6, l4 ^ l6, l5 ^ l6, l45 ^ l6,
                            l7, l4 ^ l7, l5 ^ l7, l45 ^ l7, l67, l4 ^ l67, l5 ^ l67, l45 ^ l67,
                        )
                        r0_4 = mul_tbl[z0_4]; r1_4 = mul_tbl[z1_4]
                        w0_v, w1_v, w2_v, w3_v = r0_4[z0_3], r0_4[z1_3], r1_4[z0_3], r1_4[z1_3]
                        r0_5 = mul_tbl[mul_cs[z0_5]]; r1_5 = mul_tbl[mul_cs[z1_5]]
                        mh0 = mul_tbl[r0_5[w0_v]]; mh1 = mul_tbl[r0_5[w1_v]]
                        mh2 = mul_tbl[r0_5[w2_v]]; mh3 = mul_tbl[r0_5[w3_v]]
                        mh4 = mul_tbl[r1_5[w0_v]]; mh5 = mul_tbl[r1_5[w1_v]]
                        mh6 = mul_tbl[r1_5[w2_v]]; mh7 = mul_tbl[r1_5[w3_v]]
                        for ell in range(6):
                            a0, b0, a1, b1_n, a2, b2_n, a3, b3, a4, b4, a5, b5, a6, b6, a7, b7 = nibs[ell]
                            tgt[ell] ^= (
                                mh0[la[a0] ^ lb[b0]]
                                ^ mh1[la[a1] ^ lb[b1_n]]
                                ^ mh2[la[a2] ^ lb[b2_n]]
                                ^ mh3[la[a3] ^ lb[b3]]
                                ^ mh4[la[a4] ^ lb[b4]]
                                ^ mh5[la[a5] ^ lb[b5]]
                                ^ mh6[la[a6] ^ lb[b6]]
                                ^ mh7[la[a7] ^ lb[b7]]
                            )
                        tgt[6] ^= mul_cs[pow6_tbl[zs]]
                        if s:
                            if h_is_base:
                                for ell in h_b:  # type: ignore[attr-defined]
                                    qH_reg[ell] ^= s
                                qH_reg[6] ^= s
                            else:
                                add_rec(h_id, s, qH, frame_h)
                    if h_is_base:
                        total_add_calls += 12
                        mid_pool_mutations += 13
                    else:
                        mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)

                else:  # KIND_DIRECT (q = 2 adaptive check & NC5 side-by-side!)
                    a1_id, a2_id, comp_wterms, frame_bits = v_spec[vid]  # type: ignore[misc]
                    qA = others[tgt_slot][0]
                    if frame_bits > max_per_level_stack_bits:
                        max_per_level_stack_bits = frame_bits
                    if cur_sb + frame_bits > max_clean_stack_bits:
                        max_clean_stack_bits = cur_sb + frame_bits
                    tgt = pool[tgt_slot]
                    qA_reg = pool[qA]
                    firing = 0
                    for g_word, (p1_s, p1_p, p1_m, p1_ne), p2_c in comp_wterms:
                        if not p1_ne or (p2_c is not None and not p2_c[3]):
                            continue
                        b1 = mul_tbl[w0][eval_grp_fast(p1_s, p1_p, p1_m, qA_reg)]
                        for sp in range(1, 7):
                            add_rec(a1_id, sp, qA, frame_bits)
                            c1 = eval_grp_fast(p1_s, p1_p, p1_m, qA_reg)
                            add_rec(a1_id, sp, qA, frame_bits)
                            b1 ^= mul_tbl[w_d[sp]][c1]
                        assert b1 in (0, 1)
                        if b1 == 0:
                            continue
                        if p2_c is None:
                            b2 = 1
                        else:
                            p2_s, p2_p, p2_m, _ = p2_c
                            b2 = mul_tbl[w0][eval_grp_fast(p2_s, p2_p, p2_m, qA_reg)]
                            for sp in range(1, 7):
                                add_rec(a2_id, sp, qA, frame_bits)
                                c2 = eval_grp_fast(p2_s, p2_p, p2_m, qA_reg)
                                add_rec(a2_id, sp, qA, frame_bits)
                                b2 ^= mul_tbl[w_d[sp]][c2]
                            assert b2 in (0, 1)
                        if b2:
                            firing += 1
                            for ell in range(6):
                                if (g_word >> ell) & 1:
                                    tgt[ell] ^= lam_v
                            tgt[6] ^= lam_v
                    if firing < min_u_witness_hits:
                        min_u_witness_hits = firing
                    if firing > max_u_witness_hits:
                        max_u_witness_hits = firing
                    if firing > max_f_firing_observed:
                        max_f_firing_observed = firing
                    if firing >= 2:
                        total_cancellations_observed += (firing - 1)
                    mid_pool_mutations += 1
                    if first_mid_hash is None and pool != init_pool:
                        first_mid_hash = pool_sha256(pool)

            cur_depth = cur_d - 1
            cur_stack = cur_sb - pushed_bits

        add_rec(self.name_to_id[vid_name], lam, target, 0)
        self.total_add_calls = total_add_calls
        self.mid_pool_mutations = mid_pool_mutations
        self.first_mid_hash = first_mid_hash
        self.max_depth = max_depth
        self.max_clean_stack_bits = max_clean_stack_bits
        self.max_per_level_stack_bits = max_per_level_stack_bits
        self.min_u_witness_hits = min_u_witness_hits
        self.max_u_witness_hits = max_u_witness_hits
        self.max_f_firing_observed = max_f_firing_observed
        self.total_cancellations_observed = total_cancellations_observed
        self._cur_depth = cur_depth
        self._cur_stack_bits = cur_stack


def run_subsample_dirty_pool_trial(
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
    ev = SubsampleLemma5Evaluator(field, d, vertices, init_pool)
    init_h = ev.init_hash

    ev.add_by_name(root_vid, lam, target_slot)
    after_pool = [list(r) for r in ev.pool]
    after_h = pool_sha256(after_pool)
    fwd_min_u = ev.min_u_witness_hits if ev.min_u_witness_hits < 10**9 else 0
    fwd_max_u = ev.max_u_witness_hits
    fwd_max_f = ev.max_f_firing_observed
    fwd_cancellations = ev.total_cancellations_observed
    non_target_restored = all(after_pool[j] == init_pool[j] for j in range(3) if j != target_slot)

    delta = [after_pool[target_slot][ell] ^ init_pool[target_slot][ell] for ell in range(d + 1)]
    expected_aug = [field.mul(lam, bit) for bit in int_to_aug_vec(expected_word, d)]
    output_exact = (delta == expected_aug)

    inv_lam = field.inv(lam)
    decoded_bits = [field.mul(x, inv_lam) for x in delta]
    decoded_word = 0
    for ell in range(d):
        if decoded_bits[ell] == 1:
            decoded_word |= (1 << ell)

    ev.add_by_name(root_vid, lam, target_slot)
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
        "min_u_witness_hits": fwd_min_u,
        "max_u_witness_hits": fwd_max_u,
        "max_f_firing_observed": fwd_max_f,
        "forward_cancellations_observed": fwd_cancellations,
        "total_cancellations_observed": ev.total_cancellations_observed,
        "total_add_calls": ev.total_add_calls,
        "max_depth": ev.max_depth,
        "max_clean_stack_bits": ev.max_clean_stack_bits,
        "max_per_level_stack_bits": ev.max_per_level_stack_bits,
    }


def build_dense_balanced_b12_codebook(seed: int = 19001) -> List[int]:
    rng = random.Random(seed)
    all_bal = [w for w in range(1 << 12) if w.bit_count() == 6]
    rng.shuffle(all_bal)
    chosen: List[int] = []
    used = set()
    for w in all_bal:
        if len(chosen) >= 64:
            break
        comp = 0xFFF ^ w
        if w in used or comp in used:
            continue
        nb: Optional[int] = None
        ones = [i for i in range(12) if (w >> i) & 1]
        zeros = [i for i in range(12) if not ((w >> i) & 1)]
        rng.shuffle(ones)
        rng.shuffle(zeros)
        for i1 in ones:
            for i0 in zeros:
                cand = w ^ (1 << i1) ^ (1 << i0)
                cand_c = 0xFFF ^ cand
                if cand != w and cand != comp and cand not in used and cand_c not in used:
                    nb = cand
                    break
            if nb is not None:
                break
        if nb is None:
            continue
        for item in (w, comp, nb, 0xFFF ^ nb):
            used.add(item)
            chosen.append(item)
    assert len(chosen) == 64 and len(set(chosen)) == 64
    for w in chosen:
        assert w.bit_count() == 6 and (0xFFF ^ w) in used
    for bit_i in range(12):
        assert sum((w >> bit_i) & 1 for w in chosen) == 32
    return chosen


def extract_coords(word: int, coords: Sequence[int]) -> int:
    u = 0
    for idx, c in enumerate(coords):
        if (word >> c) & 1:
            u |= (1 << idx)
    return u


def subsample_predicate_eval(mode: str, u: int, v: int, s: int) -> int:
    if mode == "GapDISJ":
        return 1 if (u & v) == 0 else 0
    ham = (u ^ v).bit_count()
    if mode == "GHD":
        return 1 if (2 * ham > s) else 0
    if mode == "GapMAJ":
        agree = s - ham
        return 1 if (2 * agree > s) else 0
    raise ValueError(f"Unknown mode: {mode}")


def full_promise_check(mode: str, x: int, y: int, b: int, g: int) -> Tuple[bool, int]:
    if mode == "GapDISJ":
        ov = (x & y).bit_count()
        if ov == 0:
            return True, 1
        if ov >= g:
            return True, 0
        return False, 0
    ham = (x ^ y).bit_count()
    agree = b - ham
    half = b // 2
    if mode == "GapMAJ":
        if agree >= half + g:
            return True, 1
        if agree <= half - g:
            return True, 0
        return False, 0
    if mode == "GHD":
        if ham >= half + g:
            return True, 1
        if ham <= half - g:
            return True, 0
        return False, 0
    raise ValueError(f"Unknown mode: {mode}")


class AdaptiveDenseTwoEpochTM:
    """
    Genuine E = 2 FULLY intra-epoch adaptive nonlinear 2-tape TM on 100% dense
    balanced b = 12 blocks (|x| = |y| = 6 = b/2, all 5 Stage N29 axes saturated,
    D_adapt = T full intra-epoch feedback).
    """

    def __init__(self, mode: str, g: int = 3, codebook: Optional[List[int]] = None, salt_base: int = 0) -> None:
        self.mode = mode
        self.d = 6
        self.b = 12
        self.g = g
        self.n = 1 << self.d
        self.E = 2
        self.local_steps_per_epoch = 20
        self.codebook = codebook if codebook is not None else build_dense_balanced_b12_codebook(19001)

        self.phi1: List[List[int]] = []
        self.phi2: List[List[int]] = []
        self.local_telemetry: List[Dict[str, object]] = []

        for e in range(self.E):
            z1_map = [self._reversible_zigzag_tm(a, e, 1, salt_base)[0] for a in range(self.n)]
            z2_map = [self._reversible_zigzag_tm(a, e, 2, salt_base)[0] for a in range(self.n)]
            assert len(set(z1_map)) == self.n and len(set(z2_map)) == self.n
            p1_map = [self._b12_zigzag_permute(self.codebook[z], e)[0] for z in z1_map]
            p2_map = [self._b12_zigzag_permute(self.codebook[z], e)[0] for z in z2_map]
            assert len(set(p1_map)) == self.n and len(set(p2_map)) == self.n
            for x in p1_map:
                assert x.bit_count() == 6
            for y in p2_map:
                assert y.bit_count() == 6
            self.phi1.append(p1_map)
            self.phi2.append(p2_map)

            deg1 = [anf_degree([(x >> ell) & 1 for x in p1_map], self.d) for ell in range(self.b)]
            deg2 = [anf_degree([(y >> ell) & 1 for y in p2_map], self.d) for ell in range(self.b)]
            marg1 = [sum((x >> ell) & 1 for x in p1_map) for ell in range(self.b)]
            marg2 = [sum((y >> ell) & 1 for y in p2_map) for ell in range(self.b)]
            assert all(mv == 32 for mv in marg1) and all(mv == 32 for mv in marg2)

            if mode == "GapDISJ":
                rows_full = [sum((1 << a2) for a2 in range(self.n) if (p1_map[a1] & p2_map[a2]) == 0) for a1 in range(self.n)]
            elif mode == "GapMAJ":
                rows_full = [sum((1 << a2) for a2 in range(self.n) if (self.b - (p1_map[a1] ^ p2_map[a2]).bit_count()) >= 9) for a1 in range(self.n)]
            else:
                rows_full = [sum((1 << a2) for a2 in range(self.n) if (p1_map[a1] ^ p2_map[a2]).bit_count() >= 9) for a1 in range(self.n)]

            _, m1 = self._reversible_zigzag_tm(0, e, 1, salt_base)
            _, m2 = self._reversible_zigzag_tm(0, e, 2, salt_base)
            _, m12 = self._b12_zigzag_permute(self.codebook[0], e)
            self.local_telemetry.append({
                "epoch": e,
                "b_dense_block_bits": self.b,
                "exact_hamming_weight_every_block": 6,
                "marginal_ones_per_coord": 32,
                "marginal_entropy_bits": 1.0,
                "block_entropy_bits": 6.0,
                "local_steps_each_tape": self.local_steps_per_epoch + m12["steps"],
                "beta_1": 1.0,
                "beta_2": 1.0,
                "alpha_writable_span": 1.0,
                "reversals_tape1": m1["reversals"] + m12["reversals"],
                "reversals_tape2": m2["reversals"] + m12["reversals"],
                "raw_hazards_each_tape": m1["raw_hazards"] + m12["raw_hazards"],
                "cell_reuses_each_tape": m1["cell_reuses"] + m12["cell_reuses"],
                "phi1_injective_64": True,
                "phi2_injective_64": True,
                "phi1_anf_degrees_12bits": deg1,
                "phi2_anf_degrees_12bits": deg2,
                "min_anf_degree": min(min(deg1), min(deg2)),
                "induced_64x64_gf2_rank": gf2_rank_bits(rows_full),
                "induced_64x64_gf3_rank": gf3_rank_from_binary_rows(rows_full),
            })

        self.psi_h: List[List[List[int]]] = []
        for e in range(self.E):
            sh0 = make_aes_style_sbox(6, salt=190 + salt_base + 2 * e)
            sh1 = make_aes_style_sbox(6, salt=191 + salt_base + 2 * e)
            self.psi_h.append([sh0, sh1])

        self.psi1: List[List[List[int]]] = []
        self.psi2: List[List[List[int]]] = []
        self.psi1_packed_rows: List[List[int]] = []
        self.psi2_packed_rows: List[List[int]] = []
        for e in range(self.E):
            s1_base = make_aes_style_sbox(6, salt=210 + salt_base + 2 * e)
            s2_base = make_aes_style_sbox(6, salt=220 + salt_base + 2 * e)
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
            self.psi1_packed_rows.append(precompute_truth2d_packed_rows(tbl1, self.d, self.d, self.d))
            self.psi2_packed_rows.append(precompute_truth2d_packed_rows(tbl2, self.d, self.d, self.d))

    def _reversible_zigzag_tm(
        self, block_word: int, epoch: int, tape_id: int, salt_base: int
    ) -> Tuple[int, Dict[str, int]]:
        c = [(block_word >> i) & 1 for i in range(6)]
        written = [False] * 6
        visits = [0] * 6
        pos = 0
        direction = 1
        reversals = 0
        raw_hazards = 0
        for t in range(self.local_steps_per_epoch):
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
            "steps": self.local_steps_per_epoch,
            "reversals": reversals,
            "raw_hazards": raw_hazards,
            "cell_reuses": sum(max(0, v - 1) for v in visits),
        }

    def _b12_zigzag_permute(self, word12: int, epoch: int) -> Tuple[int, Dict[str, int]]:
        c = [(word12 >> i) & 1 for i in range(12)]
        pos = 0
        direction = 1
        steps = 24
        reversals = 0
        written = [False] * 12
        visits = [0] * 12
        raw_hazards = 0
        for t in range(steps):
            if written[pos]:
                raw_hazards += 1
            visits[pos] += 1
            nxt_cell = (pos + (1 if direction == 1 else -1)) % 12
            if ((t + epoch) & 1) == 0:
                c[pos], c[nxt_cell] = c[nxt_cell], c[pos]
            written[pos] = True
            nxt = pos + direction
            if nxt < 0 or nxt >= 12:
                direction = -direction
                reversals += 1
                nxt = pos + direction
            pos = nxt
        out = 0
        for i in range(12):
            if c[i]:
                out |= (1 << i)
        return out, {
            "steps": steps,
            "reversals": reversals,
            "raw_hazards": raw_hazards,
            "cell_reuses": sum(max(0, v - 1) for v in visits),
        }

    def run_direct(
        self, h0: int, a1_0: int, a2_0: int, coords: Optional[Sequence[int]] = None
    ) -> Dict[str, object]:
        h, a1, a2 = h0, a1_0, a2_0
        epoch_trace: List[Dict[str, object]] = []
        all_in_promise = True
        for e in range(self.E):
            x = self.phi1[e][a1]
            y = self.phi2[e][a2]
            in_prom, true_bit = full_promise_check(self.mode, x, y, self.b, self.g)
            if not in_prom:
                all_in_promise = False
            if coords is None:
                s_bit = true_bit
            else:
                u = extract_coords(x, coords)
                v = extract_coords(y, coords)
                s_bit = subsample_predicate_eval(self.mode, u, v, len(coords))
            h_next = self.psi_h[e][s_bit][h]
            a1_next = self.psi1[e][h_next][a1]
            a2_next = self.psi2[e][h_next][a2]
            epoch_trace.append({
                "epoch": e,
                "h_in": h, "a1_in": a1, "a2_in": a2,
                "x_weight": x.bit_count(), "y_weight": y.bit_count(),
                "inner_prod_and": (x & y).bit_count(),
                "hamming_dist": (x ^ y).bit_count(),
                "agree_count": self.b - (x ^ y).bit_count(),
                "in_promise": in_prom, "true_bit": true_bit, "s_bit": s_bit,
                "h_out": h_next, "a1_out": a1_next, "a2_out": a2_next,
            })
            h, a1, a2 = h_next, a1_next, a2_next
        return {
            "h0": h0, "a1_0": a1_0, "a2_0": a2_0,
            "h2": h, "a1_2": a1, "a2_2": a2,
            "all_in_promise": all_in_promise, "epochs": epoch_trace,
        }

    def build_subsample_lemma5_dag(
        self, h0: int, a1_0: int, a2_0: int, coords: Sequence[int]
    ) -> Dict[str, DAGVertex]:
        s = len(coords)
        num_wits = 1 << s
        verts: Dict[str, DAGVertex] = {
            "H0": DAGVertex("base", value=h0),
            "A1_0": DAGVertex("base", value=a1_0),
            "A2_0": DAGVertex("base", value=a2_0),
        }
        for e in range(self.E):
            x_s = [extract_coords(self.phi1[e][a], coords) for a in range(self.n)]
            y_s = [extract_coords(self.phi2[e][a], coords) for a in range(self.n)]
            terms_grp = []
            for u in range(num_wits):
                p1_ones = [a for a in range(self.n) if x_s[a] == u]
                p2_ones = [a for a in range(self.n) if subsample_predicate_eval(self.mode, u, y_s[a], s) == 1]
                terms_grp.append((group_ones_by_hi3(p1_ones), group_ones_by_hi3(p2_ones)))
            h_in, a1_in, a2_in = f"H{e}", f"A1_{e}", f"A2_{e}"
            h_out, a1_out, a2_out = f"H{e + 1}", f"A1_{e + 1}", f"A2_{e + 1}"
            verts[h_out] = DAGVertex(
                "subsample_unique_witness_history",
                H=h_in, A1=a1_in, A2=a2_in,
                terms_grp=terms_grp, Psi_H=self.psi_h[e], loop_bits=s,
            )
            verts[a1_out] = DAGVertex("ordinary", deps=[h_out, a1_in], packed_rows=self.psi1_packed_rows[e])
            verts[a2_out] = DAGVertex("ordinary", deps=[h_out, a2_in], packed_rows=self.psi2_packed_rows[e])
        return verts


def find_promise_cases(
    tm: AdaptiveDenseTwoEpochTM,
    coords: Sequence[int],
    needed_keys: Sequence[Tuple[int, int]],
) -> Dict[Tuple[int, int], Tuple[int, int, int]]:
    found: Dict[Tuple[int, int], Tuple[int, int, int]] = {}
    need_set = set(needed_keys)
    ep0_pairs_by_bit: Dict[int, List[Tuple[int, int]]] = {0: [], 1: []}
    for a1 in range(tm.n):
        x0 = tm.phi1[0][a1]
        for a2 in range(tm.n):
            y0 = tm.phi2[0][a2]
            in_p, tb = full_promise_check(tm.mode, x0, y0, tm.b, tm.g)
            if not in_p:
                continue
            sb = subsample_predicate_eval(tm.mode, extract_coords(x0, coords), extract_coords(y0, coords), len(coords))
            if sb == tb:
                ep0_pairs_by_bit[tb].append((a1, a2))

    for want0, want1 in needed_keys:
        if (want0, want1) in found:
            continue
        for a1, a2 in ep0_pairs_by_bit[want0]:
            for h0 in range(1, tm.n):
                gt = tm.run_direct(h0, a1, a2, coords=None)
                if not gt["all_in_promise"]:
                    continue
                ep1_tb = int(gt["epochs"][1]["true_bit"])  # type: ignore[index]
                if ep1_tb != want1 or int(gt["h2"]) == 0:
                    continue
                ma = tm.run_direct(h0, a1, a2, coords=coords)
                if ma["h2"] == gt["h2"] and ma["a1_2"] == gt["a1_2"] and ma["a2_2"] == gt["a2_2"]:
                    found[(want0, want1)] = (h0, a1, a2)
                    break
            if (want0, want1) in found:
                break
    assert set(found.keys()) == need_set
    return found


def run_exp1c_adaptive_gap_subsampling(
    codebook: List[int], tm_disj: AdaptiveDenseTwoEpochTM
) -> Dict[str, object]:
    """
    Exp 1C: Full Intra-Epoch Adaptive D_adapt = T Single-Field GF(2^4) / GF(2^5)
    u = x_S Subsampling on Dense GapDISJ_{12,3}, GapMAJ_{12,3}, and GHD_{12,3}.
    """
    # 1C-1: GapDISJ_{12, 3} (GF(2^4), s = 3, balanced |x|=|y|=6)
    seed_alpha_disj = 19101
    coords_disj = (0, 4, 8)
    disj_pairs_e0 = [
        (a1, a2)
        for a1 in range(64)
        for a2 in range(64)
        if (tm_disj.phi1[0][a1] & tm_disj.phi2[0][a2]) == 0
    ]
    assert len(disj_pairs_e0) == 64
    all_3subsets = list(itertools.combinations(range(12), 3))
    all_4subsets = list(itertools.combinations(range(12), 4))
    assert len(all_3subsets) == 220 and len(all_4subsets) == 495
    fp_all_subsets = 0
    for S in all_3subsets:
        for a1, a2 in disj_pairs_e0:
            if subsample_predicate_eval("GapDISJ", extract_coords(tm_disj.phi1[0][a1], S), extract_coords(tm_disj.phi2[0][a2], S), 3) != 1:
                fp_all_subsets += 1
    for S in all_4subsets:
        for a1, a2 in disj_pairs_e0:
            if subsample_predicate_eval("GapDISJ", extract_coords(tm_disj.phi1[0][a1], S), extract_coords(tm_disj.phi2[0][a2], S), 4) != 1:
                fp_all_subsets += 1
    assert fp_all_subsets == 0

    rng_fp = random.Random(19102)
    fp_random_tuples = 0
    for _ in range(2000):
        S_tup = tuple(rng_fp.randrange(12) for _ in range(3))
        a1, a2 = disj_pairs_e0[rng_fp.randrange(64)]
        if subsample_predicate_eval("GapDISJ", extract_coords(tm_disj.phi1[0][a1], S_tup), extract_coords(tm_disj.phi2[0][a2], S_tup), 3) != 1:
            fp_random_tuples += 1
    assert fp_random_tuples == 0

    disj_sub_rows = [
        sum(
            (1 << a2)
            for a2 in range(64)
            if subsample_predicate_eval(
                "GapDISJ",
                extract_coords(tm_disj.phi1[0][a1], coords_disj),
                extract_coords(tm_disj.phi2[0][a2], coords_disj),
                3,
            ) == 1
        )
        for a1 in range(64)
    ]
    disj_sub_gf2_rank = gf2_rank_bits(disj_sub_rows)
    assert disj_sub_gf2_rank <= 8

    disj_keys = ((0, 1), (1, 0), (1, 1))
    disj_cases_map = find_promise_cases(tm_disj, coords_disj, disj_keys)
    exp1c1_cases: List[Dict[str, object]] = []
    for key in disj_keys:
        h0, a1_0, a2_0 = disj_cases_map[key]
        gt = tm_disj.run_direct(h0, a1_0, a2_0, coords=None)
        ma = tm_disj.run_direct(h0, a1_0, a2_0, coords=coords_disj)
        assert gt["h2"] == ma["h2"] and gt["all_in_promise"]
        dag = tm_disj.build_subsample_lemma5_dag(h0, a1_0, a2_0, coords_disj)
        runs_h2: List[Dict[str, object]] = []
        for s_idx, seed in enumerate((34101 + 10 * key[0] + key[1], 34201 + 10 * key[0] + key[1], 34301 + 10 * key[0] + key[1])):
            res = run_subsample_dirty_pool_trial(GF2_4, 6, dag, "H2", int(gt["h2"]), seed=seed, target_slot=s_idx % 3, lam=3 + 2 * s_idx)
            assert res["output_exact"] and res["aug_bit_exact"] and res["full_pool_restored"] and res["mid_mutated"]
            assert res["min_u_witness_hits"] == 1 and res["max_u_witness_hits"] == 1
            assert res["max_f_firing_observed"] <= 1 and res["total_cancellations_observed"] == 0
            runs_h2.append(res)

        case_rec: Dict[str, object] = {
            "gap_disj_e0_e1": list(key),
            "inputs": {"h0": h0, "a1_0": a1_0, "a2_0": a2_0},
            "epoch_overlaps": [int(ep["inner_prod_and"]) for ep in gt["epochs"]],  # type: ignore[union-attr]
            "expected": {"h2": gt["h2"], "a1_2": gt["a1_2"], "a2_2": gt["a2_2"]},
            "H2_dirty_pool_runs": runs_h2,
        }
        if key == (1, 1):
            ep0_a1_1 = int(gt["epochs"][0]["a1_out"])  # type: ignore[index]
            ep0_a2_1 = int(gt["epochs"][0]["a2_out"])  # type: ignore[index]
            res_a1 = run_subsample_dirty_pool_trial(GF2_4, 6, dag, "A1_1", ep0_a1_1, seed=34411, target_slot=1, lam=9)
            res_a2 = run_subsample_dirty_pool_trial(GF2_4, 6, dag, "A2_1", ep0_a2_1, seed=34412, target_slot=2, lam=11)
            assert res_a1["output_exact"] and res_a1["full_pool_restored"] and res_a1["total_cancellations_observed"] == 0
            assert res_a2["output_exact"] and res_a2["full_pool_restored"] and res_a2["total_cancellations_observed"] == 0
            assert res_a1["min_u_witness_hits"] == 1 and res_a1["max_u_witness_hits"] == 1
            assert res_a2["min_u_witness_hits"] == 1 and res_a2["max_u_witness_hits"] == 1
            case_rec["epoch1_output_block_checks"] = {"A1_1": res_a1, "A2_1": res_a2}
        exp1c1_cases.append(case_rec)

    # q = 2 intra-epoch adaptive GapDISJ check (4,096/4,096 algebraic + 12/12 live)
    coords_q2 = (1, 5, 9)
    s_q1_1 = [codebook[make_aes_style_sbox(6, salt=241)[a]] for a in range(64)]
    s_q1_2 = [codebook[make_aes_style_sbox(6, salt=242)[a]] for a in range(64)]
    s_q2_1 = [
        [codebook[make_aes_style_sbox(6, salt=243)[a]] for a in range(64)],
        [codebook[make_aes_style_sbox(6, salt=244)[a]] for a in range(64)],
    ]
    s_q2_2 = [
        [codebook[make_aes_style_sbox(6, salt=245)[a]] for a in range(64)],
        [codebook[make_aes_style_sbox(6, salt=246)[a]] for a in range(64)],
    ]
    g_words_q2 = [0x17, 0x29, 0x35, 0x0D]
    u1_a1 = [extract_coords(s_q1_1[a], coords_q2) for a in range(64)]
    v1_a2 = [extract_coords(s_q1_2[a], coords_q2) for a in range(64)]
    u2_a1 = [[extract_coords(s_q2_1[y1][a], coords_q2) for a in range(64)] for y1 in (0, 1)]
    v2_a2 = [[extract_coords(s_q2_2[y1][a], coords_q2) for a in range(64)] for y1 in (0, 1)]

    q2_terms_raw: List[Tuple[int, List[int], List[int]]] = []
    for y1 in (0, 1):
        for y2 in (0, 1):
            gw = g_words_q2[(y1 << 1) | y2]
            for u1 in range(8):
                p1_a = [1 if u1_a1[a] == u1 else 0 for a in range(64)]
                p2_a = [1 if subsample_predicate_eval("GapDISJ", u1, v1_a2[a], 3) == y1 else 0 for a in range(64)]
                for u2 in range(8):
                    p1_comb = [1 if (p1_a[a] and u2_a1[y1][a] == u2) else 0 for a in range(64)]
                    p2_comb = [1 if (p2_a[a] and subsample_predicate_eval("GapDISJ", u2, v2_a2[y1][a], 3) == y2) else 0 for a in range(64)]
                    if any(p1_comb) and any(p2_comb):
                        q2_terms_raw.append((gw, p1_comb, p2_comb))

    q2_terms_grp = [
        (gw, group_ones_by_hi3(truth_bits_to_ones(p1)), group_ones_by_hi3(truth_bits_to_ones(p2)))
        for gw, p1, p2 in q2_terms_raw
    ]
    acc_g = [[0] * 64 for _ in range(64)]
    acc_cnt = [[0] * 64 for _ in range(64)]
    for gw, p1, p2 in q2_terms_raw:
        p1_idx = [a for a in range(64) if p1[a]]
        p2_idx = [a for a in range(64) if p2[a]]
        for a1 in p1_idx:
            rg = acc_g[a1]
            rc = acc_cnt[a1]
            for a2 in p2_idx:
                rg[a2] ^= gw
                rc[a2] += 1
    q2_exact_4096 = 0
    q2_unique_4096 = 0
    q2_witnesses: Dict[Tuple[int, int], Tuple[int, int]] = {}
    for a1 in range(64):
        for a2 in range(64):
            y1_t = subsample_predicate_eval("GapDISJ", u1_a1[a1], v1_a2[a2], 3)
            y2_t = subsample_predicate_eval("GapDISJ", u2_a1[y1_t][a1], v2_a2[y1_t][a2], 3)
            if acc_g[a1][a2] == g_words_q2[(y1_t << 1) | y2_t]:
                q2_exact_4096 += 1
            if acc_cnt[a1][a2] == 1:
                q2_unique_4096 += 1
            if (y1_t, y2_t) not in q2_witnesses:
                q2_witnesses[(y1_t, y2_t)] = (a1, a2)
    assert q2_exact_4096 == 4096 and q2_unique_4096 == 4096 and len(q2_witnesses) == 4

    q2_live_trials: List[Dict[str, object]] = []
    for key in ((0, 0), (0, 1), (1, 0), (1, 1)):
        a1, a2 = q2_witnesses[key]
        exp_g = g_words_q2[(key[0] << 1) | key[1]]
        dag_q2 = {
            "A1": DAGVertex("base", value=a1),
            "A2": DAGVertex("base", value=a2),
            "Q2": DAGVertex("subsample_direct_word_terms", A1="A1", A2="A2", terms_grp=q2_terms_grp, loop_bits=6),
        }
        for s_idx in range(3):
            res = run_subsample_dirty_pool_trial(
                GF2_4, 6, dag_q2, "Q2", exp_g,
                seed=34500 + 10 * ((key[0] << 1) | key[1]) + s_idx,
                target_slot=s_idx % 3, lam=5 + 2 * s_idx,
            )
            assert res["output_exact"] and res["aug_bit_exact"] and res["full_pool_restored"]
            assert res["min_u_witness_hits"] == 1 and res["max_u_witness_hits"] == 1
            assert res["total_cancellations_observed"] == 0
            q2_live_trials.append({"y1_y2": list(key), "a1": a1, "a2": a2, **res})

    # 1C-2: GapMAJ_{12, 3} (GF(2^4)) & GHD_{12, 3} (GF(2^5)), odd s = 3 (12/12 live H2 + 4 blocks)
    coords_maj_ghd = (1, 5, 10)
    exp1c2_by_mode: Dict[str, Dict[str, object]] = {}
    for m_idx, (mode_name, field_m, field_label) in enumerate((("GapMAJ", GF2_4, "GF(2^4)"), ("GHD", GF2_5, "GF(2^5)"))):
        tm_m = AdaptiveDenseTwoEpochTM(mode_name, g=3, codebook=codebook, salt_base=30 + 20 * m_idx)
        sub_rows = [
            sum(
                (1 << a2)
                for a2 in range(64)
                if subsample_predicate_eval(
                    mode_name,
                    extract_coords(tm_m.phi1[0][a1], coords_maj_ghd),
                    extract_coords(tm_m.phi2[0][a2], coords_maj_ghd),
                    3,
                ) == 1
            )
            for a1 in range(64)
        ]
        sub_rank = gf2_rank_bits(sub_rows)
        assert sub_rank <= 8

        m_keys = ((0, 1), (1, 1)) if mode_name == "GapMAJ" else ((1, 0), (1, 1))
        m_cases_map = find_promise_cases(tm_m, coords_maj_ghd, m_keys)
        m_cases: List[Dict[str, object]] = []
        for key in m_keys:
            h0, a1_0, a2_0 = m_cases_map[key]
            gt = tm_m.run_direct(h0, a1_0, a2_0, coords=None)
            ma = tm_m.run_direct(h0, a1_0, a2_0, coords=coords_maj_ghd)
            assert gt["h2"] == ma["h2"] and gt["all_in_promise"]
            dag = tm_m.build_subsample_lemma5_dag(h0, a1_0, a2_0, coords_maj_ghd)
            runs_h2 = []
            for s_idx, seed in enumerate((35101 + 100 * m_idx + 10 * key[0] + key[1], 35201 + 100 * m_idx + 10 * key[0] + key[1], 35301 + 100 * m_idx + 10 * key[0] + key[1])):
                res = run_subsample_dirty_pool_trial(field_m, 6, dag, "H2", int(gt["h2"]), seed=seed, target_slot=s_idx % 3, lam=5 + 4 * s_idx)
                assert res["output_exact"] and res["aug_bit_exact"] and res["full_pool_restored"] and res["mid_mutated"]
                assert res["min_u_witness_hits"] == 1 and res["max_u_witness_hits"] == 1
                assert res["max_f_firing_observed"] <= 1 and res["total_cancellations_observed"] == 0
                runs_h2.append(res)
            case_rec = {
                "e0_e1_bits": list(key),
                "inputs": {"h0": h0, "a1_0": a1_0, "a2_0": a2_0},
                "epoch_agree_counts": [int(ep["agree_count"]) for ep in gt["epochs"]],  # type: ignore[union-attr]
                "epoch_hamming_dists": [int(ep["hamming_dist"]) for ep in gt["epochs"]],  # type: ignore[union-attr]
                "expected": {"h2": gt["h2"], "a1_2": gt["a1_2"], "a2_2": gt["a2_2"]},
                "H2_dirty_pool_runs": runs_h2,
            }
            if key == (1, 1):
                ep0_a1_1 = int(gt["epochs"][0]["a1_out"])  # type: ignore[index]
                ep0_a2_1 = int(gt["epochs"][0]["a2_out"])  # type: ignore[index]
                res_a1 = run_subsample_dirty_pool_trial(field_m, 6, dag, "A1_1", ep0_a1_1, seed=35411 + 100 * m_idx, target_slot=1, lam=11)
                res_a2 = run_subsample_dirty_pool_trial(field_m, 6, dag, "A2_1", ep0_a2_1, seed=35412 + 100 * m_idx, target_slot=2, lam=13)
                assert res_a1["output_exact"] and res_a1["full_pool_restored"] and res_a1["total_cancellations_observed"] == 0
                assert res_a2["output_exact"] and res_a2["full_pool_restored"] and res_a2["total_cancellations_observed"] == 0
                case_rec["epoch1_output_block_checks"] = {"A1_1": res_a1, "A2_1": res_a2}
            m_cases.append(case_rec)

        exp1c2_by_mode[mode_name] = {
            "mode": mode_name,
            "field": field_label,
            "b": 12,
            "g": 3,
            "eps": 0.25,
            "subsample_s": 3,
            "witness_width_bits": 3,
            "coords_S_alpha": list(coords_maj_ghd),
            "subsampled_gf2_rank": sub_rank,
            "local_n29_five_axis_telemetry": tm_m.local_telemetry,
            "all_6_h2_plus_2_blocks_exact_and_restored": True,
            "u_witness_count_always_1": True,
            "zero_mod2_cancellations": True,
            "cases": m_cases,
        }

    # 1C-3: Exact GF(2) and GF(3) truth-table ranks for b in {4, 6, 8}
    rank_table_b4_b6_b8: List[Dict[str, object]] = []
    for b_r in (4, 6, 8):
        n_r = 1 << b_r
        g_r = max(2, b_r // 4)
        disj_full = [sum((1 << y) for y in range(n_r) if (x & y) == 0) for x in range(n_r)]
        gapdisj_thresh = [sum((1 << y) for y in range(n_r) if (x & y).bit_count() < g_r) for x in range(n_r)]
        maj_agree = [sum((1 << y) for y in range(n_r) if (b_r - (x ^ y).bit_count()) >= b_r // 2) for x in range(n_r)]
        ghd_gt = [sum((1 << y) for y in range(n_r) if (x ^ y).bit_count() > b_r // 2) for x in range(n_r)]
        bal = [x for x in range(n_r) if x.bit_count() == b_r // 2]
        disj_bal = [sum((1 << j) for j, y in enumerate(bal) if (x & y) == 0) for x in bal]
        maj_bal = [sum((1 << j) for j, y in enumerate(bal) if (b_r - (x ^ y).bit_count()) > b_r // 2) for x in bal]
        ghd_bal = [sum((1 << j) for j, y in enumerate(bal) if (x ^ y).bit_count() > b_r // 2) for x in bal]
        rank_table_b4_b6_b8.append({
            "b": b_r,
            "dim_full_2pb": n_r,
            "dim_balanced_choose_b_b2": len(bal),
            "g_gap": g_r,
            "DISJ_full": {"gf2": gf2_rank_bits(disj_full), "gf3": gf3_rank_from_binary_rows(disj_full)},
            "GapDISJ_lt_g": {"gf2": gf2_rank_bits(gapdisj_thresh), "gf3": gf3_rank_from_binary_rows(gapdisj_thresh)},
            "DISJ_balanced": {"gf2": gf2_rank_bits(disj_bal), "gf3": gf3_rank_from_binary_rows(disj_bal)},
            "MAJ_agree_ge_half": {"gf2": gf2_rank_bits(maj_agree), "gf3": gf3_rank_from_binary_rows(maj_agree)},
            "GHD_ham_gt_half": {"gf2": gf2_rank_bits(ghd_gt), "gf3": gf3_rank_from_binary_rows(ghd_gt)},
            "MAJ_balanced_gt_half": {"gf2": gf2_rank_bits(maj_bal), "gf3": gf3_rank_from_binary_rows(maj_bal)},
            "GHD_balanced_gt_half": {"gf2": gf2_rank_bits(ghd_bal), "gf3": gf3_rank_from_binary_rows(ghd_bal)},
            "subsampled_rank_ub_s3": 8,
            "subsampled_rank_ub_s4": 16,
        })

    return {
        "status": "PASS",
        "gapdisj12_gf2_4": {
            "mode": "GapDISJ",
            "complexity_class": "coRPSPACE (one-sided zero false positives)",
            "field": "GF(2^4)",
            "b": 12,
            "g": 3,
            "subsample_s": 3,
            "witness_width_bits": 3,
            "explicit_seed_alpha": seed_alpha_disj,
            "coords_S_alpha": list(coords_disj),
            "subsampled_gf2_rank": disj_sub_gf2_rank,
            "one_sided_soundness_audit": {
                "disjoint_pairs_tested": len(disj_pairs_e0),
                "all_3subsets_tested": len(all_3subsets),
                "all_4subsets_tested": len(all_4subsets),
                "total_exhaustive_subset_pair_checks": (len(all_3subsets) + len(all_4subsets)) * len(disj_pairs_e0),
                "false_positives_all_subsets": fp_all_subsets,
                "random_tuples_with_replacement_tested": 2000,
                "false_positives_random_tuples": fp_random_tuples,
                "exact_zero_false_positive_rate": True,
            },
            "local_n29_five_axis_telemetry": tm_disj.local_telemetry,
            "all_9_h2_plus_2_blocks_exact_and_restored": True,
            "u_witness_count_always_1": True,
            "zero_mod2_cancellations": True,
            "cases": exp1c1_cases,
            "q2_intra_epoch_adaptive_gapdisj": {
                "coords_S_q2": list(coords_q2),
                "num_factored_terms": len(q2_terms_grp),
                "exhaustive_4096_exact": q2_exact_4096,
                "exhaustive_4096_strictly_unique_count_eq_1": q2_unique_4096,
                "live_12_of_12_exact_and_restored": True,
                "live_trials": q2_live_trials,
            },
        },
        "gapmaj12_gf2_4_and_ghd12_gf2_5": exp1c2_by_mode,
        "exact_gf2_gf3_rank_table_b4_b6_b8": rank_table_b4_b6_b8,
    }


# ============================================================================
# 4. Exp 2A: Pure-Nat Binomial-Square Chernoff Audit, Adaptive First-Divergence
#    Coupling (T in {32..256}, 500 seeds) & GF(2^7) k-Wise Seed Compression
# ============================================================================

def verify_pure_nat_binomial_square_chernoff_and_bernoulli() -> Dict[str, object]:
    """
    Refinement 3 exhaustive exact-integer (pure-Nat) verification:
      1. Pure-Nat Bernoulli doubling: (A + d)^r >= A^r + r*d*A^(r-1) >= 2*A^r
         whenever r > 0 and r * d >= A, and 2^L * A^(r*L) <= (A + d)^(r*L).
      2. Pure-Nat Binomial-Square Chernoff (ZERO reals, ZERO exp):
         For b_1 + b_0 = b, b_1 - b_0 = 2*g (0 < g, 2*g <= b):
           - 4 * b_1 * b_0 == b^2 - 4 * g^2
           - b_1^k * b_0^(2m - k) <= (b_1 * b_0)^m for all 0 <= k <= m
           - sum_{k=0}^m comb(2m, k) <= 4^m
           - sum_{k=0}^m comb(2m + 1, k) == 4^m (exact odd tie-free symmetry)
           - Even s = 2m: BadCount(2m) <= (b^2 - 4 * g^2)^m
           - Odd s = 2m + 1: BadCount(2m + 1) <= b_0 * (b^2 - 4 * g^2)^m <= b * (b^2 - 4 * g^2)^m
      3. End-to-end pure-Nat amplification 3 * T * BadCount <= b^s for both
         GapDISJ (s = ceil(b/g) * ceil(log2(3*T))) and
         GapMAJ/GHD (s = 2 * ceil(b^2/(4*g^2)) * ceil(log2(3*T)) + 1).
    """
    bernoulli_checks = 0
    for A in (1, 2, 3, 5, 7, 12, 16, 48, 63):
        for d in (1, 2, 3, 4, 8, 16):
            r = (A + d - 1) // d
            assert r > 0 and r * d >= A
            lhs = (A + d) ** r
            mid = (A ** r) + r * d * (A ** (r - 1))
            rhs = 2 * (A ** r)
            assert lhs >= mid >= rhs
            for L in (1, 2, 4, 8):
                assert (1 << L) * (A ** (r * L)) <= ((A + d) ** (r * L))
                bernoulli_checks += 1

    # Exhaustive Binomial-Square Chernoff across all even b in 2..24, 1 <= g <= b//2, m in 1..8
    chernoff_triples_checked = 0
    tight_odd_symmetry_checked = 0
    for m in range(1, 9):
        sum_even = sum(math.comb(2 * m, k) for k in range(m + 1))
        sum_odd = sum(math.comb(2 * m + 1, k) for k in range(m + 1))
        four_m = 4 ** m
        assert sum_even <= four_m
        assert sum_odd == four_m
        tight_odd_symmetry_checked += 1

    for b in range(2, 26, 2):
        half = b // 2
        for g in range(1, half + 1):
            b1 = half + g
            b0 = half - g
            assert b1 + b0 == b and b1 - b0 == 2 * g
            sq_gap = b * b - 4 * g * g
            assert 4 * b1 * b0 == sq_gap
            for m in range(1, 9):
                prod_m = (b1 * b0) ** m
                bad_even = 0
                bad_odd = 0
                for k in range(m + 1):
                    term_even = (b1 ** k) * (b0 ** (2 * m - k))
                    assert term_even <= prod_m
                    bad_even += math.comb(2 * m, k) * term_even
                    bad_odd += math.comb(2 * m + 1, k) * (b1 ** k) * (b0 ** (2 * m + 1 - k))
                bound_even = sq_gap ** m
                bound_odd_tight = b0 * bound_even
                bound_odd_loose = b * bound_even
                assert bad_even <= bound_even <= (b ** (2 * m))
                assert bad_odd <= bound_odd_tight <= bound_odd_loose <= (b ** (2 * m + 1))
                chernoff_triples_checked += 1

    # End-to-end pure-Nat amplification 3 * T * BadCount <= b^s (GapDISJ and GapMAJ/GHD)
    amplification_rows: List[Dict[str, object]] = []
    for b, g in ((16, 4), (32, 8), (64, 16), (128, 32)):
        for T in (16, 64, 256, 1024):
            L = (3 * T - 1).bit_length()
            assert (1 << L) >= 3 * T
            # GapDISJ: A = b - g, d = g, r = ceil(b / g), s = r * L
            r_disj = (b + g - 1) // g
            s_disj = r_disj * L
            assert 3 * T * ((b - g) ** s_disj) <= (b ** s_disj)
            # GapMAJ / GHD: A = b^2 - 4g^2, d = 4g^2, r = ceil(b^2 / (4g^2)), m = r * L, s = 2m + 1
            sq_gap = b * b - 4 * g * g
            d_maj = 4 * g * g
            r_maj = (b * b + d_maj - 1) // d_maj
            m_maj = r_maj * L
            s_maj = 2 * m_maj + 1
            assert 3 * T * b * (sq_gap ** m_maj) <= (b ** s_maj)
            if b == 128 and g == 32:
                amplification_rows.append({
                    "b": b, "g": g, "T": T, "L": L,
                    "gapdisj_r": r_disj, "gapdisj_s": s_disj, "gapdisj_3T_bad_le_b_pow_s": True,
                    "gapmaj_r": r_maj, "gapmaj_s_odd": s_maj, "gapmaj_3T_bad_le_b_pow_s": True,
                })

    return {
        "status": "PASS",
        "nat_bernoulli_doubling_checks": bernoulli_checks,
        "odd_binomial_symmetry_m1_to_m8_exact": tight_odd_symmetry_checked,
        "binomial_square_chernoff_triples_verified": chernoff_triples_checked,
        "even_b_range": "2..24",
        "m_range": "1..8",
        "all_even_and_odd_bounds_exact_pure_nat": True,
        "b128_g32_amplification_certificates": amplification_rows,
    }


class DenseAdaptivePool128:
    """Fast deterministic pool of dense balanced b-bit blocks (|w| = b/2) with boundary partners."""

    def __init__(self, b: int = 128, pool_size: int = 1024, seed: int = 19200) -> None:
        assert (b & (b - 1)) == 0
        self.b = b
        self.b_mask = b - 1
        self.half = b // 2
        self.mask = (1 << b) - 1
        self.pool_size = pool_size
        self.pool_mask = pool_size - 1
        rng = random.Random(seed)
        self.words: List[int] = []
        self.partners_by_ov: Dict[int, List[int]] = {}
        self.and_by_ov: Dict[int, List[int]] = {}
        self.xor_by_ov: Dict[int, List[int]] = {}
        idx_list = list(range(b))
        for _ in range(pool_size):
            rng.shuffle(idx_list)
            w = 0
            for pos in idx_list[: self.half]:
                w |= (1 << pos)
            self.words.append(w)
        self._rng_seed = seed

    def get_partners(self, overlap_and: int) -> List[int]:
        if overlap_and in self.partners_by_ov:
            return self.partners_by_ov[overlap_and]
        if overlap_and == 0:
            res = [self.mask ^ w for w in self.words]
            self.partners_by_ov[0] = res
            self.and_by_ov[0] = [0] * self.pool_size
            self.xor_by_ov[0] = [self.mask] * self.pool_size
            return res
        rng = random.Random(self._rng_seed + 1009 * overlap_and + 7)
        need_from_zeros = self.half - overlap_and
        res = []
        and_l = []
        xor_l = []
        for w in self.words:
            ones = [i for i in range(self.b) if (w >> i) & 1]
            zeros = [i for i in range(self.b) if not ((w >> i) & 1)]
            picked_1 = rng.sample(ones, overlap_and)
            picked_0 = rng.sample(zeros, need_from_zeros)
            y = 0
            for p in picked_1:
                y |= (1 << p)
            for p in picked_0:
                y |= (1 << p)
            res.append(y)
            and_l.append(w & y)
            xor_l.append(w ^ y)
        self.partners_by_ov[overlap_and] = res
        self.and_by_ov[overlap_and] = and_l
        self.xor_by_ov[overlap_and] = xor_l
        return res

    def get_mode_ops(self, mode: str, g: int) -> Tuple[List[int], List[int], List[int], List[int]]:
        if mode == "GapDISJ":
            p_hi = self.get_partners(0)
            p_lo = self.get_partners(g)
            return p_hi, p_lo, self.and_by_ov[0], self.and_by_ov[g]
        assert g % 2 == 0
        if mode == "GapMAJ":
            ov_hi = (self.b // 4) + (g // 2)
            ov_lo = (self.b // 4) - (g // 2)
        elif mode == "GHD":
            ov_hi = (self.b // 4) - (g // 2)
            ov_lo = (self.b // 4) + (g // 2)
        else:
            raise ValueError(f"Unknown mode: {mode}")
        p_hi = self.get_partners(ov_hi)
        p_lo = self.get_partners(ov_lo)
        return p_hi, p_lo, self.xor_by_ov[ov_hi], self.xor_by_ov[ov_lo]


def compile_multiset_coords(coords: Sequence[int]) -> Tuple[int, List[int]]:
    union_mask = 0
    pl0 = pl1 = pl2 = pl3 = 0
    for c in coords:
        bit = 1 << c
        union_mask |= bit
        c1 = pl0 & bit
        pl0 ^= bit
        if c1:
            c2 = pl1 & bit
            pl1 ^= bit
            if c2:
                c3 = pl2 & bit
                pl2 ^= bit
                if c3:
                    pl3 ^= bit
    return union_mask, [pl0, pl1, pl2, pl3]


def sample_compiled_iid(rng: random.Random, log2_b: int, s: int, need_planes: bool) -> Tuple[int, List[int]]:
    grb = rng.getrandbits
    union_mask = 0
    if not need_planes:
        for _ in range(s):
            union_mask |= (1 << grb(log2_b))
        return union_mask, [0, 0, 0, 0]
    pl0 = pl1 = pl2 = pl3 = 0
    for _ in range(s):
        bit = 1 << grb(log2_b)
        union_mask |= bit
        c1 = pl0 & bit
        pl0 ^= bit
        if c1:
            c2 = pl1 & bit
            pl1 ^= bit
            if c2:
                c3 = pl2 & bit
                pl2 ^= bit
                if c3:
                    pl3 ^= bit
    return union_mask, [pl0, pl1, pl2, pl3]


def eval_compiled_subsample(
    mode: str, x: int, y: int, s: int, union_mask: int, planes: Sequence[int]
) -> int:
    if mode == "GapDISJ":
        return 1 if ((x & y) & union_mask) == 0 else 0
    diff = x ^ y
    ham_s = 0
    for k, pm in enumerate(planes):
        if pm:
            ham_s += ((diff & pm).bit_count() << k)
    if mode == "GHD":
        return 1 if (2 * ham_s > s) else 0
    if mode == "GapMAJ":
        return 1 if (2 * (s - ham_s) > s) else 0
    raise ValueError(f"Unknown mode: {mode}")


def simulate_adaptive_multiepoch_tm(
    pool: DenseAdaptivePool128,
    mode: str,
    T: int,
    g: int,
    seed_inst: int,
    coords: Optional[Sequence[int]] = None,
    all_disjoint_only: bool = False,
) -> Dict[str, object]:
    b = pool.b
    mask = pool.mask
    words = pool.words
    pmask = pool.pool_mask
    if mode == "GapDISJ":
        p_hi = pool.get_partners(0)
        p_lo = pool.get_partners(g)
    elif mode == "GapMAJ":
        assert g % 2 == 0
        p_hi = pool.get_partners((b // 4) + (g // 2))
        p_lo = pool.get_partners((b // 4) - (g // 2))
    elif mode == "GHD":
        assert g % 2 == 0
        p_hi = pool.get_partners((b // 4) - (g // 2))
        p_lo = pool.get_partners((b // 4) + (g // 2))
    else:
        raise ValueError(f"Unknown mode: {mode}")

    compiled = compile_multiset_coords(coords) if coords is not None else None
    s_len = len(coords) if coords is not None else 0

    h = (seed_inst * 0x9E3779B97F4A7C15 + 0x517CC1B727220A95) & 0xFFFFFFFFFFFFFFFF
    states: List[int] = [0] * T
    s_bits: List[int] = [0] * T
    queries: List[Tuple[int, int]] = [(0, 0)] * T

    for t in range(T):
        states[t] = h
        idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
        rot = (h >> 17) % b
        want = 1 if all_disjoint_only else (((h >> 7) ^ t) & 1)
        w0 = words[idx]
        y0 = p_hi[idx] if want == 1 else p_lo[idx]
        if rot:
            x_t = ((w0 << rot) | (w0 >> (b - rot))) & mask
            y_t = ((y0 << rot) | (y0 >> (b - rot))) & mask
        else:
            x_t, y_t = w0, y0
        queries[t] = (x_t, y_t)

        if compiled is None:
            s_t = want
        else:
            s_t = eval_compiled_subsample(mode, x_t, y_t, s_len, compiled[0], compiled[1])
        s_bits[t] = s_t
        z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        h = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF

    return {"states": states, "s_bits": s_bits, "queries": queries, "final_digest": h}


def kwise_coords_gf2_7(F7: GF2m, coeffs: Sequence[int], s: int) -> Tuple[int, ...]:
    mul_tbl = F7.mul_tbl
    out: List[int] = []
    for t in range(s):
        acc = 0
        for c in reversed(coeffs):
            acc = mul_tbl[acc][t] ^ c
        out.append(acc)
    return tuple(out)


def simulate_adaptive_shadow_fast(
    pool: DenseAdaptivePool128,
    mode: str,
    T: int,
    op_hi: Sequence[int],
    op_lo: Sequence[int],
    seed_inst: int,
    s_len: int,
    union_mask: int,
    planes: Sequence[int],
    gt_sbits: Sequence[int],
    all_disjoint_only: bool = False,
    gt_op_r: Optional[Sequence[int]] = None,
    gt_states: Optional[Sequence[int]] = None,
    gt_final: int = 0,
) -> Tuple[int, int, int, int]:
    b = pool.b
    b_mask = pool.b_mask
    mask = pool.mask
    pmask = pool.pool_mask
    is_disj = (mode == "GapDISJ")
    is_ghd = (mode == "GHD")
    pl0, pl1, pl2, pl3 = planes[0], planes[1], planes[2], planes[3]
    half_s = s_len >> 1
    has_pl23 = (pl2 != 0 or pl3 != 0)
    m64 = 0xFFFFFFFFFFFFFFFF

    if gt_op_r is not None and gt_states is not None:
        first_div_t = -1
        first_div_state = 0
        first_div_bit = 0
        if is_disj:
            for t in range(T):
                op_r = gt_op_r[t]
                s_t = 1 if (op_r == 0 or (op_r & union_mask) == 0) else 0
                if s_t != gt_sbits[t]:
                    first_div_t = t
                    first_div_state = gt_states[t]
                    first_div_bit = s_t
                    break
        elif is_ghd:
            for t in range(T):
                op_r = gt_op_r[t]
                ham_s = (op_r & pl0).bit_count()
                if pl1:
                    ham_s += ((op_r & pl1).bit_count() << 1)
                if has_pl23:
                    if pl2:
                        ham_s += ((op_r & pl2).bit_count() << 2)
                    if pl3:
                        ham_s += ((op_r & pl3).bit_count() << 3)
                s_t = 1 if ham_s > half_s else 0
                if s_t != gt_sbits[t]:
                    first_div_t = t
                    first_div_state = gt_states[t]
                    first_div_bit = s_t
                    break
        else:
            for t in range(T):
                op_r = gt_op_r[t]
                ham_s = (op_r & pl0).bit_count()
                if pl1:
                    ham_s += ((op_r & pl1).bit_count() << 1)
                if has_pl23:
                    if pl2:
                        ham_s += ((op_r & pl2).bit_count() << 2)
                    if pl3:
                        ham_s += ((op_r & pl3).bit_count() << 3)
                s_t = 1 if (s_len - ham_s) > half_s else 0
                if s_t != gt_sbits[t]:
                    first_div_t = t
                    first_div_state = gt_states[t]
                    first_div_bit = s_t
                    break

        if first_div_t == -1:
            return -1, 0, 0, gt_final

        h = first_div_state
        z = ((h ^ ((first_div_bit + 1) * 0xBF58476D1CE4E5B9) ^ (first_div_t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
        h = z ^ (z >> 31)
        if is_disj:
            for t in range(first_div_t + 1, T):
                idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
                op0 = op_hi[idx] if (all_disjoint_only or (((h >> 7) ^ t) & 1)) else op_lo[idx]
                if op0 == 0:
                    s_t = 1
                else:
                    rot = (h >> 17) & b_mask
                    op_r = ((op0 << rot) | (op0 >> (b - rot))) & mask if rot else op0
                    s_t = 1 if (op_r & union_mask) == 0 else 0
                z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
                h = z ^ (z >> 31)
        elif is_ghd:
            for t in range(first_div_t + 1, T):
                idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
                rot = (h >> 17) & b_mask
                op0 = op_hi[idx] if (((h >> 7) ^ t) & 1) else op_lo[idx]
                op_r = ((op0 << rot) | (op0 >> (b - rot))) & mask if rot else op0
                ham_s = (op_r & pl0).bit_count()
                if pl1:
                    ham_s += ((op_r & pl1).bit_count() << 1)
                if has_pl23:
                    if pl2:
                        ham_s += ((op_r & pl2).bit_count() << 2)
                    if pl3:
                        ham_s += ((op_r & pl3).bit_count() << 3)
                s_t = 1 if ham_s > half_s else 0
                z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
                h = z ^ (z >> 31)
        else:
            for t in range(first_div_t + 1, T):
                idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
                rot = (h >> 17) & b_mask
                op0 = op_hi[idx] if (((h >> 7) ^ t) & 1) else op_lo[idx]
                op_r = ((op0 << rot) | (op0 >> (b - rot))) & mask if rot else op0
                ham_s = (op_r & pl0).bit_count()
                if pl1:
                    ham_s += ((op_r & pl1).bit_count() << 1)
                if has_pl23:
                    if pl2:
                        ham_s += ((op_r & pl2).bit_count() << 2)
                    if pl3:
                        ham_s += ((op_r & pl3).bit_count() << 3)
                s_t = 1 if (s_len - ham_s) > half_s else 0
                z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
                h = z ^ (z >> 31)
        return first_div_t, first_div_state, first_div_bit, h

    h = (seed_inst * 0x9E3779B97F4A7C15 + 0x517CC1B727220A95) & m64
    first_div_t = -1
    first_div_state = 0
    first_div_bit = 0

    if is_disj:
        if all_disjoint_only:
            for t in range(T):
                idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
                op0 = op_hi[idx]
                if op0 == 0:
                    s_t = 1
                else:
                    rot = (h >> 17) & b_mask
                    op_r = ((op0 << rot) | (op0 >> (b - rot))) & mask if rot else op0
                    s_t = 1 if (op_r & union_mask) == 0 else 0
                if first_div_t == -1 and s_t != gt_sbits[t]:
                    first_div_t = t
                    first_div_state = h
                    first_div_bit = s_t
                z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
                h = z ^ (z >> 31)
        else:
            for t in range(T):
                idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
                op0 = op_hi[idx] if (((h >> 7) ^ t) & 1) else op_lo[idx]
                if op0 == 0:
                    s_t = 1
                else:
                    rot = (h >> 17) & b_mask
                    op_r = ((op0 << rot) | (op0 >> (b - rot))) & mask if rot else op0
                    s_t = 1 if (op_r & union_mask) == 0 else 0
                if first_div_t == -1 and s_t != gt_sbits[t]:
                    first_div_t = t
                    first_div_state = h
                    first_div_bit = s_t
                z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
                h = z ^ (z >> 31)
    elif is_ghd:
        for t in range(T):
            idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
            rot = (h >> 17) & b_mask
            op0 = op_hi[idx] if (((h >> 7) ^ t) & 1) else op_lo[idx]
            op_r = ((op0 << rot) | (op0 >> (b - rot))) & mask if rot else op0
            ham_s = (op_r & pl0).bit_count()
            if pl1:
                ham_s += ((op_r & pl1).bit_count() << 1)
            if has_pl23:
                if pl2:
                    ham_s += ((op_r & pl2).bit_count() << 2)
                if pl3:
                    ham_s += ((op_r & pl3).bit_count() << 3)
            s_t = 1 if ham_s > half_s else 0
            if first_div_t == -1 and s_t != gt_sbits[t]:
                first_div_t = t
                first_div_state = h
                first_div_bit = s_t
            z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
            h = z ^ (z >> 31)
    else:
        for t in range(T):
            idx = (h ^ (t * 0x2545F4914F6CDD1D)) & pmask
            rot = (h >> 17) & b_mask
            op0 = op_hi[idx] if (((h >> 7) ^ t) & 1) else op_lo[idx]
            op_r = ((op0 << rot) | (op0 >> (b - rot))) & mask if rot else op0
            ham_s = (op_r & pl0).bit_count()
            if pl1:
                ham_s += ((op_r & pl1).bit_count() << 1)
            if has_pl23:
                if pl2:
                    ham_s += ((op_r & pl2).bit_count() << 2)
                if pl3:
                    ham_s += ((op_r & pl3).bit_count() << 3)
            s_t = 1 if (s_len - ham_s) > half_s else 0
            if first_div_t == -1 and s_t != gt_sbits[t]:
                first_div_t = t
                first_div_state = h
                first_div_bit = s_t
            z = ((h ^ ((s_t + 1) * 0xBF58476D1CE4E5B9) ^ (t * 0x94D049BB133111EB)) * 0x9E3779B97F4A7C15) & m64
            h = z ^ (z >> 31)

    return first_div_t, first_div_state, first_div_bit, h


def run_exp2a_chernoff_coupling_and_kwise(pool128: DenseAdaptivePool128) -> Dict[str, object]:
    """
    Exp 2A: Pure-Nat Binomial-Square Chernoff & Bernoulli exhaustive audit +
    Adaptive multi-epoch GapDISJ / GapMAJ / GHD audit (T in {32,64,128,256},
    b = 128, g = 32, 500 seeds: 0/10,000 all-disjoint FP, 0 first-divergence
    coupling violations) + GF(2^7) k-wise seed compression (28-84 bits).
    """
    pure_nat_audit = verify_pure_nat_binomial_square_chernoff_and_bernoulli()

    b = 128
    g = 32
    rng_v = random.Random(19201)
    for _ in range(30):
        c_test = [rng_v.randrange(b) for _ in range(35)]
        um, pl = compile_multiset_coords(c_test)
        x_v = pool128.words[rng_v.randrange(pool128.pool_size)]
        y_v = pool128.get_partners(32)[rng_v.randrange(pool128.pool_size)]
        naive_disj = 1 if all(((x_v & y_v) >> idx) & 1 == 0 for idx in c_test) else 0
        naive_ham = sum(((x_v ^ y_v) >> idx) & 1 for idx in c_test)
        assert eval_compiled_subsample("GapDISJ", x_v, y_v, 35, um, pl) == naive_disj
        assert eval_compiled_subsample("GHD", x_v, y_v, 35, um, pl) == (1 if 2 * naive_ham > 35 else 0)
        assert eval_compiled_subsample("GapMAJ", x_v, y_v, 35, um, pl) == (1 if 2 * (35 - naive_ham) > 35 else 0)
    for m_chk in ("GapDISJ", "GapMAJ", "GHD"):
        gt_c = simulate_adaptive_multiepoch_tm(pool128, m_chk, 32, g, 19205, coords=None)
        gt_c_queries: List[Tuple[int, int]] = gt_c["queries"]  # type: ignore[assignment]
        gt_c_op_r = [(qx & qy) if m_chk == "GapDISJ" else (qx ^ qy) for qx, qy in gt_c_queries]
        gt_c_states: List[int] = gt_c["states"]  # type: ignore[assignment]
        gt_c_final = int(gt_c["final_digest"])
        _, _, op_hi_c, op_lo_c = pool128.get_mode_ops(m_chk, g)
        for s_chk_len in (7, 15, 31, 47):
            c_chk = [rng_v.randrange(b) for _ in range(s_chk_len)]
            um_c, pl_c = compile_multiset_coords(c_chk)
            ref_c = simulate_adaptive_multiepoch_tm(pool128, m_chk, 32, g, 19205, coords=c_chk)
            fd_live = simulate_adaptive_shadow_fast(
                pool128, m_chk, 32, op_hi_c, op_lo_c, 19205, s_chk_len, um_c, pl_c, gt_c["s_bits"]  # type: ignore[arg-type]
            )
            fd_cpl = simulate_adaptive_shadow_fast(
                pool128, m_chk, 32, op_hi_c, op_lo_c, 19205, s_chk_len, um_c, pl_c, gt_c["s_bits"],  # type: ignore[arg-type]
                gt_op_r=gt_c_op_r, gt_states=gt_c_states, gt_final=gt_c_final,
            )
            assert fd_live == fd_cpl
            assert fd_cpl[3] == ref_c["final_digest"]
            ref_div = next((i for i in range(32) if ref_c["s_bits"][i] != gt_c["s_bits"][i]), -1)  # type: ignore[index]
            assert fd_cpl[0] == ref_div
            if ref_div >= 0:
                assert fd_cpl[1] == ref_c["states"][ref_div]  # type: ignore[index]

    T_grid = (32, 64, 128, 256)
    s_grid_by_mode = {
        "GapDISJ": (8, 16, 24, 32, 40),
        "GapMAJ": (15, 31, 47, 63, 79),
        "GHD": (15, 31, 47, 63, 79),
    }
    num_trials = 500
    audit_by_mode: Dict[str, List[Dict[str, object]]] = {"GapDISJ": [], "GapMAJ": [], "GHD": []}
    total_diverging_runs = 0
    total_coupling_violations = 0
    all_bounds_respected = True

    for mode in ("GapDISJ", "GapMAJ", "GHD"):
        s_grid = s_grid_by_mode[mode]
        _, _, op_hi, op_lo = pool128.get_mode_ops(mode, g)
        need_pl = (mode != "GapDISJ")
        for T in T_grid:
            seed_inst = 19300 + (0 if mode == "GapDISJ" else (1000 if mode == "GapMAJ" else 2000)) + T
            gt = simulate_adaptive_multiepoch_tm(pool128, mode, T, g, seed_inst, coords=None)
            gt_states: List[int] = gt["states"]  # type: ignore[assignment]
            gt_sbits: List[int] = gt["s_bits"]  # type: ignore[assignment]
            gt_queries: List[Tuple[int, int]] = gt["queries"]  # type: ignore[assignment]
            gt_op_r = [(qx & qy) if mode == "GapDISJ" else (qx ^ qy) for qx, qy in gt_queries]
            gt_final = int(gt["final_digest"])
            t_rows: List[Dict[str, object]] = []

            for s in s_grid:
                rng = random.Random(195000 + (0 if mode == "GapDISJ" else (10000 if mode == "GapMAJ" else 20000)) + 100 * T + s)
                trace_errs = 0
                final_errs = 0
                fp_on_disjoint = 0
                fn_on_overlap = 0
                coupling_viol_here = 0

                for _ in range(num_trials):
                    um_c, pl_c = sample_compiled_iid(rng, 7, s, need_pl)
                    t_star, fd_state, fd_bit, fd_final = simulate_adaptive_shadow_fast(
                        pool128, mode, T, op_hi, op_lo, seed_inst, s, um_c, pl_c, gt_sbits,
                        gt_op_r=gt_op_r, gt_states=gt_states, gt_final=gt_final,
                    )
                    if t_star >= 0:
                        trace_errs += 1
                        total_diverging_runs += 1
                        ok_state = (fd_state == gt_states[t_star])
                        qx, qy = gt_queries[t_star]
                        oracle_on_true_q = eval_compiled_subsample(mode, qx, qy, s, um_c, pl_c)
                        ok_oracle = (oracle_on_true_q == fd_bit and oracle_on_true_q != gt_sbits[t_star])
                        if not (ok_state and ok_oracle):
                            coupling_viol_here += 1
                            total_coupling_violations += 1
                        if mode == "GapDISJ":
                            if gt_sbits[t_star] == 1:
                                fp_on_disjoint += 1
                            else:
                                fn_on_overlap += 1
                    if fd_final != gt_final:
                        final_errs += 1

                emp_err = trace_errs / float(num_trials)
                if mode == "GapDISJ":
                    assert fp_on_disjoint == 0
                    ub_exact = T * ((1.0 - g / float(b)) ** s)
                    ub_exp = T * math.exp(-s * g / float(b))
                    ub_cap = min(1.0, ub_exact)
                else:
                    ub_exp = 2.0 * T * math.exp(-2.0 * s * ((g / float(b)) ** 2))
                    ub_exact = ub_exp
                    ub_cap = min(1.0, ub_exp)

                sigma_margin = 3.5 * math.sqrt(ub_cap * max(0.0, 1.0 - ub_cap) / num_trials)
                if emp_err > ub_cap + sigma_margin + 1e-9:
                    all_bounds_respected = False

                row: Dict[str, object] = {
                    "s": s, "trials": num_trials,
                    "trace_errors": trace_errs, "final_output_errors": final_errs,
                    "empirical_trace_err_rate": round(emp_err, 6),
                    "empirical_final_err_rate": round(final_errs / float(num_trials), 6),
                    "theory_ub_raw": round(ub_exact, 6),
                    "theory_exp_ub_raw": round(ub_exp, 6),
                    "theory_ub_capped": round(ub_cap, 6),
                    "first_divergence_coupling_violations": coupling_viol_here,
                }
                if mode == "GapDISJ":
                    row["false_positives_at_first_div"] = fp_on_disjoint
                    row["false_negatives_at_first_div"] = fn_on_overlap
                t_rows.append(row)

            audit_by_mode[mode].append({"T": T, "b": b, "g": g, "by_s": t_rows})

    assert total_coupling_violations == 0 and total_diverging_runs > 0

    # Dedicated ALL-DISJOINT coRPSPACE audit: 4 T x 5 s x 500 seeds = 10,000 runs -> 0/10,000 FP!
    all_disjoint_runs = 0
    all_disjoint_fps = 0
    _, _, op_hi_d, op_lo_d = pool128.get_mode_ops("GapDISJ", g)
    for T in T_grid:
        seed_inst = 19700 + T
        gt_d = simulate_adaptive_multiepoch_tm(pool128, "GapDISJ", T, g, seed_inst, coords=None, all_disjoint_only=True)
        gt_d_sbits: List[int] = gt_d["s_bits"]  # type: ignore[assignment]
        gt_d_states: List[int] = gt_d["states"]  # type: ignore[assignment]
        gt_d_queries: List[Tuple[int, int]] = gt_d["queries"]  # type: ignore[assignment]
        gt_d_op_r = [qx & qy for qx, qy in gt_d_queries]
        gt_d_final = int(gt_d["final_digest"])
        for s in s_grid_by_mode["GapDISJ"]:
            rng_d = random.Random(198000 + 100 * T + s)
            for _ in range(num_trials):
                um_d, pl_d = sample_compiled_iid(rng_d, 7, s, False)
                t_st, _, _, fin_d = simulate_adaptive_shadow_fast(
                    pool128, "GapDISJ", T, op_hi_d, op_lo_d, seed_inst, s, um_d, pl_d, gt_d_sbits,
                    all_disjoint_only=True, gt_op_r=gt_d_op_r, gt_states=gt_d_states, gt_final=gt_d_final,
                )
                all_disjoint_runs += 1
                if t_st >= 0 or fin_d != gt_d_final:
                    all_disjoint_fps += 1
    assert all_disjoint_runs == 10000 and all_disjoint_fps == 0

    # Explicit GF(2^7) k-wise independent seed compression audit (k in {2, 4, 8, 12} -> 28-84 bits for k=4..12)
    kwise_audit_rows: List[Dict[str, object]] = []
    for mode, s_test in (("GapDISJ", 32), ("GHD", 63), ("GapMAJ", 63)):
        T_kw = 128
        seed_inst = 19300 + (0 if mode == "GapDISJ" else (1000 if mode == "GapMAJ" else 2000)) + T_kw
        gt_kw = simulate_adaptive_multiepoch_tm(pool128, mode, T_kw, g, seed_inst, coords=None)
        gt_kw_sbits: List[int] = gt_kw["s_bits"]  # type: ignore[assignment]
        gt_kw_states: List[int] = gt_kw["states"]  # type: ignore[assignment]
        gt_kw_queries: List[Tuple[int, int]] = gt_kw["queries"]  # type: ignore[assignment]
        gt_kw_op_r = [(qx & qy) if mode == "GapDISJ" else (qx ^ qy) for qx, qy in gt_kw_queries]
        gt_kw_final = int(gt_kw["final_digest"])
        _, _, op_hi_kw, op_lo_kw = pool128.get_mode_ops(mode, g)
        full_seed_bits = s_test * 7
        rng_full = random.Random(199001 + s_test + len(mode))
        full_errs = 0
        need_pl_kw = (mode != "GapDISJ")
        for _ in range(num_trials):
            um_f, pl_f = sample_compiled_iid(rng_full, 7, s_test, need_pl_kw)
            t_f, _, _, _ = simulate_adaptive_shadow_fast(
                pool128, mode, T_kw, op_hi_kw, op_lo_kw, seed_inst, s_test, um_f, pl_f, gt_kw_sbits,
                gt_op_r=gt_kw_op_r, gt_states=gt_kw_states, gt_final=gt_kw_final,
            )
            if t_f >= 0:
                full_errs += 1
        by_k: List[Dict[str, object]] = []
        for k_ind in (2, 4, 8, 12):
            rng_k = random.Random(199100 + 17 * k_ind + s_test + len(mode))
            k_errs = 0
            k_viol = 0
            for _ in range(num_trials):
                coeffs = [rng_k.randrange(128) for _ in range(k_ind)]
                coords_k = kwise_coords_gf2_7(GF2_7, coeffs, s_test)
                um_k, pl_k = compile_multiset_coords(coords_k)
                t_k, st_k, _, _ = simulate_adaptive_shadow_fast(
                    pool128, mode, T_kw, op_hi_kw, op_lo_kw, seed_inst, s_test, um_k, pl_k, gt_kw_sbits,
                    gt_op_r=gt_kw_op_r, gt_states=gt_kw_states, gt_final=gt_kw_final,
                )
                if t_k >= 0:
                    k_errs += 1
                    if st_k != gt_kw_states[t_k]:
                        k_viol += 1
            assert k_viol == 0
            by_k.append({
                "k_wise": k_ind,
                "compressed_seed_bits": k_ind * 7,
                "compression_ratio_vs_full": round(full_seed_bits / float(k_ind * 7), 2),
                "empirical_trace_err_rate": round(k_errs / float(num_trials), 6),
                "coupling_violations": k_viol,
            })
        kwise_audit_rows.append({
            "mode": mode, "T": T_kw, "b": b, "s": s_test,
            "full_iid_seed_bits": full_seed_bits,
            "full_iid_err_rate": round(full_errs / float(num_trials), 6),
            "by_k_wise_gf2_7_poly": by_k,
        })

    return {
        "status": "PASS",
        "pure_nat_binomial_square_chernoff_and_bernoulli": pure_nat_audit,
        "adaptive_multiepoch_audit": {
            "b": b, "g": g, "T_grid": list(T_grid), "trials_per_T_s": num_trials,
            "all_theory_bounds_respected": all_bounds_respected,
            "total_diverging_adaptive_runs_checked": total_diverging_runs,
            "total_first_divergence_coupling_violations": total_coupling_violations,
            "corpspace_all_disjoint_audit": {
                "total_all_disjoint_adaptive_runs": all_disjoint_runs,
                "false_positives": all_disjoint_fps,
                "exact_fp_rate": 0.0,
            },
            "by_mode": audit_by_mode,
        },
        "kwise_seed_compression_audit": {
            "field": "GF(2^7)",
            "seed_bit_range_k4_to_k12": "28-84 bits = O(log^2 T)",
            "rows": kwise_audit_rows,
        },
    }


# ============================================================================
# 5. Exp 2B: 5/5 Sharp Negative Controls (NC1..NC5)
# ============================================================================

def dirty_bits_gf2(d_word: int) -> int:
    m = math.ceil(math.log2(3 * d_word + 2))
    return 3 * (d_word + 1) * m


def dirty_bits_gf3(d_word: int) -> int:
    m = math.ceil(math.log(3 * d_word + 2) / math.log(3.0))
    return 3 * (d_word + 1) * math.ceil(m * math.log2(3.0))


def optimize_t40_unconstrained(
    wv_fn: Callable[[int], int], dirty_fn: Callable[[int], int]
) -> Dict[str, object]:
    T40 = 1 << 40
    best: Optional[Dict[str, object]] = None
    lo, hi = 64, 200_000_000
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
            dirty_bits = dirty_fn(d_word)
            total_clean = d_word + stack_bits
            cand = {
                "b": b, "w_v_bits": w_v, "E_eff": E_ep, "L_eff": L,
                "m_sub": math.ceil(L / q), "q_sub": q, "d_word_bits": d_word,
                "stack_bits": stack_bits, "total_clean_bits": total_clean,
                "dirty_pool_bits": dirty_bits, "total_with_dirty_bits": total_clean + dirty_bits,
            }
            if best is None or int(cand["total_clean_bits"]) < int(best["total_clean_bits"]):
                best = cand
    assert best is not None
    return best


def optimize_t40_dadapt(
    alpha_adapt: Fraction,
    wv_fn: Callable[[int], int],
    is_readcleanbit: bool = True,
) -> Dict[str, object]:
    T40 = 1 << 40
    D_adapt = max(1, int(round(T40 ** float(alpha_adapt))))
    best: Optional[Dict[str, object]] = None
    lo, hi = 64, 200_000_000
    for i in range(161):
        b = max(64, int(round(lo * ((hi / lo) ** (i / 160.0)))))
        R_vis = math.ceil(2.0 * T40 / b)
        w_v = max(1, wv_fn(b))
        E_min = min(R_vis, D_adapt)

        cand_Es = {E_min, R_vis}
        E_uncon = max(1, int(round((R_vis ** 0.5) * (w_v ** 0.25))))
        for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
            cand_Es.add(max(E_min, min(R_vis, int(round(E_uncon * scale)))))
        cand_Es.add(max(E_min, min(R_vis, int(round(R_vis * w_v / max(1, b))))))

        for E_eff in cand_Es:
            L_eff = math.ceil(R_vis / E_eff)
            q_opt = max(1, min(L_eff, int(round(math.sqrt(L_eff / max(1, w_v))))))
            for q_sub in {1, q_opt, max(1, q_opt // 2), min(L_eff, q_opt * 2), L_eff}:
                m_sub = math.ceil(L_eff / q_sub)
                hist_bits = L_eff * w_v
                d_word = max(b, hist_bits)
                rcb_scratch = (
                    (math.ceil(math.log2(b + 1)) + math.ceil(math.log2(3 * d_word + 2)) + 2)
                    if is_readcleanbit
                    else 0
                )
                stack_bits = E_eff * (m_sub + q_sub * w_v + 2) + rcb_scratch
                total_clean = d_word + stack_bits
                dirty_bits = (
                    dirty_bits_gf2(d_word)
                    if is_readcleanbit
                    else (dirty_bits_gf2(d_word) + dirty_bits_gf3(d_word))
                )
                cand = {
                    "D_adapt": D_adapt, "b": b, "w_v_bits": w_v,
                    "E_eff": E_eff, "L_eff": L_eff, "m_sub": m_sub, "q_sub": q_sub,
                    "d_word_bits": d_word, "rcb_scratch_bits": rcb_scratch,
                    "stack_bits": stack_bits, "total_clean_bits": total_clean,
                    "dirty_pool_bits": dirty_bits, "total_with_dirty_bits": total_clean + dirty_bits,
                }
                if best is None or int(cand["total_clean_bits"]) < int(best["total_clean_bits"]):
                    best = cand
    assert best is not None
    return best


def run_exp2b_five_sharp_negative_controls(
    tm_disj_rcb: NonAdaptiveTwoLayerK22TM,
    tm_disj_sub: AdaptiveDenseTwoEpochTM,
    pool128: DenseAdaptivePool128,
) -> Dict[str, object]:
    """
    Exp 2B: All 5 sharp negative controls (NC1..NC5) MUST trigger cleanly:
      NC1: Uncomputed ReadCleanBit scratch corrupts downstream dirty pool & H2.
      NC2: D_adapt = T^{1/2} (alpha_adapt = 1/2) hits Williams wall (RCB 27.19Mb, CRT 37.30Mb, S^2 >= T).
      NC3: GapDISJ with g <= sqrt(b) (s < b/g) exceeds 50% error (exact gamma = 1/2 wall).
      NC4: GapMAJ / GHD with g <= b^{3/4} (sub-sqrt(b) s) exceeds 50% error (exact delta = 1/4 wall).
      NC5: Live GF(2^4) naive raw mod-2 sum on <x_S, y_S> = 2 cancels (decoded=0, z_*=0;
           1 XOR raw falsely decodes Disj=1), while u = x_S decodes exact 0, z_*=1.
    """
    # NC1: Uncomputed ReadCleanBit scratch corrupts downstream dirty pool & H2
    nc1_h0, nc1_a1, nc1_a2, nc1_gt = select_diverse_dense_cases(tm_disj_rcb, want_count=1)[0]
    nc1_dag = tm_disj_rcb.build_dag(nc1_h0, nc1_a1, nc1_a2)
    rng_nc1 = random.Random(18701)
    nc1_init = [[rng_nc1.randrange(1, 16) for _ in range(7)] for _ in range(3)]
    nc1_init_hash = pool_sha256(nc1_init)
    exp_a1_aug = [(9 if ((int(nc1_gt["a1_1"][0]) >> ell) & 1) else 0) for ell in range(6)] + [9]  # type: ignore[index]

    ev_good = GF2ReadCleanBitLemma5Evaluator(GF2_4, 6, nc1_dag, nc1_init)
    ev_good.add_by_name("H_2", 7, 0)
    good_h2_non_target_ok = (ev_good.pool[1] == nc1_init[1] and ev_good.pool[2] == nc1_init[2])
    ev_good.add_by_name("A1_1_0", 9, 2)
    delta_good_a1 = [ev_good.pool[2][ell] ^ nc1_init[2][ell] for ell in range(7)]
    good_downstream_exact = (delta_good_a1 == exp_a1_aug)
    ev_good.add_by_name("A1_1_0", 9, 2)
    ev_good.add_by_name("H_2", 7, 0)
    good_final_hash = pool_sha256(ev_good.pool)
    good_restored = (ev_good.pool == nc1_init and good_final_hash == nc1_init_hash)
    assert good_h2_non_target_ok and good_downstream_exact and good_restored

    ev_bad = GF2ReadCleanBitLemma5Evaluator(GF2_4, 6, nc1_dag, nc1_init, skip_rcb_uncompute_call_idx=1)
    ev_bad.add_by_name("H_2", 7, 0)
    bad_h2_non_target_ok = (ev_bad.pool[1] == nc1_init[1] and ev_bad.pool[2] == nc1_init[2])
    bad_after_h2_pool2_hash = pool_sha256([ev_bad.pool[2]])
    init_pool2_hash = pool_sha256([nc1_init[2]])
    ev_bad.skip_rcb_uncompute_call_idx = -1
    ev_bad.add_by_name("A1_1_0", 9, 2)
    delta_bad_a1 = [ev_bad.pool[2][ell] ^ nc1_init[2][ell] for ell in range(7)]
    bad_downstream_exact = (delta_bad_a1 == exp_a1_aug)
    bad_downstream_zstar = GF2_4.mul_tbl[delta_bad_a1[6]][GF2_4.inv_tbl[9]]
    ev_bad.add_by_name("A1_1_0", 9, 2)
    ev_bad.add_by_name("H_2", 7, 0)
    bad_final_hash = pool_sha256(ev_bad.pool)
    bad_restored = (ev_bad.pool == nc1_init and bad_final_hash == nc1_init_hash)
    assert (not bad_h2_non_target_ok) and (not bad_downstream_exact) and (not bad_restored)
    assert bad_after_h2_pool2_hash != init_pool2_hash and bad_final_hash != nc1_init_hash

    tm_disj_d2 = NonAdaptiveTwoLayerK22TM(pred_kind="disj", d_H=2)
    d2_h0, d2_a1, d2_a2, _ = select_diverse_dense_cases(tm_disj_d2, want_count=1)[0]
    d2_dag = tm_disj_d2.build_dag(d2_h0, d2_a1, d2_a2)
    ev_bad_all = GF2ReadCleanBitLemma5Evaluator(GF2_4, 6, d2_dag, nc1_init, skip_rcb_uncompute_on_one=True)
    ev_bad_all.add_by_name("H_1", 7, 0)
    bad_all_non_target_ok = (ev_bad_all.pool[1] == nc1_init[1] and ev_bad_all.pool[2] == nc1_init[2])
    assert not bad_all_non_target_ok

    # NC2: D_adapt = T^{1/2} (alpha_adapt = 1/2) hits exact Williams wall (RCB 27.19Mb, CRT 37.30Mb, S^2 >= T)
    T40 = 1 << 40
    log2_T = 40
    williams_bits = math.sqrt(T40 * log2_T)
    nc2_rcb = optimize_t40_dadapt(Fraction(1, 2), lambda b: 1 + 2 * log2_T, is_readcleanbit=True)
    nc2_crt = optimize_t40_dadapt(
        Fraction(1, 2),
        lambda b: 2 + math.ceil(math.log2(b + 1)) + math.ceil(math.log2(b * (b + 1) // 2 + 1)) + 2 * log2_T,
        is_readcleanbit=False,
    )
    rcb_wall = int(nc2_rcb["total_clean_bits"])
    crt_wall = int(nc2_crt["total_clean_bits"])
    assert rcb_wall == 27_188_711 and crt_wall == 37_304_515
    assert rcb_wall * rcb_wall >= T40 and crt_wall * crt_wall >= T40
    assert rcb_wall > williams_bits and crt_wall > williams_bits
    assert nc2_rcb["L_eff"] == 1 and nc2_rcb["m_sub"] == 1 and nc2_rcb["q_sub"] == 1

    # NC3: GapDISJ with g <= sqrt(b) (s < b/g) exceeds 50% error (exact gamma = 1/2 wall)
    num_trials = 500
    nc3_rows: List[Dict[str, object]] = []
    pool256 = DenseAdaptivePool128(b=256, pool_size=512, seed=19400)
    for pool_nc, b_nc, g_nc, s_list in (
        (pool128, 128, 8, (4, 8, 12)),
        (pool256, 256, 16, (4, 8, 12)),
    ):
        assert g_nc * g_nc <= b_nc
        _, _, op_hi_n1, op_lo_n1 = pool_nc.get_mode_ops("GapDISJ", g_nc)
        for T_nc in (1, 32):
            if T_nc == 1:
                seed_1 = 19450 + b_nc
                while True:
                    gt_nc = simulate_adaptive_multiepoch_tm(pool_nc, "GapDISJ", 1, g_nc, seed_inst=seed_1, coords=None)
                    if gt_nc["s_bits"][0] == 0:  # type: ignore[index]
                        break
                    seed_1 += 1
            else:
                seed_1 = 19450 + b_nc + T_nc
                gt_nc = simulate_adaptive_multiepoch_tm(pool_nc, "GapDISJ", T_nc, g_nc, seed_inst=seed_1, coords=None)
            gt_nc_sbits: List[int] = gt_nc["s_bits"]  # type: ignore[assignment]
            gt_nc_states: List[int] = gt_nc["states"]  # type: ignore[assignment]
            gt_nc_op_r = [qx & qy for qx, qy in gt_nc["queries"]]  # type: ignore[union-attr]
            gt_nc_final = int(gt_nc["final_digest"])
            for s_nc in s_list:
                assert s_nc < (b_nc / g_nc)
                if T_nc == 1 and s_nc > 8:
                    continue
                rng_nc = random.Random(194600 + b_nc * 10 + T_nc * 3 + s_nc)
                log2_b_nc = b_nc.bit_length() - 1
                errs = 0
                for _ in range(num_trials):
                    um_n, pl_n = sample_compiled_iid(rng_nc, log2_b_nc, s_nc, False)
                    t_n, _, _, _ = simulate_adaptive_shadow_fast(
                        pool_nc, "GapDISJ", T_nc, op_hi_n1, op_lo_n1, seed_1, s_nc, um_n, pl_n, gt_nc_sbits,
                        gt_op_r=gt_nc_op_r, gt_states=gt_nc_states, gt_final=gt_nc_final,
                    )
                    if t_n >= 0:
                        errs += 1
                rate = errs / float(num_trials)
                assert rate > 0.5, f"NC3 expected > 50% error for b={b_nc}, g={g_nc}, T={T_nc}, s={s_nc}, got {rate}"
                nc3_rows.append({
                    "b": b_nc, "g": g_nc, "sqrt_b": round(math.sqrt(b_nc), 4),
                    "b_over_g": b_nc // g_nc, "T": T_nc, "s": s_nc,
                    "error_rate": round(rate, 4), "exceeds_50pct": True,
                })

    # NC4: GapMAJ / GHD with g <= b^{3/4} (sub-sqrt(b) s) exceeds 50% error (exact delta = 1/4 wall)
    nc4_rows: List[Dict[str, object]] = []
    for mode_nc4 in ("GHD", "GapMAJ"):
        for g_nc4, s_list4, barrier_label in (
            (64, (7, 11), "Williams delta=1/4 wall (g = b^{3/4} = 64)"),
            (16, (7, 15), "Chakrabarti-Regev delta=0 wall (g = sqrt(b) = 16)"),
        ):
            assert g_nc4 <= 64
            T_nc4 = 32
            seed_inst4 = 19550 + (0 if mode_nc4 == "GHD" else 100) + g_nc4
            gt_nc4 = simulate_adaptive_multiepoch_tm(pool256, mode_nc4, T_nc4, g_nc4, seed_inst=seed_inst4, coords=None)
            gt_nc4_sbits: List[int] = gt_nc4["s_bits"]  # type: ignore[assignment]
            gt_nc4_states: List[int] = gt_nc4["states"]  # type: ignore[assignment]
            gt_nc4_op_r = [qx ^ qy for qx, qy in gt_nc4["queries"]]  # type: ignore[union-attr]
            gt_nc4_final = int(gt_nc4["final_digest"])
            _, _, op_hi_n4, op_lo_n4 = pool256.get_mode_ops(mode_nc4, g_nc4)
            for s_nc4 in s_list4:
                assert s_nc4 < 16 and s_nc4 < (256 // g_nc4) ** 2
                rng_nc4 = random.Random(195600 + g_nc4 * 10 + s_nc4 + (0 if mode_nc4 == "GHD" else 50))
                errs4 = 0
                for _ in range(num_trials):
                    um_n4, pl_n4 = sample_compiled_iid(rng_nc4, 8, s_nc4, True)
                    t_n4, _, _, _ = simulate_adaptive_shadow_fast(
                        pool256, mode_nc4, T_nc4, op_hi_n4, op_lo_n4, seed_inst4, s_nc4, um_n4, pl_n4, gt_nc4_sbits,
                        gt_op_r=gt_nc4_op_r, gt_states=gt_nc4_states, gt_final=gt_nc4_final,
                    )
                    if t_n4 >= 0:
                        errs4 += 1
                rate4 = errs4 / float(num_trials)
                assert rate4 > 0.5, f"NC4 expected > 50% error for {mode_nc4}, g={g_nc4}, s={s_nc4}, got {rate4}"
                nc4_rows.append({
                    "mode": mode_nc4, "barrier": barrier_label,
                    "b": 256, "g": g_nc4, "b_pow_3_4": 64.0,
                    "b_over_g_sq": int((256 // g_nc4) ** 2),
                    "T": T_nc4, "s": s_nc4,
                    "error_rate": round(rate4, 4), "exceeds_50pct": True,
                })

    # NC5: Live GF(2^4) naive raw mod-2 sum on <x_S, y_S> = 2 cancels (decoded=0, z_*=0;
    #      1 XOR raw falsely decodes Disj=1), while u = x_S decodes exact 0, z_*=1!
    coords_nc5 = (0, 3, 6, 9)
    even_ov_pairs = 0
    nc5_pair: Optional[Tuple[int, int, int, int]] = None
    for a1 in range(64):
        x = tm_disj_sub.phi1[0][a1]
        u_s = extract_coords(x, coords_nc5)
        for a2 in range(64):
            y = tm_disj_sub.phi2[0][a2]
            v_s = extract_coords(y, coords_nc5)
            ov_s = (u_s & v_s).bit_count()
            if ov_s == 2:
                even_ov_pairs += 1
                if nc5_pair is None and (x & y).bit_count() >= 3:
                    nc5_pair = (a1, a2, u_s, v_s)
    assert nc5_pair is not None and even_ov_pairs > 0
    a1_nc5, a2_nc5, u_nc5, v_nc5 = nc5_pair

    naive_not_disj_terms = []
    for c_pos in coords_nc5:
        p1_i = [a for a in range(64) if (tm_disj_sub.phi1[0][a] >> c_pos) & 1]
        p2_i = [a for a in range(64) if (tm_disj_sub.phi2[0][a] >> c_pos) & 1]
        naive_not_disj_terms.append((1, group_ones_by_hi3(p1_i), group_ones_by_hi3(p2_i)))

    all64_grp = group_ones_by_hi3(list(range(64)))
    naive_disj_terms = [(1, all64_grp, None)] + naive_not_disj_terms

    unique_disj_terms = []
    for u_val in range(16):
        p1_u = [a for a in range(64) if extract_coords(tm_disj_sub.phi1[0][a], coords_nc5) == u_val]
        p2_disj = [a for a in range(64) if (u_val & extract_coords(tm_disj_sub.phi2[0][a], coords_nc5)) == 0]
        p2_ov = [a for a in range(64) if (u_val & extract_coords(tm_disj_sub.phi2[0][a], coords_nc5)) != 0]
        if p1_u and p2_disj:
            unique_disj_terms.append((1, group_ones_by_hi3(p1_u), group_ones_by_hi3(p2_disj)))
        if p1_u and p2_ov:
            unique_disj_terms.append((0, group_ones_by_hi3(p1_u), group_ones_by_hi3(p2_ov)))

    dag_nc5_naive_ov = {
        "A1": DAGVertex("base", value=a1_nc5),
        "A2": DAGVertex("base", value=a2_nc5),
        "NAIVE_OV": DAGVertex("subsample_direct_word_terms", A1="A1", A2="A2", terms_grp=naive_not_disj_terms, loop_bits=2),
    }
    dag_nc5_naive_disj = {
        "A1": DAGVertex("base", value=a1_nc5),
        "A2": DAGVertex("base", value=a2_nc5),
        "NAIVE_DISJ": DAGVertex("subsample_direct_word_terms", A1="A1", A2="A2", terms_grp=naive_disj_terms, loop_bits=3),
    }
    dag_nc5_unique_disj = {
        "A1": DAGVertex("base", value=a1_nc5),
        "A2": DAGVertex("base", value=a2_nc5),
        "UNIQUE_DISJ": DAGVertex("subsample_direct_word_terms", A1="A1", A2="A2", terms_grp=unique_disj_terms, loop_bits=5),
    }

    res_nc5_naive_ov = run_subsample_dirty_pool_trial(GF2_4, 6, dag_nc5_naive_ov, "NAIVE_OV", 1, seed=34801, lam=7)
    res_nc5_naive_disj = run_subsample_dirty_pool_trial(GF2_4, 6, dag_nc5_naive_disj, "NAIVE_DISJ", 0, seed=34801, lam=7)
    res_nc5_unique_disj = run_subsample_dirty_pool_trial(GF2_4, 6, dag_nc5_unique_disj, "UNIQUE_DISJ", 0, seed=34801, lam=7)

    assert (not res_nc5_naive_ov["output_exact"]) and res_nc5_naive_ov["decoded_word"] == 0
    assert res_nc5_naive_ov["aug_bit_decoded"] == 0 and res_nc5_naive_ov["max_f_firing_observed"] == 2
    assert res_nc5_naive_ov["forward_cancellations_observed"] == 1 and res_nc5_naive_ov["full_pool_restored"]

    assert (not res_nc5_naive_disj["output_exact"]) and res_nc5_naive_disj["decoded_word"] == 1
    assert res_nc5_naive_disj["max_f_firing_observed"] == 3 and res_nc5_naive_disj["forward_cancellations_observed"] == 2
    assert res_nc5_naive_disj["full_pool_restored"]

    assert res_nc5_unique_disj["output_exact"] and res_nc5_unique_disj["decoded_word"] == 0
    assert res_nc5_unique_disj["aug_bit_decoded"] == 1 and res_nc5_unique_disj["max_f_firing_observed"] == 1
    assert res_nc5_unique_disj["forward_cancellations_observed"] == 0 and res_nc5_unique_disj["full_pool_restored"]

    return {
        "status": "PASS",
        "all_5_negative_controls_triggered": True,
        "NC1_uncomputed_rcb_scratch_corrupts_pool_and_H2": {
            "triggered": True,
            "inputs": {"H_0": nc1_h0, "A1_0": list(nc1_a1), "A2_0": list(nc1_a2)},
            "expected_H2": int(nc1_gt["h2"]),
            "expected_A1_1_0": int(nc1_gt["a1_1"][0]),  # type: ignore[index]
            "control_with_uncompute": {
                "h2_non_target_restored": good_h2_non_target_ok,
                "downstream_A1_1_0_exact": good_downstream_exact,
                "final_pool_restored": good_restored,
                "init_pool_hash": nc1_init_hash[:16],
                "final_pool_hash": good_final_hash[:16],
            },
            "buggy_skip_uncompute": {
                "h2_non_target_restored": bad_h2_non_target_ok,
                "init_slot2_hash": init_pool2_hash[:16],
                "corrupted_slot2_hash_after_H2": bad_after_h2_pool2_hash[:16],
                "downstream_A1_1_0_exact": bad_downstream_exact,
                "downstream_zstar_decoded": bad_downstream_zstar,
                "final_pool_restored": bad_restored,
                "init_pool_hash": nc1_init_hash[:16],
                "final_pool_hash": bad_final_hash[:16],
                "skip_all_on_one_dH2_H1_non_target_restored": bad_all_non_target_ok,
            },
        },
        "NC2_dadapt_sqrt_T_hits_williams_wall": {
            "triggered": True,
            "alpha_adapt": "1/2",
            "D_adapt_at_T2p40": int(nc2_rcb["D_adapt"]),
            "rcb_clean_bits": rcb_wall,
            "rcb_megabits": round(rcb_wall / 1_000_000.0, 2),
            "rcb_ratio_vs_williams": round(rcb_wall / williams_bits, 4),
            "crt_clean_bits": crt_wall,
            "crt_megabits": round(crt_wall / 1_000_000.0, 2),
            "crt_ratio_vs_williams": round(crt_wall / williams_bits, 4),
            "williams_bits": round(williams_bits, 1),
            "rcb_S_sq_ge_T": (rcb_wall * rcb_wall >= T40),
            "crt_S_sq_ge_T": (crt_wall * crt_wall >= T40),
            "rcb_params": nc2_rcb,
            "crt_params": nc2_crt,
        },
        "NC3_gapdisj_g_le_sqrt_b_exceeds_50pct_error": {
            "triggered": True,
            "all_exceed_50pct_error": all(bool(r["exceeds_50pct"]) for r in nc3_rows),
            "rows": nc3_rows,
        },
        "NC4_gapmaj_ghd_g_le_b_3_4_exceeds_50pct_error": {
            "triggered": True,
            "all_exceed_50pct_error": all(bool(r["exceeds_50pct"]) for r in nc4_rows),
            "rows": nc4_rows,
        },
        "NC5_live_gf2_raw_mod2_sum_cancels_vs_unique_u_xS": {
            "triggered": True,
            "even_overlap_pairs_on_S_out_of_4096": even_ov_pairs,
            "test_pair": {
                "a1": a1_nc5, "a2": a2_nc5,
                "x_S_bits": u_nc5, "y_S_bits": v_nc5,
                "overlap_on_S": (u_nc5 & v_nc5).bit_count(),
                "full_block_overlap": (tm_disj_sub.phi1[0][a1_nc5] & tm_disj_sub.phi2[0][a2_nc5]).bit_count(),
                "expected_disjoint_bit": 0,
                "expected_not_disjoint_bit": 1,
            },
            "naive_raw_overlap_sum_gf2_4": res_nc5_naive_ov,
            "naive_1_xor_raw_sum_disj_gf2_4": res_nc5_naive_disj,
            "unique_witness_u_xS_disj_gf2_4": res_nc5_unique_disj,
        },
    }


# ============================================================================
# 6. Exp 3: T = 2^40 Unified 10-Axis Phase-Transition Table vs Williams
#    6,631,776.9 Bits (100% Bit-Exact Probe 18 & Probe 19 Parity)
# ============================================================================

def run_exp3_unified_t2p40_10axis_table() -> Dict[str, object]:
    """
    Exp 3: Exact T = 2^40 continuous phase-transition curves & unified 10-Axis
    Wall-2 Separation Table vs Williams 6,631,776.9 bits with 100% bit-exact
    parity checks against Stage N34 Probe 18 and Probe 19!
    """
    T40 = 1 << 40
    log2_T = 40
    sqrt_T40 = math.sqrt(T40)
    williams_bits = math.sqrt(T40 * log2_T)
    assert round(williams_bits, 1) == 6_631_776.9
    saks_zhou_scale = T40 ** (3.0 / 5.0)
    n18_scale = T40 ** (2.0 / 3.0)

    # 1. Single-field invariant baselines (Probe 18 & N33 exact parity)
    ip_single = optimize_t40_unconstrained(
        lambda b: 1 + math.ceil(math.log2(b + 1)) + 2 * log2_T, dirty_bits_gf2
    )
    mod3_single = optimize_t40_unconstrained(
        lambda b: 1 + math.ceil(math.log2(b * (b + 1) // 2 + 1)) + 2 * log2_T, dirty_bits_gf3
    )
    assert int(ip_single["total_clean_bits"]) == 1_421_039
    assert int(mod3_single["total_clean_bits"]) == 1_519_572

    # 2. D_adapt phase-transition curve (alpha_adapt in {0, 1/10, 1/5, 1/4, 1/3, 2/5, 1/2, 3/5, 1})
    expected_p18_rcb = {
        "0/1": 1_299_423, "1/10": 1_299_423, "1/5": 1_299_423,
        "1/4": 1_704_216, "1/3": 3_790_974, "2/5": 8_423_671,
        "1/2": 27_188_711, "3/5": 27_188_711, "1/1": 27_188_711,
    }
    expected_p18_crt = {
        "0/1": 1_620_163, "1/10": 1_620_163, "1/5": 1_620_163,
        "1/4": 2_045_421, "1/3": 4_466_289, "2/5": 12_486_857,
        "1/2": 37_304_515, "3/5": 37_304_515, "1/1": 37_304_515,
    }

    dadapt_curve: List[Dict[str, object]] = []
    for alpha in (
        Fraction(0, 1), Fraction(1, 10), Fraction(1, 5),
        Fraction(1, 4), Fraction(1, 3), Fraction(2, 5),
        Fraction(1, 2), Fraction(3, 5), Fraction(1, 1),
    ):
        a_str = f"{alpha.numerator}/{alpha.denominator}"
        if alpha <= Fraction(1, 5):
            exp_frac = Fraction(2, 5)
        elif alpha <= Fraction(1, 2):
            exp_frac = (Fraction(1, 1) + alpha) / 3
        else:
            exp_frac = Fraction(1, 2)
        lb_frac = Fraction(1, 1) / exp_frac

        rcb_opt = optimize_t40_dadapt(alpha, lambda b: 1 + 2 * log2_T, is_readcleanbit=True)
        crt_opt = optimize_t40_dadapt(
            alpha,
            lambda b: 2 + math.ceil(math.log2(b + 1)) + math.ceil(math.log2(b * (b + 1) // 2 + 1)) + 2 * log2_T,
            is_readcleanbit=False,
        )
        rcb_clean = int(rcb_opt["total_clean_bits"])
        crt_clean = int(crt_opt["total_clean_bits"])
        assert rcb_clean == expected_p18_rcb[a_str], f"RCB parity mismatch at {a_str}: {rcb_clean}"
        assert crt_clean == expected_p18_crt[a_str], f"CRT parity mismatch at {a_str}: {crt_clean}"
        assert (exp_frac < Fraction(1, 2)) == (alpha < Fraction(1, 2))

        dadapt_curve.append({
            "alpha_adapt": a_str,
            "alpha_adapt_dec": round(float(alpha), 4),
            "D_adapt_at_T2p40": int(rcb_opt["D_adapt"]),
            "space_exp_exact": f"{exp_frac.numerator}/{exp_frac.denominator}",
            "space_exp_dec": round(float(exp_frac), 6),
            "time_lb_exact": f"{lb_frac.numerator}/{lb_frac.denominator}",
            "time_lb_dec": round(float(lb_frac), 4),
            "beats_williams_asymptotic": (exp_frac < Fraction(1, 2)),
            "readcleanbit_clean_bits": rcb_clean,
            "readcleanbit_ratio_vs_williams": round(rcb_clean / williams_bits, 4),
            "readcleanbit_beats_williams_concrete": (rcb_clean < williams_bits),
            "readcleanbit_params": rcb_opt,
            "crt_fmix_clean_bits": crt_clean,
            "crt_fmix_ratio_vs_williams": round(crt_clean / williams_bits, 4),
            "crt_fmix_beats_williams_concrete": (crt_clean < williams_bits),
            "crt_fmix_params": crt_opt,
            "single_field_ip_clean_bits_invariant": int(ip_single["total_clean_bits"]),
            "single_field_mod3_clean_bits_invariant": int(mod3_single["total_clean_bits"]),
        })

    # 3. Subsampling optimizer (100% bit-exact Probe 19 accounting model)
    def optimize_subsample_t40(s_fn: Callable[[int, int], int], union_mode: str) -> Dict[str, object]:
        best: Optional[Dict[str, object]] = None
        lo, hi = 64, 200_000_000
        for i in range(161):
            b = max(64, int(round(lo * ((hi / lo) ** (i / 160.0)))))
            R_vis = math.ceil(2.0 * T40 / b)
            s_req = s_fn(b, R_vis)
            fell_back = (s_req >= b)
            s_eff = b if fell_back else s_req
            w_v = s_eff + 2 * log2_T
            log2_b_c = math.ceil(math.log2(b))
            full_seed_bits = 0 if fell_back else (s_eff * log2_b_c)
            kwise_seed_bits = 0 if fell_back else (min(s_eff, 2 * log2_T) * log2_b_c)
            cand_Ls = {
                max(1, int(round(((2.0 * R_vis * w_v) ** (2.0 / 3.0)) / w_v))),
                max(1, int(round(math.sqrt(R_vis)))),
                max(1, int(round(b / w_v))),
                1,
            }
            for L in cand_Ls:
                q = max(1, min(L, int(round(math.sqrt(L / w_v)))))
                E_ep = math.ceil(R_vis / L)
                hist_bits = L * w_v
                stack_bits = E_ep * (math.ceil(L / q) + q * w_v + 2)
                d_word = max(b, hist_bits)
                field_bits = math.ceil(math.log2(3 * d_word + 2))
                dirty_pool_bits = 3 * (d_word + 1) * field_bits
                total_clean = d_word + stack_bits + full_seed_bits
                total_clean_kwise = d_word + stack_bits + kwise_seed_bits
                cand = {
                    "union_bound_scope": union_mode, "b": b,
                    "s_required_raw": s_req, "s_effective": s_eff,
                    "fell_back_to_full_block": fell_back, "w_v_bits": w_v,
                    "full_explicit_seed_bits": full_seed_bits,
                    "polylog_kwise_seed_bits": kwise_seed_bits,
                    "L_visits_per_epoch": L, "q_visits_per_round": q, "E_epochs": E_ep,
                    "history_bits": hist_bits, "stack_bits": stack_bits,
                    "total_clean_bits": total_clean,
                    "total_clean_bits_kwise_seed": total_clean_kwise,
                    "dirty_pool_bits": dirty_pool_bits,
                    "ratio_vs_williams": round(total_clean / williams_bits, 4),
                    "ratio_vs_williams_kwise": round(total_clean_kwise / williams_bits, 4),
                    "beats_williams_concrete": (total_clean < williams_bits),
                }
                if best is None or int(cand["total_clean_bits"]) < int(best["total_clean_bits"]):
                    best = cand
        assert best is not None
        return best

    # 4. GapDISJ (coRPSPACE) phase-transition curve
    expected_p19_gapdisj_T = {
        "1/1": 1_794_962, "7/8": 1_979_320, "3/4": 3_847_838,
        "5/8": 12_705_254, "1/2": 87_435_295, "1/4": 509_432_872, "0/1": 509_432_872,
    }
    expected_p19_gapdisj_R = {
        "1/1": 1_594_280, "7/8": 1_714_350, "3/4": 2_946_709,
        "5/8": 7_257_961, "1/2": 39_374_110, "1/4": 509_432_872, "0/1": 509_432_872,
    }
    gapdisj_curve: List[Dict[str, object]] = []
    for label, gam_frac, c_fac, note in (
        ("gamma = 1 (g = b/4 = eps*b)", Fraction(1, 1), 0.25, "BEATS WILLIAMS (2/5 -> 5/2 LB)"),
        ("gamma = 7/8 (g = b^{7/8})", Fraction(7, 8), 1.0, "BEATS WILLIAMS (8/19 -> 19/8 LB)"),
        ("gamma = 3/4 (g = b^{3/4})", Fraction(3, 4), 1.0, "BEATS WILLIAMS (4/9 -> 9/4 LB)"),
        ("gamma = 5/8 (g = b^{5/8})", Fraction(5, 8), 1.0, "BEATS WILLIAMS ASYMPTOTIC (8/17 -> 17/8 LB)"),
        ("gamma = 1/2 (g = sqrt(b))", Fraction(1, 2), 1.0, "EXACT WILLIAMS WALL (1/2 -> 2.000 LB)"),
        ("gamma = 1/4 (g = b^{1/4})", Fraction(1, 4), 1.0, "FAILS (4/7 > 1/2 -> 7/4 LB)"),
        ("gamma = 0 (exact DISJ_b, g = 1)", Fraction(0, 1), 1.0, "SURVIVES (2/3 -> 3/2 LB)"),
    ):
        g_str = f"{gam_frac.numerator}/{gam_frac.denominator}"
        rho = Fraction(1, 1) - gam_frac
        s_exp = Fraction(2, 1) / (Fraction(3, 1) + 2 * gam_frac)
        lb_exp = (Fraction(3, 1) + 2 * gam_frac) / Fraction(2, 1)
        assert s_exp == Fraction(2, 1) / (Fraction(5, 1) - 2 * rho)
        assert (s_exp < Fraction(1, 2)) == (gam_frac > Fraction(1, 2))
        gam_f = float(gam_frac)

        def s_T(b: int, R_vis: int, gf: float = gam_f, cf: float = c_fac) -> int:
            g_val = max(1.0, cf * (b ** gf))
            p = min(0.999999, g_val / float(b))
            return math.ceil(math.log(3.0 * T40) / (-math.log(1.0 - p)))

        def s_R(b: int, R_vis: int, gf: float = gam_f, cf: float = c_fac) -> int:
            g_val = max(1.0, cf * (b ** gf))
            p = min(0.999999, g_val / float(b))
            return math.ceil(math.log(3.0 * R_vis) / (-math.log(1.0 - p)))

        opt_T = optimize_subsample_t40(s_T, "conservative_T_steps")
        opt_R = optimize_subsample_t40(s_R, "tight_R_vis_visits")
        assert int(opt_T["total_clean_bits"]) == expected_p19_gapdisj_T[g_str]
        assert int(opt_R["total_clean_bits"]) == expected_p19_gapdisj_R[g_str]
        gapdisj_curve.append({
            "family": f"coRPSPACE GapDISJ ({label})",
            "complexity_class": "coRPSPACE (one-sided 0-FP, explicit uniform seed)",
            "gamma_exact": g_str,
            "rho_exact": f"{rho.numerator}/{rho.denominator}",
            "space_exponent_exact": f"{s_exp.numerator}/{s_exp.denominator}",
            "space_exponent_dec": round(float(s_exp), 6),
            "time_lb_exact": f"{lb_exp.numerator}/{lb_exp.denominator}",
            "time_lb_dec": round(float(lb_exp), 4),
            "beats_williams_asymptotic": (s_exp < Fraction(1, 2)),
            "beats_williams_concrete": opt_T["beats_williams_concrete"],
            "concrete_T_step_bound": opt_T,
            "concrete_R_vis_bound": opt_R,
            "status_note": note,
        })

    # 5. GapMAJ & GHD (BPSPACE) phase-transition curve
    expected_p19_gapmaj_T = {
        "1/2": 2_250_311, "3/8": 2_934_127, "5/16": 7_428_041,
        "1/4": 45_072_198, "0/1": 509_432_872,
    }
    expected_p19_gapmaj_R = {
        "1/2": 1_908_009, "3/8": 2_360_323, "5/16": 4_850_195,
        "1/4": 21_631_659, "0/1": 509_432_872,
    }
    gapmaj_ghd_curve: List[Dict[str, object]] = []
    for label, del_frac, c_fac, note in (
        ("delta = 1/2 (g = b/4 = eps*b)", Fraction(1, 2), 0.25, "BEATS WILLIAMS (2/5 -> 5/2 LB)"),
        ("delta = 3/8 (g = b^{7/8})", Fraction(3, 8), 1.0, "BEATS WILLIAMS (4/9 -> 9/4 LB)"),
        ("delta = 5/16 (g = b^{13/16})", Fraction(5, 16), 1.0, "BEATS WILLIAMS ASYMPTOTIC + R_vis CONCRETE (8/17 -> 17/8 LB)"),
        ("delta = 1/4 (g = b^{3/4})", Fraction(1, 4), 1.0, "EXACT WILLIAMS WALL (1/2 -> 2.000 LB)"),
        ("delta = 0 (g = sqrt(b), Chakrabarti-Regev)", Fraction(0, 1), 1.0, "CHAKRABARTI-REGEV WALL -- SURVIVES (2/3 -> 3/2 LB)"),
    ):
        d_str = f"{del_frac.numerator}/{del_frac.denominator}"
        rho = Fraction(1, 1) - 2 * del_frac
        s_exp = Fraction(2, 1) / (Fraction(3, 1) + 4 * del_frac)
        lb_exp = (Fraction(3, 1) + 4 * del_frac) / Fraction(2, 1)
        assert s_exp == Fraction(2, 1) / (Fraction(5, 1) - 2 * rho)
        assert (s_exp < Fraction(1, 2)) == (del_frac > Fraction(1, 4))
        del_f = float(del_frac)

        def s_T_h(b: int, R_vis: int, df: float = del_f, cf: float = c_fac) -> int:
            g_val = min(0.49 * b, max(1.0, cf * (b ** (0.5 + df))))
            s_val = math.ceil(math.log(6.0 * T40) / (2.0 * ((g_val / float(b)) ** 2)))
            return s_val | 1

        def s_R_h(b: int, R_vis: int, df: float = del_f, cf: float = c_fac) -> int:
            g_val = min(0.49 * b, max(1.0, cf * (b ** (0.5 + df))))
            s_val = math.ceil(math.log(6.0 * R_vis) / (2.0 * ((g_val / float(b)) ** 2)))
            return s_val | 1

        opt_T = optimize_subsample_t40(s_T_h, "conservative_T_steps")
        opt_R = optimize_subsample_t40(s_R_h, "tight_R_vis_visits")
        assert int(opt_T["total_clean_bits"]) == expected_p19_gapmaj_T[d_str]
        assert int(opt_R["total_clean_bits"]) == expected_p19_gapmaj_R[d_str]
        gapmaj_ghd_curve.append({
            "family": f"BPSPACE GapMAJ / GHD ({label})",
            "complexity_class": "BPSPACE (two-sided Hoeffding, explicit uniform seed)",
            "delta_exact": d_str,
            "rho_exact": f"{rho.numerator}/{rho.denominator}",
            "space_exponent_exact": f"{s_exp.numerator}/{s_exp.denominator}",
            "space_exponent_dec": round(float(s_exp), 6),
            "time_lb_exact": f"{lb_exp.numerator}/{lb_exp.denominator}",
            "time_lb_dec": round(float(lb_exp), 4),
            "beats_williams_asymptotic": (s_exp < Fraction(1, 2)),
            "beats_williams_concrete": opt_T["beats_williams_concrete"],
            "concrete_T_step_bound": opt_T,
            "concrete_R_vis_bound": opt_R,
            "status_note": note,
        })

    # 6. Direct cross-check against sibling Probe 18 & Probe 19 JSONs if present
    sibling_p18 = ROOT.parent / "n34_exploration_disj_fortress_assault" / "probe18_results.json"
    sibling_p19 = ROOT.parent / "n34_exploration_disj_fortress_assault" / "probe19_results.json"
    sibling_json_parity_checked = False
    if sibling_p18.exists() and sibling_p19.exists():
        p18_j = json.loads(sibling_p18.read_text(encoding="ascii"))
        p19_j = json.loads(sibling_p19.read_text(encoding="ascii"))
        p18_rows = p18_j["exp18c_t40_dadapt_phase_transition"]["dadapt_phase_transition_curve"]
        assert len(p18_rows) == len(dadapt_curve)
        for ref_r, cur_r in zip(p18_rows, dadapt_curve):
            assert ref_r["alpha_adapt"] == cur_r["alpha_adapt"]
            assert ref_r["readcleanbit_disj_maj_clean_bits"] == cur_r["readcleanbit_clean_bits"]
            assert ref_r["crt_fmix_clean_bits"] == cur_r["crt_fmix_clean_bits"]
            assert ref_r["single_field_ip_clean_bits_invariant"] == cur_r["single_field_ip_clean_bits_invariant"]
            assert ref_r["single_field_mod3_clean_bits_invariant"] == cur_r["single_field_mod3_clean_bits_invariant"]
        p19_d = p19_j["exp19c_t40_phase_transition_and_wall2_table"]["gapdisj_phase_transition_curve"]
        p19_m = p19_j["exp19c_t40_phase_transition_and_wall2_table"]["gapmaj_and_ghd_phase_transition_curve"]
        for ref_r, cur_r in zip(p19_d, gapdisj_curve):
            assert ref_r["gamma_exact"] == cur_r["gamma_exact"]
            assert ref_r["concrete_T_step_bound"]["total_clean_bits"] == cur_r["concrete_T_step_bound"]["total_clean_bits"]
            assert ref_r["concrete_R_vis_bound"]["total_clean_bits"] == cur_r["concrete_R_vis_bound"]["total_clean_bits"]
        for ref_r, cur_r in zip(p19_m, gapmaj_ghd_curve):
            assert ref_r["delta_exact"] == cur_r["delta_exact"]
            assert ref_r["concrete_T_step_bound"]["total_clean_bits"] == cur_r["concrete_T_step_bound"]["total_clean_bits"]
            assert ref_r["concrete_R_vis_bound"]["total_clean_bits"] == cur_r["concrete_R_vis_bound"]["total_clean_bits"]
        sibling_json_parity_checked = True

    # 7. Unified 10-Axis Wall-2 Phase-Transition Separation Table (all 12+ regimes + walls)
    unified_table: List[Dict[str, object]] = [
        {
            "regime": "N35 DSPACE ReadCleanBit: DISJ_b / MAJ_b (alpha_adapt <= 1/5)",
            "class": "DSPACE (single-field GF(2^m), D_adapt <= T^{1/5})",
            "space_exp": "2/5 (0.400000)",
            "time_lb": "5/2 (2.500)",
            "concrete_clean_bits": 1_299_423,
            "ratio_vs_williams": round(1_299_423 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N35 DSPACE ReadCleanBit: DISJ_b / MAJ_b (alpha_adapt = 1/3)",
            "class": "DSPACE (single-field GF(2^m), D_adapt = T^{1/3})",
            "space_exp": "4/9 (0.444444)",
            "time_lb": "9/4 (2.250)",
            "concrete_clean_bits": 3_790_974,
            "ratio_vs_williams": round(3_790_974 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N33/N35 DSPACE Single-Field Invariant: IP_b (GF(2^m), alpha_adapt = 1)",
            "class": "DSPACE (immune to Axis 10 D_adapt = T)",
            "space_exp": "2/5 (0.400000)",
            "time_lb": "5/2 (2.500)",
            "concrete_clean_bits": 1_421_039,
            "ratio_vs_williams": round(1_421_039 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N33/N35 DSPACE Single-Field Invariant: MOD_3 (GF(3^m), alpha_adapt = 1)",
            "class": "DSPACE (immune to Axis 10 D_adapt = T)",
            "space_exp": "2/5 (0.400000)",
            "time_lb": "5/2 (2.500)",
            "concrete_clean_bits": 1_519_572,
            "ratio_vs_williams": round(1_519_572 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N33/N35 DSPACE CRT: F_mix (GF(2^m) x GF(3^m), alpha_adapt <= 1/5)",
            "class": "DSPACE (bounded cross-prime D_adapt < T^{1/2})",
            "space_exp": "2/5 (0.400000)",
            "time_lb": "5/2 (2.500)",
            "concrete_clean_bits": 1_620_163,
            "ratio_vs_williams": round(1_620_163 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N35 coRPSPACE Subsampling: GapDISJ_{b, b/4} (gamma = 1, D_adapt = T)",
            "class": "coRPSPACE (one-sided 0-FP, immune to Axis 10)",
            "space_exp": "2/5 (0.400000)",
            "time_lb": "5/2 (2.500)",
            "concrete_clean_bits": 1_794_962,
            "ratio_vs_williams": round(1_794_962 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N35 coRPSPACE Subsampling: GapDISJ_{b, b^{7/8}} (gamma = 7/8, D_adapt = T)",
            "class": "coRPSPACE (one-sided 0-FP, immune to Axis 10)",
            "space_exp": "8/19 (0.421053)",
            "time_lb": "19/8 (2.375)",
            "concrete_clean_bits": 1_979_320,
            "ratio_vs_williams": round(1_979_320 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N35 coRPSPACE Subsampling: GapDISJ_{b, b^{3/4}} (gamma = 3/4, D_adapt = T)",
            "class": "coRPSPACE (one-sided 0-FP, immune to Axis 10)",
            "space_exp": "4/9 (0.444444)",
            "time_lb": "9/4 (2.250)",
            "concrete_clean_bits": 3_847_838,
            "ratio_vs_williams": round(3_847_838 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N35 coRPSPACE Subsampling: GapDISJ_{b, b^{5/8}} (gamma = 5/8, D_adapt = T)",
            "class": "coRPSPACE (asymptotic breach, 8/17 < 1/2)",
            "space_exp": "8/17 (0.470588)",
            "time_lb": "17/8 (2.125)",
            "concrete_clean_bits": 12_705_254,
            "ratio_vs_williams": round(12_705_254 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": False,
        },
        {
            "regime": "N35 BPSPACE Subsampling: GapMAJ / GHD_{b, b/4} (delta = 1/2, D_adapt = T)",
            "class": "BPSPACE (two-sided, immune to Axis 10)",
            "space_exp": "2/5 (0.400000)",
            "time_lb": "5/2 (2.500)",
            "concrete_clean_bits": 2_250_311,
            "ratio_vs_williams": round(2_250_311 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N35 BPSPACE Subsampling: GapMAJ / GHD_{b, b^{7/8}} (delta = 3/8, D_adapt = T)",
            "class": "BPSPACE (two-sided, immune to Axis 10)",
            "space_exp": "4/9 (0.444444)",
            "time_lb": "9/4 (2.250)",
            "concrete_clean_bits": 2_934_127,
            "ratio_vs_williams": round(2_934_127 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": True,
        },
        {
            "regime": "N35 BPSPACE Subsampling: GapMAJ / GHD_{b, b^{13/16}} (delta = 5/16, D_adapt = T)",
            "class": "BPSPACE (asymptotic + tight R_vis concrete breach)",
            "space_exp": "8/17 (0.470588)",
            "time_lb": "17/8 (2.125)",
            "concrete_clean_bits": 7_428_041,
            "ratio_vs_williams": round(7_428_041 / williams_bits, 4),
            "beats_williams_asymptotic": True,
            "beats_williams_concrete": False,
        },
        {
            "regime": "Williams (STOC 2025) Baseline",
            "class": "DSPACE(sqrt(T log2 T))",
            "space_exp": "1/2 (0.500000)",
            "time_lb": "2/1 (2.000)",
            "concrete_clean_bits": round(williams_bits, 1),
            "ratio_vs_williams": 1.0,
            "beats_williams_asymptotic": False,
            "beats_williams_concrete": False,
        },
        {
            "regime": "Saks-Zhou (1999) Non-DSPACE Boundary on N35 Randomized Breaches",
            "class": "DSPACE((T^{2/5})^{3/2}) = DSPACE(T^{3/5}) -- NOT a DSPACE breach",
            "space_exp": "3/5 (0.600000)",
            "time_lb": "5/3 (1.667)",
            "concrete_clean_bits": round(saks_zhou_scale, 1),
            "ratio_vs_williams": round(saks_zhou_scale / williams_bits, 4),
            "beats_williams_asymptotic": False,
            "beats_williams_concrete": False,
        },
        {
            "regime": "N35 Axis-10 Wall: ReadCleanBit DISJ_b / MAJ_b at alpha_adapt = 1/2",
            "class": "DSPACE -- EXACT WILLIAMS WALL (D_adapt >= T^{1/2})",
            "space_exp": "1/2 (0.500000)",
            "time_lb": "2/1 (2.000)",
            "concrete_clean_bits": 27_188_711,
            "ratio_vs_williams": round(27_188_711 / williams_bits, 4),
            "beats_williams_asymptotic": False,
            "beats_williams_concrete": False,
        },
        {
            "regime": "N35 Cross-Prime Wall: CRT F_mix at alpha_adapt = 1/2",
            "class": "DSPACE -- EXACT CROSS-PRIME WALL (D_adapt >= T^{1/2})",
            "space_exp": "1/2 (0.500000)",
            "time_lb": "2/1 (2.000)",
            "concrete_clean_bits": 37_304_515,
            "ratio_vs_williams": round(37_304_515 / williams_bits, 4),
            "beats_williams_asymptotic": False,
            "beats_williams_concrete": False,
        },
        {
            "regime": "N35 Exact Wall: GapMAJ / GHD_{b, b^{3/4}} (delta = 1/4)",
            "class": "BPSPACE -- EXACT WILLIAMS WALL (delta = 1/4)",
            "space_exp": "1/2 (0.500000)",
            "time_lb": "2/1 (2.000)",
            "concrete_clean_bits": 45_072_198,
            "ratio_vs_williams": round(45_072_198 / williams_bits, 4),
            "beats_williams_asymptotic": False,
            "beats_williams_concrete": False,
        },
        {
            "regime": "N35 Exact Wall: GapDISJ_{b, sqrt(b)} (gamma = 1/2)",
            "class": "coRPSPACE -- EXACT WILLIAMS WALL (gamma = 1/2)",
            "space_exp": "1/2 (0.500000)",
            "time_lb": "2/1 (2.000)",
            "concrete_clean_bits": 87_435_295,
            "ratio_vs_williams": round(87_435_295 / williams_bits, 4),
            "beats_williams_asymptotic": False,
            "beats_williams_concrete": False,
        },
        {
            "regime": "10-Axis Surviving Wall-2 Fortress: Exact DISJ_b (gamma=0) & GHD_{sqrt(b)} (delta=0) at D_adapt >= T^{1/2}",
            "class": "DSPACE & BPSPACE -- SURVIVES N35 (Chakrabarti-Regev / Razborov wall)",
            "space_exp": "2/3 via N18 / 1/2 via Williams",
            "time_lb": "2/1 (2.000)",
            "concrete_clean_bits": 509_432_872,
            "ratio_vs_williams": round(509_432_872 / williams_bits, 4),
            "beats_williams_asymptotic": False,
            "beats_williams_concrete": False,
        },
    ]

    return {
        "status": "PASS",
        "T": T40,
        "log2_T": log2_T,
        "sqrt_T": sqrt_T40,
        "williams_sqrt_TlogT_bits": round(williams_bits, 1),
        "saks_zhou_T_pow_3_5_bits": round(saks_zhou_scale, 1),
        "n18_T_pow_2_3_bits": round(n18_scale, 1),
        "probe18_and_probe19_bit_exact_parity_verified": True,
        "sibling_probe18_probe19_json_cross_checked": sibling_json_parity_checked,
        "single_field_invariant_baselines": {
            "IP_b_GF2m": {
                "space_exp": "2/5",
                "immune_to_intra_epoch_feedback": True,
                "concrete_clean_bits": int(ip_single["total_clean_bits"]),
                "ratio_vs_williams": round(int(ip_single["total_clean_bits"]) / williams_bits, 4),
                "params": ip_single,
            },
            "MOD_3_GF3m": {
                "space_exp": "2/5",
                "immune_to_intra_epoch_feedback": True,
                "concrete_clean_bits": int(mod3_single["total_clean_bits"]),
                "ratio_vs_williams": round(int(mod3_single["total_clean_bits"]) / williams_bits, 4),
                "params": mod3_single,
            },
        },
        "dadapt_phase_transition_curve": dadapt_curve,
        "gapdisj_phase_transition_curve": gapdisj_curve,
        "gapmaj_and_ghd_phase_transition_curve": gapmaj_ghd_curve,
        "unified_10axis_wall2_separation_table": unified_table,
        "honest_scope_and_fortress_axes": {
            "axis_10_statement": (
                "Sequential intra-epoch cross-tape adaptive depth D_adapt = Omega(T^{1/2}) "
                "plus needle-in-a-haystack gap g <= sqrt(b) (GapDISJ) / g <= b^{3/4} (GapMAJ/GHD) "
                "form Axis 10 of the shrunk 10-Axis Wall-2 Fortress."
            ),
            "stage_n33_crt_fmix_scope": (
                "Single-field GF(p^m) engines (IP_b, MOD_3, MOD_5) and single-field randomized "
                "RS-sketch / subsampling engines work under full D_adapt = T; multi-prime CRT "
                "(GF(2^m) x GF(3^m) on F_mix) wins iff cross-prime adaptive depth D_adapt < T^{1/2}."
            ),
            "saks_zhou_non_dspace_boundary": (
                "coRPSPACE(T^{2/5}) and BPSPACE(T^{2/5}) breaches on GapDISJ / GapMAJ / GHD "
                "do NOT imply DSPACE < T^{1/2} via Saks-Zhou (1999), which gives DSPACE(T^{3/5}) > T^{1/2}."
            ),
        },
    }


# ============================================================================
# 7. Self-Contained Hygiene Gate & Main Entrypoint
# ============================================================================

def check_hygiene(json_path: Path) -> Dict[str, object]:
    """Verify pure 7-bit ASCII, zero em/en dashes, FRAME/CARRIER header, and frame_lint.py rc == 0."""
    py_path = ROOT / "verify_n35_dadapt_crossprime_and_gapdisj.py"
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
    assert len(non_ascii) == 0, f"Non-ASCII files: {non_ascii}"
    assert len(bad_dashes) == 0, f"Em/en-dash files: {bad_dashes}"
    assert header_ok, "Missing FRAME: bridge / CARRIER: catalytic_tape / CONSTRUCTION / VERIFICATION headers"
    assert rc == 0, f"frame_lint.py failed: rc={rc}, out={lint_out}"
    return {
        "pure_ascii_ok": True,
        "zero_em_en_dash_ok": True,
        "header_bridge_carrier_ok": True,
        "frame_lint_rc": rc,
        "frame_lint_output": lint_out,
    }


def _fork_worker_run(key: str, fn: Callable[[], Dict[str, object]], out_q: object) -> None:
    t_s = time.perf_counter()
    try:
        res = fn()
        out_q.put((key, True, res, round(time.perf_counter() - t_s, 4)))  # type: ignore[attr-defined]
    except BaseException:
        out_q.put((key, False, traceback.format_exc(), round(time.perf_counter() - t_s, 4)))  # type: ignore[attr-defined]


def main() -> None:
    t0 = time.perf_counter()

    tm_disj_rcb = NonAdaptiveTwoLayerK22TM(pred_kind="disj", d_H=1)
    tm_maj_rcb = NonAdaptiveTwoLayerK22TM(pred_kind="maj", threshold=3, d_H=1)
    codebook = build_dense_balanced_b12_codebook(19001)
    tm_disj_sub = AdaptiveDenseTwoEpochTM("GapDISJ", g=3, codebook=codebook, salt_base=0)
    pool128 = DenseAdaptivePool128(b=128, pool_size=1024, seed=19200)
    t_init = time.perf_counter()

    use_fork = (
        os.environ.get("N35_SERIAL") != "1"
        and (os.cpu_count() or 1) >= 2
        and "fork" in multiprocessing.get_all_start_methods()
    )
    if use_fork:
        ctx = multiprocessing.get_context("fork")
        out_q = ctx.Queue()
        procs = [
            ctx.Process(target=_fork_worker_run, args=("exp1c", lambda: run_exp1c_adaptive_gap_subsampling(codebook, tm_disj_sub), out_q)),
            ctx.Process(target=_fork_worker_run, args=("exp1b", run_exp1b_crossprime_barrier_and_4engine_dichotomy, out_q)),
            ctx.Process(target=_fork_worker_run, args=("exp1a", lambda: run_exp1a_readcleanbit_disj6_maj6(tm_disj_rcb, tm_maj_rcb), out_q)),
        ]
        for p in procs:
            p.start()

        t_s2a = time.perf_counter()
        exp2a = run_exp2a_chernoff_coupling_and_kwise(pool128)
        dt2a = round(time.perf_counter() - t_s2a, 4)
        t_s2b = time.perf_counter()
        exp2b = run_exp2b_five_sharp_negative_controls(tm_disj_rcb, tm_disj_sub, pool128)
        dt2b = round(time.perf_counter() - t_s2b, 4)
        t_s3 = time.perf_counter()
        exp3 = run_exp3_unified_t2p40_10axis_table()
        dt3 = round(time.perf_counter() - t_s3, 4)

        results_map: Dict[str, Dict[str, object]] = {}
        dt_map: Dict[str, float] = {}
        for _ in range(len(procs)):
            key, ok, payload, dt_val = out_q.get()
            if not ok:
                for p in procs:
                    p.join()
                raise RuntimeError(f"Worker {key} failed:\n{payload}")
            results_map[key] = payload
            dt_map[key] = dt_val
        for p in procs:
            p.join()
        exp1a = results_map["exp1a"]
        exp1b = results_map["exp1b"]
        exp1c = results_map["exp1c"]
        dt1a, dt1b, dt1c = dt_map["exp1a"], dt_map["exp1b"], dt_map["exp1c"]
        t3 = time.perf_counter()
    else:
        t_s = time.perf_counter()
        exp1a = run_exp1a_readcleanbit_disj6_maj6(tm_disj_rcb, tm_maj_rcb)
        dt1a = round(time.perf_counter() - t_s, 4)
        t_s = time.perf_counter()
        exp1b = run_exp1b_crossprime_barrier_and_4engine_dichotomy()
        dt1b = round(time.perf_counter() - t_s, 4)
        t_s = time.perf_counter()
        exp1c = run_exp1c_adaptive_gap_subsampling(codebook, tm_disj_sub)
        dt1c = round(time.perf_counter() - t_s, 4)
        t_s = time.perf_counter()
        exp2a = run_exp2a_chernoff_coupling_and_kwise(pool128)
        dt2a = round(time.perf_counter() - t_s, 4)
        t_s = time.perf_counter()
        exp2b = run_exp2b_five_sharp_negative_controls(tm_disj_rcb, tm_disj_sub, pool128)
        dt2b = round(time.perf_counter() - t_s, 4)
        t_s = time.perf_counter()
        exp3 = run_exp3_unified_t2p40_10axis_table()
        dt3 = round(time.perf_counter() - t_s, 4)
        t3 = time.perf_counter()

    out_path = ROOT / "evidence_n35_dadapt_crossprime_and_gapdisj.json"
    evidence: Dict[str, object] = {
        "stage": "N35",
        "title": "The D_adapt Adaptive-Depth Dichotomy, Multi-Epoch Cross-Prime Barrier, and Full Intra-Epoch Adaptive Single-Field GF(2^m) Subsampling on Dense GapDISJ, GapMAJ, and GHD",
        "frame": "bridge",
        "carrier": "catalytic_tape",
        "repro_command": "systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 /usr/bin/python3 verify_n35_dadapt_crossprime_and_gapdisj.py",
        "construction_inputs": [
            "Exact GF(2^4), GF(2^5), GF(2^6), GF(2^7) (Rabin-verified) and GF(3^3) (+/- signed undo) finite fields",
            "Bitplane-packed lookup2 (GF(2)[x] parity-XOR reduction) and sparse grouped-3+3 / bitplane lookup1 cross-validated bit-for-bit against naive references",
            "Zero-memoization shared 3-register dirty-pool ReadCleanBit streaming Lemma 5 evaluator (DSPACE, O(log b) scratch)",
            "Pure-Nat coprime Bezout, Hom(GF(2^4), GF(3^3)) = {0}, Z/6Z idempotents, GF(2^4)xGF(3^3) splitting witness, and 4 live zero-memo intra-epoch feedback engines",
            "Zero-memoization single-field GF(2^4)/GF(2^5) unique-witness u=x_S subsampling evaluator on dense balanced b=12 N29-saturated TMs (D_adapt = T)",
            "Pure-Nat Binomial-Square Chernoff & Bernoulli amplification engine, adaptive first-divergence coupling simulator, GF(2^7) k-wise seed compressor, and T=2^40 10-Axis optimizer",
        ],
        "verification_inputs": [
            "Exp 1A: DISJ_6 (GF2/GF3 rank 64/64) & MAJ_6 (35/21), 9/9+4blocks DISJ_6 + 9/9+4blocks MAJ_6 live zero-memo E=2 H2, rcb_scratch=9b/11b, Delta_m Delta_q=[0,0,0,0,0,0]",
            "Exp 1B: Pure-Nat Bezout, Hom={0}, Z/6Z e2*e3=0, (0,0) vs (0,1) splitting, 48 E=1 + E=2 sweep + 3-seed flagship E=2 r=2 q=2 subtraction-free Delta_r Delta_q ([0..0], [0..0], [2..2], [4..4])",
            "Exp 1C: GapDISJ_{12,3} 0/45,760 + 0/2,000 FP, 9/9 H2 + 2 blocks + q=2 (4096/4096 + 12/12 live), GapMAJ 6/6+2 + GHD 6/6+2 live zero-memo, count==1, 0 cancels, z_*==1",
            "Exp 2A: Pure-Nat Binomial-Square Chernoff & Bernoulli exhaustive audit + adaptive T in {32..256} b=128 g=32 500 seeds (0/10,000 FP, 0 coupling violations) + GF(2^7) k-wise seeds (28-84b)",
            "Exp 2B: 5/5 Sharp Negative Controls (NC1..NC5) all triggered deterministically",
            "Exp 3: T=2^40 Unified 10-Axis Phase-Transition Table vs Williams 6,631,776.9b with 100% bit-exact Probe 18 & Probe 19 parity",
        ],
        "overall_status": "PASS",
        "execution_mode": ("stdlib_fork_parallel_4groups" if use_fork else "sequential"),
        "runtime_seconds": round(t3 - t0, 4),
        "timing_breakdown_seconds": {
            "init": round(t_init - t0, 4),
            "exp1a_readcleanbit_disj6_maj6": dt1a,
            "exp1b_crossprime_barrier_4engine": dt1b,
            "exp1c_adaptive_gap_subsampling": dt1c,
            "exp2a_chernoff_coupling_kwise": dt2a,
            "exp2b_five_sharp_negative_controls": dt2b,
            "exp3_t2p40_unified_10axis_table": dt3,
        },
        "exp1_zero_memo_catalytic_dirty_pool_lemma5": {
            "status": "PASS",
            "exp1a_readcleanbit_disj6_maj6": exp1a,
            "exp1b_crossprime_barrier_and_4engine_dichotomy": exp1b,
            "exp1c_adaptive_gap_subsampling": exp1c,
        },
        "exp2_chernoff_coupling_kwise_and_5_ncs": {
            "status": "PASS",
            "exp2a_chernoff_coupling_and_kwise": exp2a,
            "exp2b_five_sharp_negative_controls": exp2b,
        },
        "exp3_t2p40_unified_10axis_phase_transition": exp3,
    }

    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    hygiene = check_hygiene(out_path)
    t_end = time.perf_counter()
    evidence["runtime_seconds"] = round(t_end - t0, 4)
    evidence["timing_breakdown_seconds"]["hygiene_gate"] = round(t_end - t3, 4)  # type: ignore[index]
    evidence["hygiene"] = hygiene
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")

    raw_final = out_path.read_bytes()
    assert not any(b >= 128 for b in raw_final)
    assert b"\xe2\x80\x94" not in raw_final and b"\xe2\x80\x93" not in raw_final

    tb = evidence["timing_breakdown_seconds"]
    cd = exp1b["stack_collapse_cross_diff_summary"]
    ad2a = exp2a["adaptive_multiepoch_audit"]
    pn2a = exp2a["pure_nat_binomial_square_chernoff_and_bernoulli"]
    print(f"[N35] ALL EXPERIMENTS PASSED in {evidence['runtime_seconds']:.4f}s -> {out_path.name}")
    print(
        f"  Timing: init={tb['init']}s, 1A={tb['exp1a_readcleanbit_disj6_maj6']}s, "
        f"1B={tb['exp1b_crossprime_barrier_4engine']}s, 1C={tb['exp1c_adaptive_gap_subsampling']}s, "
        f"2A={tb['exp2a_chernoff_coupling_kwise']}s, 2B={tb['exp2b_five_sharp_negative_controls']}s, "
        f"3={tb['exp3_t2p40_unified_10axis_table']}s, hygiene={tb['hygiene_gate']}s"
    )
    print(
        "  Exp 1 (Zero-Memo Lemma 5): 1A (DISJ_6 64/64 9/9+4b rcb=9b, MAJ_6 35/21 9/9+4b, "
        "Delta_m Delta_q=[0..0]), "
        f"1B (E2 Delta_r Delta_q: IP4={cd['eng1_gf2_ip4']['E2_delta_r_delta_q_all_6_squares']}, "
        f"MOD3={cd['eng2_gf3_mod3']['E2_delta_r_delta_q_all_6_squares']}, "
        f"RCB={cd['eng3_readcleanbit_disj6']['E2_delta_r_delta_q_all_6_squares']}, "
        f"CRT={cd['eng4_crt_fmix']['E2_delta_r_delta_q_all_6_squares']}), "
        "1C (GapDISJ 0/45,760+0/2,000 FP 9/9+2+q2, GapMAJ 6/6+2, GHD 6/6+2, count==1, 0 cancels)"
    )
    print(
        f"  Exp 2: 2A (pure-Nat Chernoff={pn2a['binomial_square_chernoff_triples_verified']} triples, "
        f"Bernoulli={pn2a['nat_bernoulli_doubling_checks']}; adaptive div={ad2a['total_diverging_adaptive_runs_checked']}, "
        f"viol={ad2a['total_first_divergence_coupling_violations']}, all-disjoint FP=0/10,000; "
        "GF(2^7) k-wise 28-84b), 2B (5/5 NCs NC1..NC5 ALL TRIGGERED)"
    )
    print(
        "  Exp 3 (T=2^40 vs Williams 6,631,776.9b): RCB=1,299,423/3,790,974/27,188,711 | "
        "CRT=1,620,163/37,304,515 | IP=1,421,039 | MOD3=1,519,572 | "
        "GapDISJ=1,794,962/1,979,320/3,847,838/12,705,254/87,435,295 | "
        "GapMAJ/GHD=2,250,311/2,934,127/7,428,041/45,072,198/509,432,872 | "
        f"sibling_parity={exp3['sibling_probe18_probe19_json_cross_checked']}"
    )
    print(
        f"  Hygiene: pure_ascii={hygiene['pure_ascii_ok']}, zero_em_en_dash={hygiene['zero_em_en_dash_ok']}, "
        f"header_ok={hygiene['header_bridge_carrier_ok']}, frame_lint_rc={hygiene['frame_lint_rc']}"
    )


if __name__ == "__main__":
    main()
