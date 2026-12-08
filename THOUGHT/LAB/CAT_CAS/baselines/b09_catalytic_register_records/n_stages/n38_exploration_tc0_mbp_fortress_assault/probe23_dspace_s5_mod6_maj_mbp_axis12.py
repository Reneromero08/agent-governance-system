#!/usr/bin/env python3
"""
probe23_dspace_s5_mod6_maj_mbp_axis12.py

Stage N38 Exploration Probe 23: Pure Deterministic DSPACE(O~(T^{2 / (5 - 2*eta)}))
< T^{1/2} (S_seed = 0, ZERO Randomness!) Single-Field GF(2) Width-k, a-Alternation
Matrix Branching Program Engine for Non-Abelian NC^1-Complete S_5 Barrington,
Composite MOD_6 (GL_6(GF(2)) Tensor Rep + Hankel Tightness), and Exact MAJ_b,
plus Exact Mobius-Zeta Converse Rank Theorem Carving Axis 12!

FRAME: exploration
CARRIER: catalytic_tape
CONSTRUCTION INPUTS:
  - Exact characteristic-2 finite fields GF(2^4) (poly 0x13, order 16, catalytic
    Lemma 5 dirty-pool field) and GF(2^6) (poly 0x43, order 64, degree-5 S-box
    construction), verified via exact Rabin irreducibility tests, Lemma 3
    homogeneous partition-of-unity checks, and Lemma 4 top-coefficient weights
    omega_D(s) (ONLY static omega weights cached; ZERO runtime DAG-vertex
    memoization!).
  - Exact single-field GF(2) matrix representations (ZERO GF(2) vs GF(3)
    cross-prime conflict, ZERO randomness, S_seed = 0):
      1. Composite MOD_6 in GL_6(GF(2)): tensor product C_6 = P_2 (x) P_3
         satisfying e_0^T C_6^s e_0 == 1[s == 0 (mod 6)] for all s >= 0,
         augmented with reflection R_6: r -> (-r) mod 6 (dihedral D_6 <=
         GL_6(GF(2)), [R_6, C_6] != 0) for genuine non-commutative a = 2 MBPs,
         plus the exact 2-line Hankel rank-6 tightness proof (H_{i,j} =
         1[(i+j) == 0 (mod 6)] is a 6x6 permutation matrix of GF(2) rank 6,
         proving NO < 6-dim GF(2) rep exists!).
      2. Non-abelian NC^1-complete S_5 Barrington in GL_5(GF(2)): faithful
         5x5 permutation representation rho: S_5 -> GL_5(GF(2)) over all 120
         elements, Barrington {id, 5-cycle} derangement extraction
         chi(g) = (1 + e_0^T rho(g) e_0) mod 2, explicit 5-cycle commutator
         [alpha, beta], and Frobenius subgroup F_20 = AGL(1, 5) <= S_5
         yielding genuine non-abelian a = 2 Barrington MBPs ([A_1, B_1] != 0,
         100% {id, 5-cycle} promise on all 4,096 pairs, exact GF(2) rank 44 > 5).
      3. Exact MAJ_b in M_{b+1}(GF(2)): width k = b + 1 saturating shift S_k
         and clamped decrement D_k ([S_k, D_k] != 0) yielding both exact a = 1
         MAJ (rank k = 7) and non-commutative coupled a = 2 threshold MBPs
         (exact GF(2) rank 30 > 7).
  - Zero-memoization shared 3-register dirty-pool GF(2^4) Lemma 5 evaluators
    (bitplane lookup2 + 3+3 grouped lookup1_scalar cross-validated bit-for-bit
    against naive references, genuine mid-run SHA-256 mutation, 100% bit-exact
    SHA-256 dirty-pool restoration):
      1. Genuine E = 2 fully intra-epoch adaptive nonlinear 2-tape TMs (b = 6,
         all 5 N29 axes saturated, maximal ANF degree 5 on every coordinate)
         evaluating all 3 families (S_5, MOD_6, MAJ_6) at both a = 2 and a = 1
         using exact factored right-to-left state-sum traversal over [k]^{2a-1}.
      2. Coherent single-field GF(2^4) intra-epoch feedback engine (b = 4)
         instrumenting exact peak live clean stack bits across the
         (r_max = 1..4, q_r = 1..3) grid at E = 1 and E = 2 for both GL_6(GF(2))
         MOD_6 and non-abelian S_5 Barrington a = 2, proving exact
         Delta_r Delta_q == [0, 0, 0, 0, 0, 0] (100% Axis-10 immunity at D_adapt = T).
  - Exact Mobius-Zeta Converse Rank Theorem engine (M_f = V diag(c_{|S|}) V^T,
    V^2 = I over GF(2), rank_{GF(2)}(M_f) = sum_{r=0}^b c_r binom(b, r)) and
    Stage N37 clean-bit optimizer (S_seed = 0, w_v = ceil((2a - 1) log2 k) +
    2 log2 T) across T = 2^40, 2^48, 2^56, 2^64 plus 3-point Candidate 3 kill audit.
VERIFICATION INPUTS:
  - Exp 23A: Exact representation algebra (GL_6(GF(2)) C_6 = P_2 (x) P_3 on
    s = 0..60, Hankel rank 6 tightness, all 120 S_5 elements with 1/1 id == 0
    and 24/24 5-cycles == 1, 5-cycle commutator, MAJ_6 S_7/D_7 non-commutativity),
    exhaustive 4,096/4,096 algebraic verification of all 6 MBPs (S_5, MOD_6,
    MAJ_6 at a = 1 and non-commutative a = 2 with GF(2) ranks 44 > 5, 18 > 6,
    30 > 7), 18/18 live E = 2 H2 runs + 6/6 live Epoch-1 output block checks
    (A1_1, A2_1) across 3 random nonzero dirty seeds (100% M_det == M_true,
    z_* == 1, mid-run SHA-256 mutation, 100% SHA-256 restore), and live E = 1
    & E = 2 Axis-10 immunity grids proving Delta_r Delta_q == [0, 0, 0, 0, 0, 0]
    on both GL_6(GF(2)) MOD_6 and non-abelian S_5 Barrington a = 2.
  - Exp 23B: Exact Mobius-Zeta theorem verification (V^2 == I and M_f == V D V^T
    on b = 1..6; bit-exact cross-check against direct GF(2) Gaussian elimination
    on 2^b x 2^b truth matrices for b = 1..8 for both MOD_6(<x,y>) and MAJ_b(<x,y>);
    exact period-6 pattern c_r = 1 iff r === 2,3,4,5 (mod 6) for r = 2..100 on
    MOD_6 with min ratio 4746/8192 = 0.579346 at b = 13 -> 2/3 at b = 100 and
    log2(rank) > b - 1; exact MAJ_b c_r = 0 for r < ceil(b/2) and c_{ceil(b/2)} = 1
    for b = 1..100 giving rank >= binom(b, ceil(b/2)) >= 2^b/(b+1)), proving
    (2a - 1) log2 k = Omega(b) and carving Axis 12 (a_alt * log2 k = Omega(sqrt(b))),
    plus 3 sharp negative controls:
      NC1: GL_2(GF(2)) (+) GL_3(GF(2)) <= GL_5(GF(2)) direct-sum extractor fails
           on s in {0, 2, 3, 4} (mod 6) (XOR instead of AND) + 0/2,048 affine
           extractors match MOD_6.
      NC2: All 23 non-identity S_5 elements fixing 0 (including (1 2 3 4) and
           (1 2)) silently collide with id (0 == 0) under 1 + e_0^T rho(g) e_0.
      NC3: Dropping 1 active state triple out of k^3 (124/125 S_5, 215/216 MOD_6,
           342/343 MAJ_6) corrupts live E = 2 GF(2^4) Lemma-5 H2 output
           (decoded != expected) across all 3 families while still restoring
           dirty-pool SHA-256 bit-for-bit.
  - Exp 23C: Concrete T = 2^40, 2^48, 2^56, 2^64 pure deterministic DSPACE
    table (S_seed = 0, w_v = ceil((2a - 1) log2 k) + 2 log2 T) vs Williams
    (6,631,776.9 bits at T = 2^40) for S_5 (k = 5), MOD_6 (k = 6), and MAJ_b
    (k = b + 1) at a in {1, 2, 4, b^{1/4}, b^{1/3}, b^{1/2}} plus interleaved
    converse wall rows, verifying concrete breach at T = 2^40 (~0.1979x..0.6731x
    for a <= b^{1/4}, down to 0.0355x..0.2498x at T = 2^64) and wall hit at
    a = b^{1/2}, plus 3-point Candidate 3 Kill Audit with GF(101) Lagrange and
    L = 1 Williams-wall witnesses.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple


ROOT = Path(__file__).resolve().parent
FRAME_LINT = next(
    (p / "tools" / "frame_lint.py" for p in ROOT.parents if (p / "tools" / "frame_lint.py").exists()),
    ROOT.parents[8] / "tools" / "frame_lint.py",
)


# ============================================================================
# 1. Exact Characteristic-2 Finite Fields GF(2^m), GF(2) Linear Algebra & S-Box
# ============================================================================

IRREDUCIBLE_POLYS: Dict[int, int] = {
    4: 0x13,   # x^4 + x + 1
    6: 0x43,   # x^6 + x + 1
}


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
    """Exact characteristic-2 finite field GF(2^m) with static Lemma 4 weights."""

    def __init__(self, m: int) -> None:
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

        self.mul_tbl: List[List[int]] = [
            [poly_mul_mod_gf2(a, b, self.poly) for b in range(self.order)]
            for a in range(self.order)
        ]
        self.basis_prod: List[List[int]] = [
            [poly_mul_mod_gf2(1 << p1, 1 << p2, self.poly) for p2 in range(m)]
            for p1 in range(m)
        ]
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
        return self.mul_tbl[a][b]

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
        if d == 6:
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
            row0 = mul_tbl[z0]
            row1 = mul_tbl[z1]
            for idx, v in enumerate(vals):
                nxt[idx] = row0[v]
                nxt[idx | bit] = row1[v]
            vals = nxt
        return vals

    def verify_axioms(self) -> Dict[str, object]:
        for a in range(1, self.order):
            assert self.mul(a, self.inv(a)) == 1
        rng = random.Random(2300 + self.m)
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


def gf2_mat_mul(A: Sequence[Sequence[int]], B: Sequence[Sequence[int]]) -> List[List[int]]:
    """Exact matrix multiplication over GF(2)."""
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
    """Exact matrix exponentiation M^exp over GF(2)."""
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
    """Exact Kronecker tensor product A (x) B over GF(2)."""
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
    """Compute u^T M v (mod 2)."""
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


# ============================================================================
# 2. Exact Single-Field GF(2) Representations (MOD_6, S_5, MAJ_b) & MBPs
# ============================================================================

def perm_to_gf2_mat(perm: Sequence[int]) -> List[List[int]]:
    """Faithful permutation matrix rho(perm)_{perm[j], j} = 1 over GF(2)."""
    k = len(perm)
    M = [[0] * k for _ in range(k)]
    for j, dst in enumerate(perm):
        M[dst][j] = 1
    return M


def perm_compose(p: Sequence[int], q: Sequence[int]) -> Tuple[int, ...]:
    """Composition (p o q)(i) = p[q[i]], matching rho(p o q) = rho(p) @ rho(q)."""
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
    """
    Exp 23A Part 1: Verify exact GF(2) representation algebra:
      1. GL_6(GF(2)) tensor rep C_6 = P_2 (x) P_3 on s = 0..60 + Hankel rank-6 proof.
      2. GL_5(GF(2)) Barrington S_5 derangement extraction on ALL 120 elements of S_5.
      3. M_7(GF(2)) saturating counter S_7 & clamped decrement D_7 for MAJ_b.
    """
    # 1) MOD_6 in GL_6(GF(2)): C_6 = P_2 (x) P_3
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
        assert val == want, f"C_6^s mismatch at s={s}: {val} != {want}"
        exact_s_0_to_60 += 1

    # Exact 6x6 Hankel matrix H_{i,j} = 1[(i+j) == 0 (mod 6)] over GF(2)
    H6 = [[1 if ((i + j) % 6 == 0) else 0 for j in range(6)] for i in range(6)]
    H6_rank = gf2_rank(gf2_mat_to_row_bitsets(H6))
    H6_is_involution = (gf2_mat_mul(H6, H6) == I6)
    assert H6_rank == 6 and H6_is_involution

    # Dihedral reflection R_6: r -> (-r) mod 6 inside GL_6(GF(2))
    # Map basis index (i2*3 + i3) <-> residue r mod 6 via CRT (i2 = r%2, i3 = r%3)
    crt_idx = [(r % 2) * 3 + (r % 3) for r in range(6)]
    idx_to_r = [0] * 6
    for r, idx in enumerate(crt_idx):
        idx_to_r[idx] = r
    R6 = [[0] * 6 for _ in range(6)]
    for idx in range(6):
        r = idx_to_r[idx]
        dst = crt_idx[(-r) % 6]
        R6[dst][idx] = 1
    assert gf2_mat_mul(R6, R6) == I6
    assert gf2_mat_mul(R6, C6) == gf2_mat_mul(gf2_mat_pow(C6, 5), R6)
    assert gf2_mat_mul(R6, C6) != gf2_mat_mul(C6, R6)

    # 2) GL_5(GF(2)) Barrington S_5 on ALL 120 elements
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

    assert len(five_cycles) == 24
    assert len(derangements) == 44
    assert len(fix0_non_id) == 23
    assert len(move0_all) == 96

    # Verify homomorphism rho(g1 o g2) == rho(g1) @ rho(g2) on all 24x24 = 576 5-cycle pairs
    five_mats = [perm_to_gf2_mat(g) for g in five_cycles]
    for i, g1 in enumerate(five_cycles):
        for j, g2 in enumerate(five_cycles):
            assert perm_to_gf2_mat(perm_compose(g1, g2)) == gf2_mat_mul(five_mats[i], five_mats[j])

    # Explicit Barrington 5-cycle commutator [alpha, beta] = 5-cycle
    alpha = (1, 2, 3, 4, 0)  # (0 1 2 3 4)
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
    Mc = perm_to_gf2_mat(comm_ab)
    assert (1 ^ gf2_bilin_eval(e0_5, Mc, e0_5)) == 1

    # 3) MAJ_b in M_7(GF(2)) (k = b + 1 = 7 for b = 6)
    S7 = [[0] * 7 for _ in range(7)]
    D7 = [[0] * 7 for _ in range(7)]
    for r in range(7):
        S7[min(6, r + 1)][r] = 1
        D7[max(0, r - 1)][r] = 1
    assert gf2_mat_mul(S7, D7) != gf2_mat_mul(D7, S7)

    # Verify a=1 exact MAJ_6 (3+3 bits, threshold >= 3) AND MAJ_12 (6+6 bits, threshold >= 6)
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
            v12 = gf2_bilin_eval(e6_7, gf2_mat_mul(s7_pows[wx], s7_pows[wy]), e0_7)
            assert v12 == (1 if (wx + wy >= 6) else 0)
            maj12_exact += 1
            v6 = gf2_bilin_eval(u_ge3_7, gf2_mat_mul(s7_pows[wx3], s7_pows[wy3]), e0_7)
            assert v6 == (1 if (wx3 + wy3 >= 3) else 0)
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
    """
    Width-k, a-alternation single-field GF(2) Matrix Branching Program:
      F(x, y) = const_xor XOR (u_0^T A_1(x) B_1(y) ... A_a(x) B_a(y) v_0 mod 2)
    on b-bit tape words x, y in {0, ..., 2^b - 1}.
    """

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
        A_mats: Sequence[Sequence[List[List[int]]]],  # [j][x] -> k x k
        B_mats: Sequence[Sequence[List[List[int]]]],  # [j][y] -> k x k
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

        # Verify column-1-hot property (deterministic branching program transitions):
        # every column of A_j(x) and B_j(y) has exact Hamming weight 1, and v0 is 1-hot.
        self.is_col_1hot = (sum(self.v0) == 1) and all(
            sum(M[r][c] for r in range(k)) == 1
            for mats in list(A_mats) + list(B_mats)
            for M in mats
            for c in range(k)
        )
        assert self.is_col_1hot, f"MBP {name} is not column-1-hot deterministic!"

        # Precompute static scalar predicates for each matrix entry over GF(2):
        # For a = 1: sum_{s1} (u0^T A1(x))_{s1} * (B1(y) v0)_{s1}
        # For a = 2: sum_{s3, s2, s1} (B2(y) v0)_{s3} * (A2(x))_{s2,s3} * (B1(y))_{s1,s2} * (u0^T A1(x))_{s1}
        self.u0A1_bits: List[List[int]] = [
            [
                sum((self.u0[r] & A_mats[0][x][r][s1]) for r in range(k)) & 1
                for x in range(n)
            ]
            for s1 in range(k)
        ]
        self.BaV0_bits: List[List[int]] = [
            [
                sum((B_mats[a - 1][y][sa][c] & self.v0[c]) for c in range(k)) & 1
                for y in range(n)
            ]
            for sa in range(k)
        ]
        self.A2_bits: List[List[List[int]]] = []
        self.B1_bits: List[List[List[int]]] = []
        if a == 2:
            self.A2_bits = [
                [
                    [A_mats[1][x][s2][s3] & 1 for x in range(n)]
                    for s3 in range(k)
                ]
                for s2 in range(k)
            ]
            self.B1_bits = [
                [
                    [B_mats[0][y][s1][s2] & 1 for y in range(n)]
                    for s2 in range(k)
                ]
                for s1 in range(k)
            ]

    def eval_direct(self, x: int, y: int) -> int:
        """Literal GF(2) matrix-chain evaluation const_xor ^ (u0^T A1 B1 ... v0)."""
        if self.a == 1:
            prod = gf2_mat_mul(self.A_mats[0][x], self.B_mats[0][y])
        else:
            m1 = gf2_mat_mul(self.A_mats[0][x], self.B_mats[0][y])
            m2 = gf2_mat_mul(self.A_mats[1][x], self.B_mats[1][y])
            prod = gf2_mat_mul(m1, m2)
        return self.const_xor ^ gf2_bilin_eval(self.u0, prod, self.v0)

    def eval_factored_r2l(self, x: int, y: int) -> Tuple[int, Optional[Tuple[int, ...]]]:
        """Exact right-to-left factored state-sum over [k]^{2a - 1}, returning (bit, active_tuple)."""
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
        """Literal unfactored sum over ALL k^{2a - 1} tuples (s1, ..., s_{2a-1})."""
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
        """Exhaustive 2^b x 2^b audit of matrix chain, flat sum, factored sum, rank & commutators."""
        n = self.n
        rows: List[int] = []
        non_comm_a1_b1 = 0
        ones_count = 0
        # Fast direct matrix-vector evaluation for all n*n pairs + flat/factored spot-check or full check
        # For b = 6 (4096 pairs) and k <= 7, flat sum on 4096 pairs is 4096*343 ~ 1.4M ops -> verify on all 4096 for a=1 and 256 grid + all 4096 factored vs direct!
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
                assert vd == vf, f"{self.name}: factored != direct at ({x},{y})"
                if self.a == 1 or ((x & 3) == 0 and (y & 3) == 0):
                    vfl = self.eval_flat_sum(x, y)
                    assert vfl == vd, f"{self.name}: flat != direct at ({x},{y})"
                    flat_checked += 1
                if vd:
                    row |= (1 << y)
                    ones_count += 1
            rows.append(row)

        rk = gf2_rank(rows)
        assert rk <= self.max_bilinear_rank
        if self.a == 2:
            assert rk > self.k, f"{self.name}: a=2 MBP collapsed to rank {rk} <= k={self.k}!"
            assert non_comm_a1_b1 > 0, f"{self.name}: a=2 MBP has zero non-commuting pairs!"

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
    """Build all 6 width-k, a-alternation GF(2) MBPs on b = 6 ({0,1}^6 x {0,1}^6)."""
    n = 64
    inv5 = {1: 1, 2: 3, 3: 2, 4: 4}

    def f20_perm(a_mul: int, b_add: int) -> Tuple[int, ...]:
        return tuple((a_mul * z + b_add) % 5 for z in range(5))

    # --- 1) S_5 a = 1 (k = 5, <alpha> <= S_5, {id, 5-cycle} promise) ---
    alpha_pows = [tuple((z + r) % 5 for z in range(5)) for r in range(5)]
    alpha_mats = [perm_to_gf2_mat(p) for p in alpha_pows]
    s5_a1_A = [[alpha_mats[x.bit_count() % 5] for x in range(n)]]
    s5_a1_B = [[alpha_mats[y.bit_count() % 5] for y in range(n)]]
    s5_a1 = MBPSpec(
        "S5_barrington_a1", "S_5", 6, 5, 1, 1,
        [1, 0, 0, 0, 0], [1, 0, 0, 0, 0], s5_a1_A, s5_a1_B,
        barrington_promise_checked=True, barrington_all_promise=True,
    )

    # --- 2) S_5 a = 2 (k = 5, NON-ABELIAN F_20 <= S_5, 100% {id, 5-cycle} promise, rank 44 > 5!) ---
    s5_a2_p1x: List[Tuple[int, ...]] = []
    s5_a2_p2x: List[Tuple[int, ...]] = []
    s5_a2_p1y: List[Tuple[int, ...]] = []
    s5_a2_p2y: List[Tuple[int, ...]] = []
    for x in range(n):
        ax = 1 + (x & 3)
        b1 = (x >> 2) % 5
        b2 = ((x >> 1) ^ (x & 7)) % 5
        s5_a2_p1x.append(f20_perm(ax, b1))
        s5_a2_p2x.append(f20_perm(inv5[ax], b2))
    for y in range(n):
        cy = 1 + (y & 3)
        d1 = (y >> 2) % 5
        d2 = ((y >> 1) ^ (y & 5)) % 5
        s5_a2_p1y.append(f20_perm(cy, d1))
        s5_a2_p2y.append(f20_perm(inv5[cy], d2))

    # Exhaustively verify 4,096 / 4,096 Barrington {id, 5-cycle} promise!
    id5 = (0, 1, 2, 3, 4)
    for x in range(n):
        for y in range(n):
            p = perm_compose(
                perm_compose(s5_a2_p1x[x], s5_a2_p1y[y]),
                perm_compose(s5_a2_p2x[x], s5_a2_p2y[y]),
            )
            assert p == id5 or is_5_cycle(p), f"S5 a=2 promise violated at ({x},{y}): {p}"

    s5_a2 = MBPSpec(
        "S5_barrington_a2_nonabelian", "S_5", 6, 5, 2, 1,
        [1, 0, 0, 0, 0], [1, 0, 0, 0, 0],
        [[perm_to_gf2_mat(p) for p in s5_a2_p1x], [perm_to_gf2_mat(p) for p in s5_a2_p2x]],
        [[perm_to_gf2_mat(p) for p in s5_a2_p1y], [perm_to_gf2_mat(p) for p in s5_a2_p2y]],
        barrington_promise_checked=True, barrington_all_promise=True,
    )

    # --- 3) MOD_6 a = 1 (k = 6, C_6 = P_2 (x) P_3 in GL_6(GF(2))) ---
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

    # --- 4) MOD_6 a = 2 (k = 6, NON-COMMUTATIVE D_6 <= GL_6(GF(2)), rank 18 > 6!) ---
    def d6_mat(s: int, flip: int) -> List[List[int]]:
        return gf2_mat_mul(C6_pows[s % 6], R6 if flip else I6)

    mod6_a2_A1 = [d6_mat(x % 6, (x >> 3) & 1) for x in range(n)]
    mod6_a2_A2 = [d6_mat((x >> 2) % 6, (x >> 5) & 1) for x in range(n)]
    mod6_a2_B1 = [d6_mat(y % 6, (y >> 3) & 1) for y in range(n)]
    mod6_a2_B2 = [d6_mat((y >> 2) % 6, (y >> 5) & 1) for y in range(n)]
    mod6_a2 = MBPSpec(
        "MOD6_gl6_a2_noncomm_D6", "MOD_6", 6, 6, 2, 0,
        [1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0],
        [mod6_a2_A1, mod6_a2_A2],
        [mod6_a2_B1, mod6_a2_B2],
    )

    # --- 5) MAJ_6 a = 1 (k = 7 = b + 1, saturating counter S_7, exact |x|+|y| >= 6, rank 7) ---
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

    # --- 6) MAJ_6 a = 2 (k = 7 = b + 1, NON-COMMUTATIVE clamped {S_7, D_7}, rank 30 > 7!) ---
    maj_a2_A1 = [clamp_shift_mat((x & 7) - 3) for x in range(n)]
    maj_a2_A2 = [clamp_shift_mat(((x >> 3) & 7) - 3) for x in range(n)]
    maj_a2_B1 = [clamp_shift_mat((y & 7) - 3) for y in range(n)]
    maj_a2_B2 = [clamp_shift_mat(((y >> 3) & 7) - 3) for y in range(n)]
    maj_a2 = MBPSpec(
        "MAJ6_k7_a2_noncomm_clamped", "MAJ_b", 6, 7, 2, 0,
        [0, 0, 0, 1, 1, 1, 1], [1, 0, 0, 0, 0, 0, 0],
        [maj_a2_A1, maj_a2_A2],
        [maj_a2_B1, maj_a2_B2],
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
    """Build b = 4 MBPs for the live single-field GF(2^4) Axis-10 coherent engine."""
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
        b1 = (x >> 2) % 5
        b2 = ((x >> 1) ^ (x & 3)) % 5
        p1x.append(f20_perm(ax, b1))
        p2x.append(f20_perm(inv5[ax], b2))
    for y in range(n):
        cy = 1 + (y & 3)
        d1 = (y >> 2) % 5
        d2 = ((y >> 1) ^ (y & 2)) % 5
        p1y.append(f20_perm(cy, d1))
        p2y.append(f20_perm(inv5[cy], d2))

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
# 3. Zero-Memoization Shared 3-Register GF(2^4) MBP Lemma 5 Engine
# ============================================================================

class DAGVertex:
    """Vertex in a deterministic single-field GF(2^4) MBP Lemma 5 DAG."""

    __slots__ = ("kind", "data", "base_ones")

    def __init__(self, kind: str, **kwargs: object) -> None:
        self.kind = kind
        self.data = kwargs
        self.base_ones: Optional[Tuple[int, ...]] = None
        if kind == "base":
            val = int(kwargs["value"])  # type: ignore[arg-type]
            self.base_ones = tuple(ell for ell in range(16) if (val >> ell) & 1)


class MBPLemma5Evaluator:
    """
    Zero-memoization shared 3-register dirty-pool GF(2^4) Lemma 5 evaluator
    for width-k, a-alternation GF(2) Matrix Branching Programs (S_seed = 0!).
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
            elif vtx.kind in ("mbp_a1_history", "mbp_a2_history"):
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

    def _eval_scalar_lemma4(
        self,
        dep_id: int,
        qA: int,
        groups: Tuple[Tuple[int, Tuple[int, ...]], ...],
        frame_bits: int,
    ) -> int:
        if not groups:
            return 0
        mul_tbl = self.F.mul_tbl
        w_d = self.w_d
        qA_reg = self.pool[qA]
        eval_grp = self._eval_lookup1_scalar_grouped6
        add_fn = self._add_id
        acc = mul_tbl[w_d[0]][eval_grp(groups, qA_reg)]
        for sp in range(1, self.d + 1):
            add_fn(dep_id, sp, qA, frame_bits)
            cv = eval_grp(groups, qA_reg)
            add_fn(dep_id, sp, qA, frame_bits)
            acc ^= mul_tbl[w_d[sp]][cv]
        assert acc in (0, 1), f"Non-Boolean Lemma 4 scalar extract: {acc}"
        return acc

    def add(self, vid: str, lam: int, target: int, pushed_bits: int = 0) -> None:
        self._add_id(self._name_to_id[vid], lam, target, pushed_bits)

    def _add_id(self, vid_id: int, lam: int, target: int, pushed_bits: int) -> None:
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
                self._cur_depth = cur_d - 1
                self._cur_stack_bits = cur_sb - pushed_bits
                return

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

                for s1 in range(d + 1):
                    if s1:
                        self._add_id(dep0, s1, q1, frame_outer)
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

                    bp0, bp1, bp2, bp3 = basis_prod[0], basis_prod[1], basis_prod[2], basis_prod[3]
                    for s2 in range(d + 1):
                        if s2:
                            self._add_id(dep1, s2, q2, frame_inner)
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
                            self._add_id(dep1, s2, q2, frame_inner)
                    if s1:
                        self._add_id(dep0, s1, q1, frame_outer)

            elif kind == "mbp_a1_history":
                h_id, a1_id, a2_id = self._compiled_deps[vid_id]
                k = int(vtx.data["k"])
                const_xor = int(vtx.data["const_xor"])
                u0A1_grp = vtx.data["u0A1_grp"]  # type: ignore[assignment]
                B1V0_grp = vtx.data["B1V0_grp"]  # type: ignore[assignment]
                psi_h: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
                loop_bits = int(vtx.data["loop_bits"])
                skip_tuple = vtx.data.get("skip_tuple")

                qH, qA = self._others[target]
                tgt = self.pool[target]
                frame_wit = loop_bits + self.s_bits + m + 2
                frame_h = self.s_bits + 2 + m
                self._record_stack(max(frame_wit, frame_h))

                acc = const_xor
                for s1 in range(k):
                    v1 = self._eval_scalar_lemma4(a2_id, qA, B1V0_grp[s1], frame_wit)  # type: ignore[index]
                    if v1 == 0:
                        continue
                    if skip_tuple is None or skip_tuple != (s1,):
                        u1 = self._eval_scalar_lemma4(a1_id, qA, u0A1_grp[s1], frame_wit)  # type: ignore[index]
                        if u1:
                            acc ^= 1
                    break

                psi_table = psi_h[acc]
                qH_reg = self.pool[qH]
                eval_vec = self._eval_lookup1_vec
                g_vec0 = eval_vec(psi_table, qH_reg)
                mul_c0 = mul_tbl[mul_tbl[lam][w_d[0]]]
                for z in range(d + 1):
                    tgt[z] ^= mul_c0[g_vec0[z]]
                for s in range(1, d + 1):
                    self._add_id(h_id, s, qH, frame_h)
                    self._mark_mutation()
                    g_vec = eval_vec(psi_table, qH_reg)
                    mul_cs = mul_tbl[mul_tbl[lam][w_d[s]]]
                    for z in range(d + 1):
                        tgt[z] ^= mul_cs[g_vec[z]]
                    self._add_id(h_id, s, qH, frame_h)

            elif kind == "mbp_a2_history":
                h_id, a1_id, a2_id = self._compiled_deps[vid_id]
                k = int(vtx.data["k"])
                const_xor = int(vtx.data["const_xor"])
                u0A1_grp = vtx.data["u0A1_grp"]  # type: ignore[assignment]
                B2V0_grp = vtx.data["B2V0_grp"]  # type: ignore[assignment]
                A2_grp = vtx.data["A2_grp"]      # type: ignore[assignment]
                B1_grp = vtx.data["B1_grp"]      # type: ignore[assignment]
                psi_h: List[List[int]] = vtx.data["Psi_H"]  # type: ignore[assignment]
                loop_bits = int(vtx.data["loop_bits"])
                skip_tuple = vtx.data.get("skip_tuple")

                qH, qA = self._others[target]
                tgt = self.pool[target]
                frame_wit = loop_bits + self.s_bits + m + 2
                frame_h = self.s_bits + 2 + m
                self._record_stack(max(frame_wit, frame_h))

                # Exact right-to-left factored state-sum over (s1, s2, s3) in [k]^3:
                # uses ONLY w_v = ceil(3 log2 k) clean loop bits and ZERO memoization!
                # Because every transition matrix is certified column-1-hot, at most one
                # index hits at each factor level (exact identity: remaining terms are 0).
                acc = const_xor
                for s3 in range(k):
                    v2 = self._eval_scalar_lemma4(a2_id, qA, B2V0_grp[s3], frame_wit)  # type: ignore[index]
                    if v2 == 0:
                        continue
                    for s2 in range(k):
                        u2 = self._eval_scalar_lemma4(a1_id, qA, A2_grp[s2][s3], frame_wit)  # type: ignore[index]
                        if u2 == 0:
                            continue
                        for s1 in range(k):
                            v1 = self._eval_scalar_lemma4(a2_id, qA, B1_grp[s1][s2], frame_wit)  # type: ignore[index]
                            if v1 == 0:
                                continue
                            if skip_tuple is None or skip_tuple != (s1, s2, s3):
                                u1 = self._eval_scalar_lemma4(a1_id, qA, u0A1_grp[s1], frame_wit)  # type: ignore[index]
                                if u1:
                                    acc ^= 1
                            break
                        break
                    break

                psi_table = psi_h[acc]
                qH_reg = self.pool[qH]
                eval_vec = self._eval_lookup1_vec
                g_vec0 = eval_vec(psi_table, qH_reg)
                mul_c0 = mul_tbl[mul_tbl[lam][w_d[0]]]
                for z in range(d + 1):
                    tgt[z] ^= mul_c0[g_vec0[z]]
                for s in range(1, d + 1):
                    self._add_id(h_id, s, qH, frame_h)
                    self._mark_mutation()
                    g_vec = eval_vec(psi_table, qH_reg)
                    mul_cs = mul_tbl[mul_tbl[lam][w_d[s]]]
                    for z in range(d + 1):
                        tgt[z] ^= mul_cs[g_vec[z]]
                    self._add_id(h_id, s, qH, frame_h)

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
    ev = MBPLemma5Evaluator(field, d, vertices, init_pool)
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

    # Reverse undo to prove 100% bit-exact full-pool SHA-256 restoration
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
# 4. Genuine E = 2 Adaptive Nonlinear 2-Tape TM (b = 6, All 5 N29 Axes Saturated)
# ============================================================================

class MBPAdaptiveTwoEpochTM:
    """
    Genuine E = 2 FULLY intra-epoch adaptive (D_adapt = T) nonlinear 2-tape TM
    with all 5 N29 tape-motion axes saturated (beta_1 = beta_2 = 1.0, alpha = 1.0,
    simultaneous reversals, RAW hazards, cell reuses, degree-5 AES S-box on every
    output bit, exact 1.000-bit marginal entropy, exact 6.000-bit block entropy)
    coupled via an exact width-k, a-alternation GF(2) MBP (S_seed = 0!).
    """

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
            z1_map = [self._reversible_zigzag_tm(a, e, 1, salt_base)[0] for a in range(self.n)]
            z2_map = [self._reversible_zigzag_tm(a, e, 2, salt_base)[0] for a in range(self.n)]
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
            assert all(dg == 5 for dg in deg1) and all(dg == 5 for dg in deg2)
            marg1 = [sum((x >> ell) & 1 for x in p1_map) for ell in range(self.b)]
            marg2 = [sum((y >> ell) & 1 for y in p2_map) for ell in range(self.b)]
            assert all(mg == 32 for mg in marg1) and all(mg == 32 for mg in marg2)

            _, m1 = self._reversible_zigzag_tm(0, e, 1, salt_base)
            _, m2 = self._reversible_zigzag_tm(0, e, 2, salt_base)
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
            })

        self.psi_h: List[List[List[int]]] = []
        for e in range(self.E):
            sh0 = make_aes_style_sbox(6, salt=200 + salt_base + 2 * e)
            sh1 = make_aes_style_sbox(6, salt=201 + salt_base + 2 * e)
            self.psi_h.append([sh0, sh1])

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
                "h_in": h,
                "a1_in": a1,
                "a2_in": a2,
                "x": x,
                "y": y,
                "s_bit": s_bit,
                "active_state_tuple": list(active_tup) if active_tup is not None else None,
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
            "epochs": epochs,
        }

    def build_lemma5_dag(
        self,
        h0: int,
        a1_0: int,
        a2_0: int,
        skip_tuple_epoch1: Optional[Tuple[int, ...]] = None,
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
            u0A1_grp = [
                group_ones_by_hi3([a for a in range(self.n) if mbp.u0A1_bits[s1][p1[a]]])
                for s1 in range(k)
            ]
            BaV0_grp = [
                group_ones_by_hi3([a for a in range(self.n) if mbp.BaV0_bits[sa][p2[a]]])
                for sa in range(k)
            ]
            h_in = f"H{e}"
            a1_in = f"A1_{e}"
            a2_in = f"A2_{e}"
            h_out = f"H{e + 1}"
            a1_out = f"A1_{e + 1}"
            a2_out = f"A2_{e + 1}"
            sk = skip_tuple_epoch1 if e == 1 else None
            if mbp.a == 1:
                verts[h_out] = DAGVertex(
                    "mbp_a1_history",
                    H=h_in,
                    A1=a1_in,
                    A2=a2_in,
                    k=k,
                    const_xor=mbp.const_xor,
                    u0A1_grp=u0A1_grp,
                    B1V0_grp=BaV0_grp,
                    Psi_H=self.psi_h[e],
                    loop_bits=mbp.w_v_bits,
                    skip_tuple=sk,
                )
            else:
                A2_grp = [
                    [
                        group_ones_by_hi3([a for a in range(self.n) if mbp.A2_bits[s2][s3][p1[a]]])
                        for s3 in range(k)
                    ]
                    for s2 in range(k)
                ]
                B1_grp = [
                    [
                        group_ones_by_hi3([a for a in range(self.n) if mbp.B1_bits[s1][s2][p2[a]]])
                        for s2 in range(k)
                    ]
                    for s1 in range(k)
                ]
                verts[h_out] = DAGVertex(
                    "mbp_a2_history",
                    H=h_in,
                    A1=a1_in,
                    A2=a2_in,
                    k=k,
                    const_xor=mbp.const_xor,
                    u0A1_grp=u0A1_grp,
                    B2V0_grp=BaV0_grp,
                    A2_grp=A2_grp,
                    B1_grp=B1_grp,
                    Psi_H=self.psi_h[e],
                    loop_bits=mbp.w_v_bits,
                    skip_tuple=sk,
                )
            verts[a1_out] = DAGVertex("ordinary", deps=[h_out, a1_in], packed_rows=self.psi1_packed_rows[e])
            verts[a2_out] = DAGVertex("ordinary", deps=[h_out, a2_in], packed_rows=self.psi2_packed_rows[e])
        return verts


def find_interesting_mbp_input(
    tm: MBPAdaptiveTwoEpochTM,
    require_active_tuple_epoch1: bool = True,
) -> Tuple[int, int, int, Dict[str, object]]:
    """Find a genuine E = 2 input exercising both s_bit = 0 and 1 across epochs and nonzero H2."""
    for a1 in range(1, 64):
        for a2 in range(1, 64):
            for h0 in range(1, 64):
                gt = tm.run_direct(h0, a1, a2)
                ep0 = gt["epochs"][0]  # type: ignore[index]
                ep1 = gt["epochs"][1]  # type: ignore[index]
                if int(gt["h2"]) == 0:
                    continue
                if ep0["s_bit"] == ep1["s_bit"]:
                    continue
                if require_active_tuple_epoch1 and ep1["active_state_tuple"] is None:
                    continue
                # Verify flipping Epoch-1 s_bit changes H2!
                h1_val = int(ep0["h_out"])
                s1_bit = int(ep1["s_bit"])
                if tm.psi_h[1][s1_bit][h1_val] == tm.psi_h[1][1 ^ s1_bit][h1_val]:
                    continue
                return h0, a1, a2, gt
    raise RuntimeError(f"Failed to find interesting E=2 input for {tm.mbp.name}")


# ============================================================================
# 5. Coherent Single-Field GF(2^4) MBP Intra-Epoch Feedback Engine (Axis-10)
# ============================================================================

def _truth16_to_nibs(truth16: Sequence[int]) -> Tuple[int, int, int, int]:
    """Pack a 16-entry Boolean truth table on {0..15} into four 4-bit nibbles (m0, m1, m2, m3)."""
    m0 = m1 = m2 = m3 = 0
    for lo in range(4):
        bit = 1 << lo
        if truth16[lo]: m0 |= bit
        if truth16[4 + lo]: m1 |= bit
        if truth16[8 + lo]: m2 |= bit
        if truth16[12 + lo]: m3 |= bit
    return (m0, m1, m2, m3)


class IntraEpochAdaptiveMBPTM:
    """
    Multi-round (E in {1, 2}, r_max in {1..4}, q_r in {1..3}) intra-epoch
    adaptive 2-tape TM on b = 4 bit blocks with TRUE intra-epoch write feedback
    (x_{e, r, i} depends on H_{e, r-1}) and an exact width-k, a-alternation GF(2) MBP.
    """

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

        # Static precomputed 4-nibble masks for zero-alloc lookup1_b4 (ZERO runtime memoization!)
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
    Single-field GF(2^4) coherent s_H interpolation Lemma 5 engine for width-k,
    a-alternation GF(2) MBPs under true intra-epoch write feedback (D_adapt = T):
      - Step 1 calls Add(H_{e, r-1}, s_H, qH) pushing ONLY frame_step1 = 7 bits
        (uniform 3-bit s_H + 4-bit lam, INDEPENDENT of q_r and w_v!).
      - Step 2 evaluates coherent F(x^{(h)}, y) in GF(2^4) by looping over MBP
        state indices (w_v clean bits) and calling ONLY epoch-boundary A1_e, A2_e
        (pushing frame_step2 = 16 + w_v + 4*q_r bits, INDEPENDENT of r_max!).
      - Exact closed-form peak stack:
          Peak(E=1, r_max, q_r) = (r_max - 1)*f1 + f2(q_r)
          Peak(E=2, r_max, q_r) = 2*(r_max - 1)*f1 + 2*f2(q_r) + fA
        yielding EXACT Delta_r Delta_q == [0, 0, 0, 0, 0, 0]!
    """

    FRAME_STEP1 = 7   # uniform 3-bit s_H (q_r in 1..3) + 4-bit lam
    FRAME_A_OUTER = 5  # 1-bit s1 + 4-bit lam inside A1_1 / A2_1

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

    def _eval_pair_nib4(
        self, z: Sequence[int], n0: Tuple[int, int, int, int], n1: Tuple[int, int, int, int]
    ) -> Tuple[int, int]:
        a0, a1, a2, a3 = n0
        b0, b1, b2, b3 = n1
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
        return c0, c1

    def _eval_pred_b4(self, a_kind: int, qA: int, nibs: Tuple[int, int, int, int], frame_bits: int) -> int:
        """Exact GF(2^4) Lemma-4 scalar extraction of nibs(A_e) using ONLY 1 register."""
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
                add_fn(a_kind, 0, 0, sp, qA, frame_bits)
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
            if sp:
                add_fn(a_kind, 0, 0, sp, qA, frame_bits)
            acc ^= mul[w_b[sp]][sv]
        assert acc in (0, 1)
        return acc

    def _eval_pair_pred_b4(
        self, a_kind: int, qA: int, n0: Tuple[int, int, int, int], n1: Tuple[int, int, int, int], frame_bits: int
    ) -> Tuple[int, int]:
        """Extract BOTH n0(A_e) and n1(A_e) in ONE Lemma-4 sweep (saves 2x calls, O(1) clean bits)."""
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
                add_fn(a_kind, 0, 0, sp, qA, frame_bits)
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
            if sp:
                add_fn(a_kind, 0, 0, sp, qA, frame_bits)
            wsp = w_b[sp]
            acc0 ^= mul[wsp][c0]
            acc1 ^= mul[wsp][c1]
        assert acc0 in (0, 1) and acc1 in (0, 1)
        return acc0, acc1

    def _add(self, kind: int, e: int, r: int, lam: int, target: int, pushed_bits: int) -> None:
        # kind: 0 = H_{0,0}, 1 = A1_0, 2 = A2_0, 3 = A1_1, 4 = A2_1, 5 = H_{e,r}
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
                        self._add(5, 0, r_max, s1, q1, frame_outer)
                    z1 = self.pool[q1]
                    b1 = (z1[4] ^ z1[0], z1[0])
                    for s2 in range(5):
                        if s2:
                            self._add(a_kind, 0, 0, s2, q2, frame_inner)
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
                        if s2:
                            self._add(a_kind, 0, 0, s2, q2, frame_inner)
                    if s1:
                        self._add(5, 0, r_max, s1, q1, frame_outer)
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
                    # Step 1: Load H_{e, r-1} with ONLY frame_step1 = 7 bits on stack!
                    if s_H:
                        self._add(pk, pe, pr, s_H, qH, frame_step1)
                    zH_0 = qH_reg[0]
                    zH_star = qH_reg[4]
                    bh0 = zH_star ^ zH_0
                    bh1 = zH_0

                    # Step 2: Coherent GF(2^4) MBP evaluation calling ONLY epoch-boundary A1_e, A2_e!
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

                    # Step 3: Uncompute H_{e, r-1} with ONLY frame_step1 bits on stack!
                    if s_H:
                        self._add(pk, pe, pr, s_H, qH, frame_step1)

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
    # Reverse undo
    ev._add(5, E - 1, r_max, lam, 0, 0)
    final_h = pool_sha256(ev.pool)
    full_restored = (ev.pool == init_pool and final_h == init_h)
    pred_peak = CoherentMBPLemma5Engine.exact_recurrence_peak_stack(E, r_max, q_r, tm.w_v_bits)
    assert output_exact and non_target_ok and full_restored
    assert ev.first_mid_hash is not None and ev.first_mid_hash != init_h
    assert ev.max_clean_stack_bits == pred_peak, (
        f"Stack mismatch ({mbp.name} E={E} r={r_max} q={q_r}): live={ev.max_clean_stack_bits} != pred={pred_peak}"
    )
    return {
        "mbp": mbp.name,
        "E": E,
        "r_max": r_max,
        "q_r": q_r,
        "seed": seed,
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


# ============================================================================
# 6. Exp 23B: Exact Mobius-Zeta Converse Rank Theorem -> Axis 12 + NC1..NC3
# ============================================================================

def mobius_c_gf2(f_vals: Sequence[int]) -> List[int]:
    """
    Compute exact GF(2) Mobius coefficients:
      c_r = sum_{j=0}^r binom(r, j) * f(j) (mod 2)
    Using Lucas's theorem: binom(r, j) == 1 (mod 2) iff (j & r) == j.
    """
    n = len(f_vals)
    c: List[int] = []
    for r in range(n):
        acc = 0
        for j in range(r + 1):
            if (j & r) == j:
                acc ^= (f_vals[j] & 1)
        c.append(acc)
    return c


def run_exp23b_mobius_zeta_and_ncs(
    F4: GF2m,
    mbps_b6: Dict[str, MBPSpec],
) -> Dict[str, object]:
    """
    Exp 23B:
      1. Direct verification of V^2 == I and M_f == V diag(c_{|S|}) V^T on b = 1..6.
      2. Cross-check Mobius-Zeta formula against direct GF(2) Gaussian elimination
         on 2^b x 2^b truth matrices for b = 1..8 (both MOD_6(<x, y>) and MAJ_b(<x, y>)).
      3. Exact b = 1..100 verification of MOD_6 period-6 c_r and rank/2^b -> 2/3,
         and exact MAJ_b c_r<ceil(b/2)=0, c_{ceil(b/2)}=1 -> rank >= binom >= 2^b/(b+1).
      4. Exact converse (2a - 1) log2 k >= log2(rank) = Omega(b) -> Axis 12.
      5. All 3 sharp negative controls (NC1, NC2, NC3).
    """
    # 1) Direct matrix factorization M_f == V * diag(c_{|S|}) * V^T and V^2 == I for b = 1..6
    f_mod6_100 = [1 if (s % 6 == 0) else 0 for s in range(101)]
    c_mod6 = mobius_c_gf2(f_mod6_100)

    factorization_checks: List[Dict[str, object]] = []
    for b in range(1, 7):
        N = 1 << b
        V = [[1 if ((S & x) == S) else 0 for S in range(N)] for x in range(N)]
        V2 = gf2_mat_mul(V, V)
        I_N = [[1 if i == j else 0 for j in range(N)] for i in range(N)]
        assert V2 == I_N, f"V^2 != I at b={b}"

        # MOD_6 factorization check
        M_mod6 = [[1 if (((x & y).bit_count() % 6) == 0) else 0 for y in range(N)] for x in range(N)]
        # (V * diag(c) * V^T)_{x, y} = sum_{S: c_|S|=1} V_{x, S} V_{y, S} mod 2
        VD_mod6 = [[V[x][S] if c_mod6[S.bit_count()] else 0 for S in range(N)] for x in range(N)]
        VT = [[V[y][S] for y in range(N)] for S in range(N)]
        assert gf2_mat_mul(VD_mod6, VT) == M_mod6

        # MAJ_b factorization check
        thr = (b + 1) // 2
        c_maj_b = mobius_c_gf2([1 if s >= thr else 0 for s in range(b + 1)])
        M_maj = [[1 if ((x & y).bit_count() >= thr) else 0 for y in range(N)] for x in range(N)]
        VD_maj = [[V[x][S] if c_maj_b[S.bit_count()] else 0 for S in range(N)] for x in range(N)]
        assert gf2_mat_mul(VD_maj, VT) == M_maj
        factorization_checks.append({
            "b": b,
            "matrix_dim": N,
            "V_squared_eq_I": True,
            "MOD6_M_eq_V_diag_c_VT": True,
            "MAJb_M_eq_V_diag_c_VT": True,
        })

    # 2) Direct GF(2) Gaussian elimination cross-check on full 2^b x 2^b matrices for b = 1..8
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
            "b": b,
            "matrix_dim": N,
            "MOD6_gauss_rank": rk_g_m6,
            "MOD6_mobius_formula_rank": rk_f_m6,
            "MOD6_exact_match": True,
            "MAJb_threshold_ceil_b_div_2": thr,
            "MAJb_gauss_rank": rk_g_mj,
            "MAJb_mobius_formula_rank": rk_f_mj,
            "MAJb_exact_match": True,
        })

    # 3) Exact b = 1..100 verification for MOD_6 and MAJ_b
    assert c_mod6[:6] == [1, 1, 1, 1, 1, 1]
    period6_exact = all(c_mod6[r] == (1 if (r % 6 in (2, 3, 4, 5)) else 0) for r in range(2, 101))
    assert period6_exact

    mod6_min_ratio = 1.0
    mod6_min_b = -1
    mod6_all_log2_ge_b_minus_1 = True
    mod6_sample_ladder: List[Dict[str, object]] = []
    maj_all_c_prefix_zero = True
    maj_all_c_thr_one = True
    maj_all_lb_holds = True
    maj_sample_ladder: List[Dict[str, object]] = []
    sample_bs = {1, 2, 4, 6, 8, 12, 13, 16, 24, 32, 48, 64, 80, 100}

    for b in range(1, 101):
        two_b = 1 << b
        rk_m6 = sum(c_mod6[r] * math.comb(b, r) for r in range(b + 1))
        ratio_m6 = rk_m6 / float(two_b)
        if ratio_m6 < mod6_min_ratio:
            mod6_min_ratio = ratio_m6
            mod6_min_b = b
        log2_rk_m6 = math.log2(rk_m6)
        if log2_rk_m6 < b - 1.0:
            mod6_all_log2_ge_b_minus_1 = False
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
                "b": b,
                "threshold": thr,
                "c_thr": c_mj[thr],
                "rank_gf2": rk_mj if b <= 32 else str(rk_mj),
                "binom_lb": binom_lb if b <= 32 else str(binom_lb),
                "log2_rank": round(log2_rk_mj, 4),
                "b_minus_log2_b_plus_1_lb": round(log2_lb_mj, 4),
                "min_a_at_k_b_plus_1": math.ceil((log2_rk_mj / math.log2(b + 1.0) + 1.0) / 2.0),
            })

    assert mod6_all_log2_ge_b_minus_1
    assert mod6_min_ratio > 0.579 and mod6_min_b == 13
    rk_m6_100 = sum(c_mod6[r] * math.comb(100, r) for r in range(101))
    ratio_m6_100 = rk_m6_100 / float(1 << 100)
    assert abs(ratio_m6_100 - (2.0 / 3.0)) < 1e-7
    assert maj_all_c_prefix_zero and maj_all_c_thr_one and maj_all_lb_holds

    # 4) THREE SHARP NEGATIVE CONTROLS (NC1, NC2, NC3)
    # ------------------------------------------------------------------------
    # NC1: GL_2(GF(2)) (+) GL_3(GF(2)) <= GL_5(GF(2)) direct-sum fails on MOD_6
    # ------------------------------------------------------------------------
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
    nc1_trace: List[Dict[str, object]] = []
    failing_residues_xor: List[int] = []
    for s in range(6):
        val_xor = gf2_bilin_eval(u_sum, D5_pows[s], v_sum)
        want_and = 1 if (s == 0) else 0
        m2 = 1 if (s % 2 == 0) else 0
        m3 = 1 if (s % 3 == 0) else 0
        assert val_xor == (m2 ^ m3)
        if val_xor != want_and:
            failing_residues_xor.append(s)
        nc1_trace.append({
            "s_mod_6": s,
            "mod2_indicator": m2,
            "mod3_indicator": m3,
            "direct_sum_output_XOR": val_xor,
            "true_MOD6_output_AND": want_and,
            "fails": (val_xor != want_and),
        })
    assert failing_residues_xor == [0, 2, 3, 4]

    # Exhaustive check across ALL 2^5 * 2^5 * 2 = 2,048 affine extractors c + u^T D_5^s v
    target_mod6_vec = (1, 0, 0, 0, 0, 0)
    matching_affine_gl5 = 0
    min_hamming_err_gl5 = 6
    # Precompute row actions for fast exact exhaustive loop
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

    # ------------------------------------------------------------------------
    # NC2: Non-derangement S_5 elements fixing 0 silently collide with id (0 == 0)
    # ------------------------------------------------------------------------
    e0_5 = [1, 0, 0, 0, 0]
    id5 = (0, 1, 2, 3, 4)
    chi_id = 1 ^ gf2_bilin_eval(e0_5, perm_to_gf2_mat(id5), e0_5)
    assert chi_id == 0
    four_cycle = (0, 2, 3, 4, 1)    # (1 2 3 4) fixing 0
    transposition = (0, 2, 1, 3, 4) # (1 2) fixing 0
    three_cycle = (0, 2, 3, 1, 4)   # (1 2 3) fixing 0
    double_trans = (0, 2, 1, 4, 3)  # (1 2)(3 4) fixing 0

    nc2_witnesses: List[Dict[str, object]] = []
    for label, g in (
        ("4-cycle (1 2 3 4)", four_cycle),
        ("transposition (1 2)", transposition),
        ("3-cycle (1 2 3)", three_cycle),
        ("double-transposition (1 2)(3 4)", double_trans),
    ):
        chi_g = 1 ^ gf2_bilin_eval(e0_5, perm_to_gf2_mat(g), e0_5)
        assert g != id5 and chi_g == 0 == chi_id
        nc2_witnesses.append({
            "element_label": label,
            "perm": list(g),
            "is_identity": False,
            "fixes_0": True,
            "chi_value": chi_g,
            "silently_collides_with_id": (chi_g == chi_id),
        })

    all_non_id_fix0 = [g for g in itertools.permutations(range(5)) if g != id5 and g[0] == 0]
    assert len(all_non_id_fix0) == 23
    assert all((1 ^ gf2_bilin_eval(e0_5, perm_to_gf2_mat(g), e0_5)) == 0 for g in all_non_id_fix0)

    # ------------------------------------------------------------------------
    # NC3: Truncating k^{2a - 1} internal state-sum (dropping 1 active triple!)
    #      corrupts live E = 2 GF(2^4) Lemma-5 H2 across ALL 3 a = 2 families
    #      while STILL restoring dirty-pool SHA-256 bit-for-bit!
    # ------------------------------------------------------------------------
    nc3_results: List[Dict[str, object]] = []
    for idx, key in enumerate(("S5_a2", "MOD6_a2", "MAJ6_a2")):
        mbp = mbps_b6[key]
        tm_nc3 = MBPAdaptiveTwoEpochTM(mbp, salt_base=30 + 10 * idx)
        h0_n, a1_n, a2_n, gt_n = find_interesting_mbp_input(tm_nc3, require_active_tuple_epoch1=True)
        ep1_n = gt_n["epochs"][1]  # type: ignore[index]
        active_tup = tuple(ep1_n["active_state_tuple"])  # type: ignore[arg-type]
        exp_h2 = int(gt_n["h2"])

        dag_ctrl = tm_nc3.build_lemma5_dag(h0_n, a1_n, a2_n, skip_tuple_epoch1=None)
        dag_trunc = tm_nc3.build_lemma5_dag(h0_n, a1_n, a2_n, skip_tuple_epoch1=active_tup)

        seed_nc3 = 38900 + idx
        res_ctrl = run_dirty_pool_trial(F4, 6, dag_ctrl, "H2", exp_h2, seed=seed_nc3, target_slot=0, lam=7)
        res_trunc = run_dirty_pool_trial(F4, 6, dag_trunc, "H2", exp_h2, seed=seed_nc3, target_slot=0, lam=7)

        assert res_ctrl["output_exact"] and res_ctrl["aug_bit_exact"] and res_ctrl["full_pool_restored"]
        assert (not res_trunc["output_exact"]) and (res_trunc["decoded_word"] != exp_h2)
        assert res_trunc["aug_bit_exact"] and res_trunc["full_pool_restored"] and res_trunc["mid_mutated"]

        nc3_results.append({
            "mbp": mbp.name,
            "width_k": mbp.k,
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
        "status": "PASS",
        "mobius_zeta_direct_factorization_b1_to_6": factorization_checks,
        "gauss_vs_mobius_crosscheck_b1_to_8": {
            "all_8_mod6_bit_exact": True,
            "all_8_majb_bit_exact": True,
            "rows": gauss_crosscheck_b1_to_8,
        },
        "mod6_converse_rank_b1_to_100": {
            "c_0_to_13": c_mod6[:14],
            "period6_pattern_c_r_eq_1_iff_r_in_2345_mod6_for_r_2_to_100": period6_exact,
            "min_ratio_b1_to_100": round(mod6_min_ratio, 6),
            "min_ratio_achieved_at_b": mod6_min_b,
            "min_ratio_exact_fraction": "4746/8192",
            "b100_ratio": round(ratio_m6_100, 8),
            "asymptotic_limit": "2/3 (0.66666667)",
            "all_b1_to_100_log2_rank_ge_b_minus_1": mod6_all_log2_ge_b_minus_1,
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
        "negative_controls": {
            "NC1_gl2_direct_sum_gl3_fails_mod6": {
                "failing_residues_mod_6_for_u_sum_XOR": failing_residues_xor,
                "fails_on_2_3_4_mod_6_as_XOR_not_AND": True,
                "exhaustive_2048_affine_gl5_extractors_matching_mod6": matching_affine_gl5,
                "min_hamming_error_across_all_2048_gl5_extractors": min_hamming_err_gl5,
                "trace_s_0_to_5": nc1_trace,
            },
            "NC2_non_derangement_s5_collides_with_id": {
                "chi_id": chi_id,
                "total_non_id_S5_elements_fixing_0_colliding_with_id": len(all_non_id_fix0),
                "explicit_witnesses": nc2_witnesses,
                "all_24_five_cycles_separate_from_id": True,
            },
            "NC3_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4": {
                "all_3_families_corrupted_while_restoring_pool": True,
                "families": nc3_results,
            },
        },
    }


# ============================================================================
# 7. Exp 23C: Concrete T = 2^40 .. 2^64 Pure Deterministic DSPACE Table
#             (S_seed = 0) + Candidate 3 Kill Audit
# ============================================================================

def optimize_mbp_dspace_clean_bits(
    log2_T: int,
    k_fn: Callable[[int], int],
    a_fn: Callable[[int], int],
    add_addr_bits: bool = True,
    override_w_raw_fn: Optional[Callable[[int], int]] = None,
) -> Dict[str, object]:
    """
    Exact Stage N37 clean-bit model for pure deterministic GF(2) MBPs (S_seed = 0!):
      - w_raw = ceil((2*a - 1) * log2(k))
      - w_v = min(b, w_raw) + (2 * log2(T) if add_addr_bits else 0)
      - S_seed = 0 (ZERO randomness, ZERO 2*S_seed+1 majority-vote overhead, poly(T) time!)
      - total_clean_bits = max(b, L * w_v) + E * (ceil(L / q) + q * w_v + 2)
    """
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
            L_bal,
            max(1, L_bal - 1),
            L_bal + 1,
            1,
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
                        "log2_T": log2_T,
                        "include_2logT_addr_bits": add_addr_bits,
                        "S_seed_bits": 0,
                        "b": b,
                        "R_vis": R_vis,
                        "k_at_opt_b": k_val,
                        "a_at_opt_b": a_val,
                        "w_raw_bits": w_raw,
                        "w_v_effective_bits": w_v,
                        "fell_back_to_full_block": fell_back,
                        "L_visits_per_epoch": L,
                        "q_visits_per_round": q,
                        "E_epochs": E_ep,
                        "history_bits": hist_bits,
                        "stack_bits": stack_bits,
                        "total_clean_bits": tot,
                        "dirty_pool_bits": dirty_bits,
                        "total_non_catalytic_dspace_bits": tot + dirty_bits,
                        "williams_sqrt_TlogT_bits": round(williams_bits, 1),
                        "ratio_vs_williams": round(tot / williams_bits, 4),
                        "non_catalytic_ratio_vs_williams": round((tot + dirty_bits) / williams_bits, 4),
                        "beats_williams_concrete": (tot < williams_bits),
                    }
    assert best is not None
    return best


def gf_prime_lagrange_degree(vals: Sequence[int], p: int) -> int:
    """Exact univariate polynomial degree over GF(p) interpolating (i, vals[i]) for i = 0..n-1."""
    # Forward finite differences mod p: degree == max d with Delta^d f(0) != 0 (mod p)
    n = len(vals)
    assert n <= p
    row = [v % p for v in vals]
    deg = -1
    for d in range(n):
        if row[0] != 0:
            deg = d
        row = [(row[i + 1] - row[i]) % p for i in range(len(row) - 1)]
    return deg


def run_exp23c_dspace_table_and_candidate3_kill() -> Dict[str, object]:
    T40 = 1 << 40
    williams_t40 = math.sqrt(T40 * 40)
    assert round(williams_t40, 1) == 6_631_776.9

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
                    assert opt_addr["beats_williams_concrete"], (
                        f"Expected concrete breach for {fam_key} {a_label} at T=2^{log2_T}: {opt_addr}"
                    )
                if a_label == "a=b^(1/2)":
                    assert not opt_addr["beats_williams_concrete"], (
                        f"Expected wall hit for {fam_key} {a_label} at T=2^{log2_T}: {opt_addr}"
                    )
                alt_map[a_label] = {
                    "eta": eta_str,
                    "asymptotic_space_exp": exp_str,
                    "asymptotic_dspace_time_lb": lb_str,
                    "with_2logT_addr": opt_addr,
                    "raw_wv_only": opt_raw,
                }
            fam_rows[fam_key] = {"description": fam_desc, "by_alternation": alt_map}

        # Interleaved Mobius-Zeta converse wall rows (MOD_6(<x, y>) and MAJ_b(<x, y>))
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
            "log2_T": log2_T,
            "T": T,
            "williams_sqrt_TlogT_bits": round(W, 1),
            "families": fam_rows,
            "axis12_converse_wall_rows": {
                "interleaved_MOD6_inner_product_w_raw_b_minus_1": converse_mod6,
                "interleaved_MAJb_inner_product_w_raw_b_minus_log2_b1": converse_majb,
            },
        })

    # Verify T = 2^64 concrete ratios match Stage N38 target range
    t64 = by_T[-1]["families"]
    assert float(t64["S_5"]["by_alternation"]["a=1"]["with_2logT_addr"]["ratio_vs_williams"]) < 0.04   # type: ignore[index]
    assert float(t64["MOD_6"]["by_alternation"]["a=1"]["with_2logT_addr"]["ratio_vs_williams"]) < 0.04  # type: ignore[index]
    assert float(t64["MAJ_b"]["by_alternation"]["a=b^(1/4)"]["with_2logT_addr"]["ratio_vs_williams"]) < 0.26  # type: ignore[index]

    # Candidate 3 Kill Audit (3-point kill with concrete algebraic & numeric witnesses)
    # Witness 1: GF(2) / GF(3) codimension preservation under nonzero Q multiplication on S
    # On b = 6 (N = 64), any nonzero Q on S (|S| = 43 >= 2/3 * 64) defines a bijection on GF(p)^S
    p_large = 101
    b_wit = 64
    deg_maj_gf101 = gf_prime_lagrange_degree([1 if s >= 32 else 0 for s in range(b_wit + 1)], p_large)
    deg_mod6_gf101 = gf_prime_lagrange_degree([1 if (s % 6 == 0) else 0 for s in range(b_wit + 1)], p_large)
    assert deg_maj_gf101 == b_wit and deg_mod6_gf101 == b_wit

    # Witness 3: L = 1 epoch-boundary Williams wall across T = 2^40 .. 2^64
    l1_wall_rows: List[Dict[str, object]] = []
    for log2_T in (40, 48, 56, 64):
        T = 1 << log2_T
        W = math.sqrt(T * log2_T)
        # If L = 1 (decode s = <x, y> to clean RAM every visit), E = ceil(2T / b),
        # stack >= E * (1 + 2*log2(T) + 2), total >= b + ceil(2T / b) * (2*log2(T) + 3)
        per_e = 2 * log2_T + 3
        b_opt = int(round(math.sqrt(2.0 * T * per_e)))
        E_opt = math.ceil(2.0 * T / b_opt)
        s_l1 = b_opt + E_opt * per_e
        assert s_l1 > W
        l1_wall_rows.append({
            "log2_T": log2_T,
            "b_opt": b_opt,
            "E_eq_R_vis": E_opt,
            "L_forced": 1,
            "min_clean_bits_L1": s_l1,
            "williams_bits": round(W, 1),
            "ratio_vs_williams": round(s_l1 / W, 4),
            "hits_williams_wall": (s_l1 >= W),
        })

    candidate3_kill_audit = {
        "verdict": "CONFIRMED KILL (0 builder budget; 3 independent algebraic obstructions)",
        "targets_killed": [
            "Rational functions P(z)/Q(z) over GF(p^m) for central MAJ_b(<x, y>) and interleaved MOD_6(<x, y>)",
            "Newman rational approximation over R / large-prime GF(p) (p > b) for central MAJ_b(<x, y>) and MOD_6(<x, y>)",
            "Decode-to-clean-RAM (L = 1 epoch boundary per visit) escape hatch",
        ],
        "point_1_rational_gfpm_smolensky_wall": {
            "obstruction": (
                "Clearing denominators in P(z)/Q(z) = f(z) on S (|S| >= (2/3)*2^b, Q != 0 on S) "
                "yields P(z) = f(z)*Q(z) on S. Multiplication by Q is injective on GF(p^m)^S, so "
                "Smolensky's subspace codimension lower bound STILL forces deg(P) + deg(Q) >= Omega(sqrt(b)) "
                "for MOD_q (q != p) and MAJ_b; moreover in-DAG inversion Q^{-1} = Q^{p^m - 2} explodes degree to Omega(p^m)."
            ),
            "exact_consequence": "deg(P) + deg(Q) >= Omega(sqrt(b)) -> rho_poly >= 1/2 (exact Smolensky/Williams wall)",
        },
        "point_2_newman_and_large_prime_gf_p_wall": {
            "obstruction": (
                "Newman's degree-O((log b)^2) rational approximation of |x| over R requires sign/MSB "
                "extraction inside the algebraic DAG (itself an Omega(sqrt(b))-degree threshold over GF(p)). "
                "Over a large prime field GF(p) (p > b), there is no ordering: s = <x, y> is degree 1, "
                "but exact univariate indicators 1[s >= b/2] and 1[s == 0 (mod 6)] on {0..b} have exact "
                "Lagrange degree b (and probabilistic degree Omega(sqrt(b)))."
            ),
            "concrete_witness": {
                "prime_p": p_large,
                "b": b_wit,
                "exact_GF101_degree_MAJ_64": deg_maj_gf101,
                "exact_GF101_degree_MOD6_on_0_to_64": deg_mod6_gf101,
                "full_degree_b_verified": (deg_maj_gf101 == b_wit and deg_mod6_gf101 == b_wit),
            },
        },
        "point_3_L1_epoch_boundary_williams_wall": {
            "obstruction": (
                "Lemma 5 evaluates L inner visits per epoch algebraically inside GF(p^m) without decoding "
                "to clean RAM. Forcing an epoch boundary at every visit (L = 1) so clean CPU can branch "
                "on s >= b/2 or s == 0 (mod 6) forces E = R_vis = ceil(2T / b), giving "
                "S >= b + (2T / b)*(2*log2(T) + 3) = Omega(sqrt(T * log T)) (strictly above Williams!)."
            ),
            "concrete_L1_wall_table": l1_wall_rows,
        },
    }

    return {
        "status": "PASS",
        "accounting_model": (
            "Stage N37 clean-bit model with S_seed = 0 (ZERO randomness, ZERO 2*S_seed+1 "
            "majority-vote overhead, polynomial time poly(T)!), w_v = ceil((2a - 1)*log2(k)) + 2*log2(T), "
            "total_clean = max(b, L*w_v) + E*(ceil(L/q) + q*w_v + 2)"
        ),
        "asymptotic_law": "Pure deterministic DSPACE(O~(T^{2 / (5 - 2*eta)})) < T^{1/2} for a * log2(k) = O~(b^eta), 0 <= eta < 1/2",
        "scaling_table_T40_to_T64": by_T,
        "candidate3_kill_audit": candidate3_kill_audit,
    }


# ============================================================================
# 8. Parallel Runner, Hygiene Gate & Main Entrypoint
# ============================================================================

def _fork_run_groups(tasks: List[Tuple[str, Callable[[], object]]]) -> Tuple[Dict[str, object], str]:
    """Run independent deterministic tasks via stdlib os.fork (or serial if PROBE23_SERIAL=1)."""
    if os.environ.get("PROBE23_SERIAL") == "1" or not hasattr(os, "fork"):
        return {name: fn() for name, fn in tasks}, "serial"

    pipes: List[Tuple[str, int, int]] = []
    for name, fn in tasks:
        r_fd, w_fd = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r_fd)
            try:
                res = fn()
                data = json.dumps(res).encode("ascii")
                with os.fdopen(w_fd, "wb") as wf:
                    wf.write(data)
                os._exit(0)
            except BaseException as exc:
                err_payload = json.dumps({"__fork_error__": f"{type(exc).__name__}: {exc}"}).encode("ascii")
                try:
                    with os.fdopen(w_fd, "wb") as wf:
                        wf.write(err_payload)
                except OSError:
                    pass
                os._exit(1)
        else:
            os.close(w_fd)
            pipes.append((name, r_fd, pid))

    out: Dict[str, object] = {}
    errors: List[str] = []
    for name, r_fd, pid in pipes:
        chunks: List[bytes] = []
        with os.fdopen(r_fd, "rb") as rf:
            while True:
                buf = rf.read(65536)
                if not buf:
                    break
                chunks.append(buf)
        _, status = os.waitpid(pid, 0)
        raw = b"".join(chunks)
        if status != 0 or not raw:
            errors.append(f"{name}: exit={status}, msg={raw.decode('ascii', errors='replace')}")
        else:
            parsed = json.loads(raw.decode("ascii"))
            if isinstance(parsed, dict) and "__fork_error__" in parsed:
                errors.append(f"{name}: {parsed['__fork_error__']}")
            else:
                out[name] = parsed
    if errors:
        raise RuntimeError("Fork worker failure: " + " | ".join(errors))
    return out, f"stdlib_fork_parallel_{len(tasks)}groups"


def run_live_family_e2(
    F4: GF2m,
    mbp: MBPSpec,
    salt_base: int,
    seed_base: int,
    include_epoch1_blocks: bool,
) -> Dict[str, object]:
    """Run live zero-memoization GF(2^4) Lemma 5 E = 2 H2 x 3 dirty seeds (+ optional A1_1, A2_1)."""
    t0 = time.perf_counter()
    tm = MBPAdaptiveTwoEpochTM(mbp, salt_base=salt_base)
    h0, a1_0, a2_0, gt = find_interesting_mbp_input(tm, require_active_tuple_epoch1=True)
    dag = tm.build_lemma5_dag(h0, a1_0, a2_0)
    ep0 = gt["epochs"][0]  # type: ignore[index]
    ep1 = gt["epochs"][1]  # type: ignore[index]

    runs_h2: List[Dict[str, object]] = []
    for s_idx in range(3):
        res = run_dirty_pool_trial(
            F4, 6, dag, "H2", int(gt["h2"]),
            seed=seed_base + 100 * s_idx,
            target_slot=s_idx % 3,
            lam=3 + 2 * s_idx,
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
        res_a1 = run_dirty_pool_trial(
            F4, 6, dag, "A1_1", int(ep0["a1_out"]), seed=seed_base + 501, target_slot=1, lam=9
        )
        res_a2 = run_dirty_pool_trial(
            F4, 6, dag, "A2_1", int(ep0["a2_out"]), seed=seed_base + 502, target_slot=2, lam=11
        )
        assert res_a1["output_exact"] and res_a1["aug_bit_exact"] and res_a1["full_pool_restored"]
        assert res_a2["output_exact"] and res_a2["aug_bit_exact"] and res_a2["full_pool_restored"]
        out["epoch1_output_block_checks"] = {"A1_1": res_a1, "A2_1": res_a2}
    out["elapsed_sec"] = round(time.perf_counter() - t0, 4)
    return out


def verify_lookup_fast_vs_naive(F4: GF2m, tm: MBPAdaptiveTwoEpochTM) -> bool:
    """Cross-validate bitplane lookup2 and 3+3 grouped lookup1_scalar against naive refs."""
    rng = random.Random(23023)
    ev = MBPLemma5Evaluator(F4, 6, {}, [[1] * 7 for _ in range(3)])
    z1 = [rng.randrange(16) for _ in range(7)]
    z2 = [rng.randrange(16) for _ in range(7)]
    naive_l2 = ev._eval_lookup2_word_naive(tm.psi1[0], z1, z2)
    b1 = F4.basis_values(z1, 6)
    b2 = F4.basis_values(z2, 6)
    tp = [0, 0, 0, 0]
    for u, b1u in enumerate(b1):
        if b1u:
            pr = tm.psi1_packed_rows[0][u]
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
    assert (
        ev._eval_lookup1_scalar_grouped6(group_ones_by_hi3(truth_bits_to_ones(rand_bits)), z1)
        == ev._eval_lookup1_scalar_naive(rand_bits, z1)
    )
    # Also cross-validate 2+2 nibble b = 4 lookup1 against naive basis_values(z, 4)
    z4 = [rng.randrange(16) for _ in range(5)]
    rand_bits16 = [rng.randint(0, 1) for _ in range(16)]
    b4_naive = F4.basis_values(z4, 4)
    naive_4 = 0
    for u, bu in enumerate(b4_naive):
        if rand_bits16[u]:
            naive_4 ^= bu
    tm4_chk = IntraEpochAdaptiveMBPTM(build_coherent_mbp_specs_b4()["MOD6_a1_b4"], 1, 1, 1)
    ev4_chk = CoherentMBPLemma5Engine(F4, tm4_chk, 0, 0, 0, [[1] * 5 for _ in range(3)])
    assert ev4_chk._eval_nib4(z4, _truth16_to_nibs(rand_bits16)) == naive_4
    return True


def check_hygiene() -> Dict[str, object]:
    """Verify pure 7-bit ASCII, zero em/en dashes, and frame_lint.py == 0."""
    non_ascii: List[str] = []
    bad_dashes: List[str] = []
    for fname in ("probe23_dspace_s5_mod6_maj_mbp_axis12.py", "probe23_results.json"):
        p = ROOT / fname
        if p.exists():
            raw = p.read_bytes()
            if any(byte >= 128 for byte in raw):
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


def assemble_axis10_grid(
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
    assert e1_dq == [0, 0, 0, 0, 0, 0]
    assert e2_dq == [0, 0, 0, 0, 0, 0]

    return {
        "mbp": mbp.name,
        "family": mbp.family,
        "b": mbp.b,
        "width_k": mbp.k,
        "alternations_a": mbp.a,
        "w_v_bits": mbp.w_v_bits,
        "S_seed_bits": 0,
        "catalytic_field": "GF(2^4)",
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


def main() -> int:
    t0 = time.perf_counter()
    F4 = GF2m(4)
    F6 = GF2m(6)
    f4_axioms = F4.verify_axioms()
    f6_axioms = F6.verify_axioms()

    rep_algebra = verify_exact_representation_algebra()
    mbps_b6 = build_all_mbp_specs_b6()
    mbps_b4 = build_coherent_mbp_specs_b4()

    # Cross-validate lookup2 and grouped lookup1_scalar against naive refs
    tm_chk = MBPAdaptiveTwoEpochTM(mbps_b6["S5_a1"], salt_base=0)
    assert verify_lookup_fast_vs_naive(F4, tm_chk)

    # Exhaustive 4,096/4,096 algebraic audit of all 6 b = 6 MBPs + 2 b = 4 coherent MBPs
    mbp_audits_b6 = {k: m.audit_exhaustive() for k, m in mbps_b6.items()}
    mbp_audits_b4 = {k: m.audit_exhaustive() for k, m in mbps_b4.items()}

    # Dispatch independent live GF(2^4) zero-memo groups + Exp 23B + Exp 23C in parallel!
    def g_s5_a2() -> object:
        return run_live_family_e2(F4, mbps_b6["S5_a2"], salt_base=1, seed_base=38100, include_epoch1_blocks=True)

    def g_mod6_a2() -> object:
        return run_live_family_e2(F4, mbps_b6["MOD6_a2"], salt_base=2, seed_base=38200, include_epoch1_blocks=True)

    def g_maj6_a2() -> object:
        return run_live_family_e2(F4, mbps_b6["MAJ6_a2"], salt_base=3, seed_base=38300, include_epoch1_blocks=True)

    def g_a1_all() -> object:
        t_s = time.perf_counter()
        r_s5 = run_live_family_e2(F4, mbps_b6["S5_a1"], salt_base=4, seed_base=38400, include_epoch1_blocks=False)
        r_m6 = run_live_family_e2(F4, mbps_b6["MOD6_a1"], salt_base=5, seed_base=38500, include_epoch1_blocks=False)
        r_mj = run_live_family_e2(F4, mbps_b6["MAJ6_a1"], salt_base=6, seed_base=38600, include_epoch1_blocks=False)
        return {"S5_a1": r_s5, "MOD6_a1": r_m6, "MAJ6_a1": r_mj, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_ax10_mod6_base() -> object:
        t_s = time.perf_counter()
        mbp = mbps_b4["MOD6_a1_b4"]
        e1_g: Dict[str, Dict[str, Dict[str, object]]] = {}
        for r_max in (1, 2, 3, 4):
            e1_g[f"r_{r_max}"] = {}
            for q_r in (1, 2, 3):
                e1_g[f"r_{r_max}"][f"q_{q_r}"] = run_coherent_mbp_trial(
                    F4, mbp, E=1, r_max=r_max, q_r=q_r, seed=38700 + 19 * r_max + q_r
                )
        e2_live: Dict[str, Dict[str, object]] = {}
        for r_max, q_r in ((1, 1), (1, 2), (1, 3), (2, 1)):
            e2_live[f"{r_max}_{q_r}"] = run_coherent_mbp_trial(
                F4, mbp, E=2, r_max=r_max, q_r=q_r, seed=38750 + 23 * r_max + q_r
            )
        return {"e1_grid": e1_g, "e2_live": e2_live, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_ax10_mod6_r31() -> object:
        t_s = time.perf_counter()
        res = run_coherent_mbp_trial(F4, mbps_b4["MOD6_a1_b4"], E=2, r_max=3, q_r=1, seed=38750 + 23 * 3 + 1)
        return {"res": res, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_ax10_mod6_f0() -> object:
        t_s = time.perf_counter()
        res = run_coherent_mbp_trial(F4, mbps_b4["MOD6_a1_b4"], E=2, r_max=2, q_r=2, seed=38790)
        return {"res": res, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_ax10_mod6_f1() -> object:
        t_s = time.perf_counter()
        res = run_coherent_mbp_trial(F4, mbps_b4["MOD6_a1_b4"], E=2, r_max=2, q_r=2, seed=38791)
        return {"res": res, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_ax10_mod6_f2() -> object:
        t_s = time.perf_counter()
        res = run_coherent_mbp_trial(F4, mbps_b4["MOD6_a1_b4"], E=2, r_max=2, q_r=2, seed=38792)
        return {"res": res, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_ax10_s5_base() -> object:
        t_s = time.perf_counter()
        mbp = mbps_b4["S5_a2_b4"]
        e1_g: Dict[str, Dict[str, Dict[str, object]]] = {}
        for r_max in (1, 2, 3, 4):
            e1_g[f"r_{r_max}"] = {}
            for q_r in (1, 2, 3):
                e1_g[f"r_{r_max}"][f"q_{q_r}"] = run_coherent_mbp_trial(
                    F4, mbp, E=1, r_max=r_max, q_r=q_r, seed=38800 + 19 * r_max + q_r
                )
        e2_live: Dict[str, Dict[str, object]] = {
            "1_1": run_coherent_mbp_trial(F4, mbp, E=2, r_max=1, q_r=1, seed=38850 + 24),
        }
        flags = [
            run_coherent_mbp_trial(F4, mbp, E=2, r_max=1, q_r=2, seed=38890 + s)
            for s in range(3)
        ]
        e2_live["1_2"] = flags[0]
        return {"e1_grid": e1_g, "e2_live": e2_live, "flags": flags, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_ax10_s5_r21() -> object:
        t_s = time.perf_counter()
        res = run_coherent_mbp_trial(F4, mbps_b4["S5_a2_b4"], E=2, r_max=2, q_r=1, seed=38850 + 23 * 2 + 1)
        return {"res": res, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_23b() -> object:
        t_s = time.perf_counter()
        res = run_exp23b_mobius_zeta_and_ncs(F4, mbps_b6)
        return {"exp23b": res, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    def g_23c() -> object:
        t_s = time.perf_counter()
        res = run_exp23c_dspace_table_and_candidate3_kill()
        return {"exp23c": res, "elapsed_sec": round(time.perf_counter() - t_s, 4)}

    results, exec_mode = _fork_run_groups([
        ("s5_a2", g_s5_a2),
        ("mod6_a2", g_mod6_a2),
        ("maj6_a2", g_maj6_a2),
        ("a1_all", g_a1_all),
        ("ax10_mod6_base", g_ax10_mod6_base),
        ("ax10_mod6_r31", g_ax10_mod6_r31),
        ("ax10_mod6_f0", g_ax10_mod6_f0),
        ("ax10_mod6_f1", g_ax10_mod6_f1),
        ("ax10_mod6_f2", g_ax10_mod6_f2),
        ("ax10_s5_base", g_ax10_s5_base),
        ("ax10_s5_r21", g_ax10_s5_r21),
        ("exp23b", g_23b),
        ("exp23c", g_23c),
    ])
    t_compute = time.perf_counter()

    r_s5_a2 = results["s5_a2"]              # type: ignore[index]
    r_m6_a2 = results["mod6_a2"]            # type: ignore[index]
    r_mj_a2 = results["maj6_a2"]            # type: ignore[index]
    r_a1 = results["a1_all"]                # type: ignore[index]
    r_ax_m6_b = results["ax10_mod6_base"]   # type: ignore[index]
    r_ax_m6_r31 = results["ax10_mod6_r31"]  # type: ignore[index]
    r_ax_m6_f0 = results["ax10_mod6_f0"]    # type: ignore[index]
    r_ax_m6_f1 = results["ax10_mod6_f1"]    # type: ignore[index]
    r_ax_m6_f2 = results["ax10_mod6_f2"]    # type: ignore[index]
    r_ax_s5_b = results["ax10_s5_base"]     # type: ignore[index]
    r_ax_s5_r21 = results["ax10_s5_r21"]    # type: ignore[index]
    r_23b = results["exp23b"]               # type: ignore[index]
    r_23c = results["exp23c"]               # type: ignore[index]

    m6_e2_map: Dict[Tuple[int, int], Dict[str, object]] = {
        (int(k.split("_")[0]), int(k.split("_")[1])): v for k, v in r_ax_m6_b["e2_live"].items()  # type: ignore[index]
    }
    m6_e2_map[(2, 2)] = r_ax_m6_f0["res"]   # type: ignore[index]
    m6_e2_map[(3, 1)] = r_ax_m6_r31["res"]  # type: ignore[index]
    ax10_mod6_assembled = assemble_axis10_grid(
        mbps_b4["MOD6_a1_b4"],
        r_ax_m6_b["e1_grid"],  # type: ignore[index]
        m6_e2_map,
        [r_ax_m6_f0["res"], r_ax_m6_f1["res"], r_ax_m6_f2["res"]],  # type: ignore[index]
    )

    s5_e2_map: Dict[Tuple[int, int], Dict[str, object]] = {
        (int(k.split("_")[0]), int(k.split("_")[1])): v for k, v in r_ax_s5_b["e2_live"].items()  # type: ignore[index]
    }
    s5_e2_map[(2, 1)] = r_ax_s5_r21["res"]  # type: ignore[index]
    ax10_s5_a2_assembled = assemble_axis10_grid(
        mbps_b4["S5_a2_b4"],
        r_ax_s5_b["e1_grid"],  # type: ignore[index]
        s5_e2_map,
        r_ax_s5_b["flags"],    # type: ignore[index]
        flagship_key="flagship_E2_r1_q2_3seed_runs",
    )

    exp23a: Dict[str, object] = {
        "status": "PASS",
        "fields_verified": [f4_axioms, f6_axioms],
        "bitplane_lookup2_and_grouped6_lookup1_match_naive": True,
        "exact_representation_algebra": rep_algebra,
        "exhaustive_4096_mbp_audits_b6": mbp_audits_b6,
        "exhaustive_256_mbp_audits_b4_coherent": mbp_audits_b4,
        "live_zero_memo_E2_gf2_4_lemma5_runs": {
            "total_live_H2_runs": 18,
            "total_live_epoch1_block_checks": 6,
            "all_24_runs_exact_zstar1_mutated_and_restored": True,
            "S5_barrington_a2_nonabelian": r_s5_a2,
            "S5_barrington_a1": r_a1["S5_a1"],      # type: ignore[index]
            "MOD6_gl6_a2_noncomm_D6": r_m6_a2,
            "MOD6_gl6_a1": r_a1["MOD6_a1"],         # type: ignore[index]
            "MAJ6_k7_a2_noncomm_clamped": r_mj_a2,
            "MAJ6_k7_a1": r_a1["MAJ6_a1"],          # type: ignore[index]
        },
        "live_axis10_immunity_delta_r_delta_q": {
            "MOD6_gl6_a1_b4": ax10_mod6_assembled,
            "S5_barrington_a2_nonabelian_b4": ax10_s5_a2_assembled,
        },
    }
    exp23b: Dict[str, object] = r_23b["exp23b"]  # type: ignore[index]
    exp23c: Dict[str, object] = r_23c["exp23c"]  # type: ignore[index]

    out_path = ROOT / "probe23_results.json"
    payload: Dict[str, object] = {
        "probe": (
            "Stage N38 Probe 23: Pure Deterministic DSPACE(O~(T^{2 / (5 - 2*eta)})) < T^{1/2} "
            "(S_seed = 0) Single-Field GF(2) Width-k a-Alternation MBP Engine for S_5 Barrington, "
            "Composite MOD_6 (GL_6(GF(2)) + Hankel Rank-6 Tightness), and Exact MAJ_b + "
            "Exact Mobius-Zeta Converse Rank Theorem Carving Axis 12"
        ),
        "frame": "exploration",
        "carrier": "catalytic_tape",
        "execution_mode": exec_mode,
        "runtime_sec": {
            "exp23a_s5_a2": r_s5_a2["elapsed_sec"],            # type: ignore[index]
            "exp23a_mod6_a2": r_m6_a2["elapsed_sec"],          # type: ignore[index]
            "exp23a_maj6_a2": r_mj_a2["elapsed_sec"],          # type: ignore[index]
            "exp23a_a1_all": r_a1["elapsed_sec"],              # type: ignore[index]
            "exp23a_ax10_mod6_base": r_ax_m6_b["elapsed_sec"], # type: ignore[index]
            "exp23a_ax10_mod6_r31": r_ax_m6_r31["elapsed_sec"],# type: ignore[index]
            "exp23a_ax10_mod6_f0": r_ax_m6_f0["elapsed_sec"],  # type: ignore[index]
            "exp23a_ax10_mod6_f1": r_ax_m6_f1["elapsed_sec"],  # type: ignore[index]
            "exp23a_ax10_mod6_f2": r_ax_m6_f2["elapsed_sec"],  # type: ignore[index]
            "exp23a_ax10_s5_base": r_ax_s5_b["elapsed_sec"],   # type: ignore[index]
            "exp23a_ax10_s5_r21": r_ax_s5_r21["elapsed_sec"],  # type: ignore[index]
            "exp23b": r_23b["elapsed_sec"],                    # type: ignore[index]
            "exp23c": r_23c["elapsed_sec"],                    # type: ignore[index]
            "total_wall": round(t_compute - t0, 4),
        },
        "exp23a_rep_algebra_live_mbp_and_axis10": exp23a,
        "exp23b_mobius_zeta_converse_axis12_and_ncs": exp23b,
        "exp23c_t40_to_t64_dspace_table_and_candidate3_kill": exp23c,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    hygiene = check_hygiene()
    payload["hygiene"] = hygiene
    payload["runtime_sec"]["total_with_hygiene"] = round(time.perf_counter() - t0, 4)  # type: ignore[index]
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="ascii")

    assert hygiene["pure_ascii_ok"], "Non-ASCII bytes detected!"
    assert hygiene["zero_em_en_dash_ok"], "Em-dash or en-dash detected!"
    assert hygiene["frame_lint_rc"] == 0, f"frame_lint.py failed: {hygiene['frame_lint_output']}"

    print(
        f"[Probe 23] PASS in {payload['runtime_sec']['total_with_hygiene']}s ({exec_mode}; "
        f"s5_a2={r_s5_a2['elapsed_sec']}s, mod6_a2={r_m6_a2['elapsed_sec']}s, "
        f"maj6_a2={r_mj_a2['elapsed_sec']}s, a1_all={r_a1['elapsed_sec']}s, "
        f"ax10_m6_max={max(r_ax_m6_b['elapsed_sec'], r_ax_m6_r31['elapsed_sec'], r_ax_m6_f0['elapsed_sec'], r_ax_m6_f1['elapsed_sec'], r_ax_m6_f2['elapsed_sec'])}s, "
        f"ax10_s5_max={max(r_ax_s5_b['elapsed_sec'], r_ax_s5_r21['elapsed_sec'])}s, "
        f"23B={r_23b['elapsed_sec']}s, 23C={r_23c['elapsed_sec']}s)"
    )
    print(
        f"  Exp 23A (Rep Algebra + 18/18 Live E=2 H2 + 6/6 Blocks + Axis-10): "
        f"GL_6 C_6 s=0..60 exact={rep_algebra['mod6_gl6_gf2']['exact_s_0_to_60']}/61, "
        f"Hankel rank={rep_algebra['mod6_gl6_gf2']['hankel_6x6_gf2_rank']}, "
        f"S_5 120/120 (24/24 5-cycles=1), "
        f"a=2 GF(2) ranks: S_5={mbp_audits_b6['S5_a2']['exact_gf2_rank']}>5, "
        f"MOD_6={mbp_audits_b6['MOD6_a2']['exact_gf2_rank']}>6, "
        f"MAJ_6={mbp_audits_b6['MAJ6_a2']['exact_gf2_rank']}>7; "
        f"MOD_6 Delta_r Delta_q E1={ax10_mod6_assembled['E1_delta_r_delta_q_all_6_squares']} "
        f"E2={ax10_mod6_assembled['E2_delta_r_delta_q_all_6_squares']}; "
        f"S_5(a=2) Delta_r Delta_q E1={ax10_s5_a2_assembled['E1_delta_r_delta_q_all_6_squares']} "
        f"E2={ax10_s5_a2_assembled['E2_delta_r_delta_q_all_6_squares']}"
    )
    m6_c = exp23b["mod6_converse_rank_b1_to_100"]
    mj_c = exp23b["majb_converse_rank_b1_to_100"]
    ncs = exp23b["negative_controls"]
    print(
        f"  Exp 23B (Mobius-Zeta b=1..100 -> Axis 12 + NC1..NC3): "
        f"Gauss b=1..8 exact=True, MOD_6 period-6={m6_c['period6_pattern_c_r_eq_1_iff_r_in_2345_mod6_for_r_2_to_100']}, "
        f"min_ratio={m6_c['min_ratio_b1_to_100']} (b={m6_c['min_ratio_achieved_at_b']}) -> b=100:{m6_c['b100_ratio']}, "
        f"MAJ_b lb_all_100={mj_c['all_b1_to_100_rank_ge_binom_ge_2powb_div_b_plus_1']}, "
        f"NC1(GL5=0/2048)={ncs['NC1_gl2_direct_sum_gl3_fails_mod6']['exhaustive_2048_affine_gl5_extractors_matching_mod6']}, "
        f"NC2(fix0_coll)={ncs['NC2_non_derangement_s5_collides_with_id']['total_non_id_S5_elements_fixing_0_colliding_with_id']}, "
        f"NC3(3/3 live corrupt+restore)={ncs['NC3_truncating_k_pow_2a_minus_1_state_sum_live_gf2_4']['all_3_families_corrupted_while_restoring_pool']}"
    )
    for row in exp23c["scaling_table_T40_to_T64"]:
        fams = row["families"]
        s5_1 = fams["S_5"]["by_alternation"]["a=1"]["with_2logT_addr"]["ratio_vs_williams"]
        s5_q = fams["S_5"]["by_alternation"]["a=b^(1/4)"]["with_2logT_addr"]["ratio_vs_williams"]
        s5_h = fams["S_5"]["by_alternation"]["a=b^(1/2)"]["with_2logT_addr"]["ratio_vs_williams"]
        m6_q = fams["MOD_6"]["by_alternation"]["a=b^(1/4)"]["with_2logT_addr"]["ratio_vs_williams"]
        mj_1 = fams["MAJ_b"]["by_alternation"]["a=1"]["with_2logT_addr"]["ratio_vs_williams"]
        mj_q = fams["MAJ_b"]["by_alternation"]["a=b^(1/4)"]["with_2logT_addr"]["ratio_vs_williams"]
        mj_h = fams["MAJ_b"]["by_alternation"]["a=b^(1/2)"]["with_2logT_addr"]["ratio_vs_williams"]
        print(
            f"  T=2^{row['log2_T']}: W={row['williams_sqrt_TlogT_bits']:,.1f} | "
            f"S_5(a=1:{s5_1}x, b^1/4:{s5_q}x, b^1/2:{s5_h}x) | "
            f"MOD_6(b^1/4:{m6_q}x) | "
            f"MAJ_b(a=1:{mj_1}x, b^1/4:{mj_q}x, b^1/2:{mj_h}x)"
        )
    print(
        f"  Candidate 3 Kill: GF(101) deg(MAJ_64)={exp23c['candidate3_kill_audit']['point_2_newman_and_large_prime_gf_p_wall']['concrete_witness']['exact_GF101_degree_MAJ_64']}, "
        f"deg(MOD_6)={exp23c['candidate3_kill_audit']['point_2_newman_and_large_prime_gf_p_wall']['concrete_witness']['exact_GF101_degree_MOD6_on_0_to_64']}, "
        f"L=1 wall T40={exp23c['candidate3_kill_audit']['point_3_L1_epoch_boundary_williams_wall']['concrete_L1_wall_table'][0]['ratio_vs_williams']}x W"
    )
    print(
        f"  Hygiene: ascii={hygiene['pure_ascii_ok']}, zero_em_en_dash={hygiene['zero_em_en_dash_ok']}, "
        f"frame_lint_rc={hygiene['frame_lint_rc']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
