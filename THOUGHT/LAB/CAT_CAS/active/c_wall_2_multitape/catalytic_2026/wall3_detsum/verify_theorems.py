#!/usr/bin/env python3
r"""Self-contained pure-stdlib verifier for C-Wall 3 Determinant-Sum lower-bound strike.

MOONSHOT_BRANCH: C-Wall 3 (TreeEval / standalone s = m Determinant-Sum problem)
CORE_TARGET: Algebraic structure, F_bar2 barrier, s=2m collapse, and m=4 witness verification for t*(m)
BRANCH_STATUS: OPEN
"""
import itertools
import random

def poly_mul(a, b):
    res = 0
    while b:
        if b & 1:
            res ^= a
        a <<= 1
        b >>= 1
    return res

def poly_mod(a, mod, deg):
    while a.bit_length() - 1 >= deg:
        shift = (a.bit_length() - 1) - deg
        a ^= (mod << shift)
    return a

def gf_mul(a, b, mod, deg):
    return poly_mod(poly_mul(a, b), mod, deg)

def gf_pow(a, e, mod, deg):
    res = 1
    base = a
    while e > 0:
        if e & 1:
            res = gf_mul(res, base, mod, deg)
        base = gf_mul(base, base, mod, deg)
        e >>= 1
    return res

def verify_barrier_theorem():
    """
    Verify Theorem 3: Over GF(2^k) (characteristic 2), for odd m,
    the m+1 distinct roots of P(x) = x^{m+1} + x + 1 satisfy:
      sum_{r=1}^{m+1} lambda_r^j = 0 for 0 <= j < m, and = 1 for j = m.
    Hence sum_{r=1}^{m+1} det(lambda_r I_m + B) = 1 for ALL B in GF(2^k)^{m x m}!
    """
    # Test m = 3: P(x) = x^4 + x + 1 is irreducible over F_2, splits completely in GF(2^4)!
    mod4 = 0b10011 # x^4 + x + 1
    roots_m3 = []
    for x in range(16):
        val = gf_pow(x, 4, mod4, 4) ^ x ^ 1
        if val == 0:
            roots_m3.append(x)
    assert len(roots_m3) == 4, f"Expected 4 distinct roots, got {len(roots_m3)}"
    for j in range(4):
        s = 0
        for r in roots_m3:
            s ^= gf_pow(r, j, mod4, 4)
        expected = 1 if j == 3 else 0
        assert s == expected, f"m=3, j={j}: got {s}, expected {expected}"
    print(f"Theorem 3 verified for m=3 over GF(2^4): 4 distinct roots {roots_m3} give power sums [0, 0, 0, 1]!")

    # Test m = 5: P(x) = x^6 + x + 1 is irreducible over F_2, splits completely in GF(2^6)!
    mod6 = 0b1000011 # x^6 + x + 1
    roots_m5 = []
    for x in range(64):
        val = gf_pow(x, 6, mod6, 6) ^ x ^ 1
        if val == 0:
            roots_m5.append(x)
    assert len(roots_m5) == 6, f"Expected 6 distinct roots, got {len(roots_m5)}"
    for j in range(6):
        s = 0
        for r in roots_m5:
            s ^= gf_pow(r, j, mod6, 6)
        expected = 1 if j == 5 else 0
        assert s == expected, f"m=5, j={j}: got {s}, expected {expected}"
    print(f"Theorem 3 verified for m=5 over GF(2^6): 6 distinct roots {roots_m5} give power sums [0, 0, 0, 0, 0, 1]!")

def det_f2_list(rows, n):
    r = list(rows)
    for col in range(n):
        bit = 1 << col
        piv = next((i for i in range(col, n) if r[i] & bit), -1)
        if piv == -1:
            return 0
        if piv != col:
            r[col], r[piv] = r[piv], r[col]
        for i in range(col + 1, n):
            if r[i] & bit:
                r[i] ^= r[col]
    return 1

def verify_s2m_collapse():
    """Verify Theorem 5: For s = 2m, single matrix A = [[0, I_m], [I_m, 0]] gives det(A + diag(B, 0)) = 1 for all B."""
    for m in [1, 2, 3, 4]:
        s = 2 * m
        # Build A = [[0, I_m], [I_m, 0]]
        A = [0] * s
        for i in range(m):
            A[i] = 1 << (m + i)
            A[m + i] = 1 << i
        trials = (1 << (m * m)) if m <= 3 else 5000
        for t in range(trials):
            x = t if m <= 3 else random.randint(0, (1 << (m * m)) - 1)
            M = list(A)
            mask = (1 << m) - 1
            for i in range(m):
                M[i] ^= (x >> (i * m)) & mask
            assert det_f2_list(M, s) == 1
        print(f"Theorem 5 verified for m={m}, s={s}: single shift matrix A gives det(A + diag(B,0)) = 1 ({trials} checks).")

def verify_m4_t12_witness():
    S = [0x0000, 0x768c, 0x1f4e, 0x8040, 0x803e, 0xda05,
         0x900c, 0x9469, 0xa11c, 0xe101, 0x0549, 0xf288]
    assert len(set(S)) == 12
    # Precompute det4
    det4 = [det_f2_list([(x >> (4*r)) & 15 for r in range(4)], 4) for x in range(65536)]
    for B in range(65536):
        tot = 0
        for A in S:
            tot ^= det4[A ^ B]
        assert tot == 1, f"Failed at B={B:#06x}"
    print("m=4, t=12 unstructured witness directly verified over all 65,536 matrices B in F_2^{4x4}: PASS!")

if __name__ == "__main__":
    verify_barrier_theorem()
    verify_s2m_collapse()
    verify_m4_t12_witness()
