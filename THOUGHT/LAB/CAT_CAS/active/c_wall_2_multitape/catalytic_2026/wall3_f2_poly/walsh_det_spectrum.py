#!/usr/bin/env python3
r"""
MOONSHOT_BRANCH: C-Wall 3 (TreeEval / F_2-specific Determinant-Sum t*(m))
CORE_TARGET: Compute and verify exact closed-form Walsh-Hadamard rank spectrum of det_m over F_2^{m x m}
BRANCH_STATUS: OPEN
"""
"""
Exact Walsh-Hadamard (F_2-Fourier) spectrum of det_m : F_2^{m x m} -> {0, 1}
for m = 1, 2, 3, 4, plus verification of the closed-form formula for all (m, r),
and spectral / Parseval / L1-Linf / moment / LP bounds on t*(m).
"""
from fractions import Fraction
import math

def gl_size(m):
    res = 1
    for j in range(m):
        res *= (1 << m) - (1 << j)
    return res

def is_invertible_rows(rows, m):
    # rows is a list of m integers, each an m-bit bitmask
    basis = []
    for r in rows:
        x = r
        for b in basis:
            lsb = b & -b
            if x & lsb:
                x ^= b
        if x == 0:
            return False
        # insert keeping basis reduced? Actually just keep pivot bit
        # Simpler: Gaussian elimination by MSB
        basis.append(x)
        basis.sort(reverse=True)
    return True

def is_invertible_fast(rows, m):
    # Gaussian elimination over F_2 on m bitmasks
    pivots = [0] * m
    for r in rows:
        x = r
        while x:
            b = x.bit_length() - 1
            if pivots[b]:
                x ^= pivots[b]
            else:
                pivots[b] = x
                break
        else:
            return False
    return True

def compute_spectrum_exact(m):
    """Compute S(m, r) = sum_{A in GL_m(F_2)} (-1)^{a_11 + ... + a_rr} for r=0..m."""
    N = 1 << (m * m)
    mask = (1 << m) - 1
    S = [0] * (m + 1)
    for idx in range(N):
        rows = [(idx >> (i * m)) & mask for i in range(m)]
        if not is_invertible_fast(rows, m):
            continue
        # compute partial diagonal parities
        parity = 0
        S[0] += 1
        for r in range(1, m + 1):
            bit = (rows[r - 1] >> (r - 1)) & 1
            parity ^= bit
            S[r] += -1 if parity else 1
    return S

def closed_form_S(m, r):
    """
    Test conjecture for S(m, r) = sum_{A in GL_m(F_2)} (-1)^{tr(I_r A)}.
    Let's compute the ratio S(m, r) / |GL_m(F_2)| first to see the pattern.
    """
    # Known formula for Kloosterman-like Gauss sum over GL_m(F_q):
    # Wait: for q=2, let's check (-1)^r * |GL_m| / prod_{j=0}^{r-1} (2^m - 2^j)? No, wait!
    # Let's test after printing.
    pass

def main():
    print("=== Exact Walsh-Hadamard Spectrum of det_m over F_2 ===")
    for m in range(1, 5):
        S = compute_spectrum_exact(m)
        G = gl_size(m)
        N = 1 << (m * m)
        print(f"\nm = {m}: |GL_m| = {G}, 2^(m^2) = {N}, rho_m = {G/N:.8f}")
        for r in range(m + 1):
            ratio = Fraction(S[r], G)
            fhat = Fraction(S[r], N)
            print(f"  r={r}: S(m,r) = {S[r]:>8d},  S(m,r)/|GL_m| = {str(ratio):>16s},  det_hat(r) = {str(fhat):>16s} ({float(fhat):+.8f})")

    # Check if S(m, r) = (-1)^r * 2^{r(r-1)/2} * |GL_{m-r}(F_2)| * 2^{...}
    print("\n=== Checking Closed-Form Formula for S(m, r) ===")
    # Wait: S(m, r) = (-1)^r * 2^{r(r-1)/2} * prod_{j=r}^{m-1} (2^m - 2^j) ?? Let's check!
    for m in range(1, 5):
        S = compute_spectrum_exact(m)
        ok = True
        for r in range(m + 1):
            pred = ((-1) ** r) * (1 << (r * (r - 1) // 2))
            for j in range(r, m):
                pred *= ((1 << m) - (1 << j))
            if pred != S[r]:
                ok = False
                print(f"  MISMATCH at m={m}, r={r}: S={S[r]}, pred={pred}")
        if ok:
            print(f"  m={m}: EXACT MATCH with S(m,r) = (-1)^r * 2^(r(r-1)/2) * prod_{{j=r}}^{{m-1}} (2^m - 2^j)!")

    # Compute L1 norm of det_hat (number of rank-r matrices * |det_hat(r)|)
    print("\n=== L1, L2, Spectral Gap of det_m ===")
    for m in range(1, 7):
        N = 1 << (m * m)
        l1 = Fraction(0)
        l2_sq = Fraction(0)
        for r in range(m + 1):
            # number of m x m matrices of rank r over F_2:
            # num_r = prod_{i=0}^{r-1} (2^m - 2^i)^2 / (2^r - 2^i)
            num_r = 1
            den_r = 1
            for i in range(r):
                num_r *= ((1 << m) - (1 << i)) ** 2
                den_r *= ((1 << r) - (1 << i))
            count_r = num_r // den_r
            S_mr = ((-1) ** r) * (1 << (r * (r - 1) // 2))
            for j in range(r, m):
                S_mr *= ((1 << m) - (1 << j))
            fhat = Fraction(S_mr, N)
            l1 += count_r * abs(fhat)
            l2_sq += count_r * fhat * fhat
        rho = Fraction(gl_size(m), N)
        # Note: sum_{C} det_hat(C)^2 = E[det^2] = E[det] = rho_m (Parseval!)
        assert l2_sq == rho, f"Parseval failed for m={m}: {l2_sq} != {rho}"
        print(f"  m={m}: rho_m = {float(rho):.6f}, ||det_hat||_1 = {float(l1):.6f}, ||det_hat||_inf (r>=1) = {float(Fraction(gl_size(m), N * ((1<<m)-1))):.6f}, 1/(1-rho) = {float(1/(1-rho)):.4f}")

if __name__ == "__main__":
    main()
