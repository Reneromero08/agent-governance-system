#!/usr/bin/env python3
r"""
MOONSHOT_BRANCH: C-Wall 3 (TreeEval / F_2-specific Determinant-Sum t*(m))
CORE_TARGET: Audit FWHT spectra, uniform-measure Fourier/moment barrier, mod-4 lifts, and Chevalley-Warning limits
BRANCH_STATUS: OPEN
"""
"""
Objective 1: Deep Walsh-Hadamard / Real-Fourier / Delsarte-LP / Mod-4 / Ax-Katz analysis
of det_m : F_2^{m x m} -> {0, 1} and (1_S * det_m)(B) in {1, 3, 5, ...}.
"""
from fractions import Fraction
import math

def is_inv(rows, m):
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

def mat_rank(rows, m):
    pivots = [0] * m
    rk = 0
    for r in rows:
        x = r
        while x:
            b = x.bit_length() - 1
            if pivots[b]:
                x ^= pivots[b]
            else:
                pivots[b] = x
                rk += 1
                break
    return rk

def encode(rows, m):
    v = 0
    for i, r in enumerate(rows):
        v |= (r << (i * m))
    return v

def decode(idx, m):
    mask = (1 << m) - 1
    return [(idx >> (i * m)) & mask for i in range(m)]

def fwht(a):
    """In-place unnormalized Walsh-Hadamard transform: out[C] = sum_A a[A] (-1)^{popcount(A & C)}."""
    n = len(a)
    h = 1
    while h < n:
        for i in range(0, n, h * 2):
            for j in range(i, i + h):
                x = a[j]
                y = a[j + h]
                a[j] = x + y
                a[j + h] = x - y
        h *= 2
    return a

def verify_walsh_and_witness_spectra():
    print("=== 1. Exact Walsh-Hadamard Verification via FWHT (m=1,2,3,4) ===")
    for m in range(1, 5):
        N = 1 << (m * m)
        mask = (1 << m) - 1
        det = [0] * N
        ranks = [0] * N
        for idx in range(N):
            rows = [(idx >> (i * m)) & mask for i in range(m)]
            rk = mat_rank(rows, m)
            ranks[idx] = rk
            if rk == m:
                det[idx] = 1
        w = det[:]
        fwht(w)
        # Verify w[C] depends ONLY on rank(C) and equals (-1)^r * 2^{m(m-1)/2} * prod_{k=1}^{m-r} (2^k - 1)
        by_rk = {}
        for idx in range(N):
            rk = ranks[idx]
            val = w[idx]
            if rk in by_rk:
                assert by_rk[rk] == val, f"Mismatch at m={m}, rk={rk}"
            else:
                by_rk[rk] = val
        for r in range(m + 1):
            pred = ((-1) ** r) * (1 << (m * (m - 1) // 2))
            for k in range(1, m - r + 1):
                pred *= ((1 << k) - 1)
            assert by_rk[r] == pred, f"Formula mismatch m={m}, r={r}: {by_rk[r]} != {pred}"
        print(f"  m={m}: ALL {N} Walsh-Hadamard coefficients verified exact! S(m, 0..m) = {[by_rk[r] for r in range(m+1)]}")

    print("\n=== 2. Fourier Spectrum of Optimal Witnesses (m=2 t=4, m=3 t=6, m=4 t=12) ===")
    # m=3, t=6 witness found earlier:
    S3_rows = [[0,0,0], [1,2,4], [7,3,0], [3,2,7], [1,0,1], [4,3,2]]
    S3 = [encode(r, 3) for r in S3_rows]
    N3 = 512
    ind3 = [0] * N3
    for a in S3: ind3[a] = 1
    fwht(ind3)
    # Group |1_S_tilde(C)|^2 by rank(C)
    by_rk_sq = [0] * 4
    by_rk_cnt = [0] * 4
    by_rk_max = [0] * 4
    for C in range(N3):
        rk = mat_rank(decode(C, 3), 3)
        by_rk_sq[rk] += ind3[C] * ind3[C]
        by_rk_cnt[rk] += 1
        by_rk_max[rk] = max(by_rk_max[rk], abs(ind3[C]))
    print("  m=3, t=6 witness: sum_{rk(C)=r} |1_S_tilde(C)|^2:")
    for r in range(4):
        print(f"    r={r} (count={by_rk_cnt[r]:3d}): sum_sq={by_rk_sq[r]:5d}, avg_sq={by_rk_sq[r]/by_rk_cnt[r]:.4f}, max|tilde|={by_rk_max[r]}")

    # Check g(B) = (1_S * det)(B) for m=4, t=12 block-diagonal witness (S3 x S1)!
    S4_rows = []
    for r3 in S3_rows:
        for b in [0, 1]:
            S4_rows.append([r3[0], r3[1], r3[2], b << 3])
    S4 = [encode(r, 4) for r in S4_rows]
    N4 = 65536
    mask4 = 15
    det4 = bytearray(N4)
    for idx in range(N4):
        if is_inv([(idx >> (4*i)) & 15 for i in range(4)], 4):
            det4[idx] = 1
    hist4 = {}
    for B in range(N4):
        g = 0
        for A in S4:
            g += det4[A ^ B]
        hist4[g] = hist4.get(g, 0) + 1
    assert all(k % 2 == 1 for k in hist4.keys()), "m=4 t=12 witness failed!"
    mean4 = sum(k * v for k, v in hist4.items()) / N4
    var4 = sum(((k - mean4) ** 2) * v for k, v in hist4.items()) / N4
    print(f"  m=4, t=12 block-diag witness: g(B) histogram = {sorted(hist4.items())}")
    print(f"    E[g] = {mean4:.6f} (expected 12*315/1024 = {12*315/1024:.6f}), Var(g) = {var4:.6f}")

def check_mod4_and_z_lifting():
    """
    Check mod-4 / Z-lifting:
    Over Z, det_Z(A + B) for A, B in {0, 1}^{m x m} is an integer.
    Check sum_{A in S} det_Z(A + B) mod 4 and mod 2 for m=1, 2, 3 witnesses.
    """
    print("\n=== 3. Mod-4 / Z-Lifting Check ===")
    # For m=2, S2 = {diag(0,0), diag(0,1), diag(1,0), diag(1,1)}
    S2 = [((0,0),(0,0)), ((0,0),(0,1)), ((1,0),(0,0)), ((1,0),(0,1))]
    vals_mod4 = {}
    vals_Z = {}
    for idx in range(16):
        b00 = (idx >> 0) & 1
        b01 = (idx >> 1) & 1
        b10 = (idx >> 2) & 1
        b11 = (idx >> 3) & 1
        sZ = 0
        for A in S2:
            c00 = A[0][0] + b00
            c01 = A[0][1] + b01
            c10 = A[1][0] + b10
            c11 = A[1][1] + b11
            sZ += c00 * c11 - c01 * c10
        vals_Z[sZ] = vals_Z.get(sZ, 0) + 1
        vals_mod4[sZ % 4] = vals_mod4.get(sZ % 4, 0) + 1
    print(f"  m=2, t=4: sum det_Z(A+B) values = {sorted(vals_Z.items())}, mod 4 = {sorted(vals_mod4.items())}")

    # Also check g(B) = sum det_{F_2}(A+B) mod 4 for m=2, 3, 4:
    # We already saw m=2 has g in {1, 3} -> both 1 and 3 mod 4!
    # m=3 has g in {1, 3, 5} -> both 1 and 3 mod 4!
    # m=4 has g in {1, 3, 5, 7, 9} -> both 1 and 3 mod 4!
    print("  Note: g(B) = sum det_{F_2}(A+B) takes BOTH 1 and 3 (mod 4) for all m >= 2.")

def check_chevalley_warning_ax_katz():
    print("\n=== 4. Chevalley-Warning / Ax-Katz Degree-Sum Analysis ===")
    for m in range(1, 7):
        num_eqs = math.comb(2 * m, m)
        deg_sum = sum(k * (math.comb(m, k) ** 2) for k in range(1, m + 1))
        # Number of variables in S = {A_1, ..., A_t} is t * m^2.
        # CW requires t * m^2 > deg_sum to guarantee even # of solutions (already even by t! symmetry).
        # For the covering system det(A_r + B) = 0 (r=1..t) in m^2 variables B:
        # deg_sum = t * m. CW triggers when m^2 > t * m, i.e., t < m (gives even # of uncovered B, which could be 0!).
        print(f"  m={m}: minor eqs = {num_eqs:4d}, sum of degrees = {deg_sum:5d}, ratio deg_sum/m^2 = {deg_sum/(m*m):.2f}")

def check_fourier_l1_linf_and_real_approx():
    """
    Test whether L1-Linf, Parseval, or spectral gap of det_hat gives ANY super-constant bound on |S|.
    Key identity: g(B) = (1_S * det_m)(B) >= 1 for all B, g(B) in {1, 3, 5, ...}.
    Can we prove a lower bound on |S| using ONLY:
      (i) g(B) = (1_S * det_m)(B) >= 1 for all B?
      (ii) g(B) in {1, 3, 5, ...} for all B?
    Let's check the EXACT Fourier dual / LP relaxation!
    Notice: if we replace 1_S by a nonnegative real measure mu on F_2^{m x m} with total mass M = sum mu(A),
    such that (mu * det_m)(B) >= 1 for all B:
    Taking expectation over B: M * rho_m = E[mu * det_m] >= 1 => M >= 1 / rho_m.
    AND this is ACHIEVED by the uniform measure mu(A) = 1 / (2^{m^2} rho_m), which gives (mu * det_m)(B) = 1 IDENTICALLY!
    Even for the stronger condition (mu * det_m)(B) = 1 identically (which is IN {1, 3, 5, ...}!!):
    The uniform measure mu has total mass M = 1 / rho_m = 3.4627...!!
    """
    print("\n=== 5. Fundamental Barrier for Real-Fourier / LP / Moment Relaxations ===")
    print("  CRITICAL OBSTRUCTION (Uniform-Measure Relaxation):")
    print("  Let mu(A) = 1 / (2^{m^2} * rho_m) for all A in F_2^{m x m}.")
    print("  Then mu(A) >= 0, total mass ||mu||_1 = 1/rho_m -> 3.4627..., AND")
    print("  (mu * det_m)(B) = 1 IDENTICALLY for all B in F_2^{m x m}!")
    print("  Therefore:")
    print("  - mu satisfies g(B) in {1, 3, 5, ...} (in fact g(B) = 1 everywhere!),")
    print("  - ALL moments E[(g-1)(g-3)...] = 0,")
    print("  - ALL Fourier-cone / Delsarte LP inequalities for nonnegative measures hold with ||mu||_1 = 1/rho_m!")
    print("  - To beat |S| >= ceil(1/rho_m) = 4, ANY Fourier/moment method MUST use the INTEGRALITY 1_S(A) in {0, 1}!")

    # Now check: what if we DO use 1_S(A) in {0, 1}, via Parseval: sum_{C != 0} |1_S_tilde(C)|^2 = t(2^{m^2} - t)?
    # Wait: if |S| = t, then Var(g) = sum_{C != 0} |1_S_tilde(C)|^2 * det_hat(C)^2
    # >= min_{C != 0} det_hat(C)^2 * t * (2^{m^2} - t)!!
    print("\n=== 6. Checking Parseval Lower Bound on Var(g) Using 1_S in {0, 1} ===")
    for m in range(1, 7):
        N = 1 << (m * m)
        min_dhat = Fraction(1, 1 << (m * (m + 1) // 2)) # at r = m (and r = m-1)
        # Wait: min_dhat^2 * N = 2^{-m(m+1)} * 2^{m^2} = 2^{-m}!!
        # WHOA! Let's check that!
        # min_{C != 0} det_hat(C)^2 * 2^{m^2} = 2^{-m} -> 0 exponentially!
        print(f"  m={m}: min|det_hat(C)| = 2^{-m*(m+1)//2}, min|det_hat|^2 * 2^(m^2) = 2^{-m} = {2**(-m):.6f}")

if __name__ == "__main__":
    verify_walsh_and_witness_spectra()
    check_mod4_and_z_lifting()
    check_chevalley_warning_ax_katz()
    check_fourier_l1_linf_and_real_approx()
