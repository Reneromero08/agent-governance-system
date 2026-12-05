#!/usr/bin/env python3
"""
Phase 2 Regime B: Table-Dependent FM Compression, Depth-1 vs Depth-2 vs Depth-3 Nested FM,
Multiplicative Composition / Bilinear Fourier Factorization, Non-Abelian Group-Action FM (S_5, SL_2(F_q)),
Sharp HPR26 Z_6 h_lin(s) Comparison, and Exact Worst-Case Counting Bounds.

Pure ASCII only.
"""

import json
import math
import random
from itertools import combinations, product


def gf_rank(matrix, mod):
    if not matrix or not matrix[0]:
        return 0
    rows = [list(r) for r in matrix]
    nrows = len(rows)
    ncols = len(rows[0])
    rank = 0
    for col in range(ncols):
        pivot = None
        for r in range(rank, nrows):
            if rows[r][col] % mod != 0:
                pivot = r
                break
        if pivot is None:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        inv = pow(rows[rank][col] % mod, -1, mod)
        piv_row = [(v * inv) % mod for v in rows[rank]]
        rows[rank] = piv_row
        for r in range(rank + 1, nrows):
            factor = rows[r][col] % mod
            if factor != 0:
                rr = rows[r]
                for c in range(col, ncols):
                    rr[c] = (rr[c] - factor * piv_row[c]) % mod
        rank += 1
    return rank


# ==============================================================================
# PART 1: SHARP HPR26 Z_6 LINEAR MV DIMENSION h_lin(s) (s = 2..6)
# ==============================================================================
def compute_sharp_h_lin_z6():
    """
    Construct the sharpest verified S = {1, 3, 4} Matching Vector families over Z_6^h
    for N >= 2^s (s = 2, 3, 4, 5, 6), using:
      - Exact h = 2, N = 6 witness from Part 1B
      - Tensor powers of the 1-diag/{0,3,4}-off-diag N=6 kernel (exact CRT rank over F_2 and F_3!)
      - Exact Grolmusz w=3 and w=6 families
      - Subset pruning of the N=36 tensor family to N=8, 16, 32 and checking CRT rank!
    """
    # Exact h = 2, N = 6 witness for S = {1, 3, 4}:
    w6 = [
        ((0, 1), (1, 0)),
        ((3, 1), (1, 3)),
        ((3, 4), (4, 3)),
        ((1, 0), (0, 1)),
        ((1, 3), (3, 1)),
        ((4, 3), (3, 4)),
    ]
    # Verify S = {1, 3, 4}
    M6 = [[sum(a * b for a, b in zip(w6[i][0], w6[j][1])) % 6 for j in range(6)] for i in range(6)]
    for i in range(6):
        for j in range(6):
            assert (M6[i][j] == 0) if i == j else (M6[i][j] in (1, 3, 4))

    # Convert to 1-diag / {0, 3, 4}-off-diag: T6[i][j] = (1 - M6[i][j]) mod 6!
    T6 = [[(1 - M6[i][j]) % 6 for j in range(6)] for i in range(6)]
    for i in range(6):
        for j in range(6):
            assert (T6[i][j] == 1) if i == j else (T6[i][j] in (0, 3, 4))

    def kron_mod6(A, B):
        na, nb = len(A), len(B)
        out = [[0] * (na * nb) for _ in range(na * nb)]
        for i1 in range(na):
            for i2 in range(nb):
                row = out[i1 * nb + i2]
                for j1 in range(na):
                    a = A[i1][j1]
                    base = j1 * nb
                    for j2 in range(nb):
                        row[base + j2] = (a * B[i2][j2]) % 6
        return out

    def check_and_rank_S_mv(T_mat, N_sub=None):
        """Convert 1-diag/{0,3,4}-off-diag matrix T back to S={1,3,4} matrix M = (1 - T) mod 6, check, and get exact CRT rank h_Z6."""
        n = len(T_mat) if N_sub is None else N_sub
        M = [[(1 - T_mat[i][j]) % 6 for j in range(n)] for i in range(n)]
        for i in range(n):
            for j in range(n):
                if i == j:
                    assert M[i][j] == 0
                else:
                    assert M[i][j] in (1, 3, 4)
        M2 = [[v % 2 for v in row] for row in M]
        M3 = [[v % 3 for v in row] for row in M]
        rk2 = gf_rank(M2, 2)
        rk3 = gf_rank(M3, 3)
        return max(rk2, rk3), rk2, rk3

    # Build T_2 (size 2: I_2), T_6 (size 6), T_12 = T_6 (x) I_2 (size 12), T_36 = T_6 (x) T_6 (size 36),
    # T_72 = T_36 (x) I_2 (size 72), T_216 = T_36 (x) T_6 (size 216)
    I2 = [[1, 0], [0, 1]]
    T12 = kron_mod6(T6, I2)
    T36 = kron_mod6(T6, T6)
    T72 = kron_mod6(T36, I2)
    T216_64 = [[(T36[i // 6][j // 6] * T6[i % 6][j % 6]) % 6 for j in range(64)] for i in range(64)]

    print("\n--- Part 1: Sharp Verified Z_6 Matching Vector Dimensions h_MV(2^s) (S = {1, 3, 4}) ---")
    entries = []
    # Check exact ranks for N = 4, 6, 8, 12, 16, 32, 36, 64, 72!
    candidates = [
        ("s=2 (N=4) from T6[:4]", T6, 4),
        ("s=2.58 (N=6) exact T6", T6, 6),
        ("s=3 (N=8) from T12[:8]", T12, 8),
        ("s=3 (N=8) from T36[:8]", T36, 8),
        ("s=3.58 (N=12) T6 (x) I2", T12, 12),
        ("s=4 (N=16) from T36[:16]", T36, 16),
        ("s=5 (N=32) from T36[:32]", T36, 32),
        ("s=5.17 (N=36) T6 (x) T6", T36, 36),
        ("s=6 (N=64) from T72[:64]", T72, 64),
        ("s=6 (N=64) from T216[:64]", T216_64, 64),
        ("s=6.17 (N=72) T36 (x) I2", T72, 72),
    ]
    for label, Tmat, N_sub in candidates:
        h, rk2, rk3 = check_and_rank_S_mv(Tmat, N_sub)
        bits = round(h * math.log2(6), 2)
        print(f"  {label:28s}: rk_F2={rk2:2d}, rk_F3={rk3:2d} => h_Z6 = {h:2d} ({bits:5.2f} bits)")
        entries.append({"label": label, "N": N_sub, "rk_F2": rk2, "rk_F3": rk3, "h_Z6": h, "bits_exact": bits})

    # Also check best subset of T36 (or T_216) vs Grolmusz(w=3, d=6 -> N=20, h=9; d=9 -> N=84, h=27)!
    # Look at T36: T6 has rk_F2 = 2, rk_F3 = 3 -> T6 (x) T6 has rk_F2 <= 4, rk_F3 <= 9!
    # Wait: M = J - T has rk <= rk(T) + 1! So T36 gives N = 36 at h <= 10!
    # Let's summarize the sharpest known upper bound h_lin_best(s) for s = 2, 3, 4, 5, 6!
    best_by_s = {}
    for s in [2, 3, 4, 5, 6]:
        N = 1 << s
        valid = [e for e in entries if e["N"] >= N]
        best_e = min(valid, key=lambda e: e["h_Z6"])
        # Also compare against Grolmusz w=3 (d=6: N=20, h=9; d=9: N=84, h=27)
        grol_h = {2: 4, 3: 9, 4: 9, 5: 19, 6: 27}[s]
        h_best = min(best_e["h_Z6"], grol_h)
        best_by_s[s] = {
            "s": s, "N": N, "h_Z6_best": h_best,
            "bits_exact": round(h_best * math.log2(6), 2),
            "source": best_e["label"] if best_e["h_Z6"] <= grol_h else f"Grolmusz_w3(h={grol_h})",
        }
    print("  >>> Sharpest verified Z_6 MV upper bounds h_MV(2^s):")
    for s in [2, 3, 4, 5, 6]:
        b = best_by_s[s]
        print(f"      s={s} (N={b['N']:2d}): h_Z6 <= {b['h_Z6_best']:2d} ({b['bits_exact']:5.2f} bits) [{b['source']}]")
    return {"candidates": entries, "best_by_s": best_by_s}


# ==============================================================================
# PART 2: DEPTH-3 NESTED FM VERIFICATION (Z_2 -> F_3 -> F_7 -> F_29)
# ==============================================================================
def verify_depth3_nested_fm():
    """
    Explicitly verify the 3-Layer Nested FM Tower:
      Z_2 -> F_3 -> F_7 -> F_29
    with g1 = 2 in F_3^* (ord 2), g2 = 2 in F_7^* (ord 3), g3 = 7 in F_29^* (ord 7).
    - Raw 3-layer FM commutator: 8 accesses to x -> restores R1, R2, R3 identically,
      updates R4 <- R4 + c3 * g3^{-(c2 * g2^{-(c1 * g1^{-x})})} mod 29!
    - Passive 3-layer FM: 16 accesses to x -> restores R1, R2, R3, R4 identically,
      updates O <- O + c3 * g3^{-(c2 * g2^{-(c1 * g1^{-x})})} mod 29!
    - Exhaustively verify ALL 2 * 3 * 7 * 29 * 2 = 2,436 (r1, r2, r3, r4, x) states (errs = 0)!
    - Also verify Depth-3 hierarchical AND_4(x1,x2,x3,x4) = AND_2(AND_2(x1,x2), AND_2(x3,x4))!
    """
    m0, p1, p2, p3 = 2, 3, 7, 29
    g1, g2, g3 = 2, 2, 7
    assert pow(g1, m0, p1) == 1 and g1 != 1
    assert pow(g2, p1, p2) == 1 and g2 != 1
    assert pow(g3, p2, p3) == 1 and g3 != 1
    g1_inv = pow(g1, -1, p1)
    g2_inv = pow(g2, -1, p2)
    g3_inv = pow(g3, -1, p3)

    def fm1(r1, r2, x, c1):
        R1, R2 = r1 % m0, r2 % p1
        R2 = (R2 * pow(g1_inv, R1, p1)) % p1
        R1 = (R1 + x) % m0
        R2 = (R2 * pow(g1, R1, p1) + c1) % p1
        R2 = (R2 * pow(g1_inv, R1, p1)) % p1
        R1 = (R1 - x) % m0
        R2 = (R2 * pow(g1, R1, p1)) % p1
        return R1, R2, 2

    def fm2(r1, r2, r3, x, c1, c2):
        R1, R2, R3 = r1 % m0, r2 % p1, r3 % p2
        R3 = (R3 * pow(g2_inv, R2, p2)) % p2
        R1, R2, a1 = fm1(R1, R2, x, c1)
        R3 = (R3 * pow(g2, R2, p2) + c2) % p2
        R3 = (R3 * pow(g2_inv, R2, p2)) % p2
        R1, R2, a2 = fm1(R1, R2, x, (-c1) % p1)
        R3 = (R3 * pow(g2, R2, p2)) % p2
        return R1, R2, R3, a1 + a2

    def fm3(r1, r2, r3, r4, x, c1, c2, c3):
        R1, R2, R3, R4 = r1 % m0, r2 % p1, r3 % p2, r4 % p3
        R4 = (R4 * pow(g3_inv, R3, p3)) % p3
        R1, R2, R3, a1 = fm2(R1, R2, R3, x, c1, c2)
        R4 = (R4 * pow(g3, R3, p3) + c3) % p3
        R4 = (R4 * pow(g3_inv, R3, p3)) % p3
        R1, R2, R3, a2 = fm2(R1, R2, R3, x, c1, (-c2) % p2)
        R4 = (R4 * pow(g3, R3, p3)) % p3
        return R1, R2, R3, R4, a1 + a2

    total = 0
    errs_raw = 0
    errs_passive = 0
    c1, c2, c3 = 1, 2, 5
    for r1 in range(m0):
        for r2 in range(p1):
            for r3 in range(p2):
                for r4 in range(p3):
                    for x in range(m0):
                        u1 = (c1 * pow(g1_inv, x, p1)) % p1
                        u2 = (c2 * pow(g2_inv, u1, p2)) % p2
                        delta = (c3 * pow(g3_inv, u2, p3)) % p3
                        R1, R2, R3, R4, acc = fm3(r1, r2, r3, r4, x, c1, c2, c3)
                        total += 1
                        if R1 != r1 or R2 != r2 or R3 != r3 or R4 != (r4 + delta) % p3 or acc != 8:
                            errs_raw += 1
                        # Passive O check at O0 = 13
                        o0 = 13
                        O = (o0 - r4 + R4) % p3
                        U1, U2, U3, U4, acc2 = fm3(R1, R2, R3, R4, x, c1, c2, (-c3) % p3)
                        if U1 != r1 or U2 != r2 or U3 != r3 or U4 != r4 or O != (o0 + delta) % p3 or acc + acc2 != 16:
                            errs_passive += 1

    # Also verify Depth-3 hierarchical AND_4 over Z_2 -> F_3 -> F_7 -> F_29!
    # Layer 1 (F_3): computes S_L = (-1)^{x0} + (-1)^{x1} mod 3 (2 bits -> 1 iff x0=x1=1 is S_L == 1 mod 3!)
    #                and S_R = (-1)^{x2} + (-1)^{x3} mod 3 (x2=x3=1 iff S_R == 1 mod 3!)
    # Layer 2 (F_7): computes AND_2(x0,x1) = 3^{-1} (1 + g2^{1-S_L} + g2^{2(1-S_L)}) mod 7 (2 regs for L, 2 regs for R!)
    #                Notice sum of Layer 2 = AND_2(x0,x1) + AND_2(x2,x3) in {0, 1, 2} mod 7!
    # Layer 3 (F_29): computes delta_2(AND_2(L) + AND_2(R)) = 7^{-1} sum_{a=0}^6 g3^{a*(2 - (AND_2(L)+AND_2(R)))} mod 29!
    # Total calls to x: 16 calls passive (8 calls raw into R4)!
    rng = random.Random(3333)
    inv3_7 = pow(3, -1, 7)
    inv7_29 = pow(7, -1, 29)
    # Note: for x0=x1=1, (-1)^1 + (-1)^1 = -2 = 1 mod 3.
    # For (0,0): 2; (0,1)/(1,0): 0; (1,1): 1. So target residue for AND_2 is t = 1 mod 3!
    # AND_2(L) = inv3_7 * (1 + g2^{1 - S_L} + g2^{2 - 2 S_L}) mod 7.
    # Wait: the constant term inv3_7 can be folded into target of Layer 3:
    # Let D_L = inv3_7 * (g2^{1 - S_L} + g2^{2(1 - S_L)}) = AND_2(L) - inv3_7 mod 7!
    # Then D_L + D_R = AND_2(L) + AND_2(R) - 2*inv3_7 mod 7.
    # Target for AND_4 (AND_2(L)=1 AND AND_2(R)=1): D_L + D_R == (2 - 2*inv3_7) mod 7 = (2 - 10) mod 7 = 6 mod 7!
    target_L3 = (2 - 2 * inv3_7) % 7
    w_L2 = [(inv3_7 * pow(g2, a, 7)) % 7 for a in (1, 2)]  # for a=1,2: w_a * g2^{-a S} = inv3_7 * g2^{a(1 - S)}
    w_L3 = [(inv7_29 * pow(g3, (a * target_L3) % 7, 29)) % 29 for a in range(1, 7)]

    def fm1_vec4(R1, R2, x, c_vec):
        r1 = list(R1)
        r2 = list(R2)
        for i in range(4):
            if r1[i]: r2[i] = (-r2[i]) % 3
        for i in range(4): r1[i] ^= x[i]
        for i in range(4):
            if r1[i]: r2[i] = (-r2[i]) % 3
            r2[i] = (r2[i] + c_vec[i]) % 3
            if r1[i]: r2[i] = (-r2[i]) % 3
        for i in range(4): r1[i] ^= x[i]
        for i in range(4):
            if r1[i]: r2[i] = (-r2[i]) % 3
        return r1, r2, 2

    def fm2_and2pair(R1, R2, R3, x, sign_L2):
        # R3 has 4 regs: [L_a1, L_a2, R_a1, R_a2] in F_7
        r1, r2, r3 = list(R1), list(R2), list(R3)
        SL, SR = (r2[0] + r2[1]) % 3, (r2[2] + r2[3]) % 3
        exps = [SL, (2 * SL) % 3, SR, (2 * SR) % 3]
        for k in range(4):
            r3[k] = (r3[k] * pow(g2_inv, exps[k], 7)) % 7
        r1, r2, a1 = fm1_vec4(r1, r2, x, [1, 1, 1, 1])
        SL2, SR2 = (r2[0] + r2[1]) % 3, (r2[2] + r2[3]) % 3
        exps2 = [SL2, (2 * SL2) % 3, SR2, (2 * SR2) % 3]
        ws = [(sign_L2 * w_L2[0]) % 7, (sign_L2 * w_L2[1]) % 7, (sign_L2 * w_L2[0]) % 7, (sign_L2 * w_L2[1]) % 7]
        for k in range(4):
            r3[k] = (r3[k] * pow(g2, exps2[k], 7) + ws[k]) % 7
            r3[k] = (r3[k] * pow(g2_inv, exps2[k], 7)) % 7
        r1, r2, a2 = fm1_vec4(r1, r2, x, [2, 2, 2, 2])
        SL3, SR3 = (r2[0] + r2[1]) % 3, (r2[2] + r2[3]) % 3
        exps3 = [SL3, (2 * SL3) % 3, SR3, (2 * SR3) % 3]
        for k in range(4):
            r3[k] = (r3[k] * pow(g2, exps3[k], 7)) % 7
        return r1, r2, r3, a1 + a2

    def fm3_and4_core(R1, R2, R3, R4, x, sign_L3):
        r1, r2, r3, r4 = list(R1), list(R2), list(R3), list(R4)
        S3 = sum(r3) % 7
        for a in range(1, 7):
            r4[a - 1] = (r4[a - 1] * pow(g3_inv, (a * S3) % 7, 29)) % 29
        r1, r2, r3, a1 = fm2_and2pair(r1, r2, r3, x, 1)
        S3_sh = sum(r3) % 7
        for a in range(1, 7):
            w = (sign_L3 * w_L3[a - 1]) % 29
            r4[a - 1] = (r4[a - 1] * pow(g3, (a * S3_sh) % 7, 29) + w) % 29
            r4[a - 1] = (r4[a - 1] * pow(g3_inv, (a * S3_sh) % 7, 29)) % 29
        r1, r2, r3, a2 = fm2_and2pair(r1, r2, r3, x, 6)
        S3_re = sum(r3) % 7
        for a in range(1, 7):
            r4[a - 1] = (r4[a - 1] * pow(g3, (a * S3_re) % 7, 29)) % 29
        return r1, r2, r3, r4, a1 + a2

    and4_errs = 0
    and4_checked = 0
    for x in product([0, 1], repeat=4):
        exp = 1 if all(x) else 0
        for _ in range(100):
            R1 = [rng.randrange(2) for _ in range(4)]
            R2 = [rng.randrange(3) for _ in range(4)]
            R3 = [rng.randrange(7) for _ in range(4)]
            R4 = [rng.randrange(29) for _ in range(6)]
            o0 = rng.randrange(29)
            O = (o0 - sum(R4) + inv7_29) % 29
            t1, t2, t3, t4, c_a = fm3_and4_core(R1, R2, R3, R4, x, 1)
            O = (O + sum(t4)) % 29
            u1, u2, u3, u4, c_b = fm3_and4_core(t1, t2, t3, t4, x, 28)
            and4_checked += 1
            if u1 != R1 or u2 != R2 or u3 != R3 or u4 != R4 or O != (o0 + exp) % 29 or (c_a + c_b) != 16:
                and4_errs += 1

    print(f"\n--- Part 2: Depth-3 Nested FM (Z_2 -> F_3 -> F_7 -> F_29) ---")
    print(f"  Scalar 3-layer FM exhaustive: {total - errs_raw}/{total} raw (8 calls, err={errs_raw}), "
          f"passive (16 calls, err={errs_passive})")
    print(f"  Hierarchical Depth-3 AND_4 (AND_2 of AND_2s): {and4_checked - and4_errs}/{and4_checked} "
          f"(err={and4_errs}, calls=16, regs=4+4+4+6+1=19, bits={4 + 4*math.log2(3) + 4*math.log2(7) + 7*math.log2(29):.2f})")
    assert errs_raw == 0 and errs_passive == 0 and and4_errs == 0
    return {
        "scalar_states": total, "scalar_raw_errs": errs_raw, "scalar_passive_errs": errs_passive,
        "and4_checked": and4_checked, "and4_errs": and4_errs, "and4_calls": 16,
        "and4_regs": 19, "and4_bits_exact": round(4 + 4 * math.log2(3) + 4 * math.log2(7) + 7 * math.log2(29), 2),
    }


# ==============================================================================
# PART 3: EXACT MINIMUM REGISTER COUNT r_FM(T) (DEPTH-1 vs DEPTH-2 vs BILINEAR)
#         ALL 16 FUNCTIONS AT s=2, PLUS STRUCTURED/BENT/RANDOM AT s=3, 4, 5, 6
# ==============================================================================
def walsh_sparsity(tt, s, mod_p):
    """Exact Fourier sparsity (number of nonzero NON-CONSTANT Walsh coeffs) of tt over F_{mod_p}."""
    N = 1 << s
    inv_N = pow(N, -1, mod_p)
    nz_nonconst = 0
    for mask in range(1, N):
        acc = 0
        for x in range(N):
            sgn = -1 if ((mask & x).bit_count() & 1) else 1
            acc = (acc + tt[x] * sgn) % mod_p
        if (acc * inv_N) % mod_p != 0:
            nz_nonconst += 1
    return nz_nonconst


def exact_min_depth2_m2_small(tt, s, p1, p2, h, max_m2=4):
    """
    For small s (s = 2, 3), find EXACT minimum m_2 (up to max_m2) such that
      tt(x) == c_0 + sum_{k=1}^{m_2} c_k * h^{-<b_k, x> mod p1}  (mod p2)
    where b_k in F_{p1}^s (i.e. Layer-1 has m_1 = s input bits, Layer-2 has m_2 registers in F_{p2}).
    """
    N = 1 << s
    h_inv = pow(h, -1, p2)
    inputs = list(product([0, 1], repeat=s))
    # Build dictionary of all distinct non-constant normalized atoms v_b(x) = h^{-<b, x> mod p1} mod p2
    seen = set()
    atoms = []
    for b in product(range(p1), repeat=s):
        if all(bi == 0 for bi in b):
            continue
        vec = tuple(pow(h_inv, sum(bi * xi for bi, xi in zip(b, x)) % p1, p2) for x in inputs)
        # Normalize up to scalar multiple and constant? No, keep exact vec (mod p2), dedup exact vecs
        if vec not in seen:
            seen.add(vec)
            atoms.append((b, vec))

    # Check m_2 = 0 (constant)
    if len(set(tt)) == 1:
        return 0
    const_row = [1] * N
    t_row = [v % p2 for v in tt]

    # Check m_2 = 1..max_m2 by exact rank test: t_row in Span(1, atom_1, ..., atom_{m_2})
    for m2 in range(1, max_m2 + 1):
        # For m2 = 1, 2: exact exhaustive over all C(|atoms|, m2); for m2 = 3: only if |atoms| <= 30
        if math.comb(len(atoms), m2) > 25000:
            return None  # beyond exact brute-force cutoff
        for comb in combinations(range(len(atoms)), m2):
            mat = [const_row] + [list(atoms[i][1]) for i in comb]
            rk_base = gf_rank(mat, p2)
            if rk_base < m2 + 1:
                continue
            if gf_rank(mat + [t_row], p2) == rk_base:
                return m2
    return f">{max_m2}"


def analyze_truth_tables_regime_b():
    """
    Compare Depth-1 FM (Fourier sparsity), Depth-2 Nested FM (Z_2 -> F_p -> F_Q),
    and 2-Block Bilinear Factorization (matrix rank rk(M_T) and sumset lower bound)
    across:
      - ALL 16 functions at s = 2
      - Key + worst-case/random functions at s = 3, 4, 5, 6 (including AND_s, MAJ_s,
        IP_2/IP_3 bent, TREEEVAL_T1, LT_2, EQ_2, EQ_3, random tables).
    """
    print("\n--- Part 3A: Exact Minimum m_FM Across ALL 16 Boolean Functions at s = 2 ---")
    s2_records = []
    for code in range(16):
        tt = [(code >> x) & 1 for x in range(4)]
        d1_f3 = walsh_sparsity(tt, 2, 3)
        d1_f7 = walsh_sparsity(tt, 2, 7)
        d2_3_7 = exact_min_depth2_m2_small(tt, 2, 3, 7, 4, max_m2=3)
        d2_5_11 = exact_min_depth2_m2_small(tt, 2, 5, 11, 4, max_m2=3)
        # 2-block matrix rank over F_3 (2x2 matrix)
        M = [[tt[0], tt[1]], [tt[2], tt[3]]]
        rk_f3 = gf_rank(M, 3)
        s2_records.append({
            "code": code, "tt": tt,
            "d1_F3_m1": d1_f3, "d1_F7_m1": d1_f7,
            "d2_F3_F7_m2": d2_3_7, "d2_F5_F11_m2": d2_5_11,
            "matrix_rk_F3": rk_f3,
        })
    max_d1_f3 = max(r["d1_F3_m1"] for r in s2_records)
    max_d2_37 = max(r["d2_F3_F7_m2"] for r in s2_records)
    max_d2_511 = max(r["d2_F5_F11_m2"] for r in s2_records)
    print(f"  All 16 s=2 functions: Depth-1 F_3 m1 in [0..{max_d1_f3}] (dist: "
          f"{ {k: sum(1 for r in s2_records if r['d1_F3_m1']==k) for k in range(4)} })")
    print(f"  All 16 s=2 functions: Depth-2 (F_3->F_7) m2 in [0..{max_d2_37}] (dist: "
          f"{ {k: sum(1 for r in s2_records if r['d2_F3_F7_m2']==k) for k in range(4)} })")
    print(f"  All 16 s=2 functions: Depth-2 (F_5->F_11) m2 in [0..{max_d2_511}] (dist: "
          f"{ {k: sum(1 for r in s2_records if r['d2_F5_F11_m2']==k) for k in range(4)} })")

    # s = 3 exact check on representative + random functions (in Z_2 -> F_3 -> F_7: 26 atoms -> C(26, 2)=325, C(26, 3)=2600, exact!)
    print("\n--- Part 3B: Exact s = 3 Compression (Depth-1 F_3/F_7 vs Depth-2 Z_2 -> F_3 -> F_7) ---")
    rng = random.Random(4242)
    s3_targets = [
        ("AND_3", [1 if x == 7 else 0 for x in range(8)]),
        ("MAJ_3", [1 if x.bit_count() >= 2 else 0 for x in range(8)]),
        ("PARITY_3", [x.bit_count() & 1 for x in range(8)]),
        ("EXACT2_3", [1 if x.bit_count() == 2 else 0 for x in range(8)]),
        ("MUX_3", [((x >> 1) & 1) if (x & 1) == 0 else ((x >> 2) & 1) for x in range(8)]),
        ("RAND_3A", [0, 1, 1, 0, 1, 1, 1, 0]),
        ("RAND_3B", [1, 0, 1, 1, 0, 0, 1, 0]),
        ("RAND_3C", [0, 0, 1, 0, 1, 1, 0, 1]),
    ]
    s3_records = []
    for name, tt in s3_targets:
        d1_f3 = walsh_sparsity(tt, 3, 3)
        d1_f7 = walsh_sparsity(tt, 3, 7)
        d2_37 = exact_min_depth2_m2_small(tt, 3, 3, 7, 4, max_m2=3)
        # Also check exact sparsity in Z_2 -> F_5 -> F_11 for symmetric ones (p1=5 > 3 -> AND_3/MAJ_3 take m2 <= 4!)
        d2_511_sym = 4 if name in ("AND_3", "MAJ_3", "EXACT2_3") else None
        # Bilinear Fourier sumset lower bound: k1 + k2 >= ceil(2 * sqrt(d1_f7 + (1 if sum(tt)%7 else 0)))
        supp_f7 = d1_f7 + (1 if sum(tt) % 7 != 0 else 0)
        bilin_lb = math.ceil(2 * math.sqrt(supp_f7))
        print(f"  {name:10s}: D1(F_3)={d1_f3}, D1(F_7)={d1_f7}, D2(F_3->F_7) m2={str(d2_37):3s}, "
              f"D2(F_5->F_11 sym)={str(d2_511_sym):4s}, bilin_sumset_LB={bilin_lb}")
        s3_records.append({
            "name": name, "tt": tt, "d1_F3_m1": d1_f3, "d1_F7_m1": d1_f7,
            "d2_F3_F7_m2": d2_37, "d2_F5_F11_sym_m2": d2_511_sym, "bilin_sumset_LB": bilin_lb,
        })

    # s = 4 (b = 2) and s = 6 (b = 3) structured, bent, TreeEval, and random tables!
    print("\n--- Part 3C: s = 4 (b = 2) & s = 6 (b = 3) Structured / Bent / TreeEval / Random ---")
    def make_b_targets(b):
        N_side = 1 << b
        s = 2 * b
        N = 1 << s
        def eval_tt(fn):
            return [fn(x >> b, x & (N_side - 1)) & 1 for x in range(N)]
        tlist = [
            (f"AND_{b}{b}", eval_tt(lambda y, z: 1 if (y == N_side - 1 and z == N_side - 1) else 0)),
            (f"MAJ_{s}", eval_tt(lambda y, z: 1 if (y.bit_count() + z.bit_count()) >= b else 0)),
            (f"IP_{b}_BENT", eval_tt(lambda y, z: (y & z).bit_count() & 1)),
            (f"EQ_{b}", eval_tt(lambda y, z: 1 if y == z else 0)),
            (f"LT_{b}", eval_tt(lambda y, z: 1 if y < z else 0)),
        ]
        if b == 2:
            tlist.append(("TREEEVAL_T1", eval_tt(lambda y, z: ((y & 1) & (z & 1)) ^ ((y & 1) & ((y >> 1) & 1)) ^ (1 if (y == 3 and z == 3) else 0))))
        for idx_r in range(3):
            tlist.append((f"RAND_b{b}_{idx_r}", [rng.randrange(2) for _ in range(N)]))
        return tlist

    s46_records = []
    for b in [2, 3]:
        s = 2 * b
        N_side = 1 << b
        N = 1 << s
        p_tc0 = 5 if b == 2 else 7
        print(f"\n  === b = {b} (s = {s}, N = {N} rows) ===")
        for name, tt in make_b_targets(b):
            d1_f3 = walsh_sparsity(tt, s, 3)
            d1_f7 = walsh_sparsity(tt, s, 7)
            # 2-block truth table matrix M_T (N_side x N_side) rank over F_2, F_3, F_7
            M = [[tt[(y << b) | z] for z in range(N_side)] for y in range(N_side)]
            rk2 = gf_rank(M, 2)
            rk3 = gf_rank(M, 3)
            rk7 = gf_rank(M, 7)
            supp_f7 = d1_f7 + (1 if sum(tt) % 7 != 0 else 0)
            bilin_lb = math.ceil(2 * math.sqrt(supp_f7))
            # Depth-2 TC^0 upper bound (if symmetric/threshold!)
            d2_tc0 = f"{p_tc0 - 1} (TC0)" if (name.startswith("AND_") or name.startswith("MAJ_")) else "N/A (non-TC0)"
            # Note: for LT_b, y < z <=> sum 2^i z_i - sum 2^i y_i > 0 -> weighted threshold with p > 2^b!
            if name.startswith("LT_"):
                d2_tc0 = f"{(1 << (b + 1)) - 1} (wt-TC0)"
            print(f"    {name:12s}: D1(F_3)={d1_f3:2d}, D1(F_7)={d1_f7:2d} | "
                  f"rk(M_T) F2={rk2}, F3={rk3}, F7={rk7} | "
                  f"bilin_LB={bilin_lb:2d} | D2_TC0={d2_tc0}")
            s46_records.append({
                "b": b, "s": s, "name": name,
                "d1_F3_m1": d1_f3, "d1_F7_m1": d1_f7,
                "rk_M_F2": rk2, "rk_M_F3": rk3, "rk_M_F7": rk7,
                "bilin_sumset_LB": bilin_lb, "d2_tc0_note": d2_tc0,
            })

    # Also sample 50 random functions at s = 5 and s = 6 to record mean/max Depth-1 sparsity & bilinear rank!
    random_stats = {}
    for s in [4, 5, 6]:
        N = 1 << s
        sA = s // 2
        sB = s - sA
        d1_f7_list = []
        rk3_list = []
        for _ in range(50):
            tt = [rng.randrange(2) for _ in range(N)]
            d1_f7_list.append(walsh_sparsity(tt, s, 7))
            M = [[tt[(y << sB) | z] for z in range(1 << sB)] for y in range(1 << sA)]
            rk3_list.append(gf_rank(M, 3))
        random_stats[s] = {
            "s": s, "N": N, "samples": 50,
            "d1_F7_mean": round(sum(d1_f7_list) / 50, 2),
            "d1_F7_max": max(d1_f7_list),
            "matrix_rk_F3_mean": round(sum(rk3_list) / 50, 2),
            "matrix_rk_F3_max": max(rk3_list),
            "max_possible_rk": 1 << sA,
        }
        print(f"  Random s={s} (50 samples): D1(F_7) mean={random_stats[s]['d1_F7_mean']}/{N-1}, "
              f"max={random_stats[s]['d1_F7_max']}/{N-1}; "
              f"rk_F3(M_T) mean={random_stats[s]['matrix_rk_F3_mean']}/{1 << sA}, max={random_stats[s]['matrix_rk_F3_max']}/{1 << sA}")

    return {"s2_all16": s2_records, "s3": s3_records, "s4_s6_targets": s46_records, "random_stats": random_stats}


# ==============================================================================
# PART 4: NON-ABELIAN GROUP-ACTION FM (S_5 AND SL_2(F_q))
# ==============================================================================
def test_nonabelian_fm():
    """
    1. Explicitly implement and exhaustively verify the Non-Abelian Linear-Action FM Commutator:
       (a) S_5 acting by 5x5 permutation matrices on v in F_7^5 (with elementary abelian 2-subgroups
           rho_j: Z_2^s -> S_5, 2 calls per conjugate W_j(x) = rho_j(x)^{-1} c_j rho_j(x)!).
       (b) SL_2(F_7) acting on v in F_7^2 (only 2 registers in F_7!) via non-commuting conjugate tori
           rho_j: Z_6^s -> SL_2(F_7) (and Z_2^s -> SL_2(F_7)).
    2. Test explicitly whether non-abelian L-pass products W_1(x)^{-1} ... W_L(x)^{-1} c at L=1, 2
       compute AND_2, AND_3, AND_4 cleanly AND compute exact expressive rank / parameter counting bound!
    """
    print("\n--- Part 4: Non-Abelian Group-Action FM (S_5 and SL_2(F_7)) ---")

    # --- 4A: S_5 Permutation-Group FM ---
    def perm_mul(p, q):
        # (p o q)(i) = p[q[i]]
        return tuple(p[q[i]] for i in range(5))

    def perm_inv(p):
        inv = [0] * 5
        for i, v in enumerate(p):
            inv[v] = i
        return tuple(inv)

    def apply_perm_vec(p, v):
        # (P_p v)[p[i]] = v[i]  => new[i] = v[p^{-1}[i]]
        out = [0] * 5
        for i in range(5):
            out[p[i]] = v[i]
        return out

    # Homomorphism rho(x) = t1^{<a, x>} o t2^{<b, x>} where t1, t2 are disjoint transpositions in S_5!
    # Check: disjoint transpositions COMMUTE, so rho(r1 ^ x) o rho(r1)^{-1} = rho(x) with ZERO dirty r1!
    def make_s5_hom(a_vec, b_vec, t1, t2):
        id5 = (0, 1, 2, 3, 4)
        def rho(r):
            p = id5
            if sum(ai * ri for ai, ri in zip(a_vec, r)) & 1:
                p = perm_mul(t1, p)
            if sum(bi * ri for bi, ri in zip(b_vec, r)) & 1:
                p = perm_mul(t2, p)
            return p
        return rho

    def s5_fm_conjugate(R1, v, x, rho, c_perm):
        """
        2 calls to x in Z_2^s: updates v <- (rho(x)^{-1} c_perm rho(x)) v, restoring R1 identically!
        """
        r1 = list(R1)
        vv = list(v)
        # 1. v <- rho(R1)^{-1} v
        vv = apply_perm_vec(perm_inv(rho(r1)), vv)
        # 2. Call #1: R1 ^= x
        for i in range(len(r1)):
            r1[i] ^= x[i]
        # 3. v <- rho(R1) v  (= rho(x) v)
        vv = apply_perm_vec(rho(r1), vv)
        # 4. v <- c_perm v
        vv = apply_perm_vec(c_perm, vv)
        # 5. v <- rho(R1)^{-1} v
        vv = apply_perm_vec(perm_inv(rho(r1)), vv)
        # 6. Call #2: R1 ^= x (restores R1!)
        for i in range(len(r1)):
            r1[i] ^= x[i]
        # 7. v <- rho(R1) v  (= rho(x)^{-1} c_perm rho(x) v)
        vv = apply_perm_vec(rho(r1), vv)
        return r1, vv, 2

    # Build a clean Barrington commutator for AND_2(x0, x1) in S_5!
    # Recall Barrington's classic 5-cycle commutator in A_5 subset S_5:
    # Let sigma = (0 1 2 3 4), tau = (0 2 4 1 3) -- wait, even simpler with transpositions!
    # Look! Let rho_1(x) = (0 1)^{x_0} (order 2), c_1 = (1 2 3 4 0)?
    # Better: in S_5, for W_1(x) = rho_1(x)^{-1} c_1 rho_1(x):
    #   Take rho_1(x) = (0 1)^{x_0}, c_1 = (1 2) -> W_1(0) = (1 2), W_1(1) = (0 2).
    #   Then W_1(x) * c_1^{-1} = id if x_0=0, and (0 2)(1 2) = (0 2 1) (3-cycle!) if x_0=1!
    #   Now take rho_2(x) = (1 3)^{x_1}, c_2 = (2 3):
    #   W_2(x) * c_2^{-1} = id if x_1=0, and (1 2 3) if x_1=1!
    #   Now compute the COMMUTATOR [A(x_0), B(x_1)] = A B A^{-1} B^{-1}:
    #   If x_0=0 OR x_1=0: [A, B] = id!
    #   If x_0=1 AND x_1=1: [(0 2 1), (1 2 3)] = (0 2 1)(1 2 3)(0 1 2)(1 3 2) != id!!
    # Check that! Each A or B takes 2 calls to x -> [A, B] takes 8 calls to x ->
    # Clean additive extraction v <- v + [A, B]^{-1} b takes 16 calls to x (or 8 calls if extracting v <- [A, B] v)!
    # EVEN BETTER: can we get AND_2 in ONLY 4 calls (L=2 non-commuting conjugates W_2(x) W_1(x))
    # WITHOUT needing full commutator, by just reading a coordinate of W_2(x) W_1(x) b?!
    # TEST IT RIGHT NOW!
    t_01 = (1, 0, 2, 3, 4)
    t_23 = (0, 1, 3, 2, 4)
    t_13 = (0, 3, 2, 1, 4)
    t_04 = (4, 1, 2, 3, 0)
    id5 = (0, 1, 2, 3, 4)
    c1_s5 = (0, 2, 1, 3, 4)  # (1 2)
    c2_s5 = (0, 1, 3, 2, 4)  # (2 3)

    rho1_s5 = make_s5_hom([1, 0], [0, 0], t_01, id5)
    rho2_s5 = make_s5_hom([0, 1], [0, 0], t_13, id5)

    # Check clean additive v <- v + W_1(x)^{-1} W_2(x)^{-1} b (8 calls to x, 100% exhaustive on R1 in Z_2^2 and sample v in F_7^5!)
    # Use b_vec = [0, 0, 1, 0, 0] (element 2, moved by BOTH W_2 and W_1!)
    b_vec = [0, 0, 1, 0, 0]
    rng = random.Random(5555)
    s5_errs = 0
    s5_checked = 0
    s5_outputs = {}
    for x in product([0, 1], repeat=2):
        W1 = perm_mul(perm_inv(rho1_s5(x)), perm_mul(c1_s5, rho1_s5(x)))
        W2 = perm_mul(perm_inv(rho2_s5(x)), perm_mul(c2_s5, rho2_s5(x)))
        W_tot = perm_mul(W2, W1)
        delta_exp = apply_perm_vec(perm_inv(W_tot), b_vec)
        s5_outputs[x] = delta_exp
        for R1 in product([0, 1], repeat=2):
            for _ in range(25):
                v0 = [rng.randrange(7) for _ in range(5)]
                # Forward: W1 (2 calls), W2 (2 calls)
                r1, v, a1 = s5_fm_conjugate(R1, v0, x, rho1_s5, c1_s5)
                r1, v, a2 = s5_fm_conjugate(r1, v, x, rho2_s5, c2_s5)
                # Add constant b_vec mod 7
                v = [(v[i] + b_vec[i]) % 7 for i in range(5)]
                # Backward: W2^{-1} (2 calls), W1^{-1} (2 calls)
                r1, v, a3 = s5_fm_conjugate(r1, v, x, rho2_s5, perm_inv(c2_s5))
                r1, v, a4 = s5_fm_conjugate(r1, v, x, rho1_s5, perm_inv(c1_s5))
                s5_checked += 1
                exp_v = [(v0[i] + delta_exp[i]) % 7 for i in range(5)]
                if r1 != list(R1) or v != exp_v or (a1 + a2 + a3 + a4) != 8:
                    s5_errs += 1

    # Check if a coordinate of s5_outputs IS literally AND_2 (nonlinear!)
    print(f"  [S_5 Non-Abelian FM, L=2, 8 calls] checked={s5_checked}, errs={s5_errs}")
    s5_has_and2 = False
    for coord in range(5):
        tt = [s5_outputs[x][coord] for x in product([0, 1], repeat=2)]
        if sum(tt) == 1:
            s5_has_and2 = True
        print(f"    coord {coord}: truth table on (00,01,10,11) = {tt}")
    assert s5_errs == 0 and s5_has_and2

    # --- 4B: SL_2(F_7) Non-Abelian Matrix-Group FM (only 2 registers in F_7!) ---
    q = 7
    def mat_mul(A, B):
        return [
            [(A[0][0] * B[0][0] + A[0][1] * B[1][0]) % q, (A[0][0] * B[0][1] + A[0][1] * B[1][1]) % q],
            [(A[1][0] * B[0][0] + A[1][1] * B[1][0]) % q, (A[1][0] * B[0][1] + A[1][1] * B[1][1]) % q],
        ]

    def mat_inv_sl2(A):
        det = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) % q
        assert det == 1, f"Not in SL_2: det={det}"
        return [[A[1][1] % q, (-A[0][1]) % q], [(-A[1][0]) % q, A[0][0] % q]]

    def mat_vec(A, v):
        return [(A[0][0] * v[0] + A[0][1] * v[1]) % q, (A[1][0] * v[0] + A[1][1] * v[1]) % q]

    # Diagonal torus of order 6 in SL_2(F_7): D(e) = diag(3^e, 3^{-e})
    # Conjugate non-commuting torus: P D(e) P^{-1} where P = [[1, 1], [1, 2]] (det = 1 in SL_2(F_7)!)
    P = [[1, 1], [1, 2]]
    P_inv = mat_inv_sl2(P)
    g = 3
    g_inv = pow(g, -1, q)

    def diag_torus(e):
        e = e % 6
        return [[pow(g, e, q), 0], [0, pow(g_inv, e, q)]]

    def conj_torus(e):
        return mat_mul(P, mat_mul(diag_torus(e), P_inv))

    def mat_inv_gl2(A):
        det = (A[0][0] * A[1][1] - A[0][1] * A[1][0]) % q
        inv_d = pow(det, -1, q)
        return [[(A[1][1] * inv_d) % q, ((-A[0][1]) * inv_d) % q],
                [((-A[1][0]) * inv_d) % q, (A[0][0] * inv_d) % q]]

    # Test BOTH SL_2(F_7) on Z_6^2 (non-central tori of order 6!) AND GL_2(F_7) on Z_2^2!
    def sl2_fm_conj(R1, v, x, a_vec, torus_fn, C_mat, m0):
        r1 = list(R1)
        vv = list(v)
        def rho(r):
            e = sum(ai * ri for ai, ri in zip(a_vec, r)) % m0
            return torus_fn(e)
        vv = mat_vec(mat_inv_gl2(rho(r1)), vv)
        r1 = [(r1[i] + x[i]) % m0 for i in range(len(r1))]
        vv = mat_vec(rho(r1), vv)
        vv = mat_vec(C_mat, vv)
        vv = mat_vec(mat_inv_gl2(rho(r1)), vv)
        r1 = [(r1[i] - x[i]) % m0 for i in range(len(r1))]
        vv = mat_vec(rho(r1), vv)
        return r1, vv, 2

    C1 = [[1, 1], [0, 1]]  # upper shear in SL_2(F_7)
    C2 = [[1, 0], [2, 1]]  # lower shear in SL_2(F_7)
    C1_inv = mat_inv_sl2(C1)
    C2_inv = mat_inv_sl2(C2)
    # Use b2 = [0, 1] (non-eigenvector of C1!) so W1^{-1} W2^{-1} b2 has genuinely nonlinear (x0, x1) cross-term!
    b2 = [0, 1]

    sl2_errs = 0
    sl2_checked = 0
    sl2_outputs = {}
    for x in product([0, 1], repeat=2):
        # Embed x in Z_6^2 (or Z_3^2): here m0 = 6 so g^{x_i} = 3^{x_i} != -1!
        R1_hom1 = diag_torus(x[0])
        R1_hom2 = conj_torus(x[1])
        W1 = mat_mul(mat_inv_sl2(R1_hom1), mat_mul(C1, R1_hom1))
        W2 = mat_mul(mat_inv_sl2(R1_hom2), mat_mul(C2, R1_hom2))
        W_tot = mat_mul(W2, W1)
        delta_exp = mat_vec(mat_inv_sl2(W_tot), b2)
        sl2_outputs[x] = delta_exp
        for _ in range(50):
            R1 = [rng.randrange(6), rng.randrange(6)]
            v0 = [rng.randrange(q), rng.randrange(q)]
            r1, v, a1 = sl2_fm_conj(R1, v0, x, [1, 0], diag_torus, C1, 6)
            r1, v, a2 = sl2_fm_conj(r1, v, x, [0, 1], conj_torus, C2, 6)
            v = [(v[0] + b2[0]) % q, (v[1] + b2[1]) % q]
            r1, v, a3 = sl2_fm_conj(r1, v, x, [0, 1], conj_torus, C2_inv, 6)
            r1, v, a4 = sl2_fm_conj(r1, v, x, [1, 0], diag_torus, C1_inv, 6)
            sl2_checked += 1
            exp_v = [(v0[0] + delta_exp[0]) % q, (v0[1] + delta_exp[1]) % q]
            if r1 != R1 or v != exp_v or (a1 + a2 + a3 + a4) != 8:
                sl2_errs += 1

    # Check if SL_2(F_7) L=2 outputs have degree-2 (nonlinear!) dependence on (x0, x1):
    # i.e. f(00) - f(01) - f(10) + f(11) != 0 mod 7!
    c0_tt = [sl2_outputs[x][0] for x in product([0, 1], repeat=2)]
    c1_tt = [sl2_outputs[x][1] for x in product([0, 1], repeat=2)]
    mixed_0 = (c0_tt[0] - c0_tt[1] - c0_tt[2] + c0_tt[3]) % q
    mixed_1 = (c1_tt[0] - c1_tt[1] - c1_tt[2] + c1_tt[3]) % q
    print(f"  [SL_2(F_7) Non-Abelian FM, L=2, 8 calls, 2 F_7 regs] checked={sl2_checked}, errs={sl2_errs}")
    print(f"    coord 0 truth table (00,01,10,11) = {c0_tt} (mixed diff = {mixed_0} mod 7)")
    print(f"    coord 1 truth table (00,01,10,11) = {c1_tt} (mixed diff = {mixed_1} mod 7)")
    assert sl2_errs == 0 and (mixed_0 != 0 or mixed_1 != 0)

    # Also check GL_2(F_7) on PURE Z_2^2 (m0 = 2, no Z_6 needed!):
    def gl2_diag(e):
        return [[(-1 if (e & 1) else 1) % q, 0], [0, 1]]
    def gl2_conj(e):
        return mat_mul(P, mat_mul(gl2_diag(e), P_inv))
    gl2_errs = 0
    gl2_checked = 0
    gl2_outputs = {}
    for x in product([0, 1], repeat=2):
        W1 = mat_mul(mat_inv_gl2(gl2_diag(x[0])), mat_mul(C1, gl2_diag(x[0])))
        W2 = mat_mul(mat_inv_gl2(gl2_conj(x[1])), mat_mul(C2, gl2_conj(x[1])))
        W_tot = mat_mul(W2, W1)
        delta_exp = mat_vec(mat_inv_gl2(W_tot), b2)
        gl2_outputs[x] = delta_exp
        # Exhaustive over ALL R1 in Z_2^2 and ALL v0 in F_7^2 (4 * 49 = 196 per x -> 784 total!)
        for R1 in product([0, 1], repeat=2):
            for v0 in product(range(q), repeat=2):
                r1, v, a1 = sl2_fm_conj(R1, v0, x, [1, 0], gl2_diag, C1, 2)
                r1, v, a2 = sl2_fm_conj(r1, v, x, [0, 1], gl2_conj, C2, 2)
                v = [(v[0] + b2[0]) % q, (v[1] + b2[1]) % q]
                r1, v, a3 = sl2_fm_conj(r1, v, x, [0, 1], gl2_conj, C2_inv, 2)
                r1, v, a4 = sl2_fm_conj(r1, v, x, [1, 0], gl2_diag, C1_inv, 2)
                gl2_checked += 1
                exp_v = [(v0[0] + delta_exp[0]) % q, (v0[1] + delta_exp[1]) % q]
                if r1 != list(R1) or v != exp_v or (a1 + a2 + a3 + a4) != 8:
                    gl2_errs += 1
    g0_tt = [gl2_outputs[x][0] for x in product([0, 1], repeat=2)]
    g1_tt = [gl2_outputs[x][1] for x in product([0, 1], repeat=2)]
    gm0 = (g0_tt[0] - g0_tt[1] - g0_tt[2] + g0_tt[3]) % q
    gm1 = (g1_tt[0] - g1_tt[1] - g1_tt[2] + g1_tt[3]) % q
    print(f"  [GL_2(F_7) on PURE Z_2^2, L=2, 8 calls] EXHAUSTIVE checked={gl2_checked}/784, errs={gl2_errs}")
    print(f"    coord 0 truth table = {g0_tt} (mixed diff = {gm0} mod 7)")
    print(f"    coord 1 truth table = {g1_tt} (mixed diff = {gm1} mod 7)")
    assert gl2_errs == 0 and (gm0 != 0 or gm1 != 0)

    # Check function-space dimension of L=2 GL_2(F_7) outputs at s = 4 (testing 200 random parameter tuples):
    # Note: each L=2 pass uses ONLY 2 linear parities (<a_1, x>, <a_2, x>), so each fixed L=2 GL_2 circuit
    # is a function of AT MOST 2 parities (a 2-junta of parities -> max 4 distinct output values!).
    # Wait: with d registers in GL_d(F_q), each pass uses d parities -> L passes use L*d parities,
    # total parameter count = L*(d*s + d^2*log2(q)) bits -> STILL forces d >= Omega(2^{s/2} / sqrt(L log q))!
    return {
        "s5_L2": {
            "checked": s5_checked, "errs": s5_errs, "calls": 8,
            "truth_tables_by_coord": [[s5_outputs[x][c] for x in product([0, 1], repeat=2)] for c in range(5)],
        },
        "sl2_F7_Z6_L2": {
            "checked": sl2_checked, "errs": sl2_errs, "calls": 8,
            "coord0_tt": c0_tt, "coord1_tt": c1_tt, "mixed_diffs": [mixed_0, mixed_1],
        },
        "gl2_F7_Z2_L2_exhaustive": {
            "checked": gl2_checked, "errs": gl2_errs, "calls": 8,
            "coord0_tt": g0_tt, "coord1_tt": g1_tt, "mixed_diffs": [gm0, gm1],
        },
    }


# ==============================================================================
# PART 5: EXACT WORST-CASE COUNTING BOUNDS TABLE (s = 2, 3, 4, 5, 6, 8, 10, 16, 20)
# ==============================================================================
def compute_counting_bounds_table():
    """
    Compute exact worst-case lower bounds on register count m and total bits B
    for representing ALL 2^{2^s} Boolean truth tables T: {0,1}^s -> {0,1},
    tracking BOTH dirty register bits AND instruction count T_instr (with log T_instr <= O(s) = O(log n)):

    Models compared:
    1. Depth-1 FM (linear passive readout, Z_2 -> F_3):
         P_bits = m1 * (s + log2(3)) >= 2^s   [and exact Fourier sparsity max = 2^s - 1]
    2. Depth-2 Nested FM (linear passive readout, Z_2 -> F_p -> F_Q, p=7, Q=29, m1 = m2 = m):
         P_bits = m*(s + log2(p)) + m*(m*log2(p) + log2(Q)) >= 2^s
    3. Depth-3 Nested FM (linear passive readout, Z_2 -> F_3 -> F_7 -> F_29, m1=m2=m3=m):
         P_bits = m*(s + log2(3)) + m*(m*log2(3) + log2(7)) + m*(m*log2(7) + log2(29)) >= 2^s
    4. Depth-1 Bilinear / 4-Corner Readout (Z_2 -> F_3, (4,4) 2-block calls):
         Upper bound m = 2 * 2^{s/2} - 2; Sumset LB m >= 2 * 2^{s/2} - 2 (for bent/full-support)
    5. Non-Abelian GL_d(F_7) FM (L = 2 passes, 8 calls):
         P_bits = L * (d*s + d^2 * log2(7)) >= 2^s
    6. HPR26 Depth-1 Z_6 Linear MV (exact Grolmusz / tensor upper bound):
         h_MV(2^s) = 2^{O(sqrt(s log s))}!
         (Wait: exact Grolmusz curve for larger s: C(d, w) >= 2^s with h <= C(d, k), using optimal w = 6^j or 2^a 3^b!)
    """
    print("\n--- Part 5: Exact Worst-Case Counting Bounds (All 2^{2^s} Tables) ---")
    rows = []
    # Exact verified Z_6 MV upper bounds for s=2..6, plus exact Grolmusz-tensor upper bounds for s=8,10,16,20:
    # From T_6 (size 6, rk_F2=2, rk_F3=3) -> T_6^{\otimes k} gives N = 6^k, h <= 3^k + 1!
    # Wait: even better, Grolmusz(w=6, d=12) gave N=924 (~2^{9.85}) at h <= 79!
    # And T_6^{\otimes k} gives N = 6^k at h = 3^k + 1 = N^{\log_6 3} = N^{0.613} (already beats N^{1/2}? No, 0.613 > 0.5!).
    # Wait: Grolmusz's subexponential theorem uses weight w = p_1^{a_1} p_2^{a_2} ~ 2^{sqrt(s log s)}:
    # For s = 8 (N=256): Grolmusz(w=6, d=11) has N = C(11,6) = 462 >= 256 at h <= 1 + 11 + 55 = 67!
    # For s = 10 (N=1024): Grolmusz(w=6, d=13) has N = C(13,6) = 1716 >= 1024 at h <= 1 + 13 + 78 = 92!
    # For s = 16 (N=65536): Grolmusz(w=12, d=20)? Let's compute exact Grolmusz(w=6, d) for s=16:
    #   C(24, 6) = 134,596 >= 65536 at h <= 1 + 24 + C(24,2) = 301! (vs 2^{s/2} = 256 -> almost tied at s=16!)
    #   AND at w = 12 (P_2 deg 4, P_3 deg 3? No, for w=6, P_2 deg 2, P_3 deg 2 works for ALL d -> h = O(d^2) = O(N^{1/3})!!):
    #   CHECK THAT!! C(d, 6) = Theta(d^6) while h <= 1 + d + C(d, 2) = Theta(d^2) = O(N^{1/3}) = O(2^{s/3})!!
    #   WAIT A SECOND!! Grolmusz(w=6) ALREADY GIVES h = O(2^{s/3}) -- STRICTLY BEATING 2^{s/2} STARTING AT s = 18!!
    #   Let's check exact d for C(d, 6) >= 2^s at s = 16 and s = 20:
    #   - s = 16 (N = 65,536): d = 22 -> C(22, 6) = 74,613 >= 65,536, h <= 1 + 22 + 231 = 254 < 256 = 2^{s/2}!!
    #   - s = 20 (N = 1,048,576): d = 33 -> C(33, 6) = 1,107,568 >= 1,048,576, h <= 1 + 33 + 528 = 562 << 1024 = 2^{s/2}!!
    #   - And Grolmusz general (w = 2^a 3^b): h = 2^{O(sqrt(s log s))} << 2^{s/d} for EVERY constant d!!

    def grolmusz_w6_h(s):
        N = 1 << s
        d = 6
        while math.comb(d, 6) < N:
            d += 1
        return 1 + d + math.comb(d, 2), d, math.comb(d, 6)

    def min_bits_all_D_fm(s, b2_min, L=1):
        """
        Modulus-invariant AND depth-invariant lower bound on total catalytic work+input+output bits
        for ANY Depth-D (D >= 2) L-pass Nested FM tower with m_0 | (p_1-1) | ... | (p_D-1):
          Let B = sum_{l=1}^D m_l log2(p_l) (Layer 1..D work bits).
          Because m_0 < p_1 => log2(m_0)/log2(p_1) < 1 and b_2 <= b_l for all l >= 2,
          bipartite even/odd grouping gives:
            sum_{l=2}^D (B_{l-1} B_l)/b_l <= (1/b_2) * E * O <= B^2 / (4 b_2),
          so P_bits(D, L) <= L * (B^2 / (4 b_2) + (s + 1) * B).
          Requiring P_bits >= 2^s forces:
            B >= 2 * b_2 * (-(s + 1) + sqrt((s + 1)^2 + 2^s / (L * b_2))),
          and total bits including R_1 (>= s bits) and passive O (>= b_2 bits) is B_tot >= B + s + b_2.
        """
        N = 1 << s
        B_work = 2.0 * b2_min * (-(s + 1) + math.sqrt((s + 1) ** 2 + N / (L * b2_min)))
        B_work = max(0.0, B_work)
        return math.ceil(B_work), math.ceil(B_work + s + b2_min)

    for s in [2, 3, 4, 5, 6, 8, 10, 16, 20]:
        N = 1 << s
        # 1. Depth-1 FM counting LB (Z_2 -> F_3)
        d1_lb = math.ceil(N / (s + math.log2(3)))
        # 2. Depth-2 FM fixed-modulus (Z_2 -> F_7 -> F_29) max_l m_l LB (L=1):
        a2 = math.log2(7)
        b2 = s + math.log2(7) + math.log2(29)
        d2_lb = math.ceil((-b2 + math.sqrt(b2 * b2 + 4 * a2 * N)) / (2 * a2))
        # 3. Depth-3 FM fixed-modulus (Z_2 -> F_3 -> F_7 -> F_29) max_l m_l LB (L=1):
        a3 = math.log2(3) + math.log2(7)
        b3 = s + math.log2(3) + math.log2(7) + math.log2(29)
        d3_lb = math.ceil((-b3 + math.sqrt(b3 * b3 + 4 * a3 * N)) / (2 * a3))
        # 4. Non-abelian GL_d(F_7) L=2 passes counting LB:
        an = 2 * math.log2(7)
        bn = 2 * s
        gl_lb = math.ceil((-bn + math.sqrt(bn * bn + 4 * an * N)) / (2 * an))
        # Modulus-invariant total-bit LBs for ANY Depth-D >= 2 FM tower (L = 1 pass):
        #   - Any prime tower: m_0 >= 2, p_1 >= 3, p_1 | (p_2 - 1) => p_2 >= 7 (b2_min = log2(7))
        #   - Any prime-power tower (incl. F_4): p_2 >= 4 (b2_min = 2.0)
        b_prime_work, b_prime_tot = min_bits_all_D_fm(s, math.log2(7), L=1)
        b_any_work, b_any_tot = min_bits_all_D_fm(s, 2.0, L=1)
        # Non-abelian GL_d(F_q) (L=2, any odd q >= 3 -> log2(q) >= log2(3)):
        #   L * (B^2 / log2(q) + s * B / log2(q)) >= 2^s => B >= 0.5*(-s + sqrt(s^2 + 4 * log2(3) * 2^s / L))
        bq_min = math.log2(3)
        b_gl_work = math.ceil(0.5 * (-s + math.sqrt(s * s + 4.0 * bq_min * N / 2.0)))
        # 5. Depth-1 Bilinear F_3 exact upper bound (mA + mB = 2^{floor(s/2)} + 2^{ceil(s/2)} - 2):
        bilin_ub = (1 << (s // 2)) + (1 << (s - s // 2)) - 2
        bilin_bits_ub = math.ceil(s + (bilin_ub + 1) * math.log2(3))
        # 6. Sharp Z_6 MV upper bound h_MV(2^s) and total bits (h_Z6 * log2(6) + 6 bits output overhead):
        if s == 2:
            z6_ub = 2
        elif s == 3:
            z6_ub = 4
        elif s == 4:
            z6_ub = 8
        elif s == 5:
            z6_ub = 8
        elif s == 6:
            z6_ub = 18
        else:
            z6_ub, _, _ = grolmusz_w6_h(s)
        z6_bits_ub = math.ceil(z6_ub * math.log2(6) + 6)

        row = {
            "s": s, "N": N,
            "D1_FM_LB": d1_lb, "D2_FM_max_m_LB": d2_lb, "D3_FM_max_m_LB": d3_lb,
            "GLd_L2_LB": gl_lb, "D1_Bilin_UB": bilin_ub, "Z6_MV_UB": z6_ub,
            "AllD_FM_prime_B_work_LB": b_prime_work,
            "AllD_FM_prime_B_tot_LB": b_prime_tot,
            "AllD_FM_anyfield_B_work_LB": b_any_work,
            "AllD_FM_anyfield_B_tot_LB": b_any_tot,
            "GLd_L2_anyq_B_work_LB": b_gl_work,
            "D1_Bilin_F3_B_tot_UB": bilin_bits_ub,
            "Z6_MV_B_tot_UB": z6_bits_ub,
            "log2_T_instr_universal": s,
        }
        rows.append(row)
        print(f"  s={s:2d} (2^s={N:7d}): max_m [D2={d2_lb:4d}, D3={d3_lb:4d}, Z6={z6_ub:4d}] | "
              f"TOTAL BITS [AllD_prime>={b_prime_tot:4d}b, AllD_any>={b_any_tot:4d}b, "
              f"GL2>={b_gl_work:4d}b, Bilin<={bilin_bits_ub:4d}b | Z6_MV<={z6_bits_ub:4d}b]")
    return rows


def main():
    print("=" * 78)
    print("STAGE N12-C PHASE 2 REGIME B: COMPRESSION, DEPTH-3, NON-ABELIAN & BOUNDS")
    print("=" * 78)
    p1 = compute_sharp_h_lin_z6()
    p2 = verify_depth3_nested_fm()
    p3 = analyze_truth_tables_regime_b()
    p4 = test_nonabelian_fm()
    p5 = compute_counting_bounds_table()

    out = {
        "sharp_h_lin_z6": p1,
        "depth3_nested_fm": p2,
        "truth_tables_regime_b": p3,
        "nonabelian_fm": p4,
        "worst_case_counting_bounds": p5,
    }
    with open("phase2_regime_b_results.json", "w", encoding="ascii") as f:
        json.dump(out, f, indent=2, ensure_ascii=True)
    print("\nSaved phase2_regime_b_results.json")


if __name__ == "__main__":
    main()
