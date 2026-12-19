#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: wall3_m6_s14_mitm
CORE_TARGET: Exact symmetry quotienting for Strike C (Z_15(4+2), Z_5(4+2) on br2=0) and Strike B (Z_7 on br3x2=0)
BRANCH_STATUS: OPEN
"""

from collections import Counter


def mat_mul_f2(A, B):
    n, k, m = len(A), len(B), len(B[0])
    C = [[0] * m for _ in range(n)]
    for i in range(n):
        for t in range(k):
            if A[i][t]:
                for j in range(m):
                    C[i][j] ^= B[t][j]
    return C


def mat_pow_f2(A, e):
    n = len(A)
    R = [[1 if i == j else 0 for j in range(n)] for i in range(n)]
    base = [row[:] for row in A]
    while e > 0:
        if e & 1:
            R = mat_mul_f2(R, base)
        base = mat_mul_f2(base, base)
        e >>= 1
    return R


def main():
    # 1. Z_15(4+2) on br2=0:
    # P4 companion of x^4 + x + 1 (order 15)
    P4 = [
        [0, 0, 0, 1],
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    ]
    P4p = [mat_pow_f2(P4, e) for e in range(15)]

    # Enumerate GL_2(F_2) (6 matrices)
    GL2 = []
    for x in range(16):
        M = [[(x >> 0) & 1, (x >> 1) & 1], [(x >> 2) & 1, (x >> 3) & 1]]
        if (M[0][0] & M[1][1]) ^ (M[0][1] & M[1][0]):
            GL2.append(M)
    assert len(GL2) == 6

    # Canonical reps of rank-2 X in M_{4x2}(F_2) under X -> P4^e * X * G (e in 0..14, G in GL_2)
    def enc_4x2(X):
        v = 0
        for r in range(4):
            for c in range(2):
                if X[r][c]:
                    v |= (1 << (2 * r + c))
        return v

    def dec_4x2(v):
        return [[(v >> (2 * r + c)) & 1 for c in range(2)] for r in range(4)]

    seen_x = set()
    x_reps = []
    for v in range(256):
        if v in seen_x:
            continue
        X = dec_4x2(v)
        # Check rank 2: columns distinct and nonzero
        c0 = sum(X[r][0] << r for r in range(4))
        c1 = sum(X[r][1] << r for r in range(4))
        if c0 == 0 or c1 == 0 or c0 == c1:
            continue
        x_reps.append(v)
        for e in range(15):
            PX = mat_mul_f2(P4p[e], X)
            for G in GL2:
                PXG = mat_mul_f2(PX, G)
                seen_x.add(enc_4x2(PXG))

    print(f"[Z_15(4+2) br2=0] Rank-2 X equivalence classes under Z_15 x GL_2: {len(x_reps)}")
    print(f"  X canonical reps (8-bit): {[hex(x) for x in x_reps]}")

    # Canonical reps of rank-2 Y in M_{2x4}(F_2) under Y -> G * Y (G in GL_2)
    def enc_2x4(Y):
        v = 0
        for r in range(2):
            for c in range(4):
                if Y[r][c]:
                    v |= (1 << (4 * r + c))
        return v

    def dec_2x4(v):
        return [[(v >> (4 * r + c)) & 1 for c in range(4)] for r in range(2)]

    seen_y = set()
    y_reps = []
    for v in range(256):
        if v in seen_y:
            continue
        Y = dec_2x4(v)
        r0 = sum(Y[0][c] << c for c in range(4))
        r1 = sum(Y[1][c] << c for c in range(4))
        if r0 == 0 or r1 == 0 or r0 == r1:
            continue
        y_reps.append(v)
        for G in GL2:
            GY = mat_mul_f2(G, Y)
            seen_y.add(enc_2x4(GY))

    print(f"[Z_15(4+2) br2=0] Rank-2 Y equivalence classes under GL_2: {len(y_reps)}")
    print(f"  Total (X, Y, W) states for 100% EXHAUSTIVE Z_15 1-orbit search: {len(x_reps)*len(y_reps)*65536:,}")

    # Count fixed, size-3, size-5 orbits in W in M_4(F_2) (with X=0, Y=0) under W -> P4 * W * P4^b
    print("\n[Z_15(4+2) br2=0] Orbit sizes in W (X=0, Y=0) under W -> P4 * W * P4^b:")
    for b in range(15):
        # Build perm of 65536
        # Faster: linear map on 16 bits, compute fixed dims of g, g^3, g^5
        def fixed_count(step):
            Pa = P4p[step % 15]
            Pb = P4p[(b * step) % 15]
            basis = []
            for r in range(4):
                for c in range(4):
                    row = 1 << (4 * r + c)
                    for u in range(4):
                        if Pa[r][u]:
                            for v in range(4):
                                if Pb[v][c]:
                                    row ^= (1 << (4 * u + v))
                    x = row
                    for bv in basis:
                        if (x ^ bv) < x:
                            x ^= bv
                    if x:
                        basis.append(x)
                        basis.sort(reverse=True)
            return 1 << (16 - len(basis))

        c1 = fixed_count(1)
        c3 = fixed_count(3)
        c5 = fixed_count(5)
        n_fix = c1
        n_orb3 = (c3 - c1) // 3
        n_orb5 = (c5 - c1) // 5
        if n_fix > 1 or n_orb3 > 0 or n_orb5 > 0 or b in (0, 1):
            print(f"  b={b:2d}: fix={n_fix:3d}, orb3={n_orb3:4d}, orb5={n_orb5:4d}")


if __name__ == "__main__":
    main()
