#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: wall3_m6_s14_mitm
CORE_TARGET: Exact orbit-size arithmetic and symmetry analysis for Strikes A, B, C at m=6
BRANCH_STATUS: OPEN

Computes exact orbit sizes, fixed-point spaces, det_6 parity on fixed points,
and surviving equation counts for:
  - Strike A: Z_7(3+3) on br3 = 0 (all exponent tuples (a1,a2,b1,b2))
  - Strike B: Z_7 on br3x2 = 0 (acting on 3-dim blocks, fixing 2-dim/1-dim blocks)
  - Strike C: Z_7(3+3), Z_15(4+2), Z_5(4+2) on br2 = 0
"""

from collections import Counter


def mat_mul_f2(A, B):
    n = len(A)
    m = len(B[0])
    k = len(B)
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


def det_f2(M):
    n = len(M)
    rows = [row[:] for row in M]
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, n):
            if rows[i][c]:
                piv = i
                break
        if piv is None:
            return 0
        if piv != r:
            rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(r + 1, n):
            if rows[i][c]:
                for j in range(c, n):
                    rows[i][j] ^= rows[r][j]
        r += 1
    return 1


def block_diag(A, B):
    na, nb = len(A), len(B)
    n = na + nb
    M = [[0] * n for _ in range(n)]
    for i in range(na):
        for j in range(na):
            M[i][j] = A[i][j]
    for i in range(nb):
        for j in range(nb):
            M[na + i][na + j] = B[i][j]
    return M


def count_fixed_dim_3x3(P_left, P_right):
    """Count fixed matrices X in M_3(F_2) with P_left * X * P_right = X, and how many have det=1."""
    fixed = 0
    fixed_det1 = 0
    for x in range(512):
        X = [[(x >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
        Y = mat_mul_f2(mat_mul_f2(P_left, X), P_right)
        if Y == X:
            fixed += 1
            if det_f2(X):
                fixed_det1 += 1
    return fixed, fixed_det1


def main():
    # Companion matrix of x^3 + x + 1 over F_2 (order 7)
    P3 = [
        [0, 0, 1],
        [1, 0, 1],
        [0, 1, 0],
    ]
    I3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]
    P3_pows = [mat_pow_f2(P3, e) for e in range(7)]
    assert P3_pows[0] == I3 and mat_mul_f2(P3_pows[6], P3) == I3

    print("=== 3x3 block fixed points under X -> P^a X P^b ===")
    for a in [0, 1]:
        for b in range(7):
            f, fd1 = count_fixed_dim_3x3(P3_pows[a], P3_pows[b])
            print(f"  (a={a}, b={b}): fixed={f:3d}, fixed_det1={fd1:3d}, size7_orbits={(512-f)//7:2d}")

    print("\n=== Strike A: Z_7(3+3) on br3 = 0 (W=0 projection (X,Y) in M_3 x M_3) ===")
    print("Action: L = diag(P^a1, P^a2), R = diag(P^b1, P^b2)")
    print("  X -> P^a1 X P^b2,  Y -> P^a2 Y P^b1")
    print("Note: det_6(A) = det_3(X) * det_3(Y).")
    print("For a fixed point (X,Y) to have det_6 = 1, BOTH X and Y must be fixed AND invertible!")
    print("WLOG by scaling generator of Z_7, if a1 != 0 set a1 = 1.")
    for a1 in [0, 1]:
        for b2 in range(7):
            fx, fxd1 = count_fixed_dim_3x3(P3_pows[a1], P3_pows[b2])
            if a1 == 0 and b2 not in (0, 1):
                continue
            for a2 in [0, 1]:
                for b1 in range(7):
                    if a1 == 0 and b2 == 0 and a2 == 0 and b1 == 0:
                        continue
                    if a2 == 0 and b1 not in (0, 1):
                        continue
                    fy, fyd1 = count_fixed_dim_3x3(P3_pows[a2], P3_pows[b1])
                    tot_fix = fx * fy
                    tot_fix_det1 = fxd1 * fyd1
                    tot_orb7 = (512 * 512 - tot_fix) // 7
                    if tot_fix_det1 > 0 or (a1 == 1 and a2 == 1 and b1 in (0, 1, 6) and b2 in (0, 1, 6)):
                        if b2 in (0, 1, 3, 6) and b1 in (0, 1, 3, 6):
                            print(f"  a=({a1},{a2}) b=({b1},{b2}): fix={tot_fix:5d}, fix_det1={tot_fix_det1:3d}, orb7={tot_orb7:5d}")

    print("\n=== Companion matrices for Z_15(4+2) and Z_5(4+2) ===")
    # x^4 + x + 1 is primitive of order 15
    P4_15 = [
        [0, 0, 0, 1],
        [1, 0, 0, 1],
        [0, 1, 0, 0],
        [0, 0, 1, 0],
    ]
    P4_5 = mat_pow_f2(P4_15, 3)  # order 5
    I4 = [[1 if i == j else 0 for j in range(4)] for i in range(4)]
    assert mat_pow_f2(P4_15, 15) == I4 and mat_pow_f2(P4_15, 5) != I4 and mat_pow_f2(P4_15, 3) != I4
    assert mat_pow_f2(P4_5, 5) == I4 and P4_5 != I4

    # Count fixed matrices in M_4(F_2) under P4^a X P4^b for order 15 and order 5
    for name, P, ord_g in [("Z_15", P4_15, 15), ("Z_5", P4_5, 5)]:
        print(f"\n4x4 fixed dims for {name} (X -> P X P^b):")
        for b in range(ord_g):
            # Solve linear system P X P^b + X = 0 over F_2 (16 variables)
            Pb = mat_pow_f2(P, b)
            # Build 16x16 matrix over F_2
            rows = []
            for r in range(4):
                for c in range(4):
                    row = 0
                    # (P X Pb)[r][c] = sum_{u,v} P[r][u] X[u][v] Pb[v][c]
                    for u in range(4):
                        if P[r][u]:
                            for v in range(4):
                                if Pb[v][c]:
                                    row ^= (1 << (4 * u + v))
                    row ^= (1 << (4 * r + c))
                    rows.append(row)
            # Rank of rows
            rk = 0
            basis = []
            for x in rows:
                for bvec in basis:
                    if (x ^ bvec) < x:
                        x ^= bvec
                if x:
                    basis.append(x)
                    basis.sort(reverse=True)
                    rk += 1
            dim = 16 - rk
            if dim > 0 or b in (0, 1):
                print(f"  b={b:2d}: fixed_dim={dim} (count={1<<dim})")


if __name__ == "__main__":
    main()
