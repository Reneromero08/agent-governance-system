#!/usr/bin/env python3
"""Build explicit Z_6 matching-vector families for Hamming zero sets over N=2^k.

MOONSHOT_BRANCH: c_wall_3_branch_1_treeeval_in_L
CORE_TARGET: z6_multivariate_catalytic_decoder
BRANCH_STATUS: OPEN
"""
import base64
import zlib


def mod_rank(M, p):
    A = [[x % p for x in row] for row in M]
    rows = len(A)
    cols = len(A[0]) if rows else 0
    r = 0
    for c in range(cols):
        piv = None
        for i in range(r, rows):
            if A[i][c] % p != 0:
                piv = i
                break
        if piv is None:
            continue
        A[r], A[piv] = A[piv], A[r]
        inv = pow(int(A[r][c]), p - 2, p)
        A[r] = [(x * inv) % p for x in A[r]]
        for i in range(rows):
            if i != r and A[i][c] != 0:
                f = A[i][c]
                A[i] = [(A[i][j] - f * A[r][j]) % p for j in range(cols)]
        r += 1
    return r


def factor_mod_p(M, p):
    # Return U (N x r), V (N x r) such that U @ V.T == M mod p, with r = rank(M)
    A = [[x % p for x in row] for row in M]
    N = len(A)
    # Find row basis (RREF of A)
    R = [row[:] for row in A]
    piv_cols = []
    r = 0
    for c in range(N):
        piv = None
        for i in range(r, N):
            if R[i][c] % p != 0:
                piv = i
                break
        if piv is None:
            continue
        R[r], R[piv] = R[piv], R[r]
        inv = pow(int(R[r][c]), p - 2, p)
        R[r] = [(x * inv) % p for x in R[r]]
        for i in range(N):
            if i != r and R[i][c] != 0:
                f = R[i][c]
                R[i] = [(R[i][j] - f * R[r][j]) % p for j in range(N)]
        piv_cols.append(c)
        r += 1
    # V^T is the first r rows of R (so V is N x r)
    Vt = [row[:] for row in R[:r]]
    # U is the pivot columns of A (N x r)
    U = [[A[i][c] for c in piv_cols] for i in range(N)]
    for i in range(N):
        for j in range(N):
            s = sum(U[i][t] * Vt[t][j] for t in range(r)) % p
            assert s == A[i][j], "Factorization failed"
    V = [[Vt[t][i] for t in range(r)] for i in range(N)]
    return U, V


def build_mv_hamming(k):
    # For N = 2^k, k <= 5: M2 = d_H mod 2, M3 = d_H^2 mod 3
    N = 1 << k
    xs = [[(i >> bit) & 1 for bit in range(k)] for i in range(N)]
    M2 = [[0] * N for _ in range(N)]
    M3 = [[0] * N for _ in range(N)]
    for i in range(N):
        for j in range(N):
            dh = sum(xs[i][b] != xs[j][b] for b in range(k))
            M2[i][j] = dh % 2
            M3[i][j] = (dh * dh) % 3
    U2, V2 = factor_mod_p(M2, 2)
    U3, V3 = factor_mod_p(M3, 3)
    r2, r3 = len(U2[0]), len(U3[0])
    h = max(r2, r3)
    # Pad to width h
    U2p = [row + [0] * (h - r2) for row in U2]
    V2p = [row + [0] * (h - r2) for row in V2]
    U3p = [row + [0] * (h - r3) for row in U3]
    V3p = [row + [0] * (h - r3) for row in V3]
    # CRT: x = 3*x2 + 4*x3 mod 6
    U = [[(3 * U2p[i][t] + 4 * U3p[i][t]) % 6 for t in range(h)] for i in range(N)]
    V = [[(3 * V2p[i][t] + 4 * V3p[i][t]) % 6 for t in range(h)] for i in range(N)]
    # Verify
    for i in range(N):
        for j in range(N):
            ip = sum(U[i][t] * V[j][t] for t in range(h)) % 6
            if i == j:
                assert ip == 0
            else:
                assert ip in (1, 3, 4), f"Bad IP {ip} at {i},{j}"
    print(f"N={N} (k={k}): r2={r2}, r3={r3} ==> h({N}) = {h} (VERIFIED S={{1,3,4}})")
    return U, V, h


for k in [2, 3, 4]:
    build_mv_hamming(k)

# Also check if we can get smaller h(4) or h(8) or h(16) by subset of Z6^h!
# Note: for N=4, can h(4) = 3?
# In M3, 4x4 matrix with 0 on diag and {0,1} off-diag, rank <= 3:
# Wait: M3 = [[0,1,1,0],[1,0,0,1],[1,0,0,1],[0,1,1,0]] has rank 2 over F3!
# And M2 needs 1 where M3=0 off-diag: i.e. M2(0,3)=M2(3,0)=1, M2(1,2)=M2(2,1)=1, diag 0!
# Take M2 = [[0,0,0,1],[0,0,1,0],[0,1,0,0],[1,0,0,0]]? Rank 4.
# What about M2 = [[0,1,0,1],[1,0,1,0],[0,1,0,1],[1,0,1,0]]?
# Check M2(0,3)=1, M2(1,2)=1, diag=0, AND rank(M2) = 2!!
M2_4 = [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
M3_4 = [[0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 0, 1], [0, 1, 1, 0]]
r2_4 = mod_rank(M2_4, 2)
r3_4 = mod_rank(M3_4, 3)
print(f"Tighter N=4: r2={r2_4}, r3={r3_4} ==> h(4) = {max(r2_4, r3_4)}!!")
M_4 = [[(3 * M2_4[i][j] + 4 * M3_4[i][j]) % 6 for j in range(4)] for i in range(4)]
print("M_4 mod 6:")
for idx, row in enumerate(M_4):
    left = " [[" if idx == 0 else " ["
    right = "]]" if idx == len(M_4) - 1 else "]"
    print(left + " ".join(str(x) for x in row) + right)

# What about tighter N=8? Can we take the first 8 rows/cols of the N=64, h=11 family, or build h(8) = 4 or 5?
# Wait: for N=8, M2 can have rank 2 or 3, and M3?
# Try product of N=4 (h=2) and N=2 (h=2?): N=2 has M2=[[0,1],[1,0]] (r2=2), M3=[[0,1],[1,0]] (r3=2).
# Better: for N=8, we can use x in {0,1}^3, M2 = d_H mod 2 (r2=2), M3 = (x_1+x_2+x_3)^2?
# Wait: for N=8, d_H^2 mod 3 had what rank? The output above shows r3=3!
