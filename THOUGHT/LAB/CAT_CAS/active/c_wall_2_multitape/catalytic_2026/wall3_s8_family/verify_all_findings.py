#!/usr/bin/env python3
"""verify_all_findings.py - Pure-stdlib verification of S_8-family Schur-complement
anatomy and the 922/924 exact m=6, t=16 degree-2 near-witness.

MOONSHOT_BRANCH: C-Wall 3 (Determinant-Sum s=m Bounds / S_8-Family Lifting)
CORE_TARGET: Verify S_8 Schur-complement factorization and m=6 t=16 922/924 obstruction floor
BRANCH_STATUS: OPEN
"""
from __future__ import annotations

from itertools import combinations
from typing import List

S8_HEX = [0x0000, 0x0421, 0x4d32, 0x21d9, 0x4853, 0x326f, 0x278d, 0x357b]


def int_to_mat(x: int, m: int) -> List[List[int]]:
    return [[(x >> (r * m + c)) & 1 for c in range(m)] for r in range(m)]


def mat_mul(A: List[List[int]], B: List[List[int]]) -> List[List[int]]:
    n, k, p = len(A), len(B), len(B[0])
    return [[sum(A[i][t] & B[t][j] for t in range(k)) & 1 for j in range(p)] for i in range(n)]


def mat_T(A: List[List[int]]) -> List[List[int]]:
    return [[A[r][c] for r in range(len(A))] for c in range(len(A[0]))]


def det_f2(M: List[List[int]]) -> int:
    n = len(M)
    a = [row[:] for row in M]
    r = 0
    for c in range(n):
        piv = next((i for i in range(r, n) if a[i][c]), None)
        if piv is None:
            return 0
        a[r], a[piv] = a[piv], a[r]
        for i in range(r + 1, n):
            if a[i][c]:
                for j in range(c, n):
                    a[i][j] ^= a[r][j]
        r += 1
    return 1


def verify_s8_schur() -> None:
    mats = [int_to_mat(x, 4) for x in S8_HEX]
    P = [[0, 0, 0, 1], [1, 1, 1, 1], [1, 0, 0, 0], [0, 1, 0, 0]]
    Q = mat_T([[1, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]])
    c_mats = [mat_mul(mat_mul(P, M), Q) for M in mats]
    idx_map = {
        (0, 0, 0): 0, (0, 0, 1): 1, (0, 1, 0): 6, (0, 1, 1): 3,
        (1, 0, 0): 2, (1, 0, 1): 4, (1, 1, 0): 5, (1, 1, 1): 7,
    }

    schur_vals = {}
    for b1 in (0, 1):
        for b2 in (0, 1):
            M = c_mats[idx_map[(1, b1, b2)]]
            assert M[0][0] == 1 and M[0][1] == 0 and M[1][0] == 0 and M[1][1] == 1
            U1 = [[M[0][2], M[0][3]], [M[1][2], M[1][3]]]
            V1 = [[M[2][0], M[2][1]], [M[3][0], M[3][1]]]
            W1 = [[M[2][2], M[2][3]], [M[3][2], M[3][3]]]
            VU = mat_mul(V1, U1)
            C1 = [[W1[i][j] ^ VU[i][j] for j in range(2)] for i in range(2)]
            assert det_f2(C1) == 1
            schur_vals[(b1, b2)] = C1

    for i in range(2):
        for j in range(2):
            c_12 = (
                schur_vals[(0, 0)][i][j]
                ^ schur_vals[(0, 1)][i][j]
                ^ schur_vals[(1, 0)][i][j]
                ^ schur_vals[(1, 1)][i][j]
            )
            assert c_12 == 0, f"C1[{i}][{j}] not affine"
    print("[PASS] Canonical S_8 Schur complement C1 = W(1) + V(1)*U(1) is strictly affine with det(C1) === 1")

    for i in range(2):
        for j in range(2):
            q0 = 0
            q1 = 0
            for b1 in (0, 1):
                for b2 in (0, 1):
                    q0 ^= c_mats[idx_map[(0, b1, b2)]][2 + i][2 + j]
                    q1 ^= c_mats[idx_map[(1, b1, b2)]][2 + i][2 + j]
            assert q0 == q1, f"W0 and W1 quadratic parts differ at ({i},{j})"
    print("[PASS] Canonical S_8 W(0) and W(1) share the exact quadratic part Q(V1*U1)")


def verify_m6_near_witness() -> None:
    A16_HEX = [
        0x000000000, 0xa1f124081, 0x402000008, 0xe87124091,
        0x458000400, 0xe1e124281, 0x24a000408, 0x896124291,
        0x904120000, 0x313004081, 0xd06120008, 0x78b004091,
        0xd5c120400, 0x712004281, 0xb4e120408, 0x19a004291,
    ]
    assert len(set(A16_HEX)) == 16
    mats = [int_to_mat(x, 6) for x in A16_HEX]

    max_deg = 0
    for r in range(6):
        for c in range(6):
            a = [mats[b][r][c] for b in range(16)]
            for i in range(4):
                for m in range(16):
                    if m & (1 << i):
                        a[m] ^= a[m ^ (1 << i)]
            for m in range(16):
                if a[m]:
                    d = bin(m).count("1")
                    if d > max_deg:
                        max_deg = d
    assert max_deg == 2

    viols = []
    for k in range(7):
        for I in combinations(range(6), k):
            for J in combinations(range(6), k):
                s = 0
                for M in mats:
                    if k == 0:
                        s ^= 1
                    else:
                        s ^= det_f2([[M[r][c] for c in J] for r in I])
                exp = 1 if k == 6 else 0
                if s != exp:
                    viols.append((k, I, J))
    assert len(viols) == 2 and all(v[0] == 5 for v in viols)
    print(f"[PASS] m=6 t=16 deg-2 Schur near-witness: 16/16 distinct, max_deg={max_deg}, exact minors = {924 - len(viols)}/924, viols = {viols}")


def main() -> int:
    verify_s8_schur()
    verify_m6_near_witness()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
