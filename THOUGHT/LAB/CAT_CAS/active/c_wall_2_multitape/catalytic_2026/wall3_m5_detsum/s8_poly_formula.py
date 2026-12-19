#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 3 (TreeEval / m = 5 Determinant-Sum crossover)
CORE_TARGET: Decompose canonical S_8 (m = 4, t = 8) as an exact degree-2 Boolean matrix polynomial on F_2^3
BRANCH_STATUS: OPEN
Decompose S_8 in canonical basis as a polynomial in (b0, b1, b2) in F_2^3."""
S8_HEX = [0x0000, 0x0421, 0x4d32, 0x21d9, 0x4853, 0x326f, 0x278d, 0x357b]

def int_to_mat(x, m):
    return [[(x >> (r * m + c)) & 1 for c in range(m)] for r in range(m)]

def mat_mul(A, B):
    m = len(A)
    return [[sum(A[i][k] & B[k][j] for k in range(m)) & 1 for j in range(m)] for i in range(m)]

def mat_T(A):
    m = len(A)
    return [[A[j][i] for j in range(m)] for i in range(m)]

def mat_inv(M):
    m = len(M)
    aug = [M[i][:] + [1 if i == j else 0 for j in range(m)] for i in range(m)]
    for c in range(m):
        piv = next((i for i in range(c, m) if aug[i][c]), None)
        if piv is None:
            return None
        aug[c], aug[piv] = aug[piv], aug[c]
        for i in range(m):
            if i != c and aug[i][c]:
                for j in range(2*m):
                    aug[i][j] ^= aug[c][j]
    return [row[m:] for row in aug]

def main():
    mats = [int_to_mat(x, 4) for x in S8_HEX]
    # Swap rows 0,1 in P so that X(C2) = I_2!
    P = [
        [1, 1, 1, 1],  # u2 -> row 0
        [0, 0, 0, 1],  # u1 -> row 1
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ]
    Q_T = [
        [0, 0, 0, 1],  # v1 -> col 0
        [1, 0, 1, 0],  # v2 -> col 1
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ]
    # Wait: earlier row 0 was u1, col 0 was v1, and X(C2) was [[0,1],[1,0]].
    # So if we keep row 0 = u1, row 1 = u2 and swap col 0 = v2, col 1 = v1, then X(C2) = [[1,0],[0,1]] = I_2!
    P = [
        [0, 0, 0, 1],  # u1 -> row 0
        [1, 1, 1, 1],  # u2 -> row 1
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ]
    Q_T = [
        [1, 0, 1, 0],  # v2 -> col 0
        [0, 0, 0, 1],  # v1 -> col 1
        [1, 0, 0, 0],
        [0, 1, 0, 0],
    ]
    Q = mat_T(Q_T)
    c_mats = [mat_mul(mat_mul(P, M), Q) for M in mats]

    # Map (b0, b1, b2) -> index in S_8:
    # b0=0: (0,0)->0, (0,1)->1, (1,0)->6, (1,1)->3
    # b0=1: (0,0)->2, (0,1)->4, (1,0)->5, (1,1)->7
    idx_map = {
        (0,0,0): 0, (0,0,1): 1, (0,1,0): 6, (0,1,1): 3,
        (1,0,0): 2, (1,0,1): 4, (1,1,0): 5, (1,1,1): 7,
    }
    # Compute Mobius transform (ANF coefficients) of A(b0, b1, b2)
    monomials = [
        ("1",       [(0,0,0)]),
        ("b0",      [(0,0,0),(1,0,0)]),
        ("b1",      [(0,0,0),(0,1,0)]),
        ("b2",      [(0,0,0),(0,0,1)]),
        ("b0*b1",   [(0,0,0),(1,0,0),(0,1,0),(1,1,0)]),
        ("b0*b2",   [(0,0,0),(1,0,0),(0,0,1),(1,0,1)]),
        ("b1*b2",   [(0,0,0),(0,1,0),(0,0,1),(0,1,1)]),
        ("b0*b1*b2",list(idx_map.keys())),
    ]
    print("ANF (polynomial) decomposition of A(b0, b1, b2) in F_2^{4x4}:")
    for name, pts in monomials:
        M = [[0]*4 for _ in range(4)]
        for pt in pts:
            cm = c_mats[idx_map[pt]]
            for r in range(4):
                for c in range(4):
                    M[r][c] ^= cm[r][c]
        if any(any(row) for row in M):
            print(f"\nCoeff of {name}:")
            for row in M:
                print("  ", "".join(str(b) for b in row))
        else:
            print(f"\nCoeff of {name}: ZERO")

if __name__ == "__main__":
    main()
