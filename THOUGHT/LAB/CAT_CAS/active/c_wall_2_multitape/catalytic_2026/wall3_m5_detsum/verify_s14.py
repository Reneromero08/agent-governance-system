#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: C-Wall 3 (TreeEval / m = 5 Determinant-Sum crossover)
CORE_TARGET: Verify exact m = 5, t = 14 witness S_14 on all 252 minors and random/adversarial B
BRANCH_STATUS: OPEN

Independent pure-stdlib Python verifier and structural analyzer for the newly discovered
m = 5, t = 14 Determinant-Sum witness S_14 (found via Z_7(P, P^1) MITM).
"""
import random
from itertools import combinations
from collections import Counter

S14_HEX = [
    0x0110133, 0x022700a, 0x041b360, 0x033797e, 0x063c7ee, 0x072ca5d, 0x050b694,
    0x0111df0, 0x02274ad, 0x041a321, 0x033611a, 0x063d308, 0x072c278, 0x050ba16,
]

def int_to_mat(x, m=5):
    return [[(x >> (r * m + c)) & 1 for c in range(m)] for r in range(m)]

def mat_rank(M):
    rows = [row[:] for row in M]
    m = len(rows)
    r = 0
    for c in range(m):
        piv = next((i for i in range(r, m) if rows[i][c]), None)
        if piv is None: continue
        rows[r], rows[piv] = rows[piv], rows[r]
        for i in range(m):
            if i != r and rows[i][c]:
                for j in range(c, m): rows[i][j] ^= rows[r][j]
        r += 1
    return r

def det_f2(M):
    return 1 if mat_rank(M) == len(M) else 0

def main():
    assert len(S14_HEX) == 14
    assert len(set(S14_HEX)) == 14, "Duplicate matrix in S_14!"
    mats = [int_to_mat(x, 5) for x in S14_HEX]

    # 1. Verify all 252 minor equations
    viol = []
    for k in range(6):
        for I in combinations(range(5), k):
            for J in combinations(range(5), k):
                s = 0
                for M in mats:
                    if k == 0: s ^= 1
                    else: s ^= det_f2([[M[r][c] for c in J] for r in I])
                expected = 1 if k == 5 else 0
                if s != expected:
                    viol.append((k, I, J, s))
    print(f"=== INDEPENDENT PYTHON VERIFICATION OF S_14 (m=5, t=14) ===")
    print(f"Distinct matrices: {len(set(S14_HEX))}/14")
    print(f"All 252 minor equations violations: {len(viol)}/252")

    # 2. Verify on random + adversarial B (rank 0, 1, 2, 3, 4, 5, sparse, dense, S14 elements)
    rng = random.Random(20261216)
    test_Bs = [0, (1<<25)-1] + S14_HEX[:]
    # Add all single-bit B (25), all identity-like, and 5000 random B
    for b in range(25): test_Bs.append(1 << b)
    for _ in range(5000): test_Bs.append(rng.randrange(1 << 25))
    bad_B = 0
    for B in test_Bs:
        s = 0
        for A in S14_HEX:
            s ^= det_f2(int_to_mat(A ^ B, 5))
        if s != 1:
            bad_B += 1
    print(f"Random + adversarial B check ({len(test_Bs)} matrices): bad={bad_B}")

    # 3. Structural anatomy of S_14
    print("\n=== STRUCTURAL ANATOMY OF S_14 ===")
    # Shift by S14[0] so 0 is in S_14
    shifted = [x ^ S14_HEX[0] for x in S14_HEX]
    basis = []
    for v in shifted:
        x = v
        for b in basis:
            if (x >> (b.bit_length()-1)) & 1: x ^= b
        if x:
            basis.append(x); basis.sort(reverse=True)
    print(f"Affine span dimension: {len(basis)} (max possible = 12)")

    rks = [mat_rank(M) for M in mats]
    print(f"Ranks of S_14 elements: {rks}")
    print(f"Orbit 1 ranks: {rks[:7]}, Orbit 2 ranks: {rks[7:]}")

    pr = Counter()
    for i in range(14):
        for j in range(i+1, 14):
            pr[mat_rank(int_to_mat(S14_HEX[i] ^ S14_HEX[j], 5))] += 1
    print(f"Pairwise difference rank profile (91 pairs): {dict(sorted(pr.items()))}")

    print("\nGenerator A (Orbit 1) = 0x0110133:")
    for row in mats[0]: print(" ", "".join(map(str, row)))
    print("Generator B (Orbit 2) = 0x0111df0:")
    for row in mats[7]: print(" ", "".join(map(str, row)))
    print("Difference A ^ B = 0x{:07x} (rank={}):".format(S14_HEX[0]^S14_HEX[7], mat_rank(int_to_mat(S14_HEX[0]^S14_HEX[7], 5))))
    for row in int_to_mat(S14_HEX[0]^S14_HEX[7], 5): print(" ", "".join(map(str, row)))

if __name__ == "__main__":
    main()
