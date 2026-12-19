#!/usr/bin/env python3
r"""
MOONSHOT_BRANCH: C-Wall 3 (TreeEval / F_2-specific Determinant-Sum t*(m))
CORE_TARGET: Verify exact t*(4) = 8 witness over all 65,536 matrices in M_4(F_2) and improved O(1.6818^m) upper bound
BRANCH_STATUS: OPEN
"""
"""
Independent pure-Python verification and structural anatomy of the newly discovered
m = 4, t = 8 witness (proving t*(4) = 8 EXACTLY, since t = 6 was already UNSAT)!
"""

def decode4(idx):
    return [[(idx >> (4*r + c)) & 1 for c in range(4)] for r in range(4)]

def det4_gf2(M):
    # Independent Gaussian elimination on 4x4 0/1 matrix
    A = [row[:] for row in M]
    for col in range(4):
        piv = None
        for r in range(col, 4):
            if A[r][col] == 1:
                piv = r
                break
        if piv is None:
            return 0
        if piv != col:
            A[col], A[piv] = A[piv], A[col]
        for r in range(col + 1, 4):
            if A[r][col] == 1:
                for c in range(col, 4):
                    A[r][c] ^= A[col][c]
    return 1

def rank4_gf2(M):
    A = [row[:] for row in M]
    rk = 0
    for col in range(4):
        piv = None
        for r in range(rk, 4):
            if A[r][col] == 1:
                piv = r
                break
        if piv is None:
            continue
        A[rk], A[piv] = A[piv], A[rk]
        for r in range(rk + 1, 4):
            if A[r][col] == 1:
                for c in range(col, 4):
                    A[r][c] ^= A[rk][c]
        rk += 1
    return rk

def main():
    S8 = [0x0000, 0x0421, 0x4d32, 0x21d9, 0x4853, 0x326f, 0x278d, 0x357b]
    assert len(set(S8)) == 8, "Not 8 distinct matrices!"

    print("=== INDEPENDENT VERIFICATION OF m = 4, t = 8 WITNESS ===")
    print("Witness hex codes:", [f"0x{x:04x}" for x in S8])
    for i, x in enumerate(S8):
        M = decode4(x)
        rk = rank4_gf2(M)
        d = det4_gf2(M)
        print(f"  A_{i} = 0x{x:04x} (rk={rk}, det={d}): {M}")

    # Precompute det for all 65536 matrices independently
    det_tab = bytearray(65536)
    for B in range(65536):
        det_tab[B] = det4_gf2(decode4(B))
    assert sum(det_tab) == 20160, f"GL_4 size mismatch: {sum(det_tab)}"

    hist = {}
    fails = 0
    for B in range(65536):
        g = 0
        for A in S8:
            g += det_tab[A ^ B]
        hist[g] = hist.get(g, 0) + 1
        if (g & 1) == 0:
            fails += 1

    print(f"\nEXHAUSTIVE CHECK OVER ALL 65,536 MATRICES B in M_4(F_2):")
    print(f"  Failures (even g(B)): {fails}")
    print(f"  Exact g(B) histogram: {sorted(hist.items())}")
    assert fails == 0, "VERIFICATION FAILED!"
    print("  >>> 100% VERIFIED: sum_{A in S8} det(A + B) === 1 (mod 2) FOR ALL 65,536 MATRICES B! <<<")

    # Structural anatomy of S8:
    # 1. Affine span dimension over F_2
    piv = []
    for a in S8[1:]:
        x = a
        for p in piv:
            if x & (p & -p):
                x ^= p
        if x:
            piv.append(x)
    print(f"\n=== STRUCTURAL ANATOMY OF S8 ===")
    print(f"  Affine span dimension over F_2: {len(piv)} (max possible = t - 2 = 6)")

    # 2. Sum of matrices
    xor_all = 0
    for a in S8: xor_all ^= a
    print(f"  XOR sum of all 8 matrices: 0x{xor_all:04x}")

    # 3. Pairwise rank distribution
    rk_dist = [0] * 5
    for a in S8:
        for b in S8:
            rk_dist[rank4_gf2(decode4(a ^ b))] += 1
    print(f"  Ordered pairwise rank distribution (r=0..4): {rk_dist}")

    # 4. Commutativity check
    def mul4(a, b):
        A, B = decode4(a), decode4(b)
        C = [[sum(A[i][k] * B[k][j] for k in range(4)) & 1 for j in range(4)] for i in range(4)]
        return C
    comm_pairs = sum(1 for i in range(8) for j in range(i+1, 8) if mul4(S8[i], S8[j]) == mul4(S8[j], S8[i]))
    print(f"  Commuting pairs out of C(8,2)=28: {comm_pairs}")

    # 5. Also verify the t=10 witness independently!
    S10 = [0x0000, 0x0001, 0x90e2, 0x7cf7, 0xd265, 0x9df5, 0x2660, 0xa95d, 0xeea4, 0xc21d]
    assert len(set(S10)) == 10
    hist10 = {}
    fails10 = 0
    for B in range(65536):
        g = sum(det_tab[A ^ B] for A in S10)
        hist10[g] = hist10.get(g, 0) + 1
        if (g & 1) == 0: fails10 += 1
    assert fails10 == 0
    print(f"\n  Also 100% VERIFIED m=4, t=10 witness! g(B) histogram: {sorted(hist10.items())}")

if __name__ == "__main__":
    main()
