#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: wall3_m6_s14_mitm
CORE_TARGET: Linear-algebraic and orbit-vector analysis of Strike A (Z_7(3+3) on br3=0)
BRANCH_STATUS: OPEN

Checks for all canonical Z_7(3+3) actions on (X, Y) in M_3(F_2) x M_3(F_2):
1. Whether e_19 (x) e_19 is even in the F_2-linear span of the Z_7-orbit vectors + fixed-point vectors.
2. Exact number of distinct orbit vectors and surviving equations.
3. Also checks the fixed-point subspace span for t=20 (7+7+6*1).
"""

from itertools import combinations


def mat_mul_f2(A, B):
    C = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
    for i in range(3):
        for t in range(3):
            if A[i][t]:
                for j in range(3):
                    C[i][j] ^= B[t][j]
    return C


def mat_pow_f2(A, e):
    R = [[1 if i == j else 0 for j in range(3)] for i in range(3)]
    base = [row[:] for row in A]
    while e > 0:
        if e & 1:
            R = mat_mul_f2(R, base)
        base = mat_mul_f2(base, base)
        e >>= 1
    return R


def det_f2(M):
    n = len(M)
    if n == 0:
        return 1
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


def precompute_u3():
    """Return list of 512 20-bit minor vectors u_X for X in M_3(F_2)."""
    u = [0] * 512
    for x in range(512):
        M = [[(x >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
        v = 1  # k=0
        bit = 1
        for k in range(1, 4):
            for I in combinations(range(3), k):
                for J in combinations(range(3), k):
                    sub = [[M[i][j] for j in J] for i in I]
                    if det_f2(sub):
                        v |= (1 << bit)
                    bit += 1
        u[x] = v
    return u


def build_action_perm(P_l, P_r):
    """Return permutation of 0..511 given by X -> P_l * X * P_r."""
    perm = [0] * 512
    for x in range(512):
        X = [[(x >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
        Y = mat_mul_f2(mat_mul_f2(P_l, X), P_r)
        y = 0
        for r in range(3):
            for c in range(3):
                if Y[r][c]:
                    y |= (1 << (3 * r + c))
        perm[x] = y
    return perm


def main():
    u3 = precompute_u3()
    P3 = [[0, 0, 1], [1, 0, 1], [0, 1, 0]]
    P3_pows = [mat_pow_f2(P3, e) for e in range(7)]

    # Test representative (a1, b2) and (a2, b1) pairs.
    # Up to isomorphism of Z_7-action on M_3(F_2):
    # - (0, 0): trivial (512 fixed)
    # - (1, 0): left-only (1 fixed, 73 orbits)
    # - (1, 1): P X P (1 fixed, 73 orbits)  [note: b in {1,2,4} are Frobenius-equivalent!]
    # - (1, 6): P X P^-1 (8 fixed, 72 orbits) [note: b in {3,5,6} are Frobenius-equivalent!]
    #Wait: when pairing X-action and Y-action, the relative exponent matters!
    # Specifically: X -> P^{a1} X P^{b2}, Y -> P^{a2} Y P^{b1}.
    # Let's check the representative cases:
    cases = [
        ("L=(P,P) R=(I,I) [left-only]", (1, 0), (1, 0)),
        ("L=(P,P) R=(P,P) [same-side]", (1, 1), (1, 1)),
        ("L=(P,P) R=(P^-1,P^-1) [conj]", (1, 6), (1, 6)),
        ("L=(P,P) R=(P^3,P^6) [mixed-conj]", (1, 6), (1, 3)),
        ("L=(P,P^2) R=(P^-1,P^-2) [conj-frob]", (1, 5), (2, 6)),
        ("L=(P,P) R=(I,P^-1) [half-conj]", (1, 6), (1, 0)),
        ("L=(P,I) R=(I,P^-1) [X-conj,Y-triv]", (1, 6), (0, 0)),
        ("L=(P,I) R=(I,I) [X-left,Y-triv]", (1, 0), (0, 0)),
    ]

    # Target vector: e_19 (x) e_19 -> bit (19*20 + 19) = 399
    target_bit = 1 << 399

    for name, (a1, b2), (a2, b1) in cases:
        px = build_action_perm(P3_pows[a1], P3_pows[b2])
        py = build_action_perm(P3_pows[a2], P3_pows[b1])

        # Compute Z_7-invariant subspace of F_2^20 (x) F_2^20?
        # Even simpler: compute orbit sum of u_X (x) u_Y on a random sample of orbits + all fixed points,
        # and check the F_2-rank of ALL orbit vectors!
        # Wait: u_X (x) u_Y is a 400-bit integer.
        # Since Z_7 acts on X and Y separately, the sum over g in Z_7 of u_{g.X} (x) u_{g.Y}
        # lies in the span of { sum_{g in Z_7} u_{g.X} (x) u_{g.Y} }.
        # Note: X has at most 73 orbits + 8 fixed, Y has at most 73 orbits + 8 fixed.
        # Actually let's compute the exact orbit-sum 400-bit vector for every pair of (X_orbit, Y_orbit, relative_shift)!
        def get_orbits(perm):
            seen = [False] * 512
            orbs = []
            for x in range(512):
                if not seen[x]:
                    orb = []
                    cur = x
                    while not seen[cur]:
                        seen[cur] = True
                        orb.append(cur)
                        cur = perm[cur]
                    orbs.append(orb)
            return orbs

        ox = get_orbits(px)
        oy = get_orbits(py)

        # Quick check: for fixed points (size 1 x size 1), how many?
        fix_x = [o[0] for o in ox if len(o) == 1]
        fix_y = [o[0] for o in oy if len(o) == 1]
        orb7_x = [o for o in ox if len(o) == 7]
        orb7_y = [o for o in oy if len(o) == 7]

        # Compute F_2 rank of all orbit vectors (using 400-bit ints)
        basis = []

        def add_vec(v):
            for b in basis:
                if (v ^ b) < v:
                    v ^= b
            if v:
                basis.append(v)
                basis.sort(reverse=True)
                return True
            return False

        def tensor_400(ux, uy):
            # ux, uy are 20-bit ints; return 400-bit int
            res = 0
            for i in range(20):
                if (ux >> i) & 1:
                    res |= (uy << (20 * i))
            return res

        # Add fixed x fixed
        for x in fix_x:
            ux = u3[x]
            for y in fix_y:
                add_vec(tensor_400(ux, u3[y]))

        # Add fixed x orb7
        for x in fix_x:
            ux = u3[x]
            for oy_i in orb7_y:
                sy = 0
                for y in oy_i:
                    sy ^= u3[y]
                add_vec(tensor_400(ux, sy))

        # Add orb7 x fixed
        for ox_i in orb7_x:
            sx = 0
            for x in ox_i:
                sx ^= u3[x]
            for y in fix_y:
                add_vec(tensor_400(sx, u3[y]))

        # Add orb7 x orb7 (all 7 relative shifts)
        for ox_i in orb7_x:
            uxs = [u3[x] for x in ox_i]
            for oy_i in orb7_y:
                uys = [u3[y] for y in oy_i]
                for sh in range(7):
                    v = 0
                    for g in range(7):
                        v ^= tensor_400(uxs[g], uys[(g + sh) % 7])
                    add_vec(v)

        # Check if target_bit is in span!
        rem = target_bit
        for b in basis:
            if (rem ^ b) < rem:
                rem ^= b
        in_span = (rem == 0)
        print(f"{name:38s}: fix=({len(fix_x):3d}x{len(fix_y):3d}), span_rank={len(basis):3d}/400, target_in_span={in_span}")


if __name__ == "__main__":
    main()
