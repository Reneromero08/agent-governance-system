#!/usr/bin/env python3
"""
MOONSHOT_BRANCH: wall3_m6_s14_mitm
CORE_TARGET: Complete Strike A (t=20,22 with 2 orbits + any fixed points) and design Strikes B & C
BRANCH_STATUS: OPEN
"""

from itertools import combinations


def mat_mul_f2(A, B):
    n = len(A)
    C = [[0] * n for _ in range(n)]
    for i in range(n):
        for k in range(n):
            if A[i][k]:
                for j in range(n):
                    C[i][j] ^= B[k][j]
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
    u = [0] * 512
    for x in range(512):
        M = [[(x >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
        v = 1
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


def build_perm3(Pl, Pr):
    perm = [0] * 512
    for x in range(512):
        X = [[(x >> (3 * r + c)) & 1 for c in range(3)] for r in range(3)]
        Y = mat_mul_f2(mat_mul_f2(Pl, X), Pr)
        y = 0
        for r in range(3):
            for c in range(3):
                if Y[r][c]:
                    y |= (1 << (3 * r + c))
        perm[x] = y
    return perm


def tensor_400(ux, uy):
    res = 0
    for i in range(20):
        if (ux >> i) & 1:
            res |= (uy << (20 * i))
    return res


def check_2orb_plus_any_fix():
    print("=== Strike A Supplement: 2 size-7 orbits + ANY subset of fixed points (covers t=20=7+7+6*1, t=22=7+7+8*1) ===")
    u3 = precompute_u3()
    P3 = [[0, 0, 1], [1, 0, 1], [0, 1, 0]]
    P3p = [mat_pow_f2(P3, e) for e in range(7)]
    target = 1 << 399

    # Only actions with n_fix >= 6 can have 6 or 8 fixed points!
    # That's left-conj (n_fix=8), same-conj (n_fix=8), conj-conj (n_fix=64), and X-nontriv Y-triv (n_fix=512 or 4096).
    cases = [
        ("left-conj (1,0)-(1,6)", 1, 0, 1, 6),
        ("left-conj* (1,0)-(3,4)", 1, 0, 3, 4),
        ("same-conj (1,1)-(1,6)", 1, 1, 1, 6),
        ("same-conj* (1,1)-(3,4)", 1, 1, 3, 4),
        ("conj-conj (1,6)-(1,6)", 1, 6, 1, 6),
        ("conj-conj* (1,6)-(3,4)", 1, 6, 3, 4),
    ]

    for name, a1, b2, a2, b1 in cases:
        px = build_perm3(P3p[a1], P3p[b2])
        py = build_perm3(P3p[a2], P3p[b1])
        seen = bytearray(262144)
        fix_vecs = []
        orb_vecs = []
        for x in range(512):
            for y in range(512):
                idx = (x << 9) | y
                if seen[idx]:
                    continue
                cx, cy, ln, v = x, y, 0, 0
                while not seen[(cx << 9) | cy]:
                    seen[(cx << 9) | cy] = 1
                    v ^= tensor_400(u3[cx], u3[cy])
                    cx, cy = px[cx], py[cy]
                    ln += 1
                if ln == 1:
                    fix_vecs.append(v)
                else:
                    orb_vecs.append((v, x, y))

        # Build F_2 basis of fix_vecs
        basis = []
        for fv in fix_vecs:
            v = fv
            for b in basis:
                if (v ^ b) < v:
                    v ^= b
            if v:
                basis.append(v)
                basis.sort(reverse=True)

        def reduce_mod_fix(v):
            for b in basis:
                if (v ^ b) < v:
                    v ^= b
            return v

        red_target = reduce_mod_fix(target)
        # Check if red_target == 0 (meaning target is ALREADY in span of fixed points alone!)
        # And check if any pair (o1, o2) has reduce(o1) ^ reduce(o2) == red_target!
        seen_red = {}
        hits = 0
        for v, x, y in orb_vecs:
            rv = reduce_mod_fix(v)
            need = rv ^ red_target
            if need in seen_red:
                hits += 1
            if rv not in seen_red:
                seen_red[rv] = (x, y)
        print(f"  {name:24s}: n_fix={len(fix_vecs):2d}, fix_rank={len(basis):2d}, red_target_zero={red_target==0}, 2orb_mod_fix_hits={hits}")


def main():
    check_2orb_plus_any_fix()


if __name__ == "__main__":
    main()
