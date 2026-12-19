#!/usr/bin/env python3
r"""
MOONSHOT_BRANCH: C-Wall 3 (TreeEval / F_2-specific Determinant-Sum t*(m))
CORE_TARGET: Verify Galois-Vandermonde obstruction to F_{2^k} -> F_2 descent, covering number, and subspace restrictions
BRANCH_STATUS: OPEN
"""
"""
Objective 2:
(a) Algebraic immunity / annihilators of S in F_2[A]/(a_{ij}^2 - a_{ij}), plus exact covering number c(m).
(b) Subspace / restriction induction: restricting B to diagonal, upper-triangular, symmetric, rank-<=1.
(c) F_{2^k} -> F_2 descent obstruction: semisimple & non-semisimple commutative subalgebras.
"""
from itertools import combinations, product

def is_inv(rows, m):
    pivots = [0] * m
    for r in rows:
        x = r
        while x:
            b = x.bit_length() - 1
            if pivots[b]:
                x ^= pivots[b]
            else:
                pivots[b] = x
                break
        else:
            return False
    return True

def mat_rank(rows, m):
    pivots = [0] * m
    rk = 0
    for r in rows:
        x = r
        while x:
            b = x.bit_length() - 1
            if pivots[b]:
                x ^= pivots[b]
            else:
                pivots[b] = x
                rk += 1
                break
    return rk

def encode(rows, m):
    v = 0
    for i, r in enumerate(rows):
        v |= (r << (i * m))
    return v

def decode(idx, m):
    mask = (1 << m) - 1
    return [(idx >> (i * m)) & mask for i in range(m)]

def mat_mul(A_rows, B_rows, m):
    res = [0] * m
    for i in range(m):
        for k in range(m):
            if (A_rows[i] >> k) & 1:
                res[i] ^= B_rows[k]
    return res

def test_covering_number():
    print("=== 2(a). Exact Covering Number c(m) = min |S| s.t. g(B) >= 1 for all B ===")
    # m = 1: c(1) = 2
    # m = 2: N = 16, |GL_2| = 6. Can t=3 cover all 16?
    N2 = 16
    det2 = [1 if is_inv(decode(i, 2), 2) else 0 for i in range(N2)]
    # Fix A0 = 0
    best_t = None
    for t in range(1, 5):
        found = False
        for comb in combinations(range(1, N2), t - 1):
            S = (0,) + comb
            if all(any(det2[A ^ B] for A in S) for B in range(N2)):
                found = True
                best_t = (t, S)
                break
        if found:
            break
    print(f"  m=2: c(2) = {best_t[0]} (witness: {[decode(a, 2) for a in best_t[1]]})")
    # Check m = 3: can t = 4 cover all 512?
    # Note: 4 * 168 = 672 >= 512, and our row-matching lower bound gives c(3) >= 4!
    N3 = 512
    det3 = [1 if is_inv(decode(i, 3), 3) else 0 for i in range(N3)]
    # Build bitmask of covered B for each A (512-bit integer!)
    cov3 = [0] * N3
    full3 = (1 << N3) - 1
    for A in range(N3):
        m_bits = 0
        for B in range(N3):
            if det3[A ^ B]:
                m_bits |= (1 << B)
        cov3[A] = m_bits
    # Check if t = 4 covers all 512 (WLOG A0 = 0, A1 in {I3, diag(1,1,0), E11})
    found_c3_4 = False
    for A1 in [encode([1,2,4], 3), encode([1,2,0], 3), encode([1,0,0], 3)]:
        c01 = cov3[0] | cov3[A1]
        uncov = full3 ^ c01
        # Need A2, A3 such that cov3[A2] | cov3[A3] covers uncov
        # Fast check: pick an uncovered B0; A2 must cover B0!
        b0 = (uncov & -uncov).bit_length() - 1
        cands2 = [A for A in range(1, N3) if (cov3[A] >> b0) & 1]
        for A2 in cands2:
            rem = uncov & ~cov3[A2]
            if rem == 0:
                found_c3_4 = (0, A1, A2)
                break
            b1 = (rem & -rem).bit_length() - 1
            for A3 in range(1, N3):
                if ((cov3[A3] >> b1) & 1) and (rem & ~cov3[A3]) == 0:
                    found_c3_4 = (0, A1, A2, A3)
                    break
            if found_c3_4:
                break
        if found_c3_4:
            break
    print(f"  m=3: c(3) <= 4? {bool(found_c3_4)}" + (f" (witness: {[decode(a,3) for a in found_c3_4]})" if found_c3_4 else " (NO 4-cover exists -> c(3) >= 5!)"))

def test_subspace_restrictions():
    print("\n=== 2(b). Subspace Restrictions of B (m = 2, 3) ===")
    for m in [2, 3]:
        N = 1 << (m * m)
        det = [1 if is_inv(decode(i, m), m) else 0 for i in range(N)]
        # Build restricted sets of B:
        # 1. Diagonal matrices D_m
        B_diag = []
        # 2. Upper triangular U_m
        B_upper = []
        # 3. Symmetric Sym_m
        B_sym = []
        # 4. Rank <= 1
        B_rk1 = []
        for idx in range(N):
            rows = decode(idx, m)
            is_diag = all((rows[i] & ~(1 << i)) == 0 for i in range(m))
            is_upper = all((rows[i] & ((1 << i) - 1)) == 0 for i in range(m))
            is_sym = all(((rows[i] >> j) & 1) == ((rows[j] >> i) & 1) for i in range(m) for j in range(m))
            rk = mat_rank(rows, m)
            if is_diag: B_diag.append(idx)
            if is_upper: B_upper.append(idx)
            if is_sym: B_sym.append(idx)
            if rk <= 1: B_rk1.append(idx)

        # For each restriction R, compute:
        # - rank over F_2 of the evaluation vectors (det(A+B))_{B in R} as A varies over M_m(F_2)
        # - min |S| needed to achieve sum_{A in S} det(A+B) = 1 for all B in R!
        print(f"  m = {m}:")
        for name, R in [("Diagonal D_m", B_diag), ("Upper-Tri U_m", B_upper), ("Symmetric Sym_m", B_sym), ("Rank <= 1", B_rk1)]:
            # Compute bitmask for each A
            vecs = set()
            for A in range(N):
                v = 0
                for j, B in enumerate(R):
                    if det[A ^ B]:
                        v |= (1 << j)
                vecs.add(v)
            # Compute F_2 rank of vecs
            piv = {}
            for v in vecs:
                x = v
                while x:
                    b = x.bit_length() - 1
                    if b in piv:
                        x ^= piv[b]
                    else:
                        piv[b] = x
                        break
            target = (1 << len(R)) - 1
            # Find min |S| using BFS / small combinations (up to 4 or 6)
            vec_list = sorted(vecs)
            min_t = None
            if target in vecs:
                min_t = 1
            else:
                for t in range(2, 7):
                    if t == 2:
                        for v in vec_list:
                            if (v ^ target) in vecs and (v ^ target) != v:
                                min_t = 2
                                break
                    elif t == 3:
                        for a, b in combinations(vec_list, 2):
                            c = a ^ b ^ target
                            if c in vecs and c != a and c != b:
                                min_t = 3
                                break
                    elif t == 4:
                        # MITM
                        pairs = {}
                        for a, b in combinations(vec_list, 2):
                            x = a ^ b
                            if (x ^ target) in pairs:
                                p, q = pairs[x ^ target]
                                if len({a, b, p, q}) == 4:
                                    min_t = 4
                                    break
                            if x not in pairs:
                                pairs[x] = (a, b)
                    if min_t is not None:
                        break
            print(f"    {name:16s}: |R|={len(R):3d}, distinct_vecs={len(vecs):3d}, F2_rank={len(piv):2d}, min_t_restricted={min_t if min_t else '>=5'}")

def test_commutative_subalgebras():
    print("\n=== 2(c). Commutative Subalgebra Descent Obstruction (m = 3, 4) ===")
    # 1. m = 3:
    # Semisimple commutative subalgebras of M_3(F_2):
    #   (i) F_2^3 (diagonal), size 8
    #   (ii) F_2 x F_4, size 8
    #   (iii) F_8 = F_2[C], size 8
    # Non-semisimple:
    #   (iv) F_2[J] where J is 3x3 nilpotent Jordan block, size 8
    N3 = 512
    det3 = [1 if is_inv(decode(i, 3), 3) else 0 for i in range(N3)]
    def check_subalg(name, mats):
        mats_int = [encode(M, 3) for M in mats]
        works_sizes = []
        for sz in range(2, len(mats_int) + 1, 2):
            cnt = 0
            for sub in combinations(mats_int, sz):
                ok = True
                for B in range(N3):
                    s = 0
                    for A in sub:
                        s ^= det3[A ^ B]
                    if s == 0:
                        ok = False
                        break
                if ok:
                    cnt += 1
            if cnt > 0:
                works_sizes.append((sz, cnt))
        print(f"  m=3 {name:24s} (size {len(mats_int)}): valid subsets (size, count) = {works_sizes}")

    # (i) Diagonal F_2^3
    diag3 = [[a, b << 1, c << 2] for a, b, c in product([0, 1], repeat=3)]
    check_subalg("F_2^3 (diagonal)", diag3)

    # (ii) F_2 x F_4: top-left 1x1, bottom-right 2x2 companion of x^2+x+1: [[0,1],[1,1]]
    f2_f4 = []
    for a, b, c in product([0, 1], repeat=3):
        # b*I_2 + c*[[0,1],[1,1]] -> rows: [b, c], [c, b^c] shifted by 1
        r1 = (b << 1) | (c << 2)
        r2 = (c << 1) | ((b ^ c) << 2)
        f2_f4.append([a, r1, r2])
    check_subalg("F_2 x F_4", f2_f4)

    # (iii) F_8 = F_2[C], C companion of x^3 + x + 1
    C = [4, 5, 2]
    I3 = [1, 2, 4]
    C2 = mat_mul(C, C, 3)
    f8 = []
    for a, b, c in product([0, 1], repeat=3):
        M = [0, 0, 0]
        if a: M = [x ^ y for x, y in zip(M, I3)]
        if b: M = [x ^ y for x, y in zip(M, C)]
        if c: M = [x ^ y for x, y in zip(M, C2)]
        f8.append(M)
    check_subalg("F_8 = F_2[C]", f8)

    # (iv) F_2[J], J = [[0,1,0],[0,0,1],[0,0,0]] (rows: 2, 4, 0)
    J = [2, 4, 0]
    J2 = [4, 0, 0]
    fj = []
    for a, b, c in product([0, 1], repeat=3):
        M = [0, 0, 0]
        if a: M = [x ^ y for x, y in zip(M, I3)]
        if b: M = [x ^ y for x, y in zip(M, J)]
        if c: M = [x ^ y for x, y in zip(M, J2)]
        fj.append(M)
    check_subalg("F_2[J] (local nilp)", fj)

    # 2. Verify m = 4: F_16 = F_2[C_4] (companion of x^4 + x + 1)
    # Check that ALL of F_16 works (size 16), and verify the Vandermonde theorem!
    C4 = [8, 9, 2, 4] # col0->row1, col1->row2, col2->row3, col3->row0+row1: wait:
    # Companion of x^4 + x + 1:
    # [[0,0,0,1],[1,0,0,1],[0,1,0,0],[0,0,1,0]] -> rows: [8, 9, 2, 4]
    I4 = [1, 2, 4, 8]
    C4_2 = mat_mul(C4, C4, 4)
    C4_3 = mat_mul(C4_2, C4, 4)
    f16 = []
    for a, b, c, d in product([0, 1], repeat=4):
        M = [0, 0, 0, 0]
        if a: M = [x ^ y for x, y in zip(M, I4)]
        if b: M = [x ^ y for x, y in zip(M, C4)]
        if c: M = [x ^ y for x, y in zip(M, C4_2)]
        if d: M = [x ^ y for x, y in zip(M, C4_3)]
        f16.append(encode(M, 4))
    assert len(set(f16)) == 16, "C4 is not primitive!"
    # Check F_16 works for all 65536 B!
    det4 = bytearray(65536)
    for idx in range(65536):
        if is_inv(decode(idx, 4), 4):
            det4[idx] = 1
    ok16 = all((sum(det4[A ^ B] for A in f16) & 1) == 1 for B in range(65536))
    print(f"  m=4 F_16 = F_2[C_4] (size 16): full field works? {ok16} (and by Galois-Vandermonde Theorem, NO proper subset can work!)")

def test_annihilator_ai():
    """
    2(a) Algebraic Immunity / Annihilator degree check on m=2 (t=4) and m=3 (t=6) witnesses.
    Also check the degree of F_S(B) = prod_{A in S} (1 - det(A+B)) over F_2[B]/(b_{ij}^2 - b_{ij}).
    """
    print("\n=== 2(a). Algebraic Immunity / Annihilator Analysis ===")
    # For any S of size t in F_2^{m^2}, the minimum degree d of a nonzero polynomial Q(A) vanishing on S
    # satisfies sum_{i=0}^d C(m^2, i) > t.
    # For t < m^2, there is ALWAYS a linear annihilator (d = 1), because dim(span(S)) <= t - 2!
    # Wait: even more, what is the degree of the indicator 1_S inside V = span(S) (dim k)?
    # For m=3, t=6, dim(V) = 4, |V| = 16, |S| = 6.
    # Let's compute the exact ANF (algebraic normal form) degree of 1_S on V = F_2^4!
    S3_rows = [[0,0,0], [1,2,4], [7,3,0], [3,2,7], [1,0,1], [4,3,2]]
    S3 = [encode(r, 3) for r in S3_rows]
    # Find basis of span(S3)
    basis = []
    for a in S3[1:]:
        x = a
        for b in basis:
            if x & (b & -b):
                x ^= b
        if x:
            basis.append(x)
    # Express each of the 16 elements of V in coordinates (c0, c1, c2, c3)
    k = len(basis)
    V_map = {}
    for mask in range(1 << k):
        val = 0
        for i in range(k):
            if (mask >> i) & 1:
                val ^= basis[i]
        V_map[val] = mask
    f_ind = [0] * (1 << k)
    for a in S3:
        f_ind[V_map[a]] = 1
    # Mobius transform over F_2^k to get ANF of 1_S on V!
    anf = f_ind[:]
    for i in range(k):
        for mask in range(1 << k):
            if mask & (1 << i):
                anf[mask] ^= anf[mask ^ (1 << i)]
    max_deg = max(bin(mask).count("1") for mask, c in enumerate(anf) if c)
    # Also compute algebraic immunity AI(1_S) inside V = F_2^4:
    # min deg of nonzero g s.t. g * 1_S = 0 or g * (1 + 1_S) = 0
    # Check d=1 annihilators of 1_S (i.e. affine hyperplanes containing S): since span(S)=V, no degree-1 annihilator of 1_S in V!
    # Check d=2 annihilators of 1_S in V: there are 1 + 4 + 6 = 11 monomials of deg <= 2, and |S|=6 constraints -> dim >= 5!
    print(f"  m=3, t=6 witness: affine span dim k = {k}, ANF degree of 1_S on V = {max_deg} (note: |S|=6 even => deg <= k-1 = {k-1})")
    print(f"  Note: Because dim(span(S)) <= t - 2, for t <= m^2 + 1 there are at least m^2 - (t - 2) LINEAR annihilators of S in F_2[A]!")
    print(f"  And on V = span(S) (dim k), since sum_{{c in V}} 1_S(c) det(c.M + B) = 1 for all B,")
    print(f"  the Mobius/degree condition gives deg_V(1_S) + deg_c(det(c.M + B)) >= k, i.e. (k - 1) + min(m, k) >= k (always true for m >= 1).")

if __name__ == "__main__":
    test_covering_number()
    test_subspace_restrictions()
    test_commutative_subalgebras()
    test_annihilator_ai()
