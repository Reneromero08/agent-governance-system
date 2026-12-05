"""
Probe nonlinear work-register shears U_1, U_2 in t=3 and t=4 Matching-Vector catalysis (Model II)
over Z_6^2 (36 states), Z_4^2 (16 states), Z_3^2 (9 states).

Tests whether nonlinear shears strictly increase the maximum MV family size N
(i.e. compress h_nl < h_lin) compared to G0_AFFINE on the SAME state space Z_m^h
and SAME call count t!
"""

import itertools
import numpy as np


def gf_rank_mod_q(mat, q):
    """Exact rank of integer matrix mod prime q."""
    M = [row[:] for row in mat]
    nrows = len(M)
    if nrows == 0:
        return 0
    ncols = len(M[0])
    r = 0
    for c in range(ncols):
        piv = None
        for i in range(r, nrows):
            if M[i][c] % q != 0:
                piv = i
                break
        if piv is None:
            continue
        M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c] % q, -1, q)
        M[r] = [(x * inv) % q for x in M[r]]
        for i in range(nrows):
            if i != r and M[i][c] % q != 0:
                fac = M[i][c] % q
                row_r = M[r]
                row_i = M[i]
                M[i] = [(row_i[j] - fac * row_r[j]) % q for j in range(ncols)]
        r += 1
    return r


def check_quadratic_shear_mv_t3(m, q, label):
    """
    Test our exact t=3 quadratic shear catalytic trajectory on Z_m^2:
      U1(x, y) = (x, y + 2*x^2) mod m
      U2(x, y) = (x, y - x^2) mod m
      V = U2 o U1: V(x, y) = (x, y + x^2) mod m   [NONLINEAR!]
      Call 1: +(a1, a2)
      Call 2: +(a1, b2)   [Note: b1 = a1 makes x-cross-term vanish!]
      Call 3: +(-2*a1, c2) where c2 = -(a2 + b2 - 2*a1^2) mod m
    Wait: check ALL valid (a, b, c) in (Z_m^2)^3 that satisfy exact catalytic reset
      U2(U1(R + a) + b) + c == U2(U1(R)) for ALL R in Z_m^2!
    Also check the constrained "scalar-multiple" case where a = d1*v, b = d2*v, c = d3*v!
    """
    states = list(itertools.product(range(m), repeat=2))
    n_st = len(states)
    st_idx = {s: i for i, s in enumerate(states)}

    def U1(s):
        x, y = s
        return (x, (y + 2 * x * x) % m)

    def U2(s):
        x, y = s
        return (x, (y - x * x) % m)

    V_map = {s: U2(U1(s)) for s in states}

    # Find ALL (a, b, c) with exact catalytic reset:
    # For each (a, b), compute diff(R) = V(R) - U2(U1(R + a) + b) mod m; valid iff constant in R!
    valid_triples = []
    for a in states:
        for b in states:
            diffs = set()
            for r0 in states:
                r1 = ((r0[0] + a[0]) % m, (r0[1] + a[1]) % m)
                s1 = U1(r1)
                r2 = ((s1[0] + b[0]) % m, (s1[1] + b[1]) % m)
                s2 = U2(r2)
                vr0 = V_map[r0]
                c = ((vr0[0] - s2[0]) % m, (vr0[1] - s2[1]) % m)
                diffs.add(c)
                if len(diffs) > 1:
                    break
            if len(diffs) == 1:
                c = next(iter(diffs))
                valid_triples.append((a, b, c))

    print(f"\n=== {label}: Z_{m}^2 over F_{q} with U1(x,y)=(x,y+2x^2), U2(x,y)=(x,y-x^2) ===")
    print(f"  Total valid exact-reset triples (a,b,c): {len(valid_triples)} (out of {n_st**2} pairs)")

    # Subcase A: Linear access triples (a = d1*v, b = d2*v, c = d3*v) for FIXED (d1, d2, d3)
    best_scalar = (0, None, None)
    for d1 in range(m):
        for d2 in range(m):
            for d3 in range(m):
                if d1 == 0 and d2 == 0 and d3 == 0:
                    continue
                valid_vs = []
                for v in states:
                    a = ((d1 * v[0]) % m, (d1 * v[1]) % m)
                    b = ((d2 * v[0]) % m, (d2 * v[1]) % m)
                    c = ((d3 * v[0]) % m, (d3 * v[1]) % m)
                    if (a, b, c) in set(valid_triples):
                        valid_vs.append(v)
                if len(valid_vs) > best_scalar[0]:
                    best_scalar = (len(valid_vs), (d1, d2, d3), valid_vs)
    print(f"  Best fixed scalar (d1,d2,d3)={best_scalar[1]}: {best_scalar[0]}/{n_st} vectors v reset cleanly")

    # Subcase B: EVEN IF a, b, c are arbitrary (any fixed matrices A1, A2, A3 -> i.e. ANY subset of valid_triples!),
    # test the MAXIMUM MV family size N for:
    # (i) FIXED scalar weights (c0, c1, c2) with SAME phi_a across steps (like Efremenko), AND
    # (ii) DIFFERENT arbitrary phi_{0,a}, phi_{1,a}, phi_{2,a}: Z_m^2 -> F_q!
    # Wait: For a candidate set of triples T = [(a_k, b_k, c_k)], what is the condition that
    # EVERY triple k has a separating tuple (phi_{0,k}, phi_{1,k}, phi_{2,k}) in F_q^{3*n_st}
    # that evaluates to 0 on all j != k and NONZERO EVERYWHERE (or nonzero somewhere) on k?
    # First check: for a given triple (a,b,c), the 3 states visited from R0 are:
    #   R^(0) = R0, R^(1) = R0 + a, R^(2) = U1(R0 + a) + b  (note R^(2) = U2^-1(V(R0) - c)).
    # Compare against G0_AFFINE (U1 = U2 = id) with the SAME (a, b) -> c = -(a+b)!

    def eval_trajectory_separability(triples, use_shear, q_field):
        """
        Check how many triples from `triples` can be mutually separated by arbitrary
        (phi_{0,k}, phi_{1,k}, phi_{2,k}): Z_m^2 -> F_q!
        Also check strictly-nonzero-everywhere separation (required for B/A division!).
        """
        # Build row-space basis for each triple's n_st x (3*n_st) evaluation matrix M_k
        # Actually, for each triple k, compute a basis of rowspace(M_k) in F_q^{3*n_st}.
        #Wait: a greedy check + rank of union!
        # Even better: for fixed (d1, d2, d3) = (1, 1, -2 mod m) on ALL valid_vs:
        # Check whether for a given set of vectors S_v, EVERY v in S_v has a vector phi in F_q^{3*n_st}
        # with M(v') * phi = 0 for all v' != v, AND (M(v) * phi)[R0] != 0 for ALL R0 (or at least one R0)!
        pass

    # Let's test directly on the specific nonlinear reset family:
    # For a = (a1, a2), b = (a1, b2), c = (-2*a1, -(a2+b2-2*a1^2))!
    # Notice if we fix b2 = a2 (so call 1 = +(a1, a2), call 2 = +(a1, a2), call 3 = +(-2*a1, -2*a2 + 2*a1^2)):
    # This has m^2 = n_st distinct elements (indexed by v = (a1, a2) in Z_m^2)!
    # Notice call 3 is NONLINEAR in v = (a1, a2) (it has +2*a1^2!), OR linear if we think of (a1, a2, a1^2) in 3D!
    # Let's test THIS EXACT n_st-element family (which is STRONGER than scalar calls because c2 has +2*a1^2!)
    # AND compare to G0_AFFINE (d = (1, 1, -2) mod m) on Z_m^2!
    for mode_name, is_shear in [("G0_AFFINE (d=1,1,-2)", False), ("QUAD_SHEAR (U1,U2, nonlin c2)", True)]:
        # Build M_v for all v in states
        # For each v, M_v is n_st x (3*n_st) over F_q
        M_list = []
        for v in states:
            a1, a2 = v
            rows = []
            for r0 in states:
                r1 = ((r0[0] + a1) % m, (r0[1] + a2) % m)
                if is_shear:
                    s1 = U1(r1)
                    r2 = ((s1[0] + a1) % m, (s1[1] + a2) % m)
                else:
                    r2 = ((r1[0] + a1) % m, (r1[1] + a2) % m)
                row = [0] * (3 * n_st)
                row[st_idx[r0]] = 1
                row[n_st + st_idx[r1]] = 1
                row[2 * n_st + st_idx[r2]] = 1
                rows.append(row)
            M_list.append(rows)

        # Find maximum size of a mutually-separable subset X subset states
        # Wait: first check the rank of union of ALL M_v (upper bound on dim of span)
        # Better: test if ALL v in a subset X are separable!
        # Let's check for each single v: what is rank(M_v), and for pairs, and do greedy + random search
        # for max mutually separable set X (where for each v in X, ker(M_{X\{v}}) is NOT contained in ker(M_v))!
        def is_mutually_separable(subset_idxs, require_all_nonzero=False):
            # For each k in subset_idxs, check if there exists phi in F_q^{3*n_st}
            # with M_j * phi = 0 for all j in subset_idxs \ {k} and M_k * phi != 0.
            # Equivalently, rank(stack(M_j for j != k)) < rank(stack(M_j for all j))!
            # Wait: check that!
            # rank(stack_{j in X} M_j) - rank(stack_{j in X\{k}} M_j) > 0 iff exists phi in ker(X\{k}) \ ker(M_k)!
            all_rows = []
            for j in subset_idxs:
                all_rows.extend(M_list[j])
            rk_all = gf_rank_mod_q(all_rows, q)
            for k in subset_idxs:
                other_rows = []
                for j in subset_idxs:
                    if j != k:
                        other_rows.extend(M_list[j])
                rk_other = gf_rank_mod_q(other_rows, q)
                if rk_other == rk_all:
                    return False
            return True

        # Wait: even more direct! Compute the TOTAL rank of ALL n_st matrices stacked!
        all_rows = []
        for j in range(n_st):
            all_rows.extend(M_list[j])
        rk_total = gf_rank_mod_q(all_rows, q)

        # Also check greedy maximum mutually separable subset (using fast incremental row reduction!)
        # Actually, let's test the exact rank growth AND find the largest mutually separable subset!
        # Fast exact check: for a subset X, compute rk_all once; to test adding v, check if X u {v} is mutually separable.
        rng = np.random.default_rng(123)
        best_X = []
        for trial in range(10):
            order = list(range(n_st))
            if trial > 0:
                rng.shuffle(order)
            cur = []
            for idx in order:
                cand = cur + [idx]
                if is_mutually_separable(cand):
                    cur = cand
            if len(cur) > len(best_X):
                best_X = cur
        # Wait: also check how many of best_X satisfy the STRICT condition:
        # exists phi in ker(X\{k}) with (M_k * phi)[r] != 0 for ALL r in states!
        print(f"  [{mode_name}] total_rank={rk_total}/{3*n_st}, max_weakly_separable_N >= {len(best_X)} (subset size found)")

        # Check STRICT all-R0-nonzero separability on best_X (using nullspace vector check)!
        # Compute exact nullspace of other_rows for each k in best_X, and check if ANY linear comb of nullspace
        # has M_k * phi everywhere nonzero!
        strict_ok = 0
        for k in best_X:
            other_rows = []
            for j in best_X:
                if j != k:
                    other_rows.extend(M_list[j])
            # RREF of other_rows mod q to get nullspace basis
            M = [row[:] for row in other_rows]
            nrows = len(M)
            ncols = 3 * n_st
            piv_cols = []
            r = 0
            for c in range(ncols):
                piv = None
                for i in range(r, nrows):
                    if M[i][c] % q != 0:
                        piv = i
                        break
                if piv is None:
                    continue
                M[r], M[piv] = M[piv], M[r]
                inv = pow(M[r][c] % q, -1, q)
                M[r] = [(x * inv) % q for x in M[r]]
                for i in range(nrows):
                    if i != r and M[i][c] % q != 0:
                        fac = M[i][c] % q
                        M[i] = [(M[i][j] - fac * M[r][j]) % q for j in range(ncols)]
                piv_cols.append(c)
                r += 1
            free_cols = [c for c in range(ncols) if c not in set(piv_cols)]
            # Nullspace basis vectors applied to M_list[k]
            img_vecs = []
            for fc in free_cols:
                vec = [0] * ncols
                vec[fc] = 1
                for ri, pc in enumerate(piv_cols):
                    vec[pc] = (-M[ri][fc]) % q
                # Evaluate M_list[k] @ vec
                out = [sum(M_list[k][ri][c] * vec[c] for c in range(ncols)) % q for ri in range(n_st)]
                if any(out):
                    img_vecs.append(out)
            # Check if there exists a linear combination of img_vecs with NO zero entry!
            # Necessary condition: for every row ri, at least one img_vec has img_vec[ri] != 0.
            has_zero_row = any(all(v[ri] == 0 for v in img_vecs) for ri in range(n_st))
            found_all_nz = False
            if not has_zero_row and img_vecs:
                for _ in range(50):
                    cs = rng.integers(0, q, size=len(img_vecs))
                    comb = [sum(int(cs[i]) * img_vecs[i][ri] for i in range(len(img_vecs))) % q for ri in range(n_st)]
                    if all(x != 0 for x in comb):
                        found_all_nz = True
                        break
            if found_all_nz:
                strict_ok += 1
        print(f"    -> of {len(best_X)} weakly separable vectors, {strict_ok}/{len(best_X)} have STRICT everywhere-nonzero alpha(R0)!")


if __name__ == "__main__":
    check_quadratic_shear_mv_t3(3, 7, "F_3^2 control")
    check_quadratic_shear_mv_t3(4, 5, "Z_4^2 nilpotent")
    check_quadratic_shear_mv_t3(6, 7, "Z_6^2 composite")
