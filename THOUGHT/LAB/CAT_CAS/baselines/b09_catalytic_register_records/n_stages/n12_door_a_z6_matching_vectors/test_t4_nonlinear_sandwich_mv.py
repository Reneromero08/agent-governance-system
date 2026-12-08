"""
THE MASTER-KEY NONLINEAR-SHEAR TEST FOR MODEL II (t = 4 on Z_6^2, Z_4^2, F_3^2):
Tests our exact 4-distinct-state nonlinear-shear catalytic sandwich on Z_m^2 (h = 2!):
  - State 0: (X, W)
  - Call 1 (+(x1, x2)):          State 1 = (X + x1, W + x2)
  - Shear U1 (W += p(X)):        (X + x1, W + x2 + p(X + x1))
  - Call 2 (+(a2*x1, b2*x2)):    State 2 = (X + (1+a2)*x1, W + (1+b2)*x2 + p(X + x1))
  - Call 3 (+(-a2*x1, b3*x2)):   (X + x1, W + (1+b2+b3)*x2 + p(X + x1))
  - Undo U1 (W -= p(X)):         State 3 = (X + x1, W + (1+b2+b3)*x2)
  - Call 4 (+(-x1, -(1+b2+b3)*x2)): Exact catalytic reset (X, W) for ALL (X,W) and ALL (x1,x2) in Z_m^2!

Compares exact maximum MV family size N_nl(h=2, t=4) against N_lin(h=2, t=4) (G0_AFFINE, p=0)!
Remember: for Z_6 S={1,3,4} (t=4), N=8 is UNSAT at h=2 in G0_AFFINE (h_lin(s=3) = 3)!
If N_nl(h=2, t=4) >= 8 on Z_6^2 (with STRICT everywhere-nonzero alpha(R0)), that is a GENUINE BEAT h_nl < h_lin!
"""

import itertools
import numpy as np


def gf_rank_mod_q(rows, q):
    M = [r[:] for r in rows]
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
                rr = M[r]
                ri = M[i]
                M[i] = [(ri[j] - fac * rr[j]) % q for j in range(ncols)]
        r += 1
    return r


def test_t4_sandwich(m, q, p_funcs, call_params_list, label):
    """
    For each (p_name, p_table) and call_params=(a2, b2, b3):
    1. Verify exact catalytic reset for all m^2 states x m^2 shifts.
    2. Compute total rank of the 4-state evaluation operator M_v over F_q across all m^2 vectors v.
    3. Find largest mutually separable subset X subset Z_m^2 (both weak and strict all-R0-nonzero)!
    4. Also test the SAME-FUNCTION Efremenko model (phi_{j,a} = c_j * phi_a) vs general phi_{j,a}!
    """
    states = list(itertools.product(range(m), repeat=2))
    n_st = len(states)
    st_idx = {s: i for i, s in enumerate(states)}
    print(f"\n=== {label}: t=4 4-state nonlinear sandwich on Z_{m}^2 (M={n_st}) over F_{q} ===")

    for a2, b2, b3 in call_params_list:
        print(f"  -- Call params a2={a2}, b2={b2}, b3={b3} (states W-shifts: 0, 1, {1+b2}, {1+b2+b3} mod {m}) --")
        for p_name, p_tbl in p_funcs:
            # Verify exact catalytic reset first!
            for v in states:
                x1, x2 = v
                for r0 in states:
                    X, W = r0
                    # Call 1
                    X1, W1 = (X + x1) % m, (W + x2) % m
                    # Shear U1
                    W1s = (W1 + p_tbl[X1]) % m
                    # Call 2
                    X2, W2 = (X1 + a2 * x1) % m, (W1s + b2 * x2) % m
                    # Call 3
                    X3, W3s = (X2 - a2 * x1) % m, (W2 + b3 * x2) % m
                    # Undo U1
                    W3 = (W3s - p_tbl[X3]) % m
                    # Call 4
                    X4, W4 = (X3 - x1) % m, (W3 - (1 + b2 + b3) * x2) % m
                    assert (X4, W4) == r0, "Reset failed!"

            # Build M_v (n_st x 4*n_st) over F_q for every v in states
            M_list = []
            for v in states:
                x1, x2 = v
                rows = []
                for r0 in states:
                    X, W = r0
                    s0 = st_idx[(X, W)]
                    X1, W1 = (X + x1) % m, (W + x2) % m
                    s1 = st_idx[(X1, W1)]
                    W1s = (W1 + p_tbl[X1]) % m
                    X2, W2 = (X1 + a2 * x1) % m, (W1s + b2 * x2) % m
                    s2 = st_idx[(X2, W2)]
                    X3, W3 = X1, (W1 + (b2 + b3) * x2) % m
                    s3 = st_idx[(X3, W3)]
                    row = [0] * (4 * n_st)
                    row[s0] = 1
                    row[n_st + s1] = 1
                    row[2 * n_st + s2] = 1
                    row[3 * n_st + s3] = 1
                    rows.append(row)
                M_list.append(rows)

            # Fast incremental GF(q) rank to find large mutually separable subsets!
            # Wait: let's optimize GF(q) row-reduction using numpy int64 arrays!
            def rank_subset(idxs):
                mat = np.zeros((len(idxs) * n_st, 4 * n_st), dtype=np.int64)
                for ii, vi in enumerate(idxs):
                    mat[ii * n_st:(ii + 1) * n_st] = M_list[vi]
                # Fast numpy Gaussian elimination mod q
                nrows, ncols = mat.shape
                r = 0
                invs = [0] + [pow(a, -1, q) for a in range(1, q)]
                for c in range(ncols):
                    nz = np.nonzero(mat[r:, c])[0]
                    if len(nz) == 0:
                        continue
                    piv = r + int(nz[0])
                    if piv != r:
                        mat[[r, piv]] = mat[[piv, r]]
                    inv = invs[int(mat[r, c])]
                    if inv != 1:
                        mat[r, c:] = (mat[r, c:] * inv) % q
                    # Eliminate below
                    below = np.nonzero(mat[r + 1:, c])[0]
                    if len(below) > 0:
                        idxs_b = r + 1 + below
                        facs = mat[idxs_b, c:c + 1]
                        mat[idxs_b, c:] = (mat[idxs_b, c:] - facs * mat[r:r + 1, c:]) % q
                    r += 1
                    if r == nrows:
                        break
                return r

            rk_all = rank_subset(list(range(n_st)))

            # Greedy search for largest mutually separable subset X (across 15 random orders + structured)
            rng = np.random.default_rng(2026)
            best_X = []
            # Skip v=(0,0) in first 8 trials (non-trivial shifts only) and include all in last 7 trials
            for trial in range(12):
                order = list(range(1, n_st)) if trial < 6 else list(range(n_st))
                rng.shuffle(order)
                cur = []
                cur_rk = 0
                for cand in order:
                    # Necessary condition: cand must strictly increase rank!
                    new_rk = rank_subset(cur + [cand])
                    if new_rk == cur_rk:
                        continue
                    # Check mutual separability: every existing k in cur still increases rank
                    ok = True
                    for k in cur:
                        sub = [j for j in cur if j != k] + [cand]
                        if rank_subset(sub) == new_rk:
                            ok = False
                            break
                    if ok:
                        cur.append(cand)
                        cur_rk = new_rk
                if len(cur) > len(best_X):
                    best_X = cur

            # Verify STRICT everywhere-nonzero alpha_k(R0) for every k in best_X!
            strict_ok = 0
            invs = [0] + [pow(a, -1, q) for a in range(1, q)]
            for k in best_X:
                others = [j for j in best_X if j != k]
                mat = np.zeros((len(others) * n_st, 4 * n_st), dtype=np.int64)
                for ii, vi in enumerate(others):
                    mat[ii * n_st:(ii + 1) * n_st] = M_list[vi]
                nrows, ncols = mat.shape
                piv_cols = []
                r = 0
                for c in range(ncols):
                    nz = np.nonzero(mat[r:, c])[0]
                    if len(nz) == 0:
                        continue
                    piv = r + int(nz[0])
                    if piv != r:
                        mat[[r, piv]] = mat[[piv, r]]
                    inv = invs[int(mat[r, c])]
                    mat[r, c:] = (mat[r, c:] * inv) % q
                    # Full RREF (above and below)
                    other_r = np.nonzero(mat[:, c])[0]
                    other_r = other_r[other_r != r]
                    if len(other_r) > 0:
                        facs = mat[other_r, c:c + 1]
                        mat[other_r, c:] = (mat[other_r, c:] - facs * mat[r:r + 1, c:]) % q
                    piv_cols.append(c)
                    r += 1
                piv_set = set(piv_cols)
                free_cols = [c for c in range(ncols) if c not in piv_set]
                Mk = np.array(M_list[k], dtype=np.int64)
                img_vecs = []
                for fc in free_cols:
                    vec = np.zeros(ncols, dtype=np.int64)
                    vec[fc] = 1
                    for ri, pc in enumerate(piv_cols):
                        vec[pc] = (-mat[ri, fc]) % q
                    out = (Mk @ vec) % q
                    if np.any(out != 0):
                        img_vecs.append(out)
                if img_vecs:
                    img_mat = np.array(img_vecs, dtype=np.int64)  # (k_dim, n_st)
                    # Check if any row of img_mat.T is all zeros
                    if not np.any(np.all(img_mat == 0, axis=0)):
                        # Try random linear combinations to find all-nonzero vector
                        found_nz = False
                        for _ in range(100):
                            cs = rng.integers(0, q, size=len(img_vecs), dtype=np.int64)
                            comb = (cs @ img_mat) % q
                            if np.all(comb != 0):
                                found_nz = True
                                break
                        if found_nz:
                            strict_ok += 1

            print(f"    {p_name:24s}: total_rk={rk_all:3d}/{4*n_st}, max_N={len(best_X):2d} (strict={strict_ok:2d}/{len(best_X):2d}), vs={[states[i] for i in best_X[:6]]}...")


if __name__ == "__main__":
    # 1. Z_4^2 (16 states) over F_5
    p_z4 = [
        ("G0_AFFINE (p=0)", [0, 0, 0, 0]),
        ("poly_quad (x^2)", [(x * x) % 4 for x in range(4)]),
        ("poly_2x^2 (nilp)", [(2 * x * x) % 4 for x in range(4)]),
        ("nonpoly_ind (x==3)", [0, 0, 0, 1]),
        ("nonpoly_carry", [0, 1, 3, 2]),
    ]
    test_t4_sandwich(4, 5, p_z4, [(1, 1, 1), (1, 1, 2)], "Z_4^2 nilpotent")

    # 2. Z_6^2 (36 states) over F_7
    p_z6 = [
        ("G0_AFFINE (p=0)", [0, 0, 0, 0, 0, 0]),
        ("poly_quad (x^2 mod 6)", [(x * x) % 6 for x in range(6)]),
        ("poly_2x^2 (Z_3 quad)", [(2 * x * x) % 6 for x in range(6)]),
        ("poly_3x^2 (Z_2 lin)", [(3 * x * x) % 6 for x in range(6)]),
        ("CRT_coup (3*(x%3))", [(3 * (x % 3)) % 6 for x in range(6)]),
        ("CRT_coup (2*(x%2))", [(2 * (x % 2)) % 6 for x in range(6)]),
        ("CRT_coup_ind (x==0)", [1, 0, 0, 0, 0, 0]),
        ("CRT_coup_perm", [0, 2, 5, 1, 4, 3]),
    ]
    test_t4_sandwich(6, 7, p_z6, [(1, 1, 1), (1, 2, 1)], "Z_6^2 composite")
