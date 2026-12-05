#!/usr/bin/env python3
"""
Stage N12-B Part 2: Mandatory Controls (Hard Gate) + Decisive Exact On-Variety
Probes for *-Algebra (R^T) and Structured O(poly(m)) Matrix Operators on M_m(K).

Uses exact vectorized NumPy int64 arithmetic mod P = 1000003 (P^2 ~ 1e12 << 2^63,
ZERO overflow!) with batched (B, m, m) tensor evaluation.
Strictly pure ASCII.
"""

import json
import random
import time
import numpy as np

P = 1000003


# ---------------------------------------------------------------------------
# Batched Exact F_p Matrix Primitives (arrays of shape (B, m, m), int64)
# ---------------------------------------------------------------------------

def rand_batch(B, m, rng):
    arr = [[[rng.randrange(1, P) for _ in range(m)] for _ in range(m)] for _ in range(B)]
    return np.array(arr, dtype=np.int64)


def b_mul(A, B_arr):
    return (A @ B_arr) % P


def b_pow(A, n):
    B_sz, m, _ = A.shape
    res = np.broadcast_to(np.eye(m, dtype=np.int64), (B_sz, m, m)).copy()
    base = A % P
    e = n
    while e > 0:
        if e & 1:
            res = (res @ base) % P
        base = (base @ base) % P
        e >>= 1
    return res


def b_T(A):
    return np.swapaxes(A, -1, -2).copy()


def b_diag(A):
    m = A.shape[1]
    out = np.zeros_like(A)
    idx = np.arange(m)
    out[:, idx, idx] = A[:, idx, idx]
    return out


def b_had(A, B_arr):
    return (A * B_arr) % P


def b_conj_S(A, s):
    m = A.shape[1]
    s = s % m
    if s == 0:
        return A.copy()
    return np.roll(np.roll(A, -s, axis=1), -s, axis=2).copy()


def b_lshift_S(A, s):
    m = A.shape[1]
    s = s % m
    if s == 0:
        return A.copy()
    return np.roll(A, -s, axis=1).copy()


def b_rshift_S(A, s):
    m = A.shape[1]
    s = s % m
    if s == 0:
        return A.copy()
    return np.roll(A, s, axis=2).copy()


def _self_test_batched_arith():
    rng = random.Random(42)
    for m in (1, 5, 6):
        A = rand_batch(4, m, rng)
        B = rand_batch(4, m, rng)
        C = b_mul(A, B)
        H = b_had(A, B)
        for b in range(4):
            for i in range(m):
                for j in range(m):
                    s = sum(int(A[b, i, r]) * int(B[b, r, j]) for r in range(m)) % P
                    assert int(C[b, i, j]) == s
                    assert int(H[b, i, j]) == (int(A[b, i, j]) * int(B[b, i, j])) % P


# ---------------------------------------------------------------------------
# Fast Vectorized Exact F_p Linear Algebra
# ---------------------------------------------------------------------------

def fp_rref_and_pivots_np(mat_in):
    """Exact RREF over F_p on 2D int64 array (nrows, ncols). Modifies copy."""
    mat = (mat_in % P).astype(np.int64, copy=True)
    nrows, ncols = mat.shape
    pivots = []
    r = 0
    for c in range(ncols):
        if r >= nrows:
            break
        nz = np.nonzero(mat[r:, c])[0]
        if len(nz) == 0:
            continue
        piv = r + int(nz[0])
        if piv != r:
            mat[[r, piv]] = mat[[piv, r]]
        inv = pow(int(mat[r, c]), P - 2, P)
        mat[r, c:] = (mat[r, c:] * inv) % P
        factors = mat[:, c].copy()
        factors[r] = 0
        nz_rows = np.nonzero(factors)[0]
        if len(nz_rows) > 0:
            mat[nz_rows, c:] = (mat[nz_rows, c:] - np.outer(factors[nz_rows], mat[r, c:])) % P
        pivots.append(c)
        r += 1
    return mat[:r], pivots


def fp_kernel_np(mat_in):
    """Kernel basis (list of 1D int64 arrays of length ncols) for A x = 0 over F_p."""
    rref, pivots = fp_rref_and_pivots_np(mat_in)
    ncols = mat_in.shape[1]
    piv_set = set(pivots)
    free_cols = [c for c in range(ncols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = np.zeros(ncols, dtype=np.int64)
        vec[fc] = 1
        for idx, pc in enumerate(pivots):
            vec[pc] = (-int(rref[idx, fc])) % P
        basis.append(vec)
    return basis


def fp_pivot_cols_np(mat_in):
    """Return pivot column indices of 2D int64 array (L, K) over F_p (forward echelon)."""
    mat = (mat_in % P).astype(np.int64, copy=True)
    L, K = mat.shape
    pivots = []
    r = 0
    for c in range(K):
        if r >= L:
            break
        nz = np.nonzero(mat[r:, c])[0]
        if len(nz) == 0:
            continue
        piv = r + int(nz[0])
        if piv != r:
            mat[[r, piv]] = mat[[piv, r]]
        inv = pow(int(mat[r, c]), P - 2, P)
        mat[r, c:] = (mat[r, c:] * inv) % P
        if r + 1 < L:
            factors = mat[r + 1:, c]
            nz_sub = np.nonzero(factors)[0]
            if len(nz_sub) > 0:
                idx = r + 1 + nz_sub
                mat[idx, c:] = (mat[idx, c:] - np.outer(factors[nz_sub], mat[r, c:])) % P
        pivots.append(c)
        r += 1
    return pivots


def fp_solve_check_np(A_mat, b_vec):
    """
    A_mat: (L, K) int64 array; b_vec: (L,) int64 array.
    Returns (feasible, rank_A, rank_Ab, sol_or_None).
    """
    L, K = A_mat.shape
    aug = np.empty((L, K + 1), dtype=np.int64)
    aug[:, :K] = A_mat % P
    aug[:, K] = b_vec % P

    pivots = []
    r = 0
    for c in range(K + 1):
        if r >= L:
            break
        nz = np.nonzero(aug[r:, c])[0]
        if len(nz) == 0:
            continue
        piv = r + int(nz[0])
        if piv != r:
            aug[[r, piv]] = aug[[piv, r]]
        inv = pow(int(aug[r, c]), P - 2, P)
        aug[r, c:] = (aug[r, c:] * inv) % P
        if r + 1 < L:
            factors = aug[r + 1:, c]
            nz_sub = np.nonzero(factors)[0]
            if len(nz_sub) > 0:
                idx = r + 1 + nz_sub
                aug[idx, c:] = (aug[idx, c:] - np.outer(factors[nz_sub], aug[r, c:])) % P
        pivots.append(c)
        r += 1

    inconsistent = (K in pivots)
    rank_Ab = len(pivots)
    rank_A = rank_Ab - (1 if inconsistent else 0)
    if inconsistent:
        return False, rank_A, rank_Ab, None

    sol = np.zeros(K, dtype=np.int64)
    for row_i in range(rank_A - 1, -1, -1):
        pc = pivots[row_i]
        rhs = int(aug[row_i, K])
        if pc + 1 < K:
            dot = int(np.sum((aug[row_i, pc + 1:K] * sol[pc + 1:K]) % P)) % P
            rhs = (rhs - dot) % P
        sol[pc] = rhs
    return True, rank_A, rank_Ab, sol


# ---------------------------------------------------------------------------
# Batched Expression DAG & Graded Basis Builder
# ---------------------------------------------------------------------------
# Node stored in a flat DAG list `nodes`, referenced by integer id:
#   ("var", name)
#   ("T", id1)
#   ("diag", id1)
#   ("conj", s, id1)
#   ("lshift", s, id1)
#   ("rshift", s, id1)
#   ("mul", id1, id2)
#   ("had", id1, id2)

class ExprDAG:
    def __init__(self):
        self.nodes = []
        self.index = {}

    def add(self, node):
        if node in self.index:
            return self.index[node]
        nid = len(self.nodes)
        self.nodes.append(node)
        self.index[node] = nid
        return nid

    def eval_all(self, env_batch):
        """Evaluate every node in DAG on env_batch {name: (B, m, m)}. Returns list of (B, m, m)."""
        vals = [None] * len(self.nodes)
        for nid, node in enumerate(self.nodes):
            tag = node[0]
            if tag == "var":
                vals[nid] = env_batch[node[1]]
            elif tag == "T":
                vals[nid] = b_T(vals[node[1]])
            elif tag == "diag":
                vals[nid] = b_diag(vals[node[1]])
            elif tag == "conj":
                vals[nid] = b_conj_S(vals[node[2]], node[1])
            elif tag == "lshift":
                vals[nid] = b_lshift_S(vals[node[2]], node[1])
            elif tag == "rshift":
                vals[nid] = b_rshift_S(vals[node[2]], node[1])
            elif tag == "mul":
                vals[nid] = b_mul(vals[node[1]], vals[node[2]])
            elif tag == "had":
                vals[nid] = b_had(vals[node[1]], vals[node[2]])
            else:
                raise ValueError(tag)
        return vals


def build_graded_dag_basis(var_weights, max_deg, ops, m, rng, B_est=24, max_per_deg=2500):
    """
    Build ExprDAG + linearly independent basis node IDs for exact weighted
    degrees d = 1..max_deg in `var_weights`.
    Automatically expands batch size B if needed so B * m^2 > n_cands + 30.
    """
    dag = ExprDAG()
    basis = {d: [] for d in range(1, max_deg + 1)}

    B = max(B_est, 8)
    env = {name: rand_batch(B, m, rng) for name in var_weights}
    vals = []

    def ensure_batch(n_cands):
        nonlocal B, env, vals
        need_B = max(B, (n_cands + 40) // (m * m) + 3)
        if need_B > B:
            extra = need_B - B
            for name in var_weights:
                env[name] = np.concatenate([env[name], rand_batch(extra, m, rng)], axis=0)
            B = need_B
            vals = dag.eval_all(env)

    def add_and_eval(node):
        if node in dag.index:
            return dag.index[node]
        nid = dag.add(node)
        tag = node[0]
        if tag == "var":
            v = env[node[1]]
        elif tag == "T":
            v = b_T(vals[node[1]])
        elif tag == "diag":
            v = b_diag(vals[node[1]])
        elif tag == "conj":
            v = b_conj_S(vals[node[2]], node[1])
        elif tag == "lshift":
            v = b_lshift_S(vals[node[2]], node[1])
        elif tag == "rshift":
            v = b_rshift_S(vals[node[2]], node[1])
        elif tag == "mul":
            v = b_mul(vals[node[1]], vals[node[2]])
        elif tag == "had":
            v = b_had(vals[node[1]], vals[node[2]])
        else:
            raise ValueError(tag)
        vals.append(v)
        return nid

    def dedup_ids(id_list):
        if not id_list:
            return []
        # Deduplicate exact IDs first preserving order
        seen = set()
        uniq = []
        for nid in id_list:
            if nid not in seen:
                seen.add(nid)
                uniq.append(nid)
        ensure_batch(len(uniq))
        L = B * m * m
        mat = np.empty((L, len(uniq)), dtype=np.int64)
        for col, nid in enumerate(uniq):
            mat[:, col] = vals[nid].ravel()
        pivs = fp_pivot_cols_np(mat)
        return [uniq[c] for c in pivs]

    for d in range(1, max_deg + 1):
        cands = []
        for name, wt in var_weights.items():
            if wt == d:
                cands.append(add_and_eval(("var", name)))
        for a in range(1, d):
            b = d - a
            for id1 in basis[a]:
                for id2 in basis[b]:
                    cands.append(add_and_eval(("mul", id1, id2)))
                    if "had" in ops and a <= b:
                        cands.append(add_and_eval(("had", id1, id2)))
        if not cands:
            continue
        cur = dedup_ids(cands)

        # Apply unary closure incrementally (dedup after each operator to avoid blowup!)
        if "T" in ops:
            extra = [add_and_eval(("T", nid)) for nid in cur]
            cur = dedup_ids(cur + extra)
        if "diag" in ops:
            extra = [add_and_eval(("diag", nid)) for nid in cur]
            cur = dedup_ids(cur + extra)
        if "conj" in ops and m > 1:
            extra = []
            for s in range(1, m):
                for nid in cur:
                    extra.append(add_and_eval(("conj", s, nid)))
            cur = dedup_ids(cur + extra)
        if "shift" in ops and m > 1:
            extra = []
            for s in range(1, m):
                for nid in cur:
                    extra.append(add_and_eval(("lshift", s, nid)))
                    extra.append(add_and_eval(("rshift", s, nid)))
            cur = dedup_ids(cur + extra)

        if len(cur) > max_per_deg:
            raise RuntimeError(f"Basis too large at deg={d}: {len(cur)} > {max_per_deg}")
        basis[d] = cur

    return dag, basis


def test_graded_weight2_ops(m, path_b, target_N, ops, path_bT=None,
                            use_weight2=True, seed=2026, max_per_deg=2500):
    t = len(path_b)
    k1 = len(path_b[0])
    if path_bT is None:
        path_bT = [[0] * k1 for _ in range(t)]
    rng = random.Random(seed)

    # Step 1: Build degree-2 basis in u_0..u_{k1-1}
    u_weights = {f"u{a}": 1 for a in range(k1)}
    dag_u, basis_u = build_graded_dag_basis(u_weights, 2, ops, m, rng, max_per_deg=max_per_deg)
    deg2_ids = basis_u[2]
    n_atoms2 = len(deg2_ids)

    # Step 2: Clean weight-2 shift kernel
    basis_H = []
    if use_weight2 and n_atoms2 > 0:
        n_vars_H = t * n_atoms2
        B_k = max(6, (n_vars_H + 40) // (m * m) + 3)
        u0_b = [rand_batch(B_k, m, rng) for _ in range(k1)]
        X_b = rand_batch(B_k, m, rng)
        XT_b = b_T(X_b)
        L_k = B_k * m * m
        mat_H = np.empty((L_k, n_vars_H), dtype=np.int64)
        for k in range(t):
            env_k = {}
            for a in range(k1):
                uk = (u0_b[a] + (path_b[k][a] % P) * X_b) % P
                if path_bT[k][a] != 0:
                    uk = (uk + (path_bT[k][a] % P) * XT_b) % P
                env_k[f"u{a}"] = uk
            vals_k = dag_u.eval_all(env_k)
            for j, nid in enumerate(deg2_ids):
                mat_H[:, k * n_atoms2 + j] = vals_k[nid].ravel()
        basis_H = fp_kernel_np(mat_H)

        # Fresh restoration verification on 5 independent samples
        B_chk = 5
        u0_c = [rand_batch(B_chk, m, rng) for _ in range(k1)]
        X_c = rand_batch(B_chk, m, rng)
        XT_c = b_T(X_c)
        step_atoms = []
        for k in range(t):
            env_k = {}
            for a in range(k1):
                uk = (u0_c[a] + (path_b[k][a] % P) * X_c) % P
                if path_bT[k][a] != 0:
                    uk = (uk + (path_bT[k][a] % P) * XT_c) % P
                env_k[f"u{a}"] = uk
            vals_k = dag_u.eval_all(env_k)
            step_atoms.append([vals_k[nid] for nid in deg2_ids])
        for vec in basis_H:
            acc = np.zeros((B_chk, m, m), dtype=np.int64)
            for k in range(t):
                for j in range(n_atoms2):
                    c = int(vec[k * n_atoms2 + j])
                    if c != 0:
                        acc = (acc + c * step_atoms[k][j]) % P
            assert np.all(acc == 0), "Weight-2 kernel failed fresh check!"

    d_v = len(basis_H)

    # Step 3: Build weighted-degree target_N basis in (u_0..u_{k1-1}, v_0..v_{d_v-1})
    uv_weights = {f"u{a}": 1 for a in range(k1)}
    for r in range(d_v):
        uv_weights[f"v{r}"] = 2
    dag_uv, basis_uv = build_graded_dag_basis(uv_weights, target_N, ops, m, rng, max_per_deg=max_per_deg)
    degN_ids = basis_uv[target_N]
    n_exprN = len(degN_ids)

    # Step 4: Solve linear system on batched random samples
    n_cols = t * n_exprN
    B_s = max(8, (n_cols + 40) // (m * m) + 4)
    L_s = B_s * m * m

    u0_s = [rand_batch(B_s, m, rng) for _ in range(k1)]
    v0_s = [rand_batch(B_s, m, rng) for _ in range(d_v)]
    X_s = rand_batch(B_s, m, rng)
    XT_s = b_T(X_s)
    XN_s = b_pow(X_s, target_N)

    A_mat = np.empty((L_s, n_cols), dtype=np.int64)
    b_vec = XN_s.ravel()

    v_cur = [M.copy() for M in v0_s]
    for k in range(t):
        env_u_k = {}
        for a in range(k1):
            uk = (u0_s[a] + (path_b[k][a] % P) * X_s) % P
            if path_bT[k][a] != 0:
                uk = (uk + (path_bT[k][a] % P) * XT_s) % P
            env_u_k[f"u{a}"] = uk
        env_k = dict(env_u_k)
        for r in range(d_v):
            env_k[f"v{r}"] = v_cur[r]
        vals_uv = dag_uv.eval_all(env_k)
        for e_idx, nid in enumerate(degN_ids):
            A_mat[:, k * n_exprN + e_idx] = vals_uv[nid].ravel()

        if d_v > 0:
            vals_u = dag_u.eval_all(env_u_k)
            for r in range(d_v):
                vec = basis_H[r]
                for j, nid in enumerate(deg2_ids):
                    c = int(vec[k * n_atoms2 + j])
                    if c != 0:
                        v_cur[r] = (v_cur[r] + c * vals_u[nid]) % P

    for r in range(d_v):
        assert np.array_equal(v_cur[r], v0_s[r]), "v_cur did not restore!"

    feasible, rank_A, rank_Ab, sol = fp_solve_check_np(A_mat, b_vec)

    fresh_ok = False
    if feasible:
        B_f = 15
        u0_f = [rand_batch(B_f, m, rng) for _ in range(k1)]
        v0_f = [rand_batch(B_f, m, rng) for _ in range(d_v)]
        X_f = rand_batch(B_f, m, rng)
        XT_f = b_T(X_f)
        XN_f = b_pow(X_f, target_N)
        O_f = np.zeros((B_f, m, m), dtype=np.int64)
        v_cur = [M.copy() for M in v0_f]
        for k in range(t):
            env_u_k = {}
            for a in range(k1):
                uk = (u0_f[a] + (path_b[k][a] % P) * X_f) % P
                if path_bT[k][a] != 0:
                    uk = (uk + (path_bT[k][a] % P) * XT_f) % P
                env_u_k[f"u{a}"] = uk
            env_k = dict(env_u_k)
            for r in range(d_v):
                env_k[f"v{r}"] = v_cur[r]
            vals_uv = dag_uv.eval_all(env_k)
            for e_idx, nid in enumerate(degN_ids):
                c = int(sol[k * n_exprN + e_idx])
                if c != 0:
                    O_f = (O_f + c * vals_uv[nid]) % P
            if d_v > 0:
                vals_u = dag_u.eval_all(env_u_k)
                for r in range(d_v):
                    vec = basis_H[r]
                    for j, nid in enumerate(deg2_ids):
                        c = int(vec[k * n_atoms2 + j])
                        if c != 0:
                            v_cur[r] = (v_cur[r] + c * vals_u[nid]) % P
        fresh_ok = np.array_equal(O_f, XN_f) and all(
            np.array_equal(v_cur[r], v0_f[r]) for r in range(d_v)
        )

    return {
        "m": m,
        "t": t,
        "k1": k1,
        "target_N": target_N,
        "ops": sorted(list(ops)),
        "n_atoms2": n_atoms2,
        "d_v": d_v,
        "n_exprN": n_exprN,
        "n_cols": n_cols,
        "n_samples": B_s,
        "rank_A": rank_A,
        "rank_Ab": rank_Ab,
        "feasible": feasible,
        "fresh_verified": fresh_ok,
    }


def main():
    t0 = time.time()
    _self_test_batched_arith()
    print("=" * 76)
    print("STAGE N12-B PART 2: MANDATORY CONTROLS (HARD GATE)")
    print("=" * 76)

    results = {"controls": {}, "probes": {}}

    # Control 1: Positive control 1 -- X^3 at t=4 (NC finite differences) at m=5, 6
    print("\n[Positive Control 1] X^3 at t=4 (free NC) for m=5, 6")
    for m in (5, 6):
        r = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 3, set(), use_weight2=False)
        assert r["feasible"] and r["fresh_verified"], f"PosCtrl1 FAILED at m={m}: {r}"
        results["controls"][f"pos1_m{m}"] = r
        print(f"  PASS m={m}: X^3 at t=4 FEASIBLE (rk={r['rank_A']}/{r['rank_Ab']}, fresh=True)")

    # Control 2: Positive control 2 -- m=1 (*-algebra collapses to commutative) hits X^5 at t=4
    print("\n[Positive Control 2] m=1 (*-algebra engine) MUST hit X^5 at t=4")
    r_m1 = test_graded_weight2_ops(1, [[0], [1], [2], [3]], 5, {"T"}, use_weight2=True)
    assert r_m1["feasible"] and r_m1["fresh_verified"], f"PosCtrl2 FAILED at m=1: {r_m1}"
    results["controls"]["pos2_m1_star_x5"] = r_m1
    print(f"  PASS m=1: X^5 at t=4 FEASIBLE (d_v={r_m1['d_v']}, rk={r_m1['rank_A']}/{r_m1['rank_Ab']}, fresh=True)")

    # Control 3: Negative control 1 -- t=2 capped at X^1 for m=5, 6 (even with full *-alg+diag+had)
    print("\n[Negative Control 1] t=2 capped at X^1 (X^2 infeasible) for m=5, 6")
    for m in (5, 6):
        r1 = test_graded_weight2_ops(m, [[0], [1]], 1, {"T", "diag", "had"}, use_weight2=True)
        r2 = test_graded_weight2_ops(m, [[0], [1]], 2, {"T", "diag", "had"}, use_weight2=True)
        assert r1["feasible"] and r1["fresh_verified"], f"NegCtrl1 X^1 failed at m={m}"
        assert not r2["feasible"], f"NegCtrl1 X^2 unexpectedly feasible at m={m}!"
        results["controls"][f"neg1_m{m}_x1"] = r1
        results["controls"][f"neg1_m{m}_x2"] = r2
        print(f"  PASS m={m}: t=2 X^1 FEASIBLE, X^2 INFEASIBLE (rk={r2['rank_A']}/{r2['rank_Ab']})")

    # Control 4: Negative control 2 -- R^T-free subset capped at N_max = t-1 (N=4 infeasible at t=4)
    print("\n[Negative Control 2] Free NC (no R^T) capped at X^3 (X^4 infeasible at t=4) for m=5, 6")
    for m in (5, 6):
        r4 = test_graded_weight2_ops(m, [[0], [1], [2], [3]], 4, set(), use_weight2=True)
        assert not r4["feasible"], f"NegCtrl2 unexpectedly feasible at m={m}!"
        results["controls"][f"neg2_m{m}_free_x4"] = r4
        print(f"  PASS m={m}: free NC X^4 at t=4 INFEASIBLE (d_v={r4['d_v']}, rk={r4['rank_A']}/{r4['rank_Ab']})")

    print("\nALL MANDATORY CONTROLS PASSED (HARD GATE CLEARED).")
    print("\n" + "=" * 76)
    print("DECISIVE ON-VARIETY PROBES AT m = 5, 6 (m >= N + 1)")
    print("=" * 76)

    # Probe (i-a): *-algebra {+, *, R^T}, k1=1, t=4, targets X^4, X^5
    print("\n[Probe (i-a)] *-algebra {+, *, R^T} with R_i += lam*X (t=4, m=5, 6)")
    for m in (5, 6):
        for N in (4, 5):
            r = test_graded_weight2_ops(m, [[0], [1], [2], [3]], N, {"T"}, use_weight2=True, max_per_deg=5000)
            results["probes"][f"star_k1_1_m{m}_x{N}"] = r
            print(f"  m={m} k1=1 X^{N}: feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")

    # Probe (i-a2): *-algebra {+, *, R^T}, k1=2 square path, t=4, target X^4
    print("\n[Probe (i-a2)] *-algebra {+, *, R^T}, k1=2 square path (t=4, m=5, 6)")
    for m in (5, 6):
        r = test_graded_weight2_ops(m, [[0, 0], [1, 0], [1, 1], [0, 1]], 4, {"T"}, use_weight2=True, max_per_deg=5000)
        results["probes"][f"star_k1_2_m{m}_x4"] = r
        print(f"  m={m} k1=2 X^4: feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")

    # Probe (i-b): *-algebra {+, *, R^T} WITH R_i += lam*X + mu*X^T
    print("\n[Probe (i-b)] *-algebra {+, *, R^T} WITH R_i += lam*X + mu*X^T (t=4, m=5, 6)")
    for m in (5, 6):
        r = test_graded_weight2_ops(
            m, [[0], [1], [2], [3]], 4, {"T"},
            path_bT=[[0], [2], [5], [1]], use_weight2=True, max_per_deg=5000
        )
        results["probes"][f"star_XT_m{m}_x4"] = r
        print(f"  m={m} k1=1 (X+X^T) X^4: feasible={r['feasible']} (d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")

    # Probe (ii): {+, *, R^T, diag(R), Hadamard (A o B)} at m=5, 6
    print("\n[Probe (ii)] {+, *, R^T, diag(R), Hadamard (A o B)} (t=4, m=5, 6)")
    for label, ops_set in [
        ("diag_only", {"diag"}),
        ("had_only", {"had"}),
        ("T_diag", {"T", "diag"}),
        ("T_had", {"T", "had"}),
        ("T_diag_had", {"T", "diag", "had"}),
    ]:
        for m in (5, 6):
            r = test_graded_weight2_ops(
                m, [[0], [1], [2], [3]], 4, ops_set,
                use_weight2=True, max_per_deg=6000
            )
            results["probes"][f"{label}_m{m}_x4"] = r
            print(f"  m={m} {label:12s} X^4: feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")

    # Probe (iii-a): {+, *, ..., S R S^{-1}} (conjugation only, NO constant S!)
    print("\n[Probe (iii-a)] Cyclic conjugation S R S^{-1} (NO constant S!) at t=4, m=5, 6")
    for label, ops_set in [
        ("conj_only", {"conj"}),
        ("diag_conj", {"diag", "conj"}),
        ("had_conj", {"had", "conj"}),
        ("T_conj", {"T", "conj"}),
    ]:
        for m in (5, 6):
            r = test_graded_weight2_ops(
                m, [[0], [1], [2], [3]], 4, ops_set,
                use_weight2=True, max_per_deg=8000
            )
            results["probes"][f"{label}_m{m}_x4"] = r
            print(f"  m={m} {label:12s} X^4: feasible={r['feasible']} (atoms2={r['n_atoms2']}, d_v={r['d_v']}, exprN={r['n_exprN']}, rk={r['rank_A']}/{r['rank_Ab']})")

    print(f"\nElapsed: {time.time() - t0:.2f}s")
    with open("probe_part2_prelim.json", "w", encoding="ascii") as f:
        json.dump(results, f, indent=2, ensure_ascii=True)


if __name__ == "__main__":
    main()
