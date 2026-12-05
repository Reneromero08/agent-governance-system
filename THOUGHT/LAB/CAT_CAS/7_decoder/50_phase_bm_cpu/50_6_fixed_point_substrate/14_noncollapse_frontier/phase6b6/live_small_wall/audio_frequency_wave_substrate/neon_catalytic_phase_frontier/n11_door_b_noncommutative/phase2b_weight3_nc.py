#!/usr/bin/env python3
"""
Phase 2B: Graded Non-Commutative Weight <= 3 Universal-Register Exact Linear Test.

Tests graded NC weight <= 3 (with weight-1 u, universal weight-2 v from W_nc^{(2)}(b),
and universal weight-3 z from W_nc^{(3)}(b) including ALL cubic y^3 and mixed y*w, w*y shears!)
for:
  - Positive control (COMMUTATIVE): (t=4, k1=1, weight<=3) MUST reach N=7 (Vinciguerra r=4)!
  - Non-commutative t=4, k1=1: N=3 (control), N=4, N=5 (expected NO by our cut-subalgebra theorem!)
  - Non-commutative t=4, k1=2: N=4 (expected NO by our cut-subalgebra theorem!)
  - Non-commutative t=5, k1=1: N=4 (control), N=5 (DECISIVE: can weight<=3 beat t-1 at t=5?!)
  - Non-commutative t=5, k1=1 with Strang-like / symmetric / generic rational paths!
"""
import time
from fractions import Fraction
from nc_core import (
    poly_zero, poly_const, poly_var, poly_add, poly_mul, poly_scale,
    gen_words_by_weight, build_weight2_shift_space,
    nullspace_q, nullspace_mod,
    augmented_solve_q_sparse_cols, augmented_solve_mod_sparse_cols,
)

PRIMES3 = [1000000007, 1000000009, 1000000021]


def build_weight3_shift_space(path_b, Q_basis, y_polys, comm=False, mod=None):
    """
    Given path_b and universal weight-2 Q_basis (d2 registers), compute the exact
    universal weight-3 shift space:
      W^{(3)}(b) = {(G_0, ..., G_{t-1}) : sum_j G_j(y_j, v + Q_j) == 0 identically in K<u, v, X>}.
    Returns (basis_G, Z_basis, meta).
    """
    t = len(path_b)
    k1 = len(path_b[0])
    d2 = len(Q_basis)

    gen_w12 = [(f"y{a}", 1) for a in range(k1)] + [(f"w{r}", 2) for r in range(d2)]
    w3_monos = gen_words_by_weight(gen_w12, 3, comm=comm)
    n_w3 = len(w3_monos)
    n_params = t * n_w3

    # Build step environments for (y_j, v + Q_j)
    envs12 = []
    for j in range(t):
        env = {f"y{a}": y_polys[j][a] for a in range(k1)}
        for r in range(d2):
            env[f"w{r}"] = poly_add(poly_var(f"v{r}", 1, mod=mod), Q_basis[r][j], mod=mod)
        envs12.append(env)

    # Expand every (j, mono) into K<u, v, X>
    word_to_row = {}
    col_expansions = []
    for j in range(t):
        env_j = envs12[j]
        for mono in w3_monos:
            cur = poly_const(1, mod=mod)
            for sym in mono:
                cur = poly_mul(cur, env_j[sym], mod=mod, comm=comm)
            col_expansions.append(cur)
            for w in cur:
                if w not in word_to_row:
                    word_to_row[w] = len(word_to_row)

    n_rows = len(word_to_row)
    if mod is not None:
        A_rows = [[0] * n_params for _ in range(n_rows)]
        for col_i, prod in enumerate(col_expansions):
            for w, val in prod.items():
                A_rows[word_to_row[w]][col_i] = val
        ns = nullspace_mod(A_rows, n_params, mod)
    else:
        A_rows = [[Fraction(0)] * n_params for _ in range(n_rows)]
        for col_i, prod in enumerate(col_expansions):
            for w, val in prod.items():
                A_rows[word_to_row[w]][col_i] = val
        ns = nullspace_q(A_rows, n_params)

    basis_G = []
    Z_basis = []
    for vec in ns:
        G_list = []
        Z_list = []
        running = poly_zero()
        for j in range(t):
            Z_list.append(dict(running))
            Gj = {}
            for m_idx, mono in enumerate(w3_monos):
                val = vec[j * n_w3 + m_idx]
                if val != 0:
                    Gj[mono] = val
                    term = poly_scale(col_expansions[j * n_w3 + m_idx], val, mod=mod)
                    running = poly_add(running, term, mod=mod)
            G_list.append(Gj)
        assert running == {}, f"Weight-3 closure failed! Residual size={len(running)}"
        basis_G.append(G_list)
        Z_basis.append(Z_list)

    meta = {
        "n_w3_monos": n_w3,
        "n_params_w3": n_params,
        "n_eqs_w3": n_rows,
        "dim_W3": len(ns),
    }
    return basis_G, Z_basis, meta


def test_graded_weight3_feasibility(path_b, N, comm=False, mod=None):
    t = len(path_b)
    k1 = len(path_b[0])
    basis_H, Q_basis, y_polys, meta2 = build_weight2_shift_space(path_b, comm=comm, mod=mod)
    basis_G, Z_basis, meta3 = build_weight3_shift_space(path_b, Q_basis, y_polys, comm=comm, mod=mod)

    d2 = len(Q_basis)
    d3 = len(Z_basis)

    gen_weights = (
        [(f"y{a}", 1) for a in range(k1)]
        + [(f"w{r}", 2) for r in range(d2)]
        + [(f"z{s}", 3) for s in range(d3)]
    )
    out_words = gen_words_by_weight(gen_weights, N, comm=comm)

    envs = []
    for k in range(t):
        env = {f"y{a}": y_polys[k][a] for a in range(k1)}
        for r in range(d2):
            env[f"w{r}"] = poly_add(poly_var(f"v{r}", 1, mod=mod), Q_basis[r][k], mod=mod)
        for s in range(d3):
            env[f"z{s}"] = poly_add(poly_var(f"zv{s}", 1, mod=mod), Z_basis[s][k], mod=mod)
        envs.append(env)

    target_word = tuple(["X"] * N)
    word_to_row = {target_word: 0}
    cols_dict_list = []

    for k in range(t):
        env_k = envs[k]
        memo = {(): poly_const(1, mod=mod)}
        for word in out_words:
            if word[:-1] in memo:
                expanded = poly_mul(memo[word[:-1]], env_k[word[-1]], mod=mod, comm=comm)
            else:
                cur = poly_const(1, mod=mod)
                for idx in range(len(word)):
                    pref = word[:idx + 1]
                    if pref in memo:
                        cur = memo[pref]
                    else:
                        cur = poly_mul(cur, env_k[word[idx]], mod=mod, comm=comm)
                        memo[pref] = cur
                expanded = cur
            memo[word] = expanded

            col_d = {}
            for w, val in expanded.items():
                if w not in word_to_row:
                    word_to_row[w] = len(word_to_row)
                col_d[word_to_row[w]] = val
            cols_dict_list.append(col_d)

    if mod is not None:
        feasible, rk_A, rk_Ab, sol = augmented_solve_mod_sparse_cols(cols_dict_list, 0, mod)
    else:
        feasible, rk_A, rk_Ab, sol = augmented_solve_q_sparse_cols(cols_dict_list, 0)

    return {
        "t": t, "k1": k1, "dim_W2": d2, "dim_W3": d3, "N": N, "comm": comm,
        "mod": mod, "n_rows": len(word_to_row), "n_cols": len(cols_dict_list),
        "rank_A": rk_A, "rank_Ab": rk_Ab, "feasible": feasible,
    }


def main():
    print("=" * 84)
    print("PHASE 2B: GRADED WEIGHT <= 3 UNIVERSAL-REGISTER EXACT LINEAR TEST")
    print("=" * 84)

    # 1. Positive control: COMMUTATIVE (t=4, k1=1, weight<=3) MUST reach N=7 (Vinciguerra r=4)!
    print("\n--- Positive Control: COMMUTATIVE t=4, k1=1, weight <= 3 ---")
    for label, pb in [
        ("arith_0123", [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(3)]]),
        ("strang_0101", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)]]),
    ]:
        for N in [5, 7, 8]:
            t0 = time.time()
            r = test_graded_weight3_feasibility(pb, N, comm=True, mod=PRIMES3[0])
            dt = time.time() - t0
            print(f"  [COMM p] t=4 k1=1 N={N} path={label:12s} d2={r['dim_W2']} d3={r['dim_W3']} "
                  f"mat=({r['n_rows']:4d}x{r['n_cols']:4d}) rk={r['rank_A']:4d}/{r['rank_Ab']:4d} "
                  f"-> {'HIT' if r['feasible'] else 'NO'} ({dt:.2f}s)")

    # 2. NON-COMMUTATIVE t=4, k1=1, weight <= 3 (exact Q!)
    print("\n--- NON-COMMUTATIVE t=4, k1=1, weight <= 3 (exact Q) ---")
    for label, pb in [
        ("arith_0123", [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(3)]]),
        ("strang_0101", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)]]),
        ("gen_0137", [[Fraction(0)], [Fraction(1)], [Fraction(3)], [Fraction(7)]]),
        ("rand_Q", [[Fraction(0)], [Fraction(2, 3)], [Fraction(-5, 2)], [Fraction(7, 5)]]),
    ]:
        for N in [3, 4, 5]:
            t0 = time.time()
            r = test_graded_weight3_feasibility(pb, N, comm=False, mod=None)
            dt = time.time() - t0
            print(f"  [NC Q]   t=4 k1=1 N={N} path={label:12s} d2={r['dim_W2']} d3={r['dim_W3']} "
                  f"mat=({r['n_rows']:4d}x{r['n_cols']:4d}) rk={r['rank_A']:4d}/{r['rank_Ab']:4d} "
                  f"-> {'HIT!!!' if r['feasible'] else 'NO'} ({dt:.2f}s)")

    # 3. NON-COMMUTATIVE t=5, k1=1, weight <= 3 (3 primes + exact Q!)
    print("\n--- NON-COMMUTATIVE t=5, k1=1, weight <= 3 (DECISIVE!) ---")
    for label, pb in [
        ("arith_01234", [[Fraction(0)], [Fraction(1)], [Fraction(2)], [Fraction(3)], [Fraction(4)]]),
        ("strang_01012", [[Fraction(0)], [Fraction(1)], [Fraction(0)], [Fraction(1)], [Fraction(2)]]),
        ("gen_013713", [[Fraction(0)], [Fraction(1)], [Fraction(3)], [Fraction(7)], [Fraction(13)]]),
        ("rand_Q", [[Fraction(0)], [Fraction(3, 2)], [Fraction(-1, 3)], [Fraction(5, 4)], [Fraction(-7, 2)]]),
    ]:
        for N in [4, 5, 6]:
            t0 = time.time()
            rks = []
            feas = []
            r0 = None
            for p in PRIMES3:
                rp = test_graded_weight3_feasibility(pb, N, comm=False, mod=p)
                if r0 is None:
                    r0 = rp
                rks.append((rp["rank_A"], rp["rank_Ab"]))
                feas.append(rp["feasible"])
            dt = time.time() - t0
            verdict = "HIT!!!" if any(feas) else "NO"
            print(f"  [NC 3p]  t=5 k1=1 N={N} path={label:12s} d2={r0['dim_W2']} d3={r0['dim_W3']} "
                  f"mat=({r0['n_rows']:4d}x{r0['n_cols']:4d}) rks={rks} -> {verdict} ({dt:.2f}s)")


if __name__ == "__main__":
    main()
