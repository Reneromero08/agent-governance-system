#!/usr/bin/env python3
"""
Exact Free Non-Commutative Algebra & Graded Universal-Register Linear Engine.

Strictly pure ASCII. Supports:
  - Exact free associative algebra K<vars> over Q (Fraction) and F_p (int mod p).
  - Exact abelianization map ab: K<vars> -> K[vars].
  - Exact dynamic computation of shift space W_nc(b) (and W_comm(b)) for weight <= 2
    and weight <= 3 graded passive register programs.
  - Exact augmented-rank feasibility check: rank([A | e]) == rank(A) over Q and F_p,
    plus exact solution extraction when feasible.
"""
from fractions import Fraction
from collections import defaultdict


# ---------------------------------------------------------------------------
# 1. Exact Non-Commutative Polynomials over Q or F_p
# ---------------------------------------------------------------------------
# A polynomial is a dict mapping word (tuple of symbol names/ids) -> coeff.
# Commutative mode sorts each word tuple (canonical abelianization).

def to_mod(x, mod):
    if isinstance(x, Fraction):
        return (x.numerator * pow(x.denominator % mod, mod - 2, mod)) % mod
    return int(x) % mod


def poly_zero():
    return {}


def poly_const(c, mod=None):
    if mod is not None:
        c = to_mod(c, mod)
        return {(): c} if c else {}
    c = Fraction(c)
    return {(): c} if c != 0 else {}


def poly_var(v, c=1, mod=None):
    if mod is not None:
        c = to_mod(c, mod)
        return {(v,): c} if c else {}
    c = Fraction(c)
    return {(v,): c} if c != 0 else {}


def poly_add(p, q, mod=None):
    out = dict(p)
    if mod is not None:
        for w, c in q.items():
            nv = (out.get(w, 0) + c) % mod
            if nv:
                out[w] = nv
            elif w in out:
                del out[w]
    else:
        for w, c in q.items():
            nv = out.get(w, Fraction(0)) + c
            if nv != 0:
                out[w] = nv
            elif w in out:
                del out[w]
    return out


def poly_scale(p, s, mod=None):
    if mod is not None:
        s = s % mod
        if s == 0:
            return {}
        return {w: (c * s) % mod for w, c in p.items() if (c * s) % mod != 0}
    s = Fraction(s)
    if s == 0:
        return {}
    return {w: c * s for w, c in p.items() if c * s != 0}


def poly_sub(p, q, mod=None):
    return poly_add(p, poly_scale(q, -1, mod=mod), mod=mod)


def poly_mul(p, q, mod=None, comm=False):
    if not p or not q:
        return {}
    out = defaultdict(int if mod is not None else Fraction)
    if mod is not None:
        for w1, c1 in p.items():
            for w2, c2 in q.items():
                w = tuple(sorted(w1 + w2)) if comm else (w1 + w2)
                out[w] = (out[w] + c1 * c2) % mod
        return {w: c for w, c in out.items() if c != 0}
    else:
        for w1, c1 in p.items():
            for w2, c2 in q.items():
                w = tuple(sorted(w1 + w2)) if comm else (w1 + w2)
                out[w] = out[w] + c1 * c2
        return {w: c for w, c in out.items() if c != 0}


def poly_pow(p, e, mod=None, comm=False):
    res = poly_const(1, mod=mod)
    base = p
    while e > 0:
        if e & 1:
            res = poly_mul(res, base, mod=mod, comm=comm)
        e >>= 1
        if e:
            base = poly_mul(base, base, mod=mod, comm=comm)
    return res


def poly_abelianize(p, mod=None):
    out = defaultdict(int if mod is not None else Fraction)
    if mod is not None:
        for w, c in p.items():
            sw = tuple(sorted(w))
            out[sw] = (out[sw] + c) % mod
        return {w: c for w, c in out.items() if c != 0}
    else:
        for w, c in p.items():
            sw = tuple(sorted(w))
            out[sw] = out[sw] + c
        return {w: c for w, c in out.items() if c != 0}


def poly_eval_word(word, env, mod=None, comm=False):
    res = poly_const(1, mod=mod)
    for sym in word:
        res = poly_mul(res, env[sym], mod=mod, comm=comm)
    return res


def poly_compose(p, env, mod=None, comm=False):
    res = {}
    for w, c in p.items():
        term = poly_eval_word(w, env, mod=mod, comm=comm)
        res = poly_add(res, poly_scale(term, c, mod=mod), mod=mod)
    return res


# ---------------------------------------------------------------------------
# 2. Exact Linear Algebra over Q and F_p (Nullspace, RREF, Augmented Rank)
# ---------------------------------------------------------------------------

def rref_q(rows, n_cols):
    """Exact RREF over Q. Returns (rref_rows, pivot_cols)."""
    M = [[Fraction(x) for x in r] for r in rows]
    m = len(M)
    pivots = []
    r = 0
    for c in range(n_cols):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if M[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            M[r], M[piv] = M[piv], M[r]
        pv = M[r][c]
        if pv != 1:
            inv = Fraction(1) / pv
            M[r] = [x * inv for x in M[r]]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                row_r = M[r]
                row_i = M[i]
                for j in range(c, n_cols):
                    if row_r[j] != 0:
                        row_i[j] -= f * row_r[j]
        pivots.append(c)
        r += 1
    return M[:r], pivots


def nullspace_q(rows, n_cols):
    """Exact basis of right nullspace {x : A x = 0} over Q."""
    R, pivots = rref_q(rows, n_cols)
    piv_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = [Fraction(0)] * n_cols
        vec[fc] = Fraction(1)
        for ri, pc in enumerate(pivots):
            if R[ri][fc] != 0:
                vec[pc] = -R[ri][fc]
        basis.append(vec)
    return basis


def augmented_solve_q(A_rows, b_vec, n_cols):
    """
    Exact feasibility check rank([A | b]) == rank(A) over Q.
    Returns (feasible, rank_A, rank_Ab, sol_or_None).
    """
    m = len(A_rows)
    aug = [list(A_rows[i]) + [Fraction(b_vec[i])] for i in range(m)]
    R, pivots = rref_q(aug, n_cols + 1)
    if pivots and pivots[-1] == n_cols:
        return False, len(pivots) - 1, len(pivots), None
    sol = [Fraction(0)] * n_cols
    for ri, pc in enumerate(pivots):
        sol[pc] = R[ri][n_cols]
    return True, len(pivots), len(pivots), sol


def rref_mod(rows, n_cols, p):
    """Exact RREF over F_p. Returns (rref_rows, pivot_cols)."""
    M = [[x % p for x in r] for r in rows]
    m = len(M)
    pivots = []
    r = 0
    for c in range(n_cols):
        if r >= m:
            break
        piv = None
        for i in range(r, m):
            if M[i][c] != 0:
                piv = i
                break
        if piv is None:
            continue
        if piv != r:
            M[r], M[piv] = M[piv], M[r]
        inv = pow(M[r][c], p - 2, p)
        if inv != 1:
            M[r] = [(x * inv) % p for x in M[r]]
        row_r = M[r]
        # Sparse inner loop on nonzero cols of row_r
        nz = [j for j in range(c, n_cols) if row_r[j] != 0]
        for i in range(m):
            if i != r and M[i][c] != 0:
                f = M[i][c]
                row_i = M[i]
                for j in nz:
                    row_i[j] = (row_i[j] - f * row_r[j]) % p
        pivots.append(c)
        r += 1
    return M[:r], pivots


def nullspace_mod(rows, n_cols, p):
    """Exact basis of right nullspace {x : A x = 0} over F_p."""
    R, pivots = rref_mod(rows, n_cols, p)
    piv_set = set(pivots)
    free_cols = [c for c in range(n_cols) if c not in piv_set]
    basis = []
    for fc in free_cols:
        vec = [0] * n_cols
        vec[fc] = 1
        for ri, pc in enumerate(pivots):
            if R[ri][fc] != 0:
                vec[pc] = (p - R[ri][fc]) % p
        basis.append(vec)
    return basis


def augmented_solve_mod_sparse_cols(cols_dict_list, target_row_idx, p):
    """
    Fast exact feasibility check rank([A | e_target]) == rank(A) over F_p
    using incremental sparse column-wise or row-wise Gaussian elimination.
    cols_dict_list: list of dicts {row_idx: val_mod_p} for columns of A.
    Returns (feasible, rank_A, rank_Ab, sol_or_None).

    Actually uses row-basis elimination on the TRANSPOSE? Wait:
    We want to check if e_target is in ColSpan(A)!
    Wait: e_target in ColSpan(A) iff we reduce column vectors (as sparse dicts over rows)
    by pivot row!
    If we maintain a basis of ColSpan(A) keyed by pivot row index:
      basis[piv_row] = (normalized_col_dict, combination_of_original_cols)
    Then adding each column of A is O(nnz) and checking e_target is O(nnz)!
    AND it directly returns an EXACT linear combination sol such that A @ sol = e_target!
    """
    # basis_vec[piv] = dict {row: val} with basis_vec[piv][piv] == 1
    # basis_comb[piv] = dict {col_idx: coeff} so that A * comb == vec
    basis_vec = {}
    basis_comb = {}

    for col_idx, col in enumerate(cols_dict_list):
        v = {r: val % p for r, val in col.items() if val % p != 0}
        comb = {col_idx: 1}
        while v:
            piv = min(v.keys())
            if piv in basis_vec:
                f = v[piv]
                bv = basis_vec[piv]
                for r, val in bv.items():
                    nv = (v.get(r, 0) - f * val) % p
                    if nv:
                        v[r] = nv
                    elif r in v:
                        del v[r]
                bc = basis_comb[piv]
                for ci, val in bc.items():
                    nv = (comb.get(ci, 0) - f * val) % p
                    if nv:
                        comb[ci] = nv
                    elif ci in comb:
                        del comb[ci]
            else:
                inv = pow(v[piv], p - 2, p)
                if inv != 1:
                    v = {r: (val * inv) % p for r, val in v.items()}
                    comb = {ci: (val * inv) % p for ci, val in comb.items()}
                basis_vec[piv] = v
                basis_comb[piv] = comb
                break

    rank_A = len(basis_vec)

    # Now reduce e_target against basis_vec!
    v = {target_row_idx: 1}
    sol_comb = {}
    while v:
        piv = min(v.keys())
        if piv in basis_vec:
            f = v[piv]
            bv = basis_vec[piv]
            for r, val in bv.items():
                nv = (v.get(r, 0) - f * val) % p
                if nv:
                    v[r] = nv
                elif r in v:
                    del v[r]
            bc = basis_comb[piv]
            for ci, val in bc.items():
                nv = (sol_comb.get(ci, 0) + f * val) % p
                if nv:
                    sol_comb[ci] = nv
                elif ci in sol_comb:
                    del sol_comb[ci]
        else:
            return False, rank_A, rank_A + 1, None

    # Verify solution A * sol_comb == e_target!
    check = defaultdict(int)
    for ci, coef in sol_comb.items():
        for r, val in cols_dict_list[ci].items():
            check[r] = (check[r] + coef * val) % p
    check = {r: val for r, val in check.items() if val != 0}
    assert check == {target_row_idx: 1}, f"Internal verification failed: {check}"
    return True, rank_A, rank_A, sol_comb


def augmented_solve_q_sparse_cols(cols_dict_list, target_row_idx):
    """
    Exact feasibility check e_target in ColSpan(A) over Q via sparse column elimination.
    Returns (feasible, rank_A, rank_Ab, sol_comb_or_None).
    """
    basis_vec = {}
    basis_comb = {}

    for col_idx, col in enumerate(cols_dict_list):
        v = {r: Fraction(val) for r, val in col.items() if val != 0}
        comb = {col_idx: Fraction(1)}
        while v:
            piv = min(v.keys())
            if piv in basis_vec:
                f = v[piv]
                bv = basis_vec[piv]
                for r, val in bv.items():
                    nv = v.get(r, Fraction(0)) - f * val
                    if nv != 0:
                        v[r] = nv
                    elif r in v:
                        del v[r]
                bc = basis_comb[piv]
                for ci, val in bc.items():
                    nv = comb.get(ci, Fraction(0)) - f * val
                    if nv != 0:
                        comb[ci] = nv
                    elif ci in comb:
                        del comb[ci]
            else:
                inv = Fraction(1) / v[piv]
                if inv != 1:
                    v = {r: val * inv for r, val in v.items()}
                    comb = {ci: val * inv for ci, val in comb.items()}
                basis_vec[piv] = v
                basis_comb[piv] = comb
                break

    rank_A = len(basis_vec)

    v = {target_row_idx: Fraction(1)}
    sol_comb = {}
    while v:
        piv = min(v.keys())
        if piv in basis_vec:
            f = v[piv]
            bv = basis_vec[piv]
            for r, val in bv.items():
                nv = v.get(r, Fraction(0)) - f * val
                if nv != 0:
                    v[r] = nv
                elif r in v:
                    del v[r]
            bc = basis_comb[piv]
            for ci, val in bc.items():
                nv = sol_comb.get(ci, Fraction(0)) + f * val
                if nv != 0:
                    sol_comb[ci] = nv
                elif ci in sol_comb:
                    del sol_comb[ci]
        else:
            return False, rank_A, rank_A + 1, None

    check = defaultdict(Fraction)
    for ci, coef in sol_comb.items():
        for r, val in cols_dict_list[ci].items():
            check[r] += coef * val
    check = {r: val for r, val in check.items() if val != 0}
    assert check == {target_row_idx: Fraction(1)}, f"Q verification failed: {check}"
    return True, rank_A, rank_A, sol_comb


# ---------------------------------------------------------------------------
# 3. Graded Weight <= 2 Shift Space W(b) & Output Linear System
# ---------------------------------------------------------------------------

def gen_words_by_weight(gen_weights, total_weight, comm=False):
    """
    Generate all words of exact total_weight using generators with given weights.
    gen_weights: list of (sym, wt).
    If comm=True, returns sorted tuples (multisets of symbols).
    If comm=False, returns ALL ordered tuples (non-commutative words).
    """
    if comm:
        out = []
        def rec_comm(idx, rem, cur):
            if rem == 0:
                out.append(tuple(cur))
                return
            if idx >= len(gen_weights):
                return
            sym, wt = gen_weights[idx]
            # Option 1: skip idx
            rec_comm(idx + 1, rem, cur)
            # Option 2: use idx (can reuse idx)
            if wt <= rem:
                cur.append(sym)
                rec_comm(idx, rem - wt, cur)
                cur.pop()
        rec_comm(0, total_weight, [])
        return [tuple(sorted(w)) for w in out]
    else:
        out = []
        def rec_nc(rem, cur):
            if rem == 0:
                out.append(tuple(cur))
                return
            for sym, wt in gen_weights:
                if wt <= rem:
                    cur.append(sym)
                    rec_nc(rem - wt, cur)
                    cur.pop()
        rec_nc(total_weight, [])
        return out


def build_weight2_shift_space(path_b, comm=False, mod=None):
    """
    Given path_b = [b_0, b_1, ..., b_{t-1}], where each b_k is a tuple/list of length k1,
    compute the exact basis of W(b) = {(H_0, ..., H_{t-1}) : sum_j H_j(u + b_j X) == 0}.

    Returns:
      basis_H: list of basis elements; each is a list of length t of dicts
               mapping (a, b) [or sorted (a, b) in comm] -> coeff
      Q_basis: list of d elements; each is a list of length t of polynomials
               Q_{r, k} = sum_{j < k} H_{r, j}(u + b_j X) in K<u_0..u_{k1-1}, X>
      meta: dict with dims (n_params, n_eqs, dim_W, dim_sym, dim_skew)
    """
    t = len(path_b)
    k1 = len(path_b[0])
    # Basis of homogeneous degree-2 polynomials in k1 vars
    if comm:
        quad_monos = [(a, b) for a in range(k1) for b in range(a, k1)]
    else:
        quad_monos = [(a, b) for a in range(k1) for b in range(k1)]
    n_quad = len(quad_monos)
    n_params = t * n_quad

    # Construct y_j polynomials: u_a + b_{j, a} * X
    u_syms = [f"u{a}" for a in range(k1)]
    y_polys = []
    for j in range(t):
        yj = []
        for a in range(k1):
            p = poly_var(u_syms[a], 1, mod=mod)
            bja = path_b[j][a]
            bja_val = to_mod(bja, mod) if mod is not None else Fraction(bja)
            if bja_val != 0:
                p = poly_add(p, poly_var("X", bja_val, mod=mod), mod=mod)
            yj.append(p)
        y_polys.append(yj)

    # Expand each basis element (j, mono_idx) -> y_{j,a} * y_{j,b}
    # Collect all resulting weight-2 words in {u_0..u_{k1-1}, X}
    word_to_row = {}
    col_expansions = []
    for j in range(t):
        for m_idx, (a, b) in enumerate(quad_monos):
            prod = poly_mul(y_polys[j][a], y_polys[j][b], mod=mod, comm=comm)
            col_expansions.append(prod)
            for w in prod:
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

    # Reconstruct H_j and prefix sums Q_k = sum_{j < k} H_j(y_j), verifying sum == 0
    basis_H = []
    Q_basis = []
    for vec in ns:
        H_list = []
        Q_list = []
        running = poly_zero()
        for j in range(t):
            Q_list.append(dict(running))
            Hj = {}
            for m_idx, pair in enumerate(quad_monos):
                val = vec[j * n_quad + m_idx]
                if val != 0:
                    Hj[pair] = val
                    term = poly_scale(col_expansions[j * n_quad + m_idx], val, mod=mod)
                    running = poly_add(running, term, mod=mod)
            H_list.append(Hj)
        # Strict closure check!
        assert running == {}, f"Shift closure failed! Residual: {running}"
        basis_H.append(H_list)
        Q_basis.append(Q_list)

    meta = {
        "t": t,
        "k1": k1,
        "comm": comm,
        "n_quad": n_quad,
        "n_params": n_params,
        "n_eqs": n_rows,
        "dim_W": len(ns),
    }
    return basis_H, Q_basis, y_polys, meta


def test_graded_weight2_feasibility(path_b, N, comm=False, mod=None, use_k2=None,
                                    filter_nontrivial_Q=False):
    """
    Exact linear feasibility test for weight <= 2 graded passive programs at path_b, degree N.
    If use_k2 == 0, tests weight-1 only (no weight-2 registers).
    Otherwise uses all d = dim W(b) universal weight-2 registers (or first use_k2 if int given).

    Returns dict with exact augmented-rank verdict, dims, rank_A, rank_Ab, and solution if feasible.
    """
    t = len(path_b)
    k1 = len(path_b[0])

    if use_k2 == 0:
        basis_H = []
        Q_basis = []
        u_syms = [f"u{a}" for a in range(k1)]
        y_polys = []
        for j in range(t):
            yj = []
            for a in range(k1):
                p = poly_var(u_syms[a], 1, mod=mod)
                bja = path_b[j][a]
                if (bja % mod if mod is not None else Fraction(bja)) != 0:
                    p = poly_add(p, poly_var("X", bja, mod=mod), mod=mod)
                yj.append(p)
            y_polys.append(yj)
        meta = {"t": t, "k1": k1, "comm": comm, "dim_W": 0}
    else:
        basis_H, Q_basis, y_polys, meta = build_weight2_shift_space(path_b, comm=comm, mod=mod)
        if use_k2 is not None:
            basis_H = basis_H[:use_k2]
            Q_basis = Q_basis[:use_k2]

    # Optional: filter out registers whose Q_k has zero X-dependence for all k?
    # Wait: even better, check if a register's Q_k is purely X-free (doesn't hurt to keep it,
    # unless filter_nontrivial_Q is requested to shrink matrix size; wait - keeping ALL of W(b)
    # is safest unless proven redundant!). Let's keep ALL by default.
    if filter_nontrivial_Q:
        kept_H = []
        kept_Q = []
        for H_item, Q_item in zip(basis_H, Q_basis):
            has_X = any(any("X" in w for w in qk) for qk in Q_item)
            if has_X:
                kept_H.append(H_item)
                kept_Q.append(Q_item)
        basis_H, Q_basis = kept_H, kept_Q

    d = len(Q_basis)

    # Generators for F_k: y_0..y_{k1-1} (wt 1), w_0..w_{d-1} (wt 2)
    gen_weights = [(f"y{a}", 1) for a in range(k1)] + [(f"w{r}", 2) for r in range(d)]
    out_words = gen_words_by_weight(gen_weights, N, comm=comm)

    # Build environments at each step k = 0..t-1:
    # env[k][y_a] = y_polys[k][a], env[k][w_r] = v_r + Q_basis[r][k]
    envs = []
    for k in range(t):
        env = {}
        for a in range(k1):
            env[f"y{a}"] = y_polys[k][a]
        for r in range(d):
            env[f"w{r}"] = poly_add(poly_var(f"v{r}", 1, mod=mod), Q_basis[r][k], mod=mod)
        envs.append(env)

    # Target monomial: X^N
    target_word = tuple(["X"] * N)
    word_to_row = {target_word: 0}

    cols_dict_list = []
    col_labels = []  # (k, word)

    for k in range(t):
        env_k = envs[k]
        # Memoize prefix products of words for speed!
        memo = {(): poly_const(1, mod=mod)}
        for word in out_words:
            # Compute poly_eval_word using memoized prefix
            if word[:-1] in memo:
                expanded = poly_mul(memo[word[:-1]], env_k[word[-1]], mod=mod, comm=comm)
            else:
                # Build prefixes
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
            col_labels.append((k, word))

    if mod is not None:
        feasible, rk_A, rk_Ab, sol = augmented_solve_mod_sparse_cols(cols_dict_list, 0, mod)
    else:
        feasible, rk_A, rk_Ab, sol = augmented_solve_q_sparse_cols(cols_dict_list, 0)

    res = {
        "t": t,
        "k1": k1,
        "k2_used": d,
        "dim_W": meta["dim_W"],
        "N": N,
        "comm": comm,
        "mod": mod,
        "n_out_words_per_step": len(out_words),
        "n_cols": len(cols_dict_list),
        "n_rows": len(word_to_row),
        "rank_A": rk_A,
        "rank_Ab": rk_Ab,
        "feasible": feasible,
        "sol_nnz": len(sol) if sol is not None else 0,
    }
    if feasible:
        # Store compact solution keyed by (k, word) -> coeff
        res["sol_terms"] = [(col_labels[ci][0], col_labels[ci][1], val) for ci, val in sol.items()]
        res["basis_H"] = basis_H
        res["Q_basis"] = Q_basis
    return res
