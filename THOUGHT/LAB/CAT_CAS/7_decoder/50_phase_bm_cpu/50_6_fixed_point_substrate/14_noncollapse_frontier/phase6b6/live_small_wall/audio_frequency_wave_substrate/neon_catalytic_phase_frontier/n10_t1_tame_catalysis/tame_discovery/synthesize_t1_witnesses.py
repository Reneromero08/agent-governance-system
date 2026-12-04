#!/usr/bin/env python3
"""
Stage N10 Track T1 -- Exact Q/Z Witness Synthesizer for Non-Triangular & Parallel
Theta(m^4)-Scalar Matrix-Powering World-Record Programs (Strictly inside Vinciguerra Def. 2.2).

Synthesizes and certifies by 100% LITERAL EXACT Z[x, w_1, ..., w_{r-1}] POLYNOMIAL REPLAY:
  1. prog4reg_m4_sl2_t6_x11 : r=4, t=6, wt=(1,1,2) -> x^11, log_11(6) = 0.747222
     - Non-triangular SL_2 2-base + 1 quadratic shear (1/2 m^4 + 9/2 m^2 scalars)
  2. prog5reg_m4_sl3_t6_x13 : r=5, t=6, wt=(1,1,1,2) -> x^13, log_13(6) = 0.698555 < 0.70
     - NEW ALL-TIME (1/2 m^4)-LEADING MATRIX-POWERING WORLD RECORD!
     - Non-triangular SL_3 3-base + 1 quadratic shear (1/2 m^4 + 11/2 m^2 scalars)
     - Beats N8-B's Theta(m^4) record (0.810714) by -0.1122 AND beats Vinciguerra's Theta(m^6) (0.712414)!
  3. prog5reg_m4_par_t6_x13 : r=5, t=6, wt=(1,2,2,2) -> x^13, log_13(6) = 0.698555 < 0.70
     - Purely parallel quadratic shears (3/2 m^4 + 9/2 m^2 scalars), compact 210-rank system!
  4. prog5reg_m4_par_t8_x23 : r=5, t=8, wt=(1,2,2,2) -> x^23, log_23(8) = 0.663194 < 2/3
     - NEW ALL-TIME Theta(m^4) MATRIX-POWERING WORLD RECORD!
     - Beats N8-B's Theta(m^4) (0.810714) by -0.1475 AND N9-B's Theta(m^6) (0.698555) by -0.0354!

Uses fast multi-prime CRT (with exact integer evaluation matrices + exact Z verification)
to synthesize initial full-rank sparse witnesses into `witnesses_t1.json`. Run
`minimize_d_t1.py` immediately afterward to compute the EXACT minimal completely-factored
denominators `D` (via FLINT exact solve + deterministic modular HNF + fpylll LLL/Kannan).
"""
import ctypes
import hashlib
import json
import math
import pathlib
import time
from fractions import Fraction
import numpy as np
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent

_LIB = ctypes.CDLL(str(HERE / "libgf_crt.so"))
_LIB.gf_solve_modp_c.argtypes = [
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int,
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_int),
    ctypes.POINTER(ctypes.c_int64),
]
_LIB.gf_solve_modp_c.restype = ctypes.c_int

def _gen_crt_primes(n=350):
    ps = []
    cur = 1000000007
    while len(ps) < n:
        ps.append(int(cur))
        cur = int(sp.nextprime(cur))
    return ps

CRT_PRIMES = _gen_crt_primes(600)

def rat_recon(a, m):
    a %= m
    if a == 0:
        return Fraction(0, 1)
    r0, r1 = m, a
    t0, t1 = 0, 1
    bound = math.isqrt(m // 2)
    while r1 > bound:
        q = r0 // r1
        r0, r1 = r1, r0 - q * r1
        t0, t1 = t1, t0 - q * t1
    if t1 < 0:
        r1, t1 = -r1, -t1
    if t1 <= bound and math.gcd(abs(r1), t1) == 1:
        return Fraction(r1, t1)
    return None

def qmul_int(a, b):
    res = {}
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            kk = tuple(u1 + u2 for u1, u2 in zip(k1, k2))
            res[kk] = res.get(kk, 0) + v1 * v2
    return {kk: vv for kk, vv in res.items() if vv}

def qadd_int(a, b, s=1):
    res = dict(a)
    if s == 0:
        return res
    for kk, vv in b.items():
        nv = res.get(kk, 0) + s * vv
        if nv:
            res[kk] = nv
        else:
            res.pop(kk, None)
    return res

def qpow_int(a, e, dim):
    res = {(0,) * dim: 1}
    b = a
    while e:
        if e & 1:
            res = qmul_int(res, b)
        b = qmul_int(b, b)
        e >>= 1
    return res

def gen_wt_mons(wt, exact_wt):
    m = len(wt)
    res = []
    def rec(i, cur_w, exps):
        if i == m:
            if cur_w == exact_wt:
                res.append(tuple(exps))
            return
        w = wt[i]
        for e in range((exact_wt - cur_w) // w + 1):
            rec(i + 1, cur_w + w * e, exps + [e])
    rec(0, 0, [])
    return res

def solve_modp_subset(mat_rows_modp, rhs_modp, p, col_subset=None):
    """Blazing-fast OpenMP C RREF mod p via libgf_crt.so!"""
    A_c = np.ascontiguousarray(mat_rows_modp, dtype=np.int64)
    b_c = np.ascontiguousarray(rhs_modp, dtype=np.int64)
    nr, nc = A_c.shape
    pivs_c = np.empty(min(nr, nc), dtype=np.int32)
    sol_c = np.empty(nc, dtype=np.int64)
    rk = _LIB.gf_solve_modp_c(
        A_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        int(nr), int(nc), int(p),
        pivs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        sol_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
    )
    if rk < 0:
        return None, None
    return [int(pivs_c[i]) for i in range(rk)], [int(sol_c[i]) for i in range(nc)]

def solve_sparse_exact_Q_via_eval_crt(eval_fn_modp, C_eff, target_N, p_list=CRT_PRIMES):
    """
    Solve an exact integer polynomial system sum_{c=0}^{C_eff-1} sol[c] * P_c(y, x) = x^{target_N}
    using ONLY fast numerical F_p evaluations!
    1. On prime p0, evaluate at R_fit = C_eff + 30 random points -> find minimal independent pivot columns
       `piv_cols` (so the reduced system is FULL COLUMN RANK with exact unique solution!!).
    2. Use the SAME deterministic integer evaluation points (Y_int, x_int) across primes p_0, p_1, ...
       so the pivot selection & linear system are 100% consistent across all primes!
    3. Multi-prime CRT + exact rational reconstruction -> returns exact Fraction vector `sol_Q`!
    """
    R_fit = C_eff + 32
    R_chk = 16
    R_tot = R_fit + R_chk
    rng = np.random.default_rng(20261204)
    # Use small deterministic integer evaluation points so exact integer evaluation works mod EVERY prime!
    Y_int = rng.integers(1, 500, size=(R_tot, 6), dtype=np.int64)
    x_int = rng.integers(1, 500, size=R_tot, dtype=np.int64)

    # First prime: discover exact pivot columns (making system full-column-rank and sparse!)
    p0 = p_list[0]
    A0, b0 = eval_fn_modp(Y_int, x_int, p0)
    pivs0, sol0 = solve_modp_subset(A0[:R_fit], b0[:R_fit], p0)
    assert pivs0 is not None, "Unsolvable mod p0!"
    # Verify on holdout!
    for ri in range(R_fit, R_tot):
        val = sum(int(A0[ri, c]) * sol0[c] for c in pivs0) % p0
        assert val == int(b0[ri]), "Holdout failed mod p0!"
    # Restrict to ONLY pivot columns (square/overdetermined FULL COLUMN RANK system!)
    # Even better: drop any pivot column whose sol0 entry is 0? No, keep all pivs0 for safety,
    # wait: in fact, any pivot column with sol0[c] != 0 is actually needed; keeping all pivs0 guarantees full rank!
    # Actually, let's keep ONLY pivs0 where sol0[c] != 0 (checking first that it still solves mod p0)!
    nz_pivs = [c for c in pivs0 if sol0[c] != 0]
    A0_sub = A0[:, nz_pivs]
    pivs_check, sol0_sub = solve_modp_subset(A0_sub[:len(nz_pivs) + 16], b0[:len(nz_pivs) + 16], p0)
    if pivs_check is not None and len(pivs_check) == len(nz_pivs):
        use_cols = nz_pivs
        sol_first = sol0_sub
    else:
        use_cols = pivs0
        sol_first = [sol0[c] for c in pivs0]

    nc_sub = len(use_cols)
    R_sub = nc_sub + 16
    print(f"    [CRT] C_eff={C_eff} -> exact full-rank pivot cols={nc_sub}")

    M_prod = p0
    crt_vec = list(sol_first)
    used_primes = [p0]

    for p in p_list[1:]:
        Ap, bp = eval_fn_modp(Y_int[:R_sub + 8], x_int[:R_sub + 8], p)
        Ap_sub = Ap[:, use_cols]
        pv, sp_sol = solve_modp_subset(Ap_sub[:R_sub], bp[:R_sub], p)
        if pv is None or len(pv) != nc_sub:
            continue
        inv_M = pow(M_prod % p, p - 2, p)
        for j in range(nc_sub):
            k = ((sp_sol[j] - crt_vec[j]) % p * inv_M) % p
            crt_vec[j] = crt_vec[j] + k * M_prod
        M_prod *= p
        used_primes.append(p)
        if len(used_primes) % 25 == 0:
            print(f"    [CRT] progress: {len(used_primes)} primes (~{len(str(M_prod))} digits)...", flush=True)

        # Attempt rational reconstruction every 5 primes (with 10^6 safety margin to eliminate false positives!)
        if len(used_primes) >= 4 and (len(used_primes) <= 12 or len(used_primes) % 5 == 0):
            safe_bound = math.isqrt(M_prod // 2) // 1000000
            if safe_bound < 10:
                continue
            # Quick pre-check on 4 spread-out entries: MUST reconstruct well below safe_bound!
            probe_idxs = sorted({0, nc_sub // 3, (2 * nc_sub) // 3, nc_sub - 1})
            pre_ok = True
            for pj in probe_idxs:
                fr = rat_recon(crt_vec[pj], M_prod)
                if fr is None or abs(fr.numerator) > safe_bound or fr.denominator > safe_bound:
                    pre_ok = False
                    break
            if not pre_ok:
                continue
            cand = []
            ok = True
            for j in range(nc_sub):
                fr = rat_recon(crt_vec[j], M_prod)
                if fr is None:
                    ok = False
                    break
                cand.append(fr)
            if ok:
                # Blazing-fast verification mod fresh prime p_ver (ZERO giant LCM!)
                p_ver = 2147483647
                if any(fr.denominator % p_ver == 0 for fr in cand):
                    p_ver = 2147483629
                Av, bv = eval_fn_modp(Y_int[:R_sub + 8], x_int[:R_sub + 8], p_ver)
                c_mod = [((fr.numerator % p_ver) * pow(fr.denominator % p_ver, p_ver - 2, p_ver)) % p_ver
                         for fr in cand]
                ver_ok = True
                for ri in range(R_sub, R_sub + 8):
                    lhs = sum(int(Av[ri, use_cols[j]]) * c_mod[j] for j in range(nc_sub)) % p_ver
                    if lhs != int(bv[ri]):
                        ver_ok = False
                        break
                if ver_ok:
                    full_Q = [Fraction(0)] * C_eff
                    for j, ci in enumerate(use_cols):
                        full_Q[ci] = cand[j]
                    return full_Q, len(used_primes)
    raise RuntimeError("CRT needed more primes!")


def synthesize_m4_program(name, r, t, wt, target_N, shifts_list, h_quads, sgn_v_list):
    """
    Synthesize and LITERALLY REPLAY over Z[x, w_1, ..., w_{r-1}] a weight-<=2 program:
      - n_w1 weight-1 registers (u_0 .. u_{n_w1-1}) visiting exact integer shifts `shifts_list[k]`
        (shifted so s_0 = (0,...,0), using exact SL_{n_w1}(Z) transvections + 1 input access per step!)
      - (m - n_w1) weight-2 registers v_j updated by exact integer half-shears:
          v_j <- v_j + H_{k,j}(u)
          O   <- O   + F_k(u, v)
          v_j <- v_j + H_{k,j}(u)
        where sum_{k=0}^{t-1} 2 * H_{k,j}(u + s_k x) == 0 identically over Z[u, x]!
    """
    t0 = time.time()
    m = r - 1
    n_w1 = sum(1 for w in wt if w == 1)
    n_v = m - n_w1
    dim = r  # (x, w_0, ..., w_{m-1})
    q_mons = gen_wt_mons([1] * n_w1, 2)
    n_q = len(q_mons)
    out_mons = gen_wt_mons(wt, target_N)
    n_out = len(out_mons)
    n_half = (t + 1) // 2
    C_eff = n_half * n_out
    sgn_N = -1 if (target_N & 1) else 1

    # Shift shifts_list so initial shift s_0 is (0, ..., 0)!
    # Wait: symmetric gauge uses centered shifts s_k (with s_{t-1-k} = -s_k)!
    # Notice: replacing u_j by (u_j + s_0[j]*x) shifts ALL states uniformly, so the ACTUAL program
    # starts at shift (0,...,0) and visits (s_k - s_0)!
    # Wait: shifting by s_0 preserves EXACT cleanliness AND EXACT same output sum x^N
    # (since it's just substituting u_j -> u_j - s_0[j]*x in the polynomial identity in Z[x, u, v]!).
    s0 = shifts_list[0]
    rel_shifts = [[shifts_list[k][j] - s0[j] for j in range(n_w1)] for k in range(t)]

    # Verify every step delta (rel_shifts[(k+1)%t] - rel_shifts[k]) is an EXACT INTEGER SL_{n_w1}(Z) 1-access step!
    step_deltas = []
    for k in range(t):
        nxt = rel_shifts[(k + 1) % t]
        cur = rel_shifts[k]
        dvec = [nxt[j] - cur[j] for j in range(n_w1)]
        # Find pivot axis ax with dvec[ax] != 0 and dvec[ax] divides all dvec[j]!
        piv_ax = None
        for ax in range(n_w1):
            if dvec[ax] != 0 and all(dvec[j] % dvec[ax] == 0 for j in range(n_w1)):
                piv_ax = ax
                break
        assert piv_ax is not None, f"{name}: step {k} delta {dvec} has no integer pivot axis!"
        alpha = dvec[piv_ax]
        qs = [dvec[j] // alpha for j in range(n_w1)]
        step_deltas.append({"pivot_axis": piv_ax, "alpha": alpha, "sl_ratios": qs, "delta": dvec})

    # Verify EXACT integer restoration of all weight-2 registers over Z[x, u]!
    X_d = {(1,) + (0,) * (dim - 1): 1}
    W_init = [{tuple(1 if j == i + 1 else 0 for j in range(dim)): 1} for i in range(m)]

    # Build evaluation callback mod p (using centered shifts_list for exact symmetry pairing,
    # which produces the EXACT SAME polynomial identity when translated to rel_shifts!)
    def eval_fn_modp(Y_int, x_int, p):
        R_n = Y_int.shape[0]
        Y0 = Y_int[:, :m] % p
        xv = x_int % p
        # Compute centered symmetric-gauge states s_k
        states = []
        v_cur = [Y0[:, n_w1 + vj].copy() for vj in range(n_v)]
        for k in range(t):
            u_k = [(Y0[:, j] + (shifts_list[k][j] % p) * xv) % p for j in range(n_w1)]
            v_sym = []
            for vj in range(n_v):
                dh = np.zeros(R_n, dtype=np.int64)
                for mi, qm in enumerate(q_mons):
                    cf = h_quads[vj][k][mi] % p
                    if cf == 0:
                        continue
                    term = np.full(R_n, cf, dtype=np.int64)
                    for l, e in enumerate(qm):
                        for _ in range(e):
                            term = (term * u_k[l]) % p
                    dh = (dh + term) % p
                v_sym.append((v_cur[vj] + dh) % p)
                v_cur[vj] = (v_cur[vj] + 2 * dh) % p
            states.append(u_k + v_sym)
        for vj in range(n_v):
            assert np.array_equal(v_cur[vj], Y0[:, n_w1 + vj]), f"{name}: v_{vj} did not restore mod {p}!"

        # Build symmetry-paired matrix A (R_n x C_eff)
        max_e = [max(mn[j] for mn in out_mons) for j in range(m)]
        A_full = np.empty((R_n, t * n_out), dtype=np.int64)
        for k in range(t):
            pows = []
            for j in range(m):
                pw = [np.ones(R_n, dtype=np.int64)]
                for _ in range(max_e[j]):
                    pw.append((pw[-1] * states[k][j]) % p)
                pows.append(pw)
            for mi, mn in enumerate(out_mons):
                col = np.ones(R_n, dtype=np.int64)
                for j, e in enumerate(mn):
                    if e > 0:
                        col = (col * pows[j][e]) % p
                A_full[:, k * n_out + mi] = col

        A_sym = np.empty((R_n, C_eff), dtype=np.int64)
        for k in range(n_half):
            kr = t - 1 - k
            for mi, mn in enumerate(out_mons):
                psgn = sgn_N
                for vj in range(n_v):
                    if (mn[n_w1 + vj] & 1) and sgn_v_list[vj] == -1:
                        psgn = -psgn
                v1 = A_full[:, k * n_out + mi]
                if kr == k:
                    A_sym[:, k * n_out + mi] = v1 if psgn == 1 else 0
                else:
                    v2 = A_full[:, kr * n_out + mi]
                    A_sym[:, k * n_out + mi] = (v1 + v2) % p if psgn == 1 else (v1 - v2) % p
        b = np.array([pow(int(xi), target_N, p) for xi in xv], dtype=np.int64)
        return A_sym, b

    sol_sym_Q, n_primes = solve_sparse_exact_Q_via_eval_crt(eval_fn_modp, C_eff, target_N)

    # Clear denominators -> minimal primitive integer output coefficients!
    D = 1
    for fr in sol_sym_Q:
        if fr != 0:
            D = D // math.gcd(D, fr.denominator) * fr.denominator
    c_sym_int = [int(fr * D) for fr in sol_sym_Q]
    g = 0
    for v in c_sym_int:
        g = math.gcd(g, abs(v))
    c_sym_int = [v // g for v in c_sym_int]
    D //= g

    # Expand symmetric solution to full per-step output polynomials F_k (k = 0..t-1)
    F_steps = [[] for _ in range(t)]
    for k in range(n_half):
        kr = t - 1 - k
        for mi, mn in enumerate(out_mons):
            cf = c_sym_int[k * n_out + mi]
            if cf == 0:
                continue
            psgn = sgn_N
            for vj in range(n_v):
                if (mn[n_w1 + vj] & 1) and sgn_v_list[vj] == -1:
                    psgn = -psgn
            if kr == k:
                if psgn == 1:
                    F_steps[k].append(list(mn) + [cf])
            else:
                F_steps[k].append(list(mn) + [cf])
                F_steps[kr].append(list(mn) + [psgn * cf])

    # =========================================================================
    # LITERAL EXACT Z[x, w_0, ..., w_{m-1}] SYMBOLIC REPLAY OF THE PROGRAM!!
    # =========================================================================
    st = [dict(p) for p in W_init]
    O_r = {}
    for k in range(t):
        # 1. First half-shear on each weight-2 register v_j <- v_j + H_{k,j}(u)
        for vj in range(n_v):
            for mi, qm in enumerate(q_mons):
                cf = h_quads[vj][k][mi]
                if cf == 0:
                    continue
                prod = {(0,) * dim: 1}
                for l, e in enumerate(qm):
                    if e > 0:
                        prod = qmul_int(prod, qpow_int(st[l], e, dim))
                st[n_w1 + vj] = qadd_int(st[n_w1 + vj], prod, cf)
        # 2. Passive output update O <- O + F_k(u, v)
        # Precompute powers for speed!
        max_ek = [max((term[j] for term in F_steps[k]), default=0) for j in range(m)]
        pows_st = [[qpow_int(st[j], e, dim) for e in range(max_ek[j] + 1)] for j in range(m)]
        for term in F_steps[k]:
            exps, cf = term[:-1], term[-1]
            prod = {(0,) * dim: 1}
            for j, e in enumerate(exps):
                if e > 0:
                    prod = qmul_int(prod, pows_st[j][e])
            O_r = qadd_int(O_r, prod, cf)
        # 3. Second half-shear on each weight-2 register v_j <- v_j + H_{k,j}(u)
        for vj in range(n_v):
            for mi, qm in enumerate(q_mons):
                cf = h_quads[vj][k][mi]
                if cf == 0:
                    continue
                prod = {(0,) * dim: 1}
                for l, e in enumerate(qm):
                    if e > 0:
                        prod = qmul_int(prod, qpow_int(st[l], e, dim))
                st[n_w1 + vj] = qadd_int(st[n_w1 + vj], prod, cf)
        # 4. EXACT SL_{n_w1}(Z) conjugated SINGLE input access!
        sd = step_deltas[k]
        ax = sd["pivot_axis"]
        al = sd["alpha"]
        qs = sd["sl_ratios"]
        for j in range(n_w1):
            if j != ax and qs[j] != 0:
                st[j] = qadd_int(st[j], st[ax], -qs[j])
        st[ax] = qadd_int(st[ax], X_d, al)
        for j in range(n_w1):
            if j != ax and qs[j] != 0:
                st[j] = qadd_int(st[j], st[ax], qs[j])

    for i in range(m):
        assert st[i] == W_init[i], f"{name}: register {i} did NOT restore in Z[x, w]!"
    target_mon = (target_N,) + (0,) * (dim - 1)
    assert O_r == {target_mon: D}, f"{name}: Z-replay output mismatch! len(O_r)={len(O_r)}"

    nz = sum(len(F_steps[k]) for k in range(t))
    eps = math.log(t) / math.log(target_N)
    # Factor D (trial divide small primes + factorint if < 60 digits)
    if len(str(D)) <= 55:
        fac_D = {str(pr): int(ex) for pr, ex in sorted(sp.factorint(D).items())}
        bad_p = sorted(int(pr) for pr in fac_D.keys())
        fully_fac = True
    else:
        fac_D = {}
        rem = D
        for pr in sp.primerange(2, 100000):
            ex = 0
            while rem % pr == 0:
                rem //= pr; ex += 1
            if ex:
                fac_D[str(pr)] = ex
        fully_fac = (rem == 1)
        if rem > 1 and sp.isprime(rem):
            fac_D[str(rem)] = 1; fully_fac = True
        bad_p = sorted(int(pr) for pr in fac_D.keys())

    dt = time.time() - t0
    print(f"  [SYNTHESIZED EXACT Z!] {name}: r={r} t={t} wt={wt} N={target_N} eps={eps:.10f} "
          f"nz={nz} D_digits={len(str(D))} crt_primes={n_primes} bad_p_small={bad_p[:10]} ({dt:.2f}s)")

    steps_json = []
    for k in range(t):
        h_polys = []
        for vj in range(n_v):
            terms = [list(q_mons[mi]) + [int(h_quads[vj][k][mi])]
                     for mi in range(n_q) if h_quads[vj][k][mi] != 0]
            h_polys.append(terms)
        steps_json.append({
            "k": k,
            "shift": rel_shifts[k],
            "pivot_axis": step_deltas[k]["pivot_axis"],
            "alpha": step_deltas[k]["alpha"],
            "sl_ratios": step_deltas[k]["sl_ratios"],
            "H_half_quads": h_polys,
            "F": F_steps[k],
        })

    return {
        "name": name,
        "r": r,
        "t": t,
        "weights": list(wt),
        "degree": target_N,
        "exponent": round(eps, 10),
        "matrix_lift_scalars_formula": f"{n_v}/2 * m^4 + ({n_w1} + 2 + {n_v}/2) * m^2",
        "matrix_lift_leading_m4_coeff": f"{n_v}/2",
        "D": str(D),
        "D_digits": len(str(D)),
        "D_factorization_small": fac_D,
        "fully_factored": fully_fac,
        "nonzero_terms": nz,
        "crt_primes_used": n_primes,
        "q_monomials": [list(qm) for qm in q_mons],
        "steps": steps_json,
    }


def find_exact_int_quad_nullspace(shifts_list, sgn_v_list):
    """Find SMALL exact integer half-shear vectors H_{k,j} in Z such that:
       1. sum_{k=0}^{t-1} H_{k,j}(u + s_k x) == 0 identically over Z[u, x]
       2. H_{t-1-k, j} = (-sgn_v_list[j]) * H_{k, j} (exact symmetry parity!)
       3. Distinct weight-2 registers get linearly independent vectors from the integer nullspace!
    """
    t = len(shifts_list)
    n_w1 = len(shifts_list[0])
    q_mons = gen_wt_mons([1] * n_w1, 2)
    n_q = len(q_mons)
    # Build exact integer constraint matrix for all degree-2 monomials in (u_0..u_{n_w1-1}, x)
    # Variables: u_0..u_{n_w1-1}, x (n_w1 + 1 vars)
    ux_mons = gen_wt_mons([1] * (n_w1 + 1), 2)
    mon_idx = {m: i for i, m in enumerate(ux_mons)}
    rows = [[0] * (t * n_q) for _ in range(len(ux_mons))]
    for k in range(t):
        sk = shifts_list[k]
        for mi, qm in enumerate(q_mons):
            # Expand prod_l (u_l + sk[l]*x)^{qm[l]} (sum qm == 2!)
            vars_in = []
            for l, e in enumerate(qm):
                vars_in.extend([l] * e)
            a, b = vars_in[0], vars_in[1]
            # (u_a + sk[a] x)(u_b + sk[b] x) = u_a u_b + sk[b] u_a x + sk[a] u_b x + sk[a] sk[b] x^2
            col = k * n_q + mi
            m_ab = [0] * (n_w1 + 1); m_ab[a] += 1; m_ab[b] += 1
            rows[mon_idx[tuple(m_ab)]][col] += 1
            m_ax = [0] * (n_w1 + 1); m_ax[a] += 1; m_ax[n_w1] += 1
            rows[mon_idx[tuple(m_ax)]][col] += sk[b]
            m_bx = [0] * (n_w1 + 1); m_bx[b] += 1; m_bx[n_w1] += 1
            rows[mon_idx[tuple(m_bx)]][col] += sk[a]
            m_xx = [0] * (n_w1 + 1); m_xx[n_w1] += 2
            rows[mon_idx[tuple(m_xx)]][col] += sk[a] * sk[b]

    M_sp = sp.Matrix(rows)
    null_vecs = M_sp.nullspace()
    # Split nullspace into exact symmetric (sgn_a = +1 -> sgn_v = -1) and antisymmetric (sgn_a = -1 -> sgn_v = +1)
    by_sgn_v = {+1: [], -1: []}
    for nv in null_vecs:
        # Clear denominators
        lcm_d = 1
        for x in nv:
            lcm_d = math.lcm(lcm_d, int(x.q))
        vi = [int(x * lcm_d) for x in nv]
        for sv in (+1, -1):
            sa = -sv
            proj = [0] * (t * n_q)
            for k in range(t):
                for mi in range(n_q):
                    proj[k * n_q + mi] = vi[k * n_q + mi] + sa * vi[(t - 1 - k) * n_q + mi]
            g = 0
            for v in proj: g = math.gcd(g, abs(v))
            if g > 0:
                proj = [v // g for v in proj]
                by_sgn_v[sv].append(proj)

    # Deduplicate / extract linearly independent basis for each sgn_v, then pick small-norm combos!
    used_cnt = {+1: 0, -1: 0}
    h_quads = []
    for vj, sv in enumerate(sgn_v_list):
        cands = by_sgn_v[sv]
        # Build matrix of cands and extract RREF independent rows
        mat = sp.Matrix(cands)
        rref_m, _ = mat.T.rref()  # column space -> wait: use mat.rref() rows!
        # Better: independent rows of mat:
        _, piv_rows = mat.T.rref()
        basis = [cands[i] for i in piv_rows]
        idx = used_cnt[sv]
        used_cnt[sv] += 1
        assert idx < len(basis), f"Not enough independent nullspace vectors for sgn_v={sv}"
        # Take a tiny-integer combination mixing basis vectors (keeps D super compact!)
        small_w = [1, -1, 1, 2, -1, 1, -2, 1, -1, 1, 2, -1, 1, -1, 1]
        vec = [0] * (t * n_q)
        for bi, bv in enumerate(basis):
            w = small_w[(bi + 2 * vj) % len(small_w)]
            for ci in range(t * n_q):
                vec[ci] += w * bv[ci]
        g = 0
        for v in vec: g = math.gcd(g, abs(v))
        vec = [v // g for v in vec]
        h_k = [[vec[k * n_q + mi] for mi in range(n_q)] for k in range(t)]
        h_quads.append(h_k)
    return h_quads


def main():
    progs = {}

    # 1. prog4reg_m4_sl2_t6_x11 : r=4, t=6, wt=(1,1,2) -> x^11 (log_11 6 = 0.747222, 1/2 m^4 + 9/2 m^2 scalars!)
    print("\n=== 1. Synthesizing prog4reg_m4_sl2_t6_x11 (r=4, t=6, wt=(1,1,2) -> x^11) ===", flush=True)
    s_r4 = [[-3, -3], [-2, 0], [-1, -2], [1, 2], [2, 0], [3, 3]]
    h_r4 = find_exact_int_quad_nullspace(s_r4, [+1])
    progs["prog4reg_m4_sl2_t6_x11"] = synthesize_m4_program(
        "prog4reg_m4_sl2_t6_x11", 4, 6, [1, 1, 2], 11, s_r4, h_r4, [+1]
    )

    # 2. prog5reg_m4_par_t6_x13 : r=5, t=6, wt=(1,2,2,2) -> x^13 (log_13 6 = 0.698555 < 0.70, 3/2 m^4 + 9/2 m^2!)
    print("\n=== 2. Synthesizing prog5reg_m4_par_t6_x13 (r=5, t=6, wt=(1,2,2,2) -> x^13) ===", flush=True)
    s_r5_p6 = [[-3], [-2], [-1], [1], [2], [3]]
    h_r5_p6 = [
        [[1], [-1], [-1], [1], [1], [-1]],
        [[3], [-8], [5], [5], [-8], [3]],
        [[0], [1], [-2], [2], [-1], [0]],
    ]
    progs["prog5reg_m4_par_t6_x13"] = synthesize_m4_program(
        "prog5reg_m4_par_t6_x13", 5, 6, [1, 2, 2, 2], 13, s_r5_p6, h_r5_p6, [+1, -1, +1]
    )

    # 3. prog5reg_m4_sl3_t6_x13 : r=5, t=6, wt=(1,1,1,2) -> x^13 (log_13 6 = 0.698555 < 0.70, 1/2 m^4 + 11/2 m^2!!)
    print("\n=== 3. Synthesizing prog5reg_m4_sl3_t6_x13 (r=5, t=6, wt=(1,1,1,2) -> x^13) ===", flush=True)
    s_r5_sl3 = [[-3, -3, -3], [-2, 0, -1], [-1, -2, 1], [1, 2, -1], [2, 0, 1], [3, 3, 3]]
    h_r5_sl3 = find_exact_int_quad_nullspace(s_r5_sl3, [-1])
    progs["prog5reg_m4_sl3_t6_x13"] = synthesize_m4_program(
        "prog5reg_m4_sl3_t6_x13", 5, 6, [1, 1, 1, 2], 13, s_r5_sl3, h_r5_sl3, [-1]
    )

    # 4. prog5reg_m4_par_t8_x23 : r=5, t=8, wt=(1,2,2,2) -> x^23 (log_23 8 = 0.663194 < 2/3, 3/2 m^4 + 9/2 m^2!!)
    print("\n=== 4. Synthesizing prog5reg_m4_par_t8_x23 (r=5, t=8, wt=(1,2,2,2) -> x^23) ===", flush=True)
    s_r5_p8 = [[-4], [-3], [-2], [-1], [1], [2], [3], [4]]
    h_r5_p8 = [
        [[1], [-1], [-1], [1], [-1], [1], [1], [-1]],
        [[1], [-3], [3], [-1], [-1], [3], [-3], [1]],
        [[0], [1], [-1], [-1], [1], [1], [-1], [0]],
    ]
    progs["prog5reg_m4_par_t8_x23"] = synthesize_m4_program(
        "prog5reg_m4_par_t8_x23", 5, 8, [1, 2, 2, 2], 23, s_r5_p8, h_r5_p8, [+1, -1, +1]
    )

    out_path = HERE / "witnesses_t1.json"
    out_obj = {
        "stage": "N10-T1",
        "description": "Exact Z/Q witnesses for Stage N10 Track T1 Theta(m^4) non-triangular & parallel matrix-powering world records (strictly inside Vinciguerra Def. 2.2)",
        "programs": progs,
    }
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nWrote {out_path} ({out_path.stat().st_size} bytes, SHA-256={sha})")

if __name__ == "__main__":
    main()
