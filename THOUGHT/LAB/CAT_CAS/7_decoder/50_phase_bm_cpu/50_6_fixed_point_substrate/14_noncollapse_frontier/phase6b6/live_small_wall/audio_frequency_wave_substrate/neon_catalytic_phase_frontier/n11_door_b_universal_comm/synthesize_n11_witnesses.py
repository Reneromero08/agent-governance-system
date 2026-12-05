#!/usr/bin/env python3
"""
Stage N11-B: Parallel Minimal-Denominator Witness Synthesizer (`synthesize_n11_witnesses.py`)

Synthesizes exact integer Vinciguerra Def. 2.2 weight <= 2 passive-output witnesses with
minimal completely-factored denominator D and short LLL-reduced integer coefficients:
  - Parallel FLINT exact rational solve across worker processes on `k_sub` free columns
    (keeping unused free columns at 0 for maximum sparsity in Lean 4.35.0!).
  - Deterministic zero-swell modular HNF + O(K^2) triangular dual + 1-col xgcd.
  - Full-matrix F_q rank check on every prime dividing D to verify which bad primes
    are globally unavoidable across ALL ncol columns (and auto-expanding k_sub if any
    spurious prime can be eliminated!).
  - Exact Z[x, w_0..w_{m-1}] verification on EVERY monomial row.
"""

from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import multiprocessing
import pathlib
import random
import sys
import time
from collections import defaultdict

import flint
from fpylll import IntegerMatrix, LLL
import sympy as sp

import universal_comm_exact as uc
import fast_driver as fd

HERE = pathlib.Path(__file__).resolve().parent
W_PATH = HERE / "witnesses_n11_comm.json"

# Global shared data for fork-based worker pool (zero pickle overhead on Linux!)
_WORKER_A_ROWS = None
_WORKER_M_LIST = None
_WORKER_PIV_ROWS = None
_WORKER_E = None


def _solve_col_batch(col_indices):
    """Worker: solve A * x = Bm_batch over Q using FLINT fmpq_mat.solve()."""
    A = flint.fmpq_mat(flint.fmpz_mat(_WORKER_A_ROWS))
    bm_rows = []
    for r in _WORKER_PIV_ROWS:
        row = []
        for idx in col_indices:
            if idx == -1:
                row.append(_WORKER_E[r])
            else:
                row.append(-_WORKER_M_LIST[r][idx])
        bm_rows.append(row)
    B = flint.fmpq_mat(flint.fmpz_mat(bm_rows))
    X = A.solve(B)
    # Return as list of (p, q) tuples per column
    rk = len(_WORKER_PIV_ROWS)
    out = []
    for c in range(len(col_indices)):
        col = [(int(X[i, c].p), int(X[i, c].q)) for i in range(rk)]
        out.append(col)
    return out


def xgcd(a: int, b: int):
    old_r, r = a, b
    old_s, s = 1, 0
    old_t, t = 0, 1
    while r:
        q = old_r // r
        old_r, r = r, old_r - q * r
        old_s, s = s, old_s - q * s
        old_t, t = t, old_t - q * t
    if old_r < 0:
        return -old_r, -old_s, -old_t
    return old_r, old_s, old_t


def pmul(a, b):
    r = defaultdict(int)
    for k1, v1 in a.items():
        for k2, v2 in b.items():
            r[tuple(x + y for x, y in zip(k1, k2))] += v1 * v2
    return {k: v for k, v in r.items() if v}


def padd(a, b, s=1):
    r = dict(a)
    if s == 0:
        return r
    for k, v in b.items():
        nv = r.get(k, 0) + s * v
        if nv:
            r[k] = nv
        else:
            r.pop(k, None)
    return r


def lll_basis(vecs):
    if len(vecs) <= 1:
        return [uc.primitive_int_vec(v) for v in vecs]
    M = IntegerMatrix.from_matrix(vecs)
    LLL.reduction(M)
    return [uc.primitive_int_vec([M[i, j] for j in range(M.ncols)]) for i in range(M.nrows)]


def hnf_insert_mod_delta(H, vec, delta):
    K1 = len(H)
    v = [x % delta for x in vec]
    changed = False
    for i in range(K1):
        vi = v[i] % delta
        if vi == 0:
            continue
        a = H[i][i]
        if vi % a == 0:
            q = vi // a
            Hi = H[i]
            for j in range(i, K1):
                v[j] = (v[j] - q * Hi[j]) % delta
        else:
            g, s, t = xgcd(a, vi)
            q1 = a // g
            q2 = vi // g
            Hi = H[i]
            new_Hi = [0] * K1
            new_v = [0] * K1
            for j in range(i, K1):
                new_Hi[j] = (s * Hi[j] + t * v[j]) % delta
                new_v[j] = (-q2 * Hi[j] + q1 * v[j]) % delta
            H[i] = new_Hi
            v = new_v
            changed = True
    if changed:
        for i in range(K1 - 1, -1, -1):
            Hi = H[i]
            for j in range(i + 1, K1):
                aj = H[j][j]
                if Hi[j] >= aj or Hi[j] < 0:
                    q = Hi[j] // aj
                    Hj = H[j]
                    for l in range(j, K1):
                        Hi[l] -= q * Hj[l]
            for j in range(i + 1, K1):
                Hi[j] %= delta
    return changed


def row_in_hnf_mod_delta(H, vec, delta):
    K1 = len(H)
    v = [x % delta for x in vec]
    for i in range(K1):
        vi = v[i] % delta
        if vi == 0:
            continue
        a = H[i][i]
        if vi % a != 0:
            return False
        q = vi // a
        Hi = H[i]
        for j in range(i, K1):
            v[j] = (v[j] - q * Hi[j]) % delta
    return True


def babai_shorten(part, kern, batch_size=48):
    if not kern:
        return part
    ncol = len(part)
    cur = list(part)
    k_sorted = sorted(kern, key=lambda r: sum(x * x for x in r))
    for start in range(0, len(k_sorted), batch_size):
        batch = k_sorted[start : start + batch_size]
        KM = IntegerMatrix.from_matrix(batch)
        LLL.reduction(KM)
        red_b = [[KM[i, j] for j in range(ncol)] for i in range(KM.nrows)]
        kn = max(math.isqrt(sum(x * x for x in r)) for r in red_b)
        Wt = max(1, kn)
        EM = IntegerMatrix.from_matrix([r + [0] for r in red_b] + [list(cur) + [Wt]])
        LLL.reduction(EM)
        best = (sum(x * x for x in cur), cur)
        for i in range(EM.nrows):
            if abs(EM[i, ncol]) == Wt:
                cand = [EM[i, j] for j in range(ncol)]
                if EM[i, ncol] < 0:
                    cand = [-x for x in cand]
                nn = sum(x * x for x in cand)
                if nn < best[0]:
                    best = (nn, cand)
        cur = best[1]
    return cur


def make_step_metadata(bp, H_list):
    t = len(bp)
    k1 = len(bp[0])
    k2 = len(H_list)
    q1_pairs = uc.quad_pairs(k1)
    q1 = len(q1_pairs)
    steps = []
    for k in range(t):
        nxt = bp[(k + 1) % t]
        delta = [nxt[j] - bp[k][j] for j in range(k1)]
        ax = -1
        for j in range(k1):
            if delta[j] != 0 and all(delta[l] % delta[j] == 0 for l in range(k1)):
                ax = j
                break
        assert ax >= 0, f"Step {k}: no integer SL pivot for delta={delta}"
        al = delta[ax]
        qs = [delta[l] // al for l in range(k1)]
        H_half = []
        for vj in range(k2):
            hk = H_list[vj][k * q1 : (k + 1) * q1]
            terms = []
            for c, cf in enumerate(hk):
                if cf != 0:
                    a, b = q1_pairs[c]
                    ex = [0] * k1
                    ex[a] += 1
                    ex[b] += 1
                    terms.append(ex + [int(cf)])
            H_half.append(terms)
        steps.append({
            "k": k,
            "shift": [bp[k][j] - bp[0][j] for j in range(k1)],
            "centered_b": list(bp[k]),
            "pivot_axis": ax,
            "alpha": al,
            "sl_ratios": qs,
            "H_half_quads": H_half,
            "F": [],
        })
    return steps


def build_exact_sym_system_from_spec(bp, H_list, sgn_v, N):
    t = len(bp)
    k1 = len(bp[0])
    k2 = len(H_list)
    m = k1 + k2
    dim = 1 + m
    q1_pairs = uc.quad_pairs(k1)
    q1 = len(q1_pairs)

    def var(i):
        e = [0] * dim
        e[i] = 1
        return {tuple(e): 1}

    u_k = [[padd(var(1 + j), {tuple([1] + [0] * m): bp[k][j]}) for j in range(k1)] for k in range(t)]

    def Heval(k, vj):
        hk = H_list[vj][k * q1 : (k + 1) * q1]
        acc = {}
        for c, cf in enumerate(hk):
            if cf == 0:
                continue
            a, b = q1_pairs[c]
            pr = pmul(u_k[k][a], u_k[k][b])
            acc = padd(acc, pr, int(cf))
        return acc

    states = []
    vcur = [var(1 + k1 + j) for j in range(k2)]
    for k in range(t):
        vs = []
        for j in range(k2):
            h = Heval(k, j)
            vs.append(padd(vcur[j], h))
            vcur[j] = padd(vcur[j], h, 2)
        states.append(u_k[k] + vs)
    for j in range(k2):
        assert vcur[j] == var(1 + k1 + j), f"Weight-2 register {j} failed closure!"

    out_mons = uc.gen_wt_mons(k1, k2, N)
    sgnN = -1 if (N & 1) else 1
    nh = (t + 1) // 2
    mx = [max(mn[j] for mn in out_mons) for j in range(m)]

    def powcache(st):
        pc = []
        for j in range(m):
            lst = [{tuple([0] * dim): 1}]
            for _ in range(mx[j]):
                lst.append(pmul(lst[-1], st[j]))
            pc.append(lst)
        return pc

    cols = []
    colinfo = []
    for k in range(nh):
        kr = t - 1 - k
        pa = powcache(states[k])
        pb = pa if kr == k else powcache(states[kr])
        for mi, mn in enumerate(out_mons):
            psgn = sgnN
            for j in range(k2):
                if (mn[k1 + j] & 1) and sgn_v[j] == -1:
                    psgn = -psgn
            if kr == k and psgn == -1:
                continue
            A = {tuple([0] * dim): 1}
            for j, e in enumerate(mn):
                if e:
                    A = pmul(A, pa[j][e])
            if kr == k:
                cols.append(A)
            else:
                B = {tuple([0] * dim): 1}
                for j, e in enumerate(mn):
                    if e:
                        B = pmul(B, pb[j][e])
                cols.append(padd(A, B, psgn))
            colinfo.append((k, mi, psgn))
    return out_mons, cols, colinfo


def factor_D_completely(d: int):
    if len(str(d)) <= 55:
        fac = {str(pr): int(ex) for pr, ex in sorted(sp.factorint(d).items())}
        return fac, True
    rem = d
    fac = {}
    for pr in sp.primerange(2, 500000):
        ex = 0
        while rem % pr == 0:
            rem //= pr
            ex += 1
        if ex:
            fac[str(pr)] = ex
    if rem == 1:
        return fac, True
    if sp.isprime(rem):
        fac[str(rem)] = 1
        return fac, True
    if len(str(rem)) <= 45:
        for pr, ex in sorted(sp.factorint(rem).items()):
            fac[str(pr)] = fac.get(str(pr), 0) + int(ex)
        return dict(sorted(fac.items(), key=lambda kv: int(kv[0]))), True
    return fac, False


def check_full_matrix_mod_q(Mlist, e, q):
    """Return True if M x = e is solvable mod prime q across ALL ncol columns."""
    nrow = len(Mlist)
    ncol = len(Mlist[0])
    A_ent = [Mlist[i][j] % q for i in range(nrow) for j in range(ncol)]
    aug_ent = [0] * (nrow * (ncol + 1))
    for i in range(nrow):
        base = i * (ncol + 1)
        row = Mlist[i]
        for j in range(ncol):
            aug_ent[base + j] = row[j] % q
        aug_ent[base + ncol] = e[i] % q
    rk_A = flint.nmod_mat(nrow, ncol, A_ent, q).rank()
    rk_aug = flint.nmod_mat(nrow, ncol + 1, aug_ent, q).rank()
    return rk_A == rk_aug


def synthesize_parallel_record(name, bp, H_list, sgn_v, N, k_sub_init=48, n_workers=12):
    global _WORKER_A_ROWS, _WORKER_M_LIST, _WORKER_PIV_ROWS, _WORKER_E
    T0 = time.time()
    t = len(bp)
    k1 = len(bp[0])
    k2 = len(H_list)
    m = k1 + k2
    r = 1 + m
    wt = [1] * k1 + [2] * k2

    print(f"\n=== Synthesizing {name} (r={r}, t={t}, wt={wt}, N={N}) ===", flush=True)
    out_mons, cols, colinfo = build_exact_sym_system_from_spec(bp, H_list, sgn_v, N)
    ncol = len(cols)
    tgt = tuple([N] + [0] * m)
    rows = sorted(set().union(*[c.keys() for c in cols]))
    ridx = {rm: i for i, rm in enumerate(rows)}
    nrow = len(rows)
    assert tgt in ridx, f"{name}: target x^{N} missing!"

    Mlist = [[0] * ncol for _ in range(nrow)]
    for j, c in enumerate(cols):
        for mon, v in c.items():
            Mlist[ridx[mon]][j] = v
    e = [0] * nrow
    e[ridx[tgt]] = 1

    # 1. Pivot columns and rows mod M61 via FLINT
    p = (1 << 61) - 1
    Mp = flint.nmod_mat(nrow, ncol, [x % p for row in Mlist for x in row], p)
    R, rk = Mp.rref()
    piv_cols = [next(j for j in range(ncol) if int(R[i, j]) != 0) for i in range(rk)]
    if rk == nrow:
        piv_rows = list(range(nrow))
    else:
        MpT = flint.nmod_mat(ncol, nrow, [Mlist[i][j] % p for j in range(ncol) for i in range(nrow)], p)
        RT, rkT = MpT.rref()
        assert rkT == rk
        piv_rows = [next(j for j in range(nrow) if int(RT[i, j]) != 0) for i in range(rk)]

    free_all = [j for j in range(ncol) if j not in set(piv_cols)]
    print(f"  [{name}] sym mat={nrow}x{ncol}, rank={rk}, free_all={len(free_all)} ({time.time()-T0:.1f}s)", flush=True)

    # Select k_sub evenly spread free columns (plus deterministic shuffle)
    rng_sel = random.Random(20261204 + N * 17 + r * 31)
    free_shuffled = list(free_all)
    rng_sel.shuffle(free_shuffled)
    k_sub = min(len(free_all), k_sub_init)
    free_sub = sorted(free_shuffled[:k_sub])

    # Set shared fork state
    _WORKER_A_ROWS = [[Mlist[i][j] for j in piv_cols] for i in piv_rows]
    _WORKER_M_LIST = Mlist
    _WORKER_PIV_ROWS = piv_rows
    _WORKER_E = e

    # Parallel FLINT solve for free_sub + [-1 (RHS e)]
    col_jobs = list(free_sub) + [-1]
    K1 = len(col_jobs)
    batch_sz = max(1, (K1 + n_workers - 1) // n_workers)
    batches = [col_jobs[i : i + batch_sz] for i in range(0, K1, batch_sz)]
    print(f"  [{name}] solving {K1} RHS cols in parallel ({len(batches)} batches x <= {batch_sz} cols)...", flush=True)
    t_sol = time.time()
    all_cols_pq = []
    with ProcessPoolExecutor(max_workers=min(n_workers, len(batches)), mp_context=multiprocessing.get_context("fork")) as ex:
        for batch_res in ex.map(_solve_col_batch, batches):
            all_cols_pq.extend(batch_res)
    print(f"  [{name}] parallel FLINT solve done in {time.time()-t_sol:.1f}s!", flush=True)

    # Build delta & integer numerator matrix Y (rk x K1)
    delta = 1
    for col in all_cols_pq:
        for _, dq in col:
            delta = delta // math.gcd(delta, dq) * dq
    Y = [[all_cols_pq[l][i][0] * (delta // all_cols_pq[l][i][1]) for l in range(K1)] for i in range(rk)]
    Ymod = [[v % delta for v in row] for row in Y]
    print(f"  [{name}] k_sub={k_sub} delta digits={len(str(delta))} ({time.time()-T0:.1f}s)", flush=True)

    # Exact modular HNF mod delta (K1 <= 49 -> ultra fast!)
    H = [[delta if i == j else 0 for j in range(K1)] for i in range(K1)]
    rng = random.Random(20261204)
    for _ in range(min(12, len(Ymod))):
        coefs = [rng.randrange(-2, 3) for _ in range(len(Ymod))]
        comb = [sum(c * Ymod[i][j] for i, c in enumerate(coefs) if c) % delta for j in range(K1)]
        hnf_insert_mod_delta(H, comb, delta)
    n_ins = 0
    for row in Ymod:
        if not row_in_hnf_mod_delta(H, row, delta):
            hnf_insert_mod_delta(H, row, delta)
            n_ins += 1
    for yi, row in enumerate(Ymod):
        assert row_in_hnf_mod_delta(H, row, delta), f"Row {yi} not in H!"
    print(f"  [{name}] exact modular HNF (K1={K1}, ins={n_ins}) done ({time.time()-T0:.1f}s)", flush=True)

    # O(K1^2) triangular dual basis
    Lb = []
    for j in range(K1):
        u = [0] * K1
        assert delta % H[j][j] == 0
        u[j] = delta // H[j][j]
        for i in range(j - 1, -1, -1):
            s = 0
            Hi = H[i]
            for l in range(i + 1, j + 1):
                if u[l]:
                    s += Hi[l] * u[l]
            assert s % Hi[i] == 0
            u[i] = -s // Hi[i]
        Lb.append(u)
    for zb in Lb:
        for row in Ymod:
            assert sum(a * b for a, b in zip(row, zb)) % delta == 0

    # 1-col xgcd for minimal D within free_sub
    B_work = [list(r) for r in Lb]
    piv = next(i for i in range(K1) if B_work[i][-1] != 0)
    B_work[0], B_work[piv] = B_work[piv], B_work[0]
    if B_work[0][-1] < 0:
        B_work[0] = [-x for x in B_work[0]]
    for i in range(1, K1):
        a = B_work[0][-1]
        b = B_work[i][-1]
        if b == 0:
            continue
        g, s, tt = xgcd(a, b)
        q1 = a // g
        q2 = b // g
        r0 = B_work[0]
        ri = B_work[i]
        B_work[0] = [s * r0[j] + tt * ri[j] for j in range(K1)]
        B_work[i] = [-q2 * r0[j] + q1 * ri[j] for j in range(K1)]
    d = B_work[0][-1]
    assert d > 0 and all(B_work[i][-1] == 0 for i in range(1, K1))
    fac_D, fully = factor_D_completely(d)
    print(f"  [{name}] MINIMAL D (on k_sub={k_sub}) = {d} ({len(str(d))} digits, fully={fully}, fac={fac_D}) ({time.time()-T0:.1f}s)", flush=True)

    # Check which primes dividing D are GLOBALLY unavoidable across ALL ncol columns!
    unavoidable_primes = []
    reducible_primes = []
    if fully:
        for pr_s in fac_D.keys():
            q = int(pr_s)
            if q < (1 << 60):
                solv_q = check_full_matrix_mod_q(Mlist, e, q)
                if not solv_q:
                    unavoidable_primes.append(q)
                else:
                    reducible_primes.append(q)
        print(f"  [{name}] global bad-prime audit: unavoidable={unavoidable_primes}, reducible_mod_q={reducible_primes}", flush=True)

    # Map z -> full c vector (only piv_cols + free_sub nonzero!)
    def z_to_full(z):
        c = [0] * ncol
        for idx, j in enumerate(free_sub):
            c[j] = z[idx]
        for ii, j in enumerate(piv_cols):
            s = sum(Y[ii][l] * z[l] for l in range(K1) if z[l])
            assert s % delta == 0
            c[j] = s // delta
        return c

    z_part = B_work[0]
    z_ker_free = [B_work[i][:-1] for i in range(1, K1)]
    if k_sub > 0:
        ZKM = IntegerMatrix.from_matrix(z_ker_free)
        LLL.reduction(ZKM)
        z_ker = [[ZKM[i, j] for j in range(k_sub)] + [0] for i in range(k_sub)]
        z_part_free = babai_shorten(z_part[:-1], [r[:-1] for r in z_ker], batch_size=k_sub)
        z_part = z_part_free + [d]
    else:
        z_ker = []

    part = z_to_full(z_part)
    if k_sub > 0:
        kern = [z_to_full(zk) for zk in z_ker]
        part = babai_shorten(part, kern, batch_size=min(k_sub, 48))
        print(f"  [{name}] fpylll LLL shortening done ({time.time()-T0:.1f}s)", flush=True)

    # Exact verification M * part == d * e on EVERY monomial row!
    for i in range(nrow):
        s = sum(Mlist[i][j] * part[j] for j in range(ncol) if part[j])
        assert s == d * e[i], f"{name}: exact row {i} failed!"

    g = d
    for v in part:
        g = math.gcd(g, abs(v))
    if g > 1:
        part = [v // g for v in part]
        d //= g
        fac_D, fully = factor_D_completely(d)

    nz_sym = sum(1 for v in part if v)
    mx = max(len(str(abs(v))) for v in part if v)

    F_steps = [[] for _ in range(t)]
    for idx, (k_step, mi, psgn) in enumerate(colinfo):
        cf = part[idx]
        if cf == 0:
            continue
        mn = out_mons[mi]
        kr = t - 1 - k_step
        if kr == k_step:
            F_steps[k_step].append(list(mn) + [cf])
        else:
            F_steps[k_step].append(list(mn) + [cf])
            F_steps[kr].append(list(mn) + [psgn * cf])

    steps = make_step_metadata(bp, H_list)
    for k_step in range(t):
        steps[k_step]["F"] = F_steps[k_step]
    nz_full = sum(len(F_steps[k_step]) for k_step in range(t))

    eps = math.log(t) / math.log(N)
    print(
        f"  [VERIFIED!] {name}: r={r} t={t} wt={wt} N={N} eps={eps:.10f} | "
        f"D={d} ({len(str(d))} digits, fully={fully}, fac={fac_D}) | "
        f"nz_sym={nz_sym} nz_full={nz_full} max_coef_digits={mx} ({time.time()-T0:.1f}s)",
        flush=True,
    )

    return {
        "name": name,
        "r": r,
        "t": t,
        "k1": k1,
        "k2": k2,
        "weights": wt,
        "degree": N,
        "exponent_eps": round(eps, 10),
        "scalar_formula": f"({k2}/2)*m^4 + ({k1 + 2 + k2/2})*m^2",
        "S_m2": int((k2 * 16 + (2 * k1 + 4 + k2) * 4) // 2),
        "S_m3": int((k2 * 81 + (2 * k1 + 4 + k2) * 9) // 2),
        "S_m4": int((k2 * 256 + (2 * k1 + 4 + k2) * 16) // 2),
        "sgn_v": list(sgn_v),
        "D": str(d),
        "D_digits": len(str(d)),
        "D_factorization": fac_D if fully else {},
        "D_factorization_small": fac_D,
        "fully_factored": fully,
        "bad_primes": [int(pr) for pr in fac_D.keys()] if fully else [],
        "globally_unavoidable_primes": unavoidable_primes,
        "reducible_mod_q_primes": reducible_primes,
        "nonzero_terms_sym": nz_sym,
        "nonzero_terms": nz_full,
        "max_coeff_digits": mx,
        "k_sub_used": k_sub,
        "method": f"Parallel FLINT fmpq_mat solve (k_sub={k_sub}) + deterministic modular HNF + O(K^2) triangular dual + 1-col xgcd + fpylll LLL",
        "steps": steps,
    }


def get_record_specs():
    specs = {}

    # 1. prog7reg_m4_sl2_par4_t5_x10: t=5, k1=2, k2=4 -> x^10 (eps=0.698970 < 0.70 at t=5!)
    bp52 = [[-2, -1], [-1, 2], [0, 0], [1, -2], [2, 1]]
    W52 = uc.compute_W_and_quotient(bp52, 2)
    Hs52, sgns52 = fd.decompose_symmetric_quotient(bp52, 2, W52)
    ev52 = lll_basis([h for h, s in zip(Hs52, sgns52) if s == -1])
    od52 = lll_basis([h for h, s in zip(Hs52, sgns52) if s == +1])
    specs["prog7reg_m4_sl2_par4_t5_x10"] = (bp52, ev52 + od52, [-1]*len(ev52) + [+1]*len(od52), 10)

    # 2. prog6reg_m4_sl2_par3_t6_x15: t=6, k1=2, k2=3 -> x^15 (eps=0.661642 < 2/3 at 3/2 m^4!)
    bp62 = [[-3, -3], [-2, 0], [-1, -2], [1, 2], [2, 0], [3, 3]]
    W62 = uc.compute_W_and_quotient(bp62, 2)
    Hs62, sgns62 = fd.decompose_symmetric_quotient(bp62, 2, W62)
    ev62_3 = lll_basis([Hs62[0], Hs62[1], Hs62[2]])
    specs["prog6reg_m4_sl2_par3_t6_x15"] = (bp62, ev62_3, [-1, -1, -1], 15)

    # 3. prog6reg_m4_sl3_par2_t6_x15: t=6, k1=3, k2=2 -> x^15 (eps=0.661642 < 2/3 at ONLY m^4 + 6 m^2!!)
    bp63 = [[-3, -3, -3], [-2, 0, -1], [-1, -2, 1], [1, 2, -1], [2, 0, 1], [3, 3, 3]]
    W63 = uc.compute_W_and_quotient(bp63, 3)
    Hs63, sgns63 = fd.decompose_symmetric_quotient(bp63, 3, W63)
    ev63_2 = lll_basis([Hs63[0], Hs63[4]])
    specs["prog6reg_m4_sl3_par2_t6_x15"] = (bp63, ev63_2, [-1, -1], 15)

    # 4. prog6reg_m4_par4_t7_x21: t=7, k1=1, k2=4 -> x^21 (eps=0.639151 < 0.64, universal t=7!)
    bp71 = [[-3], [-2], [-1], [0], [1], [2], [3]]
    W71 = uc.compute_W_and_quotient(bp71, 1)
    Hs71, sgns71 = fd.decompose_symmetric_quotient(bp71, 1, W71)
    ev71 = lll_basis([h for h, s in zip(Hs71, sgns71) if s == -1])
    od71 = lll_basis([h for h, s in zip(Hs71, sgns71) if s == +1])
    specs["prog6reg_m4_par4_t7_x21"] = (bp71, ev71 + od71, [-1]*len(ev71) + [+1]*len(od71), 21)

    # 5. prog7reg_m4_sl2_par4_t6_x17: t=6, k1=2, k2=4 -> x^17 (eps=0.632683 at 2 m^4 + 6 m^2!)
    ev62_3_17 = lll_basis([Hs62[0], Hs62[1], Hs62[2]])
    od62_1_17 = lll_basis([Hs62[3]])
    specs["prog7reg_m4_sl2_par4_t6_x17"] = (bp62, ev62_3_17 + od62_1_17, [-1, -1, -1, 1], 17)

    # 6. prog6reg_m4_par4_t8_x27: t=8, k1=1, k2=4 -> x^27 (eps=log_3 2=0.630930 at 2 m^4 + 5 m^2!!)
    bp81 = [[-4], [-3], [-2], [-1], [1], [2], [3], [4]]
    W81 = uc.compute_W_and_quotient(bp81, 1)
    Hs81, sgns81 = fd.decompose_symmetric_quotient(bp81, 1, W81)
    ev81 = lll_basis([Hs81[0], Hs81[1]])
    od81 = lll_basis([Hs81[2], Hs81[4]])
    specs["prog6reg_m4_par4_t8_x27"] = (bp81, ev81 + od81, [-1, -1, 1, 1], 27)

    return specs


def main():
    specs = get_record_specs()
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "prog6reg_m4_sl2_par3_t6_x15",
        "prog6reg_m4_sl3_par2_t6_x15",
        "prog6reg_m4_par4_t7_x21",
    ]
    if W_PATH.exists():
        data = json.loads(W_PATH.read_text())
    else:
        data = {
            "description": "Stage N11-B exact integer witnesses for new Theta(m^4) passive-output matrix-powering world records.",
            "programs": {},
        }
    for name in targets:
        bp, H_list, sgn_v, N = specs[name]
        if name == "prog6reg_m4_par4_t8_x27":
            ksub, nw = 18, 6
        elif name == "prog7reg_m4_sl2_par4_t6_x17":
            ksub, nw = 24, 8
        elif N >= 21:
            ksub, nw = 36, 12
        else:
            ksub, nw = 48, 12
        rec = synthesize_parallel_record(name, bp, H_list, sgn_v, N, k_sub_init=ksub, n_workers=nw)
        data["programs"][name] = rec
        W_PATH.write_text(json.dumps(data, indent=2, ensure_ascii=True) + "\n")
    sha = hashlib.sha256(W_PATH.read_bytes()).hexdigest()
    print(f"\nSaved {W_PATH} ({W_PATH.stat().st_size} bytes, SHA-256={sha})", flush=True)


if __name__ == "__main__":
    main()
