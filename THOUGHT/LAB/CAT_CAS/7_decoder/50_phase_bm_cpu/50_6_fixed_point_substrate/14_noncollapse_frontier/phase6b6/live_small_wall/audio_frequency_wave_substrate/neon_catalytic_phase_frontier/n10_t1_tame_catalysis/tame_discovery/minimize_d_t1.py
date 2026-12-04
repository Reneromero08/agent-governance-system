#!/usr/bin/env python3
"""
Stage N10 Track T1 -- Exact Zero-Swell Modular-HNF + LLL Minimal-Denominator Solver (`minimize_d_t1.py`)

Given `witnesses_t1.json`, computes the EXACT minimal positive denominator `D` and
LLL-shortened integer output coefficients `F_k` for ALL FOUR graded-triangular
low-weight matrix-powering programs:
  1. prog4reg_m4_sl2_t6_x11  (r=4, t=6, wt=(1,1,2),   N=11)
  2. prog5reg_m4_par_t6_x13  (r=5, t=6, wt=(1,2,2,2), N=13)
  3. prog5reg_m4_sl3_t6_x13  (r=5, t=6, wt=(1,1,1,2), N=13)
  4. prog5reg_m4_par_t8_x23  (r=5, t=8, wt=(1,2,2,2), N=23)

Uses exact FLINT rational solve + zero-swell modular HNF (O(K^2) per row mod delta,
deterministically verified against EVERY row of Y) + triangular back-substitution
for the exact dual lattice + 1-column xgcd for minimal D + fpylll LLL/Babai shortening,
then maps back to per-step `F` and verifies 100% LITERAL Z[x, w_0..w_{m-1}] replay!
"""
import hashlib
import json
import math
import pathlib
import random
import sys
import time
from collections import defaultdict
import flint
from fpylll import IntegerMatrix, LLL
import sympy as sp

HERE = pathlib.Path(__file__).resolve().parent
W_PATH = HERE / "witnesses_t1.json"

CENTERED = {
    "prog4reg_m4_sl2_t6_x11": ([[-3, -3], [-2, 0], [-1, -2], [1, 2], [2, 0], [3, 3]], [+1]),
    "prog5reg_m4_par_t6_x13": ([[-3], [-2], [-1], [1], [2], [3]], [+1, -1, +1]),
    "prog5reg_m4_sl3_t6_x13": ([[-3, -3, -3], [-2, 0, -1], [-1, -2, 1], [1, 2, -1], [2, 0, 1], [3, 3, 3]], [-1]),
    "prog5reg_m4_par_t8_x23": ([[-4], [-3], [-2], [-1], [1], [2], [3], [4]], [+1, -1, +1]),
}


def xgcd(a: int, b: int):
    """Return (g, s, t) with g >= 0 and s*a + t*b == g."""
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


def gen_wt_mons(wt, exact):
    res = []
    def rec(i, cw, ex):
        if i == len(wt):
            if cw == exact:
                res.append(tuple(ex))
            return
        for e in range((exact - cw) // wt[i] + 1):
            rec(i + 1, cw + wt[i] * e, ex + [e])
    rec(0, 0, [])
    return res


def build_exact_sym_system(w, name):
    wt = w["weights"]
    m = len(wt)
    n1 = wt.count(1)
    nv = m - n1
    t = w["t"]
    N = w["degree"]
    cen, sgnv = CENTERED[name]
    for k in range(t):
        assert w["steps"][k]["shift"] == [cen[k][j] - cen[0][j] for j in range(n1)]
    dim = 1 + m

    def var(i):
        e = [0] * dim
        e[i] = 1
        return {tuple(e): 1}

    u_k = [[padd(var(1 + j), {tuple([1] + [0] * m): cen[k][j]}) for j in range(n1)] for k in range(t)]

    def Heval(k, vj):
        acc = {}
        for term in w["steps"][k]["H_half_quads"][vj]:
            ex, cf = term[:-1], int(term[-1])
            pr = {tuple([0] * dim): cf}
            for l, e in enumerate(ex):
                for _ in range(e):
                    pr = pmul(pr, u_k[k][l])
            acc = padd(acc, pr)
        return acc

    states = []
    vcur = [var(1 + n1 + j) for j in range(nv)]
    for k in range(t):
        vs = []
        for j in range(nv):
            h = Heval(k, j)
            vs.append(padd(vcur[j], h))
            vcur[j] = padd(vcur[j], h, 2)
        states.append(u_k[k] + vs)
    for j in range(nv):
        assert vcur[j] == var(1 + n1 + j)

    out_mons = gen_wt_mons(wt, N)
    sgnN = -1 if N & 1 else 1
    nh = t // 2
    assert t % 2 == 0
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
        pa, pb = powcache(states[k]), powcache(states[kr])
        for mi, mn in enumerate(out_mons):
            psgn = sgnN
            for j in range(nv):
                if (mn[n1 + j] & 1) and sgnv[j] == -1:
                    psgn = -psgn
            A = {tuple([0] * dim): 1}
            B = {tuple([0] * dim): 1}
            for j, e in enumerate(mn):
                if e:
                    A = pmul(A, pa[j][e])
                    B = pmul(B, pb[j][e])
            cols.append(padd(A, B, psgn))
            colinfo.append((k, mi, psgn))
    return out_mons, cols, colinfo, sgnv


def hnf_insert_mod_delta(H, vec, delta):
    """Insert row `vec` into upper-triangular HNF `H` representing lattice containing `delta * Z^K1`."""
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
        # Canonicalize off-diagonals bottom-up so 0 <= H[i][j] < H[j][j] <= delta!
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


def solve_minimal_D(w, name):
    T0 = time.time()
    out_mons, cols, colinfo, sgnv = build_exact_sym_system(w, name)
    ncol = len(cols)
    N = w["degree"]
    m = len(w["weights"])
    tgt = tuple([N] + [0] * m)
    rows = sorted(set().union(*[c.keys() for c in cols]))
    ridx = {r: i for i, r in enumerate(rows)}
    nrow = len(rows)
    Mlist = [[0] * ncol for _ in range(nrow)]
    for j, c in enumerate(cols):
        for mon, v in c.items():
            Mlist[ridx[mon]][j] = v
    e = [0] * nrow
    e[ridx[tgt]] = 1

    # 1. Pivot columns and rows mod 2^61 - 1 via FLINT
    p = (1 << 61) - 1
    Mp = flint.nmod_mat(nrow, ncol, [x % p for row in Mlist for x in row], p)
    R, rk = Mp.rref()
    piv_cols = []
    for i in range(rk):
        for j in range(ncol):
            if int(R[i, j]) != 0:
                piv_cols.append(j)
                break
    MpT = flint.nmod_mat(ncol, nrow, [Mlist[i][j] % p for j in range(ncol) for i in range(nrow)], p)
    RT, rkT = MpT.rref()
    assert rkT == rk
    piv_rows = []
    for i in range(rk):
        for j in range(nrow):
            if int(RT[i, j]) != 0:
                piv_rows.append(j)
                break
    free = [j for j in range(ncol) if j not in set(piv_cols)]
    k = len(free)
    K1 = k + 1
    print(f"[{name}] rows={nrow} cols={ncol} rank={rk} free={k} ({time.time()-T0:.1f}s)", flush=True)

    # 2. Exact rational solve via FLINT fmpq_mat
    A = flint.fmpz_mat([[Mlist[i][j] for j in piv_cols] for i in piv_rows])
    Bm = flint.fmpz_mat([[-Mlist[i][j] for j in free] + [e[i]] for i in piv_rows])
    X = flint.fmpq_mat(A).solve(flint.fmpq_mat(Bm))
    print(f"[{name}] exact rational solve done ({time.time()-T0:.1f}s)", flush=True)

    # 3. Common denominator `delta` and integer numerator matrix `Y`
    delta = 1
    Xl = X.tolist()
    for row in Xl:
        for q in row:
            dq = int(q.q)
            delta = delta // math.gcd(delta, dq) * dq
    Y = [[int(q.p) * (delta // int(q.q)) for q in row] for row in Xl]
    Ymod = [[v % delta for v in row] for row in Y]
    print(f"[{name}] delta digits={len(str(delta))} ({time.time()-T0:.1f}s)", flush=True)

    # 4. Zero-swell modular HNF mod delta (seeded by 8 random combos + deterministic sweep of ALL rows of Y!)
    H = [[delta if i == j else 0 for j in range(K1)] for i in range(K1)]
    rng = random.Random(20261204)
    for _ in range(min(10, len(Ymod))):
        coefs = [rng.randrange(-2, 3) for _ in range(len(Ymod))]
        comb = [sum(c * Ymod[i][j] for i, c in enumerate(coefs) if c) % delta for j in range(K1)]
        hnf_insert_mod_delta(H, comb, delta)

    n_ins = 0
    for yi, row in enumerate(Ymod):
        if not row_in_hnf_mod_delta(H, row, delta):
            hnf_insert_mod_delta(H, row, delta)
            n_ins += 1
    # Final deterministic check that EVERY row of Ymod is in H!
    for yi, row in enumerate(Ymod):
        assert row_in_hnf_mod_delta(H, row, delta), f"Row {yi} not in H!"
    nontriv = sum(1 for i in range(K1) if H[i][i] != 1)
    print(f"[{name}] exact modular HNF done (extra_ins={n_ins}, nontriv_diag={nontriv}/{K1}) ({time.time()-T0:.1f}s)", flush=True)

    # 5. Exact dual basis Lb = delta * H^{-T} via O(K1^2) triangular back-substitution!
    # Row j of Lb solves H * u = delta * e_j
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

    # Verify dual basis against EVERY row of Y!
    for zb in Lb:
        for row in Ymod:
            assert sum(a * b for a, b in zip(row, zb)) % delta == 0, "Dual check failed!"
    print(f"[{name}] dual basis verified against all {len(Y)} rows ({time.time()-T0:.1f}s)", flush=True)

    # 6. Extract exact minimal D via 1-column xgcd on column (K1 - 1) (ZERO HNF swell!)
    # Maintain rows where row 0 holds running gcd on col (K1-1), and rows 1..K1-1 have col (K1-1) == 0!
    B_work = [list(r) for r in Lb]
    # Find first row with nonzero D-coord
    piv = next(i for i in range(K1) if B_work[i][-1] != 0)
    B_work[0], B_work[piv] = B_work[piv], B_work[0]
    if B_work[0][-1] < 0:
        B_work[0] = [-x for x in B_work[0]]
    for i in range(1, K1):
        a = B_work[0][-1]
        b = B_work[i][-1]
        if b == 0:
            continue
        g, s, t = xgcd(a, b)
        q1 = a // g
        q2 = b // g
        r0 = B_work[0]
        ri = B_work[i]
        B_work[0] = [s * r0[j] + t * ri[j] for j in range(K1)]
        B_work[i] = [-q2 * r0[j] + q1 * ri[j] for j in range(K1)]
    d = B_work[0][-1]
    assert d > 0 and all(B_work[i][-1] == 0 for i in range(1, K1))
    print(f"[{name}] EXACT MINIMAL D = {d} ({len(str(d))} digits) ({time.time()-T0:.1f}s)", flush=True)

    # 7. Map z -> full c vector (part and integer kernel basis)
    def z_to_full(z):
        c = [0] * ncol
        for idx, j in enumerate(free):
            c[j] = z[idx]
        for ii, j in enumerate(piv_cols):
            s = sum(Y[ii][l] * z[l] for l in range(K1))
            assert s % delta == 0
            c[j] = s // delta
        return c

    # First LLL-reduce kernel in free coordinates (k x k) if entries grew during xgcd!
    z_part = B_work[0]
    z_ker_free = [B_work[i][:-1] for i in range(1, K1)]
    if k > 0:
        ZKM = IntegerMatrix.from_matrix(z_ker_free)
        LLL.reduction(ZKM)
        z_ker = [[ZKM[i, j] for j in range(k)] + [0] for i in range(k)]
        # Also Babai-reduce z_part[:-1] against ZKM in free coords to keep z_part tiny!
        z_part_free = z_part[:-1]
        kn_f = max(math.isqrt(sum(x * x for x in r[:-1])) for r in z_ker)
        Wf = max(1, kn_f)
        EMf = IntegerMatrix.from_matrix([r[:-1] + [0] for r in z_ker] + [list(z_part_free) + [Wf]])
        LLL.reduction(EMf)
        best_f = None
        for i in range(EMf.nrows):
            if abs(EMf[i, k]) == Wf:
                cand = [EMf[i, j] for j in range(k)]
                if EMf[i, k] < 0:
                    cand = [-x for x in cand]
                nn = sum(x * x for x in cand)
                if best_f is None or nn < best_f[0]:
                    best_f = (nn, cand)
        if best_f is not None:
            z_part = best_f[1] + [d]
    else:
        z_ker = []

    part = z_to_full(z_part)
    kern = [z_to_full(zk) for zk in z_ker]

    # 8. LLL-reduce kernel in FULL coordinates + Kannan embedding to shorten `part`!
    if kern:
        print(f"[{name}] running fpylll LLL on {len(kern)}x{ncol} kernel...", flush=True)
        KM = IntegerMatrix.from_matrix(kern)
        LLL.reduction(KM)
        kern = [[KM[i, j] for j in range(ncol)] for i in range(KM.nrows)]
        kn = max(math.isqrt(sum(x * x for x in r)) for r in kern)
        Wt = max(1, kn)
        EM = IntegerMatrix.from_matrix([r + [0] for r in kern] + [list(part) + [Wt]])
        LLL.reduction(EM)
        best = None
        for i in range(EM.nrows):
            if abs(EM[i, ncol]) == Wt:
                cand = [EM[i, j] for j in range(ncol)]
                if EM[i, ncol] < 0:
                    cand = [-x for x in cand]
                nn = sum(x * x for x in cand)
                if best is None or nn < best[0]:
                    best = (nn, cand)
        assert best is not None, "Kannan embedding failed"
        part = best[1]
        print(f"[{name}] LLL done (kernel max norm digits={len(str(kn))}) ({time.time()-T0:.1f}s)", flush=True)

    # 9. Exact verification M * part == d * e on EVERY monomial row!
    for i in range(nrow):
        s = sum(Mlist[i][j] * part[j] for j in range(ncol) if part[j])
        assert s == d * e[i], f"{name}: row {i} failed!"

    g = d
    for v in part:
        g = math.gcd(g, abs(v))
    if g > 1:
        part = [v // g for v in part]
        d //= g

    nz_sym = sum(1 for v in part if v)
    mx = max(len(str(abs(v))) for v in part if v)
    fac_D = {str(pr): int(ex) for pr, ex in sorted(sp.factorint(d).items())} if len(str(d)) <= 55 else {}
    print(f"  [MINIMAL-D VERIFIED!] {name}: D={d} ({len(str(d))} digits), fac={fac_D}, "
          f"nz_sym={nz_sym}, max_coef_digits={mx} ({time.time()-T0:.1f}s)", flush=True)

    # 10. Expand symmetric c_sym back to per-step F_steps (k = 0..t-1)
    t = w["t"]
    n1 = w["weights"].count(1)
    nv = len(w["weights"]) - n1
    F_steps = [[] for _ in range(t)]
    for idx, (k_step, mi, psgn) in enumerate(colinfo):
        cf = part[idx]
        if cf == 0:
            continue
        mn = out_mons[mi]
        kr = t - 1 - k_step
        if kr == k_step:
            if psgn == 1:
                F_steps[k_step].append(list(mn) + [cf])
        else:
            F_steps[k_step].append(list(mn) + [cf])
            F_steps[kr].append(list(mn) + [psgn * cf])

    # Update witness record cleanly
    w_new = json.loads(json.dumps(w))
    for k_step in range(t):
        w_new["steps"][k_step]["F"] = F_steps[k_step]
    nz_full = sum(len(F_steps[k_step]) for k_step in range(t))
    w_new["D"] = str(d)
    w_new["D_digits"] = len(str(d))
    if len(str(d)) <= 55:
        w_new["D_factorization"] = fac_D
        w_new["D_factorization_small"] = fac_D
        w_new["fully_factored"] = True
        w_new["bad_primes"] = [int(pr) for pr in fac_D.keys()]
    else:
        rem = d
        fac_sm = {}
        for pr in sp.primerange(2, 100000):
            ex = 0
            while rem % pr == 0:
                rem //= pr
                ex += 1
            if ex:
                fac_sm[str(pr)] = ex
        fully = (rem == 1)
        if rem > 1 and sp.isprime(rem):
            fac_sm[str(rem)] = 1
            fully = True
        w_new["D_factorization_small"] = fac_sm
        w_new["fully_factored"] = fully
        if fully:
            w_new["D_factorization"] = fac_sm
            w_new["bad_primes"] = [int(pr) for pr in fac_sm.keys()]
    w_new["nonzero_terms"] = nz_full
    w_new["max_coeff_digits"] = mx
    w_new["minimal_D_method"] = "FLINT exact fmpq_mat solve + deterministic modular HNF + O(K^2) triangular dual + 1-col xgcd + fpylll LLL/Kannan"
    return w_new


def main():
    data = json.loads(W_PATH.read_text())
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "prog4reg_m4_sl2_t6_x11",
        "prog5reg_m4_par_t6_x13",
        "prog5reg_m4_sl3_t6_x13",
        "prog5reg_m4_par_t8_x23",
    ]
    for name in targets:
        data["programs"][name] = solve_minimal_D(data["programs"][name], name)
    data["description"] = (
        "Exact minimal-denominator Z/Q witnesses (FLINT + modular HNF + fpylll LLL) for Stage N10 Track T1 "
        "graded-triangular low-weight (Theta(m^4)-scalar) matrix-powering programs strictly inside Vinciguerra Def. 2.2."
    )
    W_PATH.write_text(json.dumps(data, indent=2) + "\n")
    sha = hashlib.sha256(W_PATH.read_bytes()).hexdigest()
    print(f"\nUpdated {W_PATH} ({W_PATH.stat().st_size} bytes, SHA-256={sha})", flush=True)


if __name__ == "__main__":
    main()
