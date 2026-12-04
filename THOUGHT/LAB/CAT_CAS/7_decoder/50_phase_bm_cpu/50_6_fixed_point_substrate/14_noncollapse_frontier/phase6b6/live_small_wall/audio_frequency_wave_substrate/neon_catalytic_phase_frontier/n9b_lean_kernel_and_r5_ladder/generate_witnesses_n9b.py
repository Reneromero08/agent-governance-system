#!/usr/bin/env python3
"""
Stage N9-B Exact Witness Synthesizer (Zero-Cheat Exact Z/Q Synthesis).

Synthesizes and verifies by literal Z[x, r_1, ..., r_{r-1}] replay:
  1. prog4reg_t6_x13 : NEW ALL-TIME r=4 WORLD RECORD!
     x^13 in RP^{pass}_Q(4, 6) via Iterated Strang Chain (lams = [2, -4, 2]),
     exponent log_13(6) = 0.69855550 < 0.70 < 0.70622674 (N8-B) < 0.71241437 (Vinciguerra),
     bad primes ONLY {2, 3, 5}, exact same Theta(m^6) matrix-lift scalar count as Vinciguerra Thm. 5.2!
  2. prog5reg_t6_x17 : Universal Iterated Strang Chain at r=5!
     x^17 in RP^{pass}_Q(5, 6) (lams = [2, -4, 2]),
     exponent log_17(6) = 0.63241240, bad primes ONLY {2, 3, 5, 7}!
  3. prog6reg_t6_x21 : Universal Iterated Strang Chain at r=6!
     x^21 in RP^{pass}_Q(6, 6) (lams = [2, -4, 2]),
     exponent log_21(6) = 0.58851856, solved via multi-prime CRT + exact rational reconstruction
     and certified by 100% EXACT integer polynomial replay in Z[x, r_1, ..., r_5]!

Writes witnesses_n9b.json (containing all 3 new Stage N9-B programs plus SHA-256 reference
to Stage N8-B witnesses_n8b.json).
"""
import hashlib
import json
import math
import pathlib
import time
from fractions import Fraction
import numpy as np
import sympy as sp
from sympy.polys.matrices import DomainMatrix

HERE = pathlib.Path(__file__).resolve().parent
N8B_WITNESSES = HERE.parent / "n8b_catalytic_register_world_record" / "witnesses_n8b.json"

def rat_recon(a, m):
    """Exact rational reconstruction: find p/q = a (mod m) with |p|, q < sqrt(m/2)."""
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

def solve_modp_system(mat_int, rhs_int, p):
    """Fast vectorized NumPy Gaussian elimination mod prime p (30-bit p)."""
    nr = len(mat_int)
    nc = len(mat_int[0])
    A = np.empty((nr, nc + 1), dtype=np.int64)
    for i in range(nr):
        A[i, :nc] = [v % p for v in mat_int[i]]
        A[i, nc] = rhs_int[i] % p
    pivs = []
    row = 0
    for c in range(nc):
        nz = np.nonzero(A[row:, c])[0]
        if len(nz) == 0:
            continue
        piv = row + int(nz[0])
        if piv != row:
            A[[row, piv]] = A[[piv, row]]
        inv = pow(int(A[row, c]), p - 2, p)
        A[row, c:] = (A[row, c:] * inv) % p
        factors = A[:, c].copy()
        factors[row] = 0
        nz_r = np.nonzero(factors)[0]
        if len(nz_r) > 0:
            A[nz_r, c:] = (A[nz_r, c:] - factors[nz_r, None] * A[row, None, c:]) % p
        pivs.append(c)
        row += 1
        if row == nr:
            break
    if any(int(A[r, nc]) != 0 for r in range(row, nr)):
        return None
    sol = [0] * nc
    for ri, ci in enumerate(pivs):
        sol[ci] = int(A[ri, nc])
    return sol

def solve_exact_Q_crt(mat_int, rhs_int, primes):
    """
    Solve full-column-rank integer linear system M * x = rhs over Q via multi-prime CRT
    + rational reconstruction, then VERIFY M * x == rhs EXACTLY over Z!
    """
    nc = len(mat_int[0])
    sols = []
    used_primes = []
    M_prod = 1
    crt_vec = [0] * nc
    for p in primes:
        sp_sol = solve_modp_system(mat_int, rhs_int, p)
        if sp_sol is None:
            continue
        if M_prod == 1:
            crt_vec = list(sp_sol)
            M_prod = p
        else:
            inv_M = pow(M_prod % p, p - 2, p)
            for j in range(nc):
                k = ((sp_sol[j] - crt_vec[j]) % p * inv_M) % p
                crt_vec[j] = crt_vec[j] + k * M_prod
            M_prod *= p
        used_primes.append(p)
        # Attempt rational reconstruction once modulus >= 10^45 (or every 2 primes after 4)
        if len(used_primes) >= 4:
            cand = []
            ok = True
            for j in range(nc):
                fr = rat_recon(crt_vec[j], M_prod)
                if fr is None:
                    ok = False
                    break
                cand.append(fr)
            if ok:
                # Verify EXACTLY M * cand == rhs over Z!
                D = 1
                for fr in cand:
                    if fr != 0:
                        D = D // math.gcd(D, fr.denominator) * fr.denominator
                c_int = [int(fr * D) for fr in cand]
                exact_ok = True
                for i, row in enumerate(mat_int):
                    s = sum(row[j] * c_int[j] for j in range(nc) if c_int[j] != 0 and row[j] != 0)
                    if s != rhs_int[i] * D:
                        exact_ok = False
                        break
                if exact_ok:
                    return cand, len(used_primes)
    raise RuntimeError("CRT rational reconstruction needed more primes!")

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

def synthesize_strang_t6(name, r, lams, target_N, use_crt=False):
    t0 = time.time()
    x = sp.Symbol("x")
    deg = r - 1
    Ys = sp.symbols(f"Y1:{r}")
    Rs = sp.symbols(f"r1:{r}")
    a, b, a2 = lams
    S = a + b + a2
    alphas = [1, -1, 1, -1, 1, -1]
    lam_full = [a, 0, b, 0, a2, S]

    # Step 1: compile Vinciguerra Lemma 2.7 triangular conjugations Pi_k & minimal integer rescaling
    raw_h = []
    c_list = []
    for k in range(6):
        al = sp.Rational(alphas[k])
        lm = sp.Rational(lam_full[k])
        c = deg * al * (1 + lm)
        assert c != 0
        c_list.append(c)

        def apply_D(expr):
            res = sp.diff(expr, Ys[0]) * c
            for j in range(1, deg):
                res += sp.diff(expr, Ys[j]) * ((deg - j) * al * Ys[j - 1])
            return sp.expand(res)

        hs = []
        for idx in range(1, deg):
            cur = Ys[idx]
            V = sp.Integer(0)
            fact = 1
            for n in range(idx + 2):
                V += ((-Ys[0] / c) ** n / fact) * cur
                cur = apply_D(cur)
                fact *= (n + 1)
            hs.append(sp.expand(V - Ys[idx]))
        raw_h.append(hs)

    scale_y = [1] * deg
    for idx in range(1, deg):
        L = 1
        for k in range(6):
            sub_map = {Ys[m]: Rs[m] / scale_y[m] for m in range(idx)}
            h_R = sp.expand(raw_h[k][idx - 1].subs(sub_map))
            p = sp.Poly(h_R, *Rs[:idx])
            for cf in p.coeffs():
                q = int(cf.q)
                L = L // math.gcd(L, q) * q
        scale_y[idx] = L

    instr_steps = []
    for k in range(6):
        h_lists = []
        for idx in range(1, deg):
            sub_map = {Ys[m]: Rs[m] / scale_y[m] for m in range(idx)}
            h_R = sp.expand(scale_y[idx] * raw_h[k][idx - 1].subs(sub_map))
            p = sp.Poly(h_R, *Rs[:idx])
            assert all(cf.q == 1 for cf in p.coeffs())
            terms = [list(mon) + [int(cf)] for mon, cf in sorted(p.as_dict().items())]
            h_lists.append(terms)
        c_R = sp.Rational(scale_y[0]) * c_list[k]
        assert c_R.q == 1
        instr_steps.append({"k": k, "c_input": int(c_R), "h_polys": h_lists})

    # Step 2: execute literally in exact Z[x, r_1, ..., r_{r-1}]
    dim = r
    X_d = {(1,) + (0,) * (dim - 1): 1}
    R_init = [{tuple(1 if j == i + 1 else 0 for j in range(dim)): 1} for i in range(deg)]
    st = [dict(p) for p in R_init]
    states = []
    for k in range(6):
        states.append([dict(p) for p in st])
        c_R = instr_steps[k]["c_input"]
        h_lists = instr_steps[k]["h_polys"]
        # Pi: idx = deg - 1 down to 1
        for idx in range(deg - 1, 0, -1):
            for term in h_lists[idx - 1]:
                exps, cf = term[:-1], term[-1]
                prod = {(0,) * dim: 1}
                for m, e in enumerate(exps):
                    if e > 0:
                        prod = qmul_int(prod, qpow_int(st[m], e, dim))
                st[idx] = qadd_int(st[idx], prod, cf)
        # Input access: r_1 <- r_1 + c_R * x
        st[0] = qadd_int(st[0], X_d, c_R)
        # Pi^{-1}: idx = 1 up to deg - 1
        for idx in range(1, deg):
            for term in h_lists[idx - 1]:
                exps, cf = term[:-1], term[-1]
                prod = {(0,) * dim: 1}
                for m, e in enumerate(exps):
                    if e > 0:
                        prod = qmul_int(prod, qpow_int(st[m], e, dim))
                st[idx] = qadd_int(st[idx], prod, -cf)
    for idx in range(deg):
        assert st[idx] == R_init[idx], f"{name}: reg {idx+1} did not restore!"

    # Step 3: solve exact Q output polynomials (cdeg <= 4)
    yp = [[[qpow_int(states[k][j], e, dim) for e in range((4 if j > 0 else target_N) + 1)] for j in range(deg)] for k in range(6)]
    terms_Z = []
    meta = []
    for step in range(6):
        def rec(j, rem, cdeg, cur_poly, exps):
            if j == 0:
                terms_Z.append(qmul_int(cur_poly, yp[step][0][rem]))
                meta.append((step, (rem,) + tuple(reversed(exps))))
                return
            w = j + 1
            for e in range(min(rem // w, 4 - cdeg) + 1):
                exps.append(e)
                rec(j - 1, rem - w * e, cdeg + e, cur_poly if e == 0 else qmul_int(cur_poly, yp[step][j][e]), exps)
                exps.pop()
        rec(deg - 1, target_N, 0, {(0,) * dim: 1}, [])

    target = (target_N,) + (0,) * (dim - 1)
    mons = sorted({m for d in terms_Z for m in d} | {target})
    mat_int = [[d.get(m, 0) for d in terms_Z] for m in mons]
    rhs_int = [1 if m == target else 0 for m in mons]

    if use_crt:
        primes = [1000000007, 1000000009, 1000000021, 1000000033, 1000000087,
                  1000000093, 1000000097, 1000000103, 1000000123, 1000000181,
                  1000000207, 1000000223, 1000000241, 1000000271, 1000000289]
        sol_Q, n_p = solve_exact_Q_crt(mat_int, rhs_int, primes)
        solver_tag = f"CRT({n_p}p)+exact_Z_check"
    else:
        mat_sp = sp.Matrix([[sp.Integer(v) for v in row] + [sp.Integer(rhs_int[i])] for i, row in enumerate(mat_int)])
        dm = DomainMatrix.from_Matrix(mat_sp).convert_to(sp.QQ)
        rref_dm, pivs = dm.rref()
        nc = len(terms_Z)
        assert nc not in pivs, f"{name}: unsolvable over Q!"
        rm = rref_dm.to_Matrix()
        sol_Q = [Fraction(0)] * nc
        for ri, ci in enumerate(pivs):
            v = rm[ri, nc]
            if v != 0:
                sol_Q[ci] = Fraction(int(v.p), int(v.q))
        solver_tag = "DomainMatrix(QQ)"

    D = 1
    for fr in sol_Q:
        if fr != 0:
            D = D // math.gcd(D, fr.denominator) * fr.denominator
    c_int = [int(fr * D) for fr in sol_Q]
    g = 0
    for v in c_int:
        g = math.gcd(g, abs(v))
    c_int = [v // g for v in c_int]
    D //= g

    # Step 4: attach F_k to each step and run FULL LITERAL Z[x, r_1, ..., r_{r-1}] REPLAY!
    for k in range(6):
        instr_steps[k]["F"] = []
    for ci, (step, exps) in zip(c_int, meta):
        if ci != 0:
            instr_steps[step]["F"].append(list(exps) + [ci])

    O_r = {}
    st_r = [dict(p) for p in R_init]
    for st_step in instr_steps:
        # O <- O + F_k(r_1, ..., r_{r-1})
        for term in st_step["F"]:
            exps, cf = term[:-1], term[-1]
            prod = {(0,) * dim: 1}
            for m, e in enumerate(exps):
                if e > 0:
                    prod = qmul_int(prod, qpow_int(st_r[m], e, dim))
            O_r = qadd_int(O_r, prod, cf)
        # Pi
        for idx in range(deg - 1, 0, -1):
            for term in st_step["h_polys"][idx - 1]:
                exps, cf = term[:-1], term[-1]
                prod = {(0,) * dim: 1}
                for m, e in enumerate(exps):
                    if e > 0:
                        prod = qmul_int(prod, qpow_int(st_r[m], e, dim))
                st_r[idx] = qadd_int(st_r[idx], prod, cf)
        # Input access
        st_r[0] = qadd_int(st_r[0], X_d, st_step["c_input"])
        # Pi^{-1}
        for idx in range(1, deg):
            for term in st_step["h_polys"][idx - 1]:
                exps, cf = term[:-1], term[-1]
                prod = {(0,) * dim: 1}
                for m, e in enumerate(exps):
                    if e > 0:
                        prod = qmul_int(prod, qpow_int(st_r[m], e, dim))
                st_r[idx] = qadd_int(st_r[idx], prod, -cf)

    assert all(st_r[i] == R_init[i] for i in range(deg)), f"{name}: replay restoration failed!"
    assert O_r == {target: D}, f"{name}: replay output mismatch! got {len(O_r)} terms"

    fac_D = {str(p): int(e) for p, e in sorted(sp.factorint(D).items())}
    bad_primes = sorted(int(p) for p in fac_D.keys())
    nz = sum(len(st_step["F"]) for st_step in instr_steps)
    eps = math.log(6) / math.log(target_N)
    vinc_eps = math.log(4) / math.log(2 * r - 1)
    dt = time.time() - t0
    print(f"[SYNTHESIZED r={r}] {name}: t=6, N={target_N}, eps={eps:.10f} (Vinc={vinc_eps:.10f}), "
          f"nz={nz}, D={D} ({len(str(D))} dig), bad_primes={bad_primes}, solver={solver_tag} ({dt:.2f}s)")
    return {
        "name": name,
        "architecture": "iterated_strang_chain",
        "r": r,
        "t": 6,
        "degree": target_N,
        "c_degree_bound": 4,
        "lams": list(lams),
        "register_scales": scale_y,
        "D": str(D),
        "D_digits": len(str(D)),
        "D_factorization": fac_D,
        "bad_primes": bad_primes,
        "fully_factored": True,
        "nonzero_terms": nz,
        "exponent": round(eps, 10),
        "vinciguerra_exponent": round(vinc_eps, 10),
        "beats_vinciguerra": eps < vinc_eps,
        "steps": instr_steps,
    }

def main():
    progs = {}
    progs["prog4reg_t6_x13"] = synthesize_strang_t6("prog4reg_t6_x13", 4, [2, -4, 2], 13, use_crt=False)
    progs["prog5reg_t6_x17"] = synthesize_strang_t6("prog5reg_t6_x17", 5, [2, -4, 2], 17, use_crt=True)
    progs["prog6reg_t6_x21"] = synthesize_strang_t6("prog6reg_t6_x21", 6, [2, -4, 2], 21, use_crt=True)

    n8b_sha = hashlib.sha256(N8B_WITNESSES.read_bytes()).hexdigest()
    out_obj = {
        "stage": "N9-B",
        "n8b_witnesses_sha256": n8b_sha,
        "programs": progs,
    }
    out_path = HERE / "witnesses_n9b.json"
    out_path.write_text(json.dumps(out_obj, indent=2) + "\n")
    sha = hashlib.sha256(out_path.read_bytes()).hexdigest()
    print(f"\nWrote {out_path} ({out_path.stat().st_size} bytes, SHA-256={sha})")

if __name__ == "__main__":
    main()
