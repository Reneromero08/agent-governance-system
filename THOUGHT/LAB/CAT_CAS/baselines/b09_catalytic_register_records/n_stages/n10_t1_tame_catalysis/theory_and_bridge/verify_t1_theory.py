#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Stage N10 Track T1 (Theory & Bridge) Independent Reproducible Verifier (`verify_t1_theory.py`)

Reproduces and certifies all symbolic, modular (3-prime), combinatorial, and Lean-scan checks
backing `FINDINGS_T1_THEORY.md` and writes `evidence_t1_theory.json`.
"""
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path
import sympy as sp

ROOT = Path(__file__).resolve().parent
LEAN_DIR = ROOT / "lean_theory"
PRIMES = [1_000_000_007, 1_000_000_009, 1_000_000_021]


def modinv(a: int, p: int) -> int:
    return pow(a % p, p - 2, p)


def rat_mod(q, p: int) -> int:
    q = sp.Rational(q)
    return (int(q.p) * modinv(int(q.q), p)) % p


def rref_augmented_modp(rows, ncols, p):
    """Gaussian elimination on rows x (ncols + 1) mod p. Returns (rank, solvable)."""
    R = len(rows)
    A = [r[:] for r in rows]
    r_idx = 0
    for col in range(ncols):
        piv = -1
        for ri in range(r_idx, R):
            if A[ri][col] != 0:
                piv = ri
                break
        if piv == -1:
            continue
        A[r_idx], A[piv] = A[piv], A[r_idx]
        inv = modinv(A[r_idx][col], p)
        pr = A[r_idx]
        for j in range(col, ncols + 1):
            pr[j] = (pr[j] * inv) % p
        for ri in range(r_idx + 1, R):
            fac = A[ri][col]
            if fac:
                cr = A[ri]
                for j in range(col, ncols + 1):
                    cr[j] = (cr[j] - fac * pr[j]) % p
        r_idx += 1
    solvable = all(A[ri][ncols] == 0 for ri in range(r_idx, R))
    return r_idx, solvable


def verify_model_audit():
    print("=== 1. EXACT MODEL AUDIT (SYMPY SYMBOLIC CHECKS) ===")
    a, b, c, cinv, al, be, ga = sp.symbols("a b c cinv alpha beta gamma")

    # 1a. 3-shear signed swap
    U = lambda t: sp.Matrix([[1, t], [0, 1]])
    L = lambda t: sp.Matrix([[1, 0], [t, 1]])
    M_swap = U(-1) * L(1) * U(-1)
    assert M_swap * sp.Matrix([a, b]) == sp.Matrix([-b, a])
    assert M_swap.det() == 1

    # 1b. 4-shear Whitehead diagonal scaling diag(c, 1/c)
    M_diag = L(cinv) * U(1 - c) * L(-1) * U(1 - cinv)
    M_diag_sub = sp.simplify(M_diag.subs(cinv, 1 / c))
    assert M_diag_sub == sp.Matrix([[c, 0], [0, 1 / c]])
    assert M_diag_sub.det() == 1

    # 1c. 3-shear diagonal impossibility
    P_ulu = sp.expand(U(al) * L(be) * U(ga))
    assert P_ulu[1, 0] == be
    assert P_ulu.subs(be, 0)[0, 0] == 1 and P_ulu.subs(be, 0)[1, 1] == 1
    P_lul = sp.expand(L(al) * U(be) * L(ga))
    assert P_lul[0, 1] == be
    assert P_lul.subs(be, 0)[0, 0] == 1 and P_lul.subs(be, 0)[1, 1] == 1

    # 1d. Scalar register counts for matrix powering (m = 1..15)
    scalar_table = []
    for m in range(1, 16):
        bm = m * m
        vinc_r3 = 2 * bm + math.comb(bm + 2, 2) - 1
        vinc_r4 = 2 * bm + math.comb(bm + 3, 3) - 1
        w112_r4 = 4 * bm + math.comb(bm + 1, 2)
        assert vinc_r3 == 3 * bm + math.comb(bm + 1, 2)
        if m >= 2:
            assert w112_r4 < vinc_r4
        if m <= 6:
            scalar_table.append({
                "m": m, "b": bm,
                "vinc_r3_O_m4": vinc_r3,
                "w112_r4_O_m4": w112_r4,
                "vinc_r4_O_m6": vinc_r4,
                "quotient_N14_O_m28": 2 * bm + 3 * math.comb(bm + 14, 14),
            })

    print("  [PASS] 3-shear signed swap, 4-shear diag(c,1/c), 3-shear impossibility, and matrix scalar tables verified.")
    return {
        "signed_swap_shears": 3,
        "diag_scale_shears_min": 4,
        "bare_swap_det": -1,
        "scalar_register_comparison": scalar_table,
    }


def w_monoms(weights, N):
    m = len(weights)
    res = []
    def rec(idx, rem, cur):
        if idx == m - 1:
            if rem % weights[idx] == 0:
                res.append(tuple(cur + [rem // weights[idx]]))
            return
        w = weights[idx]
        for e in range(rem // w + 1):
            rec(idx + 1, rem - w * e, cur + [e])
    rec(0, N, [])
    return res


def sym_exp_sub(r, sub):
    M = sp.eye(r)
    for i in range(r):
        prod = sp.Integer(1)
        fact = 1
        for d in range(1, i + 1):
            prod *= sub[i - d]
            fact *= d
            M[i, i - d] = prod / fact
    return M


def verify_unipotent_loop_3prime(r, subs_list, N_list, label):
    t = len(subs_list)
    Es_sym = [sym_exp_sub(r, s) for s in subs_list]
    S = sp.eye(r)
    Smats_sym = []
    for E in Es_sym:
        Smats_sym.append(S)
        S = sp.expand(E * S)
    assert S == sp.eye(r), f"Loop {label} did not close symbolically!"

    weights = list(range(1, r))
    results = {}
    for N in N_list:
        mons = w_monoms(weights, N)
        ncols = t * len(mons)
        poly_dim = sum(len(w_monoms(weights, d)) for d in range(N + 1))
        per_prime = []
        for p in PRIMES:
            Smats_p = [[[rat_mod(Sm[i, j], p) for j in range(r)] for i in range(r)] for Sm in Smats_sym]
            rng = random.Random(2026 + p % 1000)
            npts = poly_dim + 6
            rows = []
            for _ in range(npts):
                y = [1] + [rng.randrange(1, p) for _ in range(r - 1)]
                row = []
                for k in range(t):
                    Sk = Smats_p[k]
                    yk = [sum(Sk[i][j] * y[j] for j in range(i + 1)) % p for i in range(1, r)]
                    pows = []
                    for idx in range(r - 1):
                        maxe = N // (idx + 1)
                        pw = [1] * (maxe + 1)
                        for e in range(1, maxe + 1):
                            pw[e] = (pw[e - 1] * yk[idx]) % p
                        pows.append(pw)
                    for mon in mons:
                        val = 1
                        for idx, e in enumerate(mon):
                            if e:
                                val = (val * pows[idx][e]) % p
                        row.append(val)
                row.append(1)
                rows.append(row)
            rk, sol = rref_augmented_modp(rows, ncols, p)
            per_prime.append({"prime": p, "rank": rk, "solvable": sol})
        assert len({x["rank"] for x in per_prime}) == 1
        assert len({x["solvable"] for x in per_prime}) == 1
        rk = per_prime[0]["rank"]
        sol = per_prime[0]["solvable"]
        coboundary_cap = t * len(w_monoms(weights, N - 1))
        assert rk <= coboundary_cap, f"Rank {rk} exceeded coboundary cap {coboundary_cap}!"
        results[str(N)] = {
            "ncols": ncols,
            "poly_dim": poly_dim,
            "coboundary_cap": coboundary_cap,
            "rank_3prime": rk,
            "rank_defect": poly_dim - rk,
            "solvable_3prime": sol,
        }
        print(f"  [{label:16s}] r={r} t={t} N={N:2d}: rk={rk:3d}/{poly_dim:3d} (cap={coboundary_cap:3d}, defect={poly_dim-rk:2d}) SOLVABLE={sol} [3-prime unanimous]")
    return results


def verify_w112_2base_3prime():
    """Verify non-triangular w=(1,1,2) r=4, t=6 -> N=11 loop across 3 primes."""
    t = 6
    a = [1, 2, 3, 5, 7, -18]
    b = [2, 1, 5, 3, 11, -22]
    U = [0]
    V = [0]
    for k in range(t):
        U.append(U[-1] + a[k])
        V.append(V[-1] + b[k])
    assert U[-1] == 0 and V[-1] == 0

    # Solve exact rational closure for A_k, B_k, C_k
    As = sp.symbols(f"A0:{t}")
    Bs = sp.symbols(f"B0:{t}")
    Cs = sp.symbols(f"C0:{t}")
    eq1 = sum(2 * As[k] * a[k] + Bs[k] * b[k] for k in range(t))
    eq2 = sum(Bs[k] * a[k] + 2 * Cs[k] * b[k] for k in range(t))
    eq3 = sum(
        As[k] * (U[k + 1] ** 2 - U[k] ** 2)
        + Bs[k] * (U[k + 1] * V[k + 1] - U[k] * V[k])
        + Cs[k] * (V[k + 1] ** 2 - V[k] ** 2)
        for k in range(t)
    )
    # Fix all except A5, B5, C5 (or A4, A5, B5)
    rng_f = random.Random(7)
    subs_fix = {}
    free_vars = list(As[:4]) + list(Bs[:5]) + list(Cs[:6])
    for idx, var in enumerate(free_vars):
        subs_fix[var] = (idx % 7) + 1
    sol = sp.solve([eq1.subs(subs_fix), eq2.subs(subs_fix), eq3.subs(subs_fix)], [As[4], As[5], Bs[5]])
    assert sol, "Could not solve w=(1,1,2) closure!"
    A_val = [subs_fix.get(v, sol.get(v)) for v in As]
    B_val = [subs_fix.get(v, sol.get(v)) for v in Bs]
    C_val = [subs_fix.get(v, sol.get(v)) for v in Cs]

    al = [sp.Integer(0)]
    be = [sp.Integer(0)]
    ga = [sp.Integer(0)]
    for k in range(t):
        al.append(al[-1] + 2 * A_val[k] * a[k] + B_val[k] * b[k])
        be.append(be[-1] + B_val[k] * a[k] + 2 * C_val[k] * b[k])
        ga.append(
            ga[-1]
            + A_val[k] * (U[k + 1] ** 2 - U[k] ** 2)
            + B_val[k] * (U[k + 1] * V[k + 1] - U[k] * V[k])
            + C_val[k] * (V[k + 1] ** 2 - V[k] ** 2)
        )
    assert al[-1] == 0 and be[-1] == 0 and ga[-1] == 0

    weights = [1, 1, 2]
    out = {}
    for N in [10, 11, 12]:
        mons = w_monoms(weights, N)
        ncols = t * len(mons)
        poly_dim = sum(len(w_monoms(weights, d)) for d in range(N + 1))
        per_prime = []
        for p in PRIMES:
            Up = [x % p for x in U[:-1]]
            Vp = [x % p for x in V[:-1]]
            alp = [rat_mod(x, p) for x in al[:-1]]
            bep = [rat_mod(x, p) for x in be[:-1]]
            gap = [rat_mod(x, p) for x in ga[:-1]]
            rng = random.Random(555 + p % 1000)
            npts = poly_dim + 6
            rows = []
            for _ in range(npts):
                u0 = rng.randrange(1, p)
                v0 = rng.randrange(1, p)
                w0 = rng.randrange(1, p)
                row = []
                for k in range(t):
                    uk = (u0 + Up[k]) % p
                    vk = (v0 + Vp[k]) % p
                    wk = (w0 + alp[k] * u0 + bep[k] * v0 + gap[k]) % p
                    pu = [1] * (N + 1)
                    for e in range(1, N + 1): pu[e] = (pu[e - 1] * uk) % p
                    pv = [1] * (N + 1)
                    for e in range(1, N + 1): pv[e] = (pv[e - 1] * vk) % p
                    pw = [1] * (N // 2 + 1)
                    for e in range(1, N // 2 + 1): pw[e] = (pw[e - 1] * wk) % p
                    for e1, e2, e3 in mons:
                        row.append((pu[e1] * pv[e2] * pw[e3]) % p)
                row.append(1)
                rows.append(row)
            rk, sol_p = rref_augmented_modp(rows, ncols, p)
            per_prime.append({"prime": p, "rank": rk, "solvable": sol_p})
        assert len({x["rank"] for x in per_prime}) == 1
        assert len({x["solvable"] for x in per_prime}) == 1
        rk = per_prime[0]["rank"]
        sol_b = per_prime[0]["solvable"]
        out[str(N)] = {"ncols": ncols, "poly_dim": poly_dim, "rank_3prime": rk, "solvable_3prime": sol_b}
        print(f"  [2base_w112_r4   ] r=4 t=6 N={N:2d}: rk={rk:3d}/{poly_dim:3d} SOLVABLE={sol_b} [3-prime unanimous]")
    assert out["11"]["solvable_3prime"] is True and out["12"]["solvable_3prime"] is False
    return out


def verify_steel_probe():
    print("\n=== 2. STEEL PROBE (3-PRIME COBOUNDARY + HAMILTONIAN RIGIDITY) ===")
    # 2a. Closed r=3 Heisenberg loop (t=4: exact c=[1,2,3,-6], g=[1,5,5,-11])
    heis4 = verify_unipotent_loop_3prime(
        3, [[1, 1], [2, 5], [3, 5], [-6, -11]], [4, 5, 6, 7], "ClosedHeis4"
    )
    assert heis4["5"]["solvable_3prime"] is True
    assert heis4["6"]["solvable_3prime"] is False and heis4["7"]["solvable_3prime"] is False

    # 2b. Vinciguerra r=4, t=4 (rank-deficient yet SOLVABLE!)
    vinc4 = verify_unipotent_loop_3prime(
        4, [[sp.Rational(9, 2), 2, 1], [-3, -2, -1], [sp.Rational(9, 2), 2, 1], [-6, -2, -1]],
        [5, 6, 7, 8], "Vinc_r4_t4"
    )
    assert vinc4["7"]["solvable_3prime"] is True and vinc4["7"]["rank_defect"] == 3

    # 2c. Generic asymmetric closed r=4, t=4 (rank-2 subdiagonals, identical rank & solvability!)
    gen4 = verify_unipotent_loop_3prime(
        4, [[-6, sp.Rational(-41, 3), -24], [3, sp.Rational(20, 3), sp.Rational(57, 5)],
            [2, 5, sp.Rational(48, 5)], [1, 2, 3]],
        [5, 6, 7, 8], "GenAsym_r4_t4"
    )
    assert gen4["7"]["solvable_3prime"] is True and gen4["7"]["rank_defect"] == 3

    # 2d. Vinciguerra r=5, t=4 (rank-deficient 60/71 yet SOLVABLE!)
    vinc5 = verify_unipotent_loop_3prime(
        5, [[6, 3, 2, 1], [-4, -3, -2, -1], [6, 3, 2, 1], [-8, -3, -2, -1]],
        [7, 8, 9, 10], "Vinc_r5_t4"
    )
    assert vinc5["9"]["solvable_3prime"] is True and vinc5["9"]["rank_defect"] == 11

    # 2e. Stage N9-B Iterated Strang Chain r=4, t=6 (rank-deficient 108/123 yet SOLVABLE!)
    strang4_6 = verify_unipotent_loop_3prime(
        4, [[9, 2, 1], [-3, -2, -1], [-9, 2, 1], [-3, -2, -1], [9, 2, 1], [-3, -2, -1]],
        [12, 13, 14], "Strang_r4_t6"
    )
    assert strang4_6["13"]["solvable_3prime"] is True and strang4_6["13"]["rank_defect"] == 15
    assert strang4_6["14"]["solvable_3prime"] is False

    # 2f. Non-triangular w=(1,1,2) r=4, t=6 -> N=11 (beats N8-B Theta(m^4) matrix powering!)
    w112 = verify_w112_2base_3prime()

    # 2g. Hamiltonian BCH rigidity at r=3, t=4
    u, v, a, b, d = sp.symbols("u v a b d")
    poisson = lambda f, g: sp.expand(sp.diff(f, v) * sp.diff(g, u) - sp.diff(f, u) * sp.diff(g, v))
    for n in [2, 3, 4, 5]:
        G = (v + a * u) ** n + b * v + d * u
        P = sp.factor(poisson(G, sp.diff(G, u)))
        expected = sp.factor(n * (n - 1) * a * (a * b - d) * (a * u + v) ** (n - 2))
        assert sp.expand(P - expected) == 0
    print("  [PASS] Hamiltonian Poisson rigidity {G, d_u G} = n(n-1)a(ab-d)(au+v)^{n-2} verified for n=2..5.")

    return {
        "ClosedHeis4": heis4,
        "Vinc_r4_t4": vinc4,
        "GenAsym_r4_t4": gen4,
        "Vinc_r5_t4": vinc5,
        "Strang_r4_t6": strang4_6,
        "NonTri_w112_r4_t6": w112,
    }


def verify_lean_and_scan():
    print("\n=== 3. LEAN 4.35.0 FORBIDDEN-TOKEN SCAN & KERNEL RECEIPT ===")
    forbidden = ["sorry", "admit", "native_decide", "axiom ", "unsafe ", "implemented_by", "@[extern"]
    lean_files = sorted(LEAN_DIR.rglob("*.lean"))
    scanned = []
    for lf in lean_files:
        if ".lake" in lf.parts:
            continue
        txt = lf.read_text(encoding="utf-8")
        # Strip comments for clean scan (Wait: also ensure ZERO occurrences in non-comment code!)
        lines_no_comment = []
        in_block = False
        for line in txt.splitlines():
            s = line
            if "/-" in s:
                in_block = True
            if not in_block:
                s = s.split("--", 1)[0]
                lines_no_comment.append(s)
            if "-/" in line:
                in_block = False
        code_only = "\n".join(lines_no_comment)
        for tok in forbidden:
            assert tok not in code_only, f"Forbidden token {tok!r} found in {lf}!"
        sha = hashlib.sha256(txt.encode("utf-8")).hexdigest()
        scanned.append({"file": str(lf.relative_to(ROOT)), "lines": len(txt.splitlines()), "sha256": sha})

    env = dict(os.environ)
    elan_bin = "/run/media/reneshizzle/860_1/Reneshizzle/Apps/elan/bin"
    env["ELAN_HOME"] = "/run/media/reneshizzle/860_1/Reneshizzle/Apps/elan"
    env["PATH"] = f"{elan_bin}:{env.get('PATH', '')}"

    t0 = time.time()
    p_build = subprocess.run(["lake", "build", "--no-ansi"], cwd=LEAN_DIR, env=env, capture_output=True, text=True)
    build_s = round(time.time() - t0, 2)
    assert p_build.returncode == 0, f"lake build failed:\n{p_build.stdout}\n{p_build.stderr}"

    p_ax = subprocess.run(["lake", "env", "lean", "AxiomAudit.lean"], cwd=LEAN_DIR, env=env, capture_output=True, text=True)
    assert p_ax.returncode == 0, f"AxiomAudit failed:\n{p_ax.stdout}\n{p_ax.stderr}"
    ax_lines = [ln.strip() for ln in p_ax.stdout.splitlines() if ln.strip()]
    for ln in ax_lines:
        assert "sorryAx" not in ln and "Lean.ofReduceBool" not in ln, f"Disallowed axiom in: {ln}"

    t1 = time.time()
    p_chk = subprocess.run(["lake", "env", "leanchecker", "TheoryBridge"], cwd=LEAN_DIR, env=env, capture_output=True, text=True)
    chk_s = round(time.time() - t1, 2)
    assert p_chk.returncode == 0, f"leanchecker failed:\n{p_chk.stdout}\n{p_chk.stderr}"

    print(f"  [PASS LEAN SCAN] {len(scanned)} Lean files scanned: ZERO forbidden tokens.")
    print(f"  [PASS LAKE BUILD] exit=0 ({build_s}s), AxiomAudit={len(ax_lines)} decls clean, leanchecker exit=0 ({chk_s}s).")
    return {
        "lean_files": scanned,
        "lake_build_exit": 0,
        "lake_build_sec": build_s,
        "axiom_audit_count": len(ax_lines),
        "axiom_audit_lines": ax_lines,
        "leanchecker_exit": 0,
        "leanchecker_sec": chk_s,
    }


def main():
    t0 = time.time()
    m1 = verify_model_audit()
    m2 = verify_steel_probe()
    m3 = verify_lean_and_scan()

    evidence = {
        "stage": "N10-T1-theory-and-bridge",
        "branch": "neon/catalytic-phase-frontier",
        "primes_tested": PRIMES,
        "deliverable_1_model_audit": {
            "primary_sources": {
                "vinciguerra_def_2_2": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/preliminaries.tex:53-90",
                "vinciguerra_lem_2_7": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/preliminaries.tex:219-276",
                "vinciguerra_lem_3_1": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/lower_bounds.tex:18-81",
                "vinciguerra_cor_4_3_1": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/register_program.tex:296-367",
                "vinciguerra_sec_4_4_matrix": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/register_program.tex:369-550",
                "vinciguerra_cor_5_1_1_streaming": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/catalytic_applications.tex:27-124",
                "vinciguerra_thm_5_2_matrix": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/catalytic_applications.tex:160-238",
                "vinciguerra_sec_6_conclusion": "n8b_catalytic_register_world_record/ref_donahue/vinciguerra/conclusion.tex:1-46",
                "donahue_def_2_1": "n8b_catalytic_register_world_record/ref_donahue/main.tex:185-206",
                "donahue_cor_5_2_5_3_5_4": "n8b_catalytic_register_world_record/ref_donahue/main.tex:483-534",
                "donahue_work3_lean": "n8b_catalytic_register_world_record/ref_donahue/FourRegisterPowering.lean:51-89",
            },
            "free_work_group": "STame_{r-1}(K) (determinant-+1 tame polynomial automorphisms generated by elementary shears)",
            "corrections": [
                "diag(c, c^{-1}) for c != 1 requires >= 4 elementary shears (Whitehead decomposition), NOT 3",
                "Bare coordinate swaps (R_1, R_2) -> (R_2, R_1) have det = -1 and are illegal over char != 2; signed swaps (-R_2, R_1) have det = +1 and take 3 shears",
                "Wild automorphisms (e.g. Nagata at r = 4) and rational/Cremona maps with denominators are outside Def. 2.2",
            ],
            "lifting_verdicts": {
                "cor_4_3_1_scalar_powering": "CLEAN_LIFT_ZERO_OVERHEAD",
                "cor_5_1_1_catalytic_streaming": "CLEAN_LIFT_ZERO_OVERHEAD",
                "thm_5_2_matrix_powering_weighted_homog": "CLEAN_LIFT_THETA_M_2WMAX",
                "thm_5_2_matrix_powering_nonlinear_cycle": "POLYNOMIAL_LIFT_BROKEN_QUOTIENT_FALLBACK_THETA_R_M_2N",
            },
            "symbolic_checks": m1,
        },
        "deliverable_2_steel_probe": {
            "opus_targets_unconditional_steel_status": {
                "N(4,6)>=14": {"status": "OPEN", "target_eps": round(math.log(6)/math.log(14), 6), "baseline_eps": round(math.log(6)/math.log(13), 6)},
                "N(4,7)>=17": {"status": "OPEN", "target_eps": round(math.log(7)/math.log(17), 6), "baseline_eps": round(math.log(6)/math.log(13), 6)},
                "N(4,8)>=20": {"status": "OPEN", "target_eps": round(math.log(8)/math.log(20), 6), "baseline_eps": round(math.log(6)/math.log(13), 6)},
                "N(5,5)>=13": {"status": "OPEN", "target_eps": round(math.log(5)/math.log(13), 6), "baseline_eps": round(math.log(4)/math.log(9), 6)},
                "N(5,6)>=18": {"status": "OPEN", "target_eps": round(math.log(6)/math.log(18), 6), "baseline_eps": round(math.log(4)/math.log(9), 6)},
                "N(6,5)>=17": {"status": "OPEN", "target_eps": round(math.log(5)/math.log(17), 6), "baseline_eps": round(math.log(4)/math.log(11), 6)},
                "N(6,6)>=23": {"status": "OPEN", "target_eps": round(math.log(6)/math.log(23), 6), "baseline_eps": round(math.log(4)/math.log(11), 6)},
            },
            "proved_class_steel_bounds": [
                "S1: D_r^{pass}(1)=D_r^{pass}(2)=1, D_r^{pass}(3)=2, D_2^{pass}(t)=t-1 (Vinciguerra Thms 3.2, 3.3, 3.5)",
                "S2 (Lean-proved): D_r^{pass, aff}(t) = t - 1 for ALL r >= 2, t >= 0 (pure SL_{r-1} / degree-1 conjugators dead)",
                "S3 (Lean-proved deficit + 3-prime exact): Coboundary Kernel Theorem rk(M_N) <= t*p_w(N-1); closed r=3 Heisenberg loops saturate at 2t-3",
                "S4: Exact t=4 BCH identity f(x) d_O = BCH(x D_1, x D_2) - BCH(-x D_4, -x D_3); symmetric r=3 slice H_1=H_3 with deg_v>=3 collapses to 2-shift degeneracy (deg <= 3 by Hankel rank <= 2)",
            ],
            "critical_search_traps_sent_to_t1_search": [
                "Secular matrix rank-deficiency is NOT a kill condition (Vinciguerra r=4,t=4,N=7 has rk=28/31, r=5,t=4,N=9 has rk=60/71, N9-B prog4reg_t6_x13 has rk=108/123, all SOLVABLE=True); must test augmented consistency rk([A|e_{x^N}]) == rk(A)",
                "N9-B attack_unipotent_5step.py:144 had S = S*E instead of S = E*S",
            ],
            "three_prime_audits": m2,
        },
        "deliverable_3_complexity_bridge": {
            "catalytic_streaming_F_D": {
                "moves_fixed_r_exponent": True,
                "moves_qualitative_asymptotic_class": False,
                "obstruction": "Vinciguerra already achieves O_eps(D^eps) passes for all eps>0; linear D_r(t)=O(r*t) forces exponential register multiplier r(eps)=Omega(4^{1/eps})",
                "needed_primitive": "Super-linear D_r^{pass}(t) = r^{omega(1)} or 2^{Omega(r)} at fixed t",
            },
            "non_commutative_matrix_powering": {
                "moves_fixed_scalar_degree_exponent": True,
                "moves_NC_logn_loglogn_in_CL": False,
                "obstruction": "Commutative l_A(z) lift uses Theta(m^{2 w_max}) scalars (or Theta(r*m^{2N}) if nonlinear shear cycles); staying poly(m) forces w_max=O(1). Whether multi-register low-weight programs push eps->0 at fixed w_max (the eps_w* question) is OPEN.",
                "needed_primitive": "Genuinely non-commutative M_m(K)-register programs X^k in RP^{pass}_{M_m(K)}(n^{O(1)}, O(1)) for k = 2^{Omega(log log n)}",
            },
            "cook_mertz_2024_TreeEval": {
                "claim_type": "FRAMEWORK_RELATIVE_ACCOUNTING_CHECK_NOT_A_LOWER_BOUND",
                "lean_content": "cook_mertz_stack_invariance / cook_mertz_time_superpoly are elementary Nat monotonicity-of-powers facts; the complexity meaning lives in informal modelling hypotheses about the Cook-Mertz recursion",
                "moves_space_bound": False,
                "moves_time_bound": False,
                "obstruction": "Logarithmic stack-index invariance h*log2(C*b^eps) = eps*h*log2(b) + O(h) = Theta(h log b) = Theta(log n * log log n) for EVERY fixed eps > 0; plus univariate x^N vs arbitrary s-variable table f_v: {0,1}^{db} -> {0,1}^b",
                "needed_primitive": "Multivariate simultaneous-access passive programs P(x_1..x_s) in RP^{pass}_R(O(s), O(s)) with O(1) simultaneous calls to all s variables",
            },
            "williams_stoc_2025_time_space": {
                "claim_type": "FRAMEWORK_RELATIVE_ACCOUNTING_CHECK_NOT_A_LOWER_BOUND",
                "lean_content": "williams_am_gm_sqrt_barrier is elementary AM-GM (T <= b*h -> 4*T <= (b+h)^2); it constrains only Williams' specific block-tree accounting, not TIME vs SPACE in general",
                "moves_sqrt_t_log_t": False,
                "moves_t_half_exponent_even_if_TreeEval_in_L": False,
                "obstruction": "Within Williams' block-recursion accounting only: (i) stack-log invariance keeps beta(b)=Theta(log b) -> Theta(sqrt(T log T)) and r*eps(r) increases with r; (ii) AM-GM block-height duality T <= b*h implies 4*T <= (b+h)^2 => b+h >= 2*sqrt(T) even if TreeEval in L",
                "needed_primitive": "Shaving sqrt(log T) requires TreeEval in L; breaking T^{1/2} requires breaking b*h = T block-height duality itself",
            },
        },
        "stage_n10_closure_corrections": {
            "source": "strategist adversarial audit, board #28",
            "framework_relative_accounting_checks": ["williams_am_gm_sqrt_barrier", "williams_weighted_am_gm", "williams_log_factor_lower_bound", "cook_mertz_stack_invariance", "cook_mertz_time_superpoly"],
            "genuine_theorems": ["affine_passive_degree_bound", "heisenberg_coboundary_deficit", "TheoryBridge.ModelAudit (STame_{r-1}(K) model audit)"],
            "retracted_wording": ["PROVABLY NO", "Double-Steel Wall", "sealing the T^{1/2} exponent unconditionally"],
        },
        "lean_4_35_verification": m3,
        "total_runtime_sec": round(time.time() - t0, 2),
        "verdict": "ALL_CHECKS_PASSED_FAIL_0",
    }

    out_path = ROOT / "evidence_t1_theory.json"
    out_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== ALL CHECKS PASSED (FAIL = 0) in {evidence['total_runtime_sec']}s! Wrote {out_path.name} ===")


if __name__ == "__main__":
    main()
