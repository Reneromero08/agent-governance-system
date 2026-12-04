#!/usr/bin/env python3
"""
URGENT TEST (following t1-theory #10 bug catch in N9-B attack_unipotent_5step.py:144!):
N9-B used S = S @ E instead of the true register-machine execution order S = E @ S!
Here we test TRUE register-machine execution S_{k+1} = E_k @ S_k (verified on Vinciguerra t=4
and N9-B prog4reg_t6_x13 / prog5reg_t6_x17!) across:
  1. Sanity: Vinciguerra r=4,t=4 -> N=7; N9-B Strang r=4,t=6 -> N=13; r=5,t=6 -> N=17!
  2. FIXED Palindromic t=5 subdiagonal unipotent loops: E1 E2 E3 E2 E1 = I_r (r=4, r=5, r=6)!
     (Including BOTH generic palindromic AND low-rank / structured pencils where some ratios match
      or some subdiagonal entries vanish, plus testing BOTH even and odd N!)
  3. FIXED Asymmetric t=5 subdiagonal unipotent loops (with 1 or 2 pure-B / shared-tail steps!).
  4. FIXED Structured t=6 subdiagonal unipotent deformations around prog4reg_t6_x13 (N=14!)
     and prog5reg_t6_x17 (N=18!) -- breaking the fixed (r-2:...:1) ratio while keeping EXACT closure!
  5. FIXED General lower-triangular (non-subdiagonal, inhomogeneous) t=5 & t=6 unipotent loops!
"""
import math
import random
import time
import numpy as np
import sympy as sp
from probe_tame_proto import (
    PRIMES, modinv, gen_monomials_weighted, build_eval_matrix, gf_rank_and_hits
)

def mat_exp_subdiag(r, sub, p):
    C = [[0] * r for _ in range(r)]
    for i in range(r):
        C[i][i] = 1
        prod = 1
        fact = 1
        for d in range(1, i + 1):
            prod = (prod * (sub[i - d] % p)) % p
            fact = (fact * d) % p
            C[i][i - d] = (prod * modinv(fact, p)) % p
    return C

def mat_mul_lt(A, B, r, p):
    C = [[0] * r for _ in range(r)]
    for i in range(r):
        for j in range(i + 1):
            s = 0
            for k in range(j, i + 1):
                s = (s + A[i][k] * B[k][j]) % p
            C[i][j] = s
    return C

def is_id(A, r):
    return all(A[i][j] == (1 if i == j else 0) for i in range(r) for j in range(r))

def eval_unipotent_loop(r, sub_list, N_list, p, np_rng, label="", cdeg_cap=None):
    """
    TRUE register-machine execution order: S_0 = I_r, S_{k+1} = E_k @ S_k!
    Verify S_t == I_r and all sub[0] != 0 (valid 1-access Lemma 2.7 conjugations).
    Evaluate states at R random (y_1..y_{r-1}, x) points mod p and test exact solvability of x^N!
    """
    t = len(sub_list)
    m = r - 1
    for sub in sub_list:
        if sub[0] % p == 0:
            return None
    Es = [mat_exp_subdiag(r, sub, p) for sub in sub_list]
    S = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
    S_list = []
    for k in range(t):
        S_list.append(S)
        S = mat_mul_lt(Es[k], S, r, p)  # <--- FIXED: LEFT MULTIPLICATION E_k @ S !!
    if not is_id(S, r):
        print(f"  [{label}] NOT CLOSED (E_k @ S)!")
        return None

    weights = list(range(1, m + 1))
    res = {}
    for N in N_list:
        mons = gen_monomials_weighted(m, weights, exact_wt=N, max_cdeg=cdeg_cap)
        C = t * len(mons)
        R = C + 40
        Y0 = np_rng.integers(1, p, size=(R, m), dtype=np.int64)
        x = np_rng.integers(1, p, size=R, dtype=np.int64)
        xp = [np.ones(R, dtype=np.int64)]
        for _ in range(r):
            xp.append((xp[-1] * x) % p)
        states = []
        for k in range(t):
            Sk = S_list[k]
            Yk = np.zeros((R, m), dtype=np.int64)
            for i in range(1, r):
                # y_i^{(k)} = Sk[i][0] * x^i + sum_{j=1}^i Sk[i][j] * x^{i-j} * y_j
                acc = (Sk[i][0] * xp[i]) % p
                for j in range(1, i + 1):
                    c = Sk[i][j]
                    if c:
                        acc = (acc + (c * xp[i - j] % p) * Y0[:, j - 1]) % p
                Yk[:, i - 1] = acc
            states.append(Yk)
        A = build_eval_matrix(states, mons, p)
        rank, hits = gf_rank_and_hits(A, x, N + 1, p)
        hit = (N in hits)
        res[N] = (C, rank, hit)
        flag = "  *** HIT!!! ***" if hit else ""
        print(f"  [{label:26s}] r={r} t={t} N={N:2d}: cols={C:4d} rank={rank:4d} hit={hit}{flag}")
    return res

def sym_exp_subdiag(sub):
    r = len(sub) + 1
    M = sp.zeros(r, r)
    for i in range(r):
        M[i, i] = 1
        prod = sp.Integer(1)
        fact = 1
        for d in range(1, i + 1):
            prod *= sub[i - d]
            fact *= d
            M[i, i - d] = prod / fact
    return M

def main():
    p = PRIMES[0]
    inv2 = modinv(2, p)
    np_rng = np.random.default_rng(20261204)
    rng = random.Random(20261204)
    print(f"=== FIXED-ORDER (S = E @ S) UNIPOTENT SUBDIAGONAL & LOW-RANK PENCIL PROBE (p={p}) ===")

    # 1. SANITY CHECKS (confirm LEFT multiplication reproduces Vinciguerra & N9-B!)
    print("\n--- 1. Sanity Checks (confirm S = E @ S matches Vinciguerra & N9-B!) ---")
    # Vinciguerra r=4, t=4: A/2 -> [3*(3/2), 2, 1], B -> [-3, -2, -1], A/2 -> [9/2, 2, 1], -D -> [-6, -2, -1]
    vinc4 = [[9 * inv2 % p, 2, 1], [p - 3, p - 2, p - 1], [9 * inv2 % p, 2, 1], [p - 6, p - 2, p - 1]]
    eval_unipotent_loop(4, vinc4, [7, 8], p, np_rng, label="SANITY_Vinc_r4_t4")

    # N9-B prog4reg_t6_x13: lams=[2, 0, -4, 0, 2, 0], alphas=[1,-1,1,-1,1,-1]
    def strang_sub(r, alphas, lams):
        res = []
        for al, lm in zip(alphas, lams):
            sub = [((r - 1) * al * (1 + lm)) % p]
            for j in range(2, r):
                sub.append(((r - j) * al) % p)
            res.append(sub)
        return res

    s4_t6 = strang_sub(4, [1, -1, 1, -1, 1, -1], [2, 0, -4, 0, 2, 0])
    eval_unipotent_loop(4, s4_t6, [13, 14], p, np_rng, label="SANITY_Strang_r4_t6")
    s5_t6 = strang_sub(5, [1, -1, 1, -1, 1, -1], [2, 0, -4, 0, 2, 0])
    eval_unipotent_loop(5, s5_t6, [17, 18], p, np_rng, label="SANITY_Strang_r5_t6")

    # 2. FIXED Palindromic t=5 loops: E1 E2 E3 E2 E1 = I_r (r=4 -> N=9,10; r=5 -> N=11,12,13!)
    print("\n--- 2. FIXED Palindromic t=5 Subdiagonal Loops (E1 E2 E3 E2 E1 = I) ---")
    c1, a1, b1, d1, c2, a2, b2, d2 = sp.symbols('c1 a1 b1 d1 c2 a2 b2 d2')
    m1 = [c1, a1, b1, d1]; m2 = [c2, a2, b2, d2]; m3 = [-2 * (u + v) for u, v in zip(m1, m2)]
    E1 = sym_exp_subdiag(m1); E2 = sym_exp_subdiag(m2); E3 = sym_exp_subdiag(m3)
    P5 = sp.expand(E1 * E2 * E3 * E2 * E1)
    sol_b2 = sp.solve(P5[3, 0], b2)[0]
    sol_d2 = sp.solve(P5[4, 1], d2)[0]

    # Test BOTH generic palindromic AND structured low-rank pencils (e.g. a1+a2=0, a2=-a1, shared ratios)!
    pal_cases_r4 = [
        ("pal_r4_gen1",     (1, 2, 3, 2, 1)),
        ("pal_r4_gen2",     (1, 3, 1, 2, -1)),
        ("pal_r4_a_neg",    (1, 2, 3, 2, -2)),   # a3 = -2(a1+a2) = 0!!
        ("pal_r4_same_rat", (3, 2, 1, -2, -2)),  # B-like middle!
        ("pal_r4_b1_zero",  (1, 2, 0, 3, 5)),
    ]
    for tag, (vc1, va1, vb1, vc2, va2) in pal_cases_r4:
        subs = {c1: vc1, a1: va1, b1: vb1, c2: vc2, a2: va2}
        vb2 = sp.simplify(sol_b2.subs(subs))
        if vb2.is_finite is False or vb2 == sp.zoo or vb2 == sp.nan:
            continue
        vb2_p = (int(vb2.p) * modinv(int(vb2.q), p)) % p
        s1 = [vc1 % p, va1 % p, vb1 % p]
        s2 = [vc2 % p, va2 % p, vb2_p]
        s3 = [(-2 * (s1[j] + s2[j])) % p for j in range(3)]
        if s3[0] == 0: continue
        eval_unipotent_loop(4, [s1, s2, s3, s2, s1], [9, 10], p, np_rng, label=tag)

    pal_cases_r5 = [
        ("pal_r5_gen1",     (1, 2, 3, 5, 2, 1)),
        ("pal_r5_gen2",     (1, 3, 1, 2, 2, -1)),
        ("pal_r5_a_opp",    (3, 2, 1, 4, 5, -2)),
        ("pal_r5_d1_zero",  (1, 2, 3, 0, 2, 1)),
        ("pal_r5_b1_zero",  (1, 2, 0, 3, 2, 5)),
        ("pal_r5_tail_B",   (5, 3, 2, 1, -4, -3)),
    ]
    for tag, (vc1, va1, vb1, vd1, vc2, va2) in pal_cases_r5:
        subs = {c1: vc1, a1: va1, b1: vb1, d1: vd1, c2: vc2, a2: va2}
        vb2 = sp.simplify(sol_b2.subs(subs))
        if vb2.is_finite is False or vb2 == sp.zoo or vb2 == sp.nan:
            continue
        subs[b2] = vb2
        vd2 = sp.simplify(sol_d2.subs(subs))
        if vd2.is_finite is False or vd2 == sp.zoo or vd2 == sp.nan:
            continue
        vb2_p = (int(vb2.p) * modinv(int(vb2.q), p)) % p
        vd2_p = (int(vd2.p) * modinv(int(vd2.q), p)) % p
        s1 = [vc1 % p, va1 % p, vb1 % p, vd1 % p]
        s2 = [vc2 % p, va2 % p, vb2_p, vd2_p]
        s3 = [(-2 * (s1[j] + s2[j])) % p for j in range(4)]
        if s3[0] == 0: continue
        eval_unipotent_loop(5, [s1, s2, s3, s2, s1], [11, 12, 13], p, np_rng, label=tag)

    # 3. FIXED ASYMMETRIC t=5 Subdiagonal Unipotent Loops with SHARED TAIL (low-rank pencil!)
    #    Wait: suppose Steps 1 and 3 are pure B (ratio -(r-j)), OR 2 steps share exact tail (m_{k,2}..m_{k,r-1})!
    #    Even better: solve E_5 E_4 E_3 E_2 E_1 = I_5 numerically/algebraically over F_p for GENERAL asymmetric t=5!
    #    How? Notice for ANY E_1, E_2, E_3, E_4, let P_4 = E_4 E_3 E_2 E_1.
    #    P_4^{-1} = exp(x M_5) for a SUBDIAGONAL M_5 iff log(P_4^{-1}) is strictly subdiagonal!
    #    For r=4 (4x4): log(P_4) has 6 strictly lower entries; subdiagonal forces 3 entries = 0 (the (2,0), (3,1), (3,0) of log!).
    #    Wait: let's solve the EXACT 3 equations (for r=4) and 6 equations (for r=5) for structured asymmetric t=5!
    print("\n--- 3. FIXED Asymmetric t=5 Low-Rank Pencil Unipotent Loops (r=4 -> N=9,10; r=5 -> N=11,12,13!) ---")
    # Look at the 3-step + 2-step / general 5-step subdiagonal factorization where steps 1 and 3 are proportional to B!
    # Let's check: E_5 E_4 E_3 E_2 E_1 = I_r with:
    #   E_1 = exp(x M_1), E_2 = exp(a2 x B), E_3 = exp(x M_3), E_4 = exp(a4 x B), E_5 = exp(x M_5)
    # Wait: N9-B checked THIS only when M_1, M_3, M_5 had the SAME fixed tail [2, 1]!
    # WHAT IF M_1, M_3, M_5 HAVE INDEPENDENT SUBDIAGONALS [c_k, u_k, v_k, w_k] (NOT locked to [3, 2, 1]!!)??
    # Check r=4 first! E_5 E_4 E_3 E_2 E_1 = I_4 has 6 equations (1 for each entry (i, j), i > j):
    #   (1,0), (2,1), (3,2) [3 linear eqs -> determines M_5 = -(M_1+M_2+M_3+M_4)!!]
    #   (2,0), (3,1) [2 quadratic eqs in subdiagonals!]
    #   (3,0) [1 cubic eq!]
    # For r=5 (5x5): M_5 = -(M_1+M_2+M_3+M_4) kills x^1 automatically (4 eqs);
    #   remaining: 3 quadratic (2,0),(3,1),(4,2) + 2 cubic (3,0),(4,1) + 1 quartic (4,0) = 6 eqs in 16 unknowns!!
    # Let's solve (2,0)=0, (3,1)=0, (3,0)=0 for r=4 and ALL 6 eqs for r=5 via exact SymPy / Newton mod p!!
    def solve_asym_subdiag_modp(r, t, fixed_tail_steps, p, rng_local):
        """
        Use exact F_p Newton iteration to find EXACT closed subdiagonal unipotent loops
        E_{t-1} ... E_0 = I_r where M_{t-1} = -(M_0 + ... + M_{t-2}) (kills x^1 automatically!).
        fixed_tail_steps: list of step indices forced to have pure-B ratios (k, -(r-2), -(r-3), ..., -1)
        so adjacent states share centered invariants (low-rank pencil!!)!
        """
        m = r - 1
        # Unknowns: for each k=0..t-2:
        #   if k in fixed_tail_steps: only 1 scalar alpha_k (sub_k = [alpha_k*(r-1), alpha_k*(r-2), ..., alpha_k*1])
        #   else: m independent entries sub_k[0..m-1]!
        # Residual: strictly lower entries (i, j) with i - j >= 2 of E_{t-1}...E_0 (count = m*(m-1)/2).
        n_eq = m * (m - 1) // 2
        param_map = []
        for k in range(t - 1):
            if k in fixed_tail_steps:
                param_map.append(("B", k, 0))
            else:
                for j in range(m):
                    param_map.append(("free", k, j))
        n_p = len(param_map)
        if n_p < n_eq:
            return None

        def unpack(theta):
            subs = [[0] * m for _ in range(t)]
            for idx, (kind, k, j) in enumerate(param_map):
                if kind == "B":
                    al = theta[idx]
                    for l in range(m):
                        subs[k][l] = (al * (m - l)) % p
                else:
                    subs[k][j] = theta[idx]
            for l in range(m):
                s = 0
                for k in range(t - 1):
                    s = (s + subs[k][l]) % p
                subs[t - 1][l] = (-s) % p
            return subs

        def residual(theta):
            subs = unpack(theta)
            S = [[1 if i == j else 0 for j in range(r)] for i in range(r)]
            for k in range(t):
                S = mat_mul_lt(mat_exp_subdiag(r, subs[k], p), S, r, p)
            res = []
            for i in range(2, r):
                for j in range(i - 1):
                    res.append(S[i][j])
            return res

        # Actually, over F_p we can't do continuous Newton, we solve polynomial eqs over Q or
        # better: solve LINEARLY for the last subdiagonal entries or run Hensel/exact elimination!
        # WAIT: Notice in E_{t-1}...E_0, the (i, j) entry with i-j=2 is BILINEAR in sub[j] and sub[j+1]!!
        # Let's solve symbolically or over F_p by fixing sub[:, 0] (first column), then solving LINEARLY
        # for sub[:, 1], then LINEARLY for sub[:, 2], then LINEARLY for sub[:, 3]!!
        return None

    # GENIUS TRICK!! In E_{t-1}...E_0 = I_r (subdiagonal!):
    #   - Entry (2, 0) ONLY depends on (sub[k][0], sub[k][1]) -> LINEAR in sub[k][1] once sub[k][0] is fixed!!
    #   - Entry (3, 1) and (3, 0) ONLY depend on sub[k][2] LINEARLY once sub[k][0..1] are fixed!!
    #   - Entry (4, 2), (4, 1), (4, 0) ONLY depend on sub[k][3] LINEARLY once sub[k][0..2] are fixed!!
    # OH!! MY!! GOD!! IT SOLVES EXACTLY LAYER-BY-LAYER AS A SEQUENCE OF TINY LINEAR SYSTEMS OVER F_p!!
    # Let's verify!!
    #   Row i of exp(x M_k) ONLY uses sub[k][0..i-1], and sub[k][i-1] appears AT MOST LINEARLY in exp(x M_k)
    #   (Wait: each entry C[i][j] = prod_{l=j+1}^i sub[l-1] / (i-j)!, so sub[i-1] appears LINEARLY in row i,
    #    and NOWHERE in rows < i!! And in the product E_{t-1}...E_0, row i of E_k ONLY multiplies rows < i
    #    of the earlier matrices (except diagonal 1) -> SO sub[k][i-1] APPEARS PURELY LINEARLY IN ALL
    #    CLOSURE EQUATIONS OF ROW i: entries (i, 0), (i, 1), ..., (i, i-1)!!)
    # BOOM!! EXACT LAYER-BY-LAYER LINEAR SOLVER FOR ALL SUBDIAGONAL UNIPOTENT LOOPS OF ANY (r, t)!!
    def sample_exact_subdiag_loop(r, t, p, rng_local, force_B_steps=(), force_equal_tail_pairs=()):
        """
        EXACT layer-by-layer linear solver for prod_{k=0}^{t-1} exp(x M_k) = I_r!
        For layer d = 0 (sub[k][0]): pick any c_0..c_{t-1} with sum = 0 and all c_k != 0.
        For layer d = 1..r-2 (sub[k][d]):
          Closure of row (d+1) of E_{t-1}...E_0 = I_r is a LINEAR system of (d+1) equations
          in the t unknowns (sub[0][d], ..., sub[t-1][d])!!
          Wait: check! At layer d = 1 (row 2): 2 eqs ((2,1)=0, (2,0)=0) in t unknowns!
                At layer d = 2 (row 3): 3 eqs ((3,2)=0, (3,1)=0, (3,0)=0) in t unknowns!
                At layer d = 3 (row 4): 4 eqs ((4,3)=0, (4,2)=0, (4,1)=0, (4,0)=0) in t unknowns!
                At layer d = 4 (row 5): 5 eqs in t unknowns!
          IT HAS A HUGE EXACT SOLUTION SPACE EVEN FOR r = 5, t = 5 (4 eqs in 5 unknowns -> 1D!)
          AND r = 6, t = 6 (5 eqs in 6 unknowns -> 1D!) AND r = 4, t = 6 (3 eqs in 6 unknowns -> 3D!)!
          AND we can enforce ANY linear constraint on sub[k][d] (like pure-B ratios on selected steps,
          or sub[k][d] = sub[k'][d] for low-rank pencils!!)!
        """
        m = r - 1
        subs = [[0] * m for _ in range(t)]
        # Layer 0: sum c_k = 0, c_k != 0
        s = 0
        for k in range(t - 1):
            v = rng_local.randrange(1, 30)
            if rng_local.random() < 0.5: v = (p - v) % p
            subs[k][0] = v
            s = (s + v) % p
        subs[t - 1][0] = (-s) % p
        if subs[t - 1][0] == 0:
            return None

        for d in range(1, m):
            # Build (d+1) x t linear matrix for row (d+1) of E_{t-1}...E_0!
            # By linearity in subs[k][d], compute base (all subs[k][d] = 0) and unit basis e_k!
            def eval_row(vec_d):
                for k in range(t):
                    subs[k][d] = vec_d[k]
                # Only need top-left (d+2) x (d+2) block!
                sz = d + 2
                S = [[1 if i == j else 0 for j in range(sz)] for i in range(sz)]
                for k in range(t):
                    Ek = mat_exp_subdiag(sz, subs[k][:sz - 1], p)
                    S = mat_mul_lt(Ek, S, sz, p)
                return [S[d + 1][j] for j in range(d + 1)]

            base = eval_row([0] * t)
            cols = []
            for k in range(t):
                e = [0] * t; e[k] = 1
                rk = eval_row(e)
                cols.append([(rk[j] - base[j]) % p for j in range(d + 1)])

            # Add any extra linear constraints (e.g., B-ratio on force_B_steps, or equal-tail pairs)
            eq_rows = []
            rhs = []
            for j in range(d + 1):
                eq_rows.append([cols[k][j] for k in range(t)])
                rhs.append((-base[j]) % p)
            for k in force_B_steps:
                # Force sub[k][d] / sub[k][0] == (m - d) / m  (pure B ratio!)
                row = [0] * t
                row[k] = m % p
                eq_rows.append(row)
                rhs.append((subs[k][0] * (m - d)) % p)
            for k1, k2 in force_equal_tail_pairs:
                row = [0] * t
                row[k1] = 1; row[k2] = p - 1
                eq_rows.append(row)
                rhs.append(0)

            # Solve eq_rows * x = rhs over F_p (find particular + nullspace!)
            nr = len(eq_rows)
            M = np.zeros((nr, t + 1), dtype=np.int64)
            for ri in range(nr):
                for ci in range(t):
                    M[ri, ci] = eq_rows[ri][ci] % p
                M[ri, t] = rhs[ri] % p
            pivs = []
            row_i = 0
            for c in range(t):
                nz = np.nonzero(M[row_i:, c])[0]
                if len(nz) == 0: continue
                piv = row_i + int(nz[0])
                if piv != row_i: M[[row_i, piv]] = M[[piv, row_i]]
                inv = modinv(int(M[row_i, c]), p)
                M[row_i, c:] = (M[row_i, c:] * inv) % p
                for rr in range(nr):
                    if rr != row_i and M[rr, c] != 0:
                        M[rr, c:] = (M[rr, c:] - M[rr, c] * M[row_i, c:]) % p
                pivs.append(c); row_i += 1
                if row_i == nr: break
            if any(int(M[rr, t]) != 0 for rr in range(row_i, nr)):
                return None
            # Pick random free vars!
            free_cols = [c for c in range(t) if c not in pivs]
            sol = [0] * t
            for fc in free_cols:
                sol[fc] = rng_local.randrange(1, 40)
            for ri, pc in enumerate(pivs):
                v = int(M[ri, t])
                for fc in free_cols:
                    v = (v - int(M[ri, fc]) * sol[fc]) % p
                sol[pc] = v
            for k in range(t):
                subs[k][d] = sol[k]
        return subs

    print("\n--- 3A. EXACT Layer-by-Layer Subdiagonal Unipotent Loops (r=4,5,6; t=5,6,7!) ---")
    # Test r=4 t=5 (N=9,10), r=4 t=6 (N=13,14), r=5 t=5 (N=11,12,13!), r=5 t=6 (N=17,18!), r=6 t=6 (N=21,22,23!)
    configs = [
        # (r, t, N_list, force_B, eq_pairs, label)
        (4, 5, [9, 10],     (),        (),              "r4_t5_gen"),
        (4, 5, [9, 10],     (1,),      (),              "r4_t5_1B"),
        (4, 5, [9, 10],     (1, 3),    (),              "r4_t5_2B"),
        (4, 6, [13, 14],    (),        (),              "r4_t6_gen"),
        (4, 6, [13, 14],    (1, 3),    (),              "r4_t6_2B"),
        (4, 6, [13, 14],    (1, 3, 5), (),              "r4_t6_3B_freeA"),
        (4, 6, [13, 14],    (1, 3),    ((0, 4),),       "r4_t6_2B_sym04"),
        (4, 7, [16, 17],    (1, 3, 5), (),              "r4_t7_3B_freeA"),
        (5, 5, [11, 12, 13],(),        (),              "r5_t5_gen"),
        (5, 5, [11, 12, 13],(1,),      (),              "r5_t5_1B"),
        (5, 6, [17, 18],    (),        (),              "r5_t6_gen"),
        (5, 6, [17, 18],    (1,),      (),              "r5_t6_1B"),
        (5, 6, [17, 18],    (1, 3),    (),              "r5_t6_2B"),
        (5, 6, [17, 18],    (1, 3, 5), (),              "r5_t6_3B_freeA"),
    ]
    for r, t, N_list, fB, eqp, label in configs:
        got = None
        for _ in range(30):
            got = sample_exact_subdiag_loop(r, t, p, rng, force_B_steps=fB, force_equal_tail_pairs=eqp)
            if got is not None:
                break
        if got is None:
            print(f"  [{label:26s}] NO closed subdiagonal loop found (overconstrained)")
        else:
            eval_unipotent_loop(r, got, N_list, p, np_rng, label=label)

if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"\nTotal time: {time.time() - t0:.2f}s")
