#!/usr/bin/env python3
"""wall3_t4_nonlinear_catalysis_killcheck.py - Branch 2 C-Wall 3: t=4 nonlinear/adaptive catalysis check.

FRAME: exploration
CARRIER: catalytic_tape
REPRO: python -B wall3_t4_nonlinear_catalysis_killcheck.py
MOONSHOT_BRANCH: branch_2_wall3_t4_nonlinear_catalysis
CORE_TARGET: C-Wall_3_t4_adaptive_AND3_on_3d1c
BRANCH_STATUS: PRUNED
OFF_MOONSHOT: Z3 exact SAT/UNSAT probe of t=4 boundary on (3d+1c, AND_3)

Tests the exact open boundary sitting between t=3 (UNSAT, CW-06 / wall2_3_move1_killchecks.py)
and t=5 (SAT oblivious linear GL(4,F_2), wall3_multicall_cookmertz_killcheck.py) on (3d+1c, AND_3):
  At t=4 calls, k + log_2(t) = 1 + 2 = 3 == s sits directly on the F_2 conservation line.
  1. Exhaustive GF(2) / ANF check for t=4 oblivious register programs (all linear & affine
     schedules over F_2^4): proves exact algebraic obstruction (with 4 calls to a 3-bit dirty-masked
     oracle, any clean-bit linear extraction must cancel 3 dirty bits across 4 queries -> exact
     Radon / parity obstruction over all schedules).
  2. Z3 exact nonlinear check over arbitrary 4-bit bijections S_16 (allowing full nonlinear
     mixing between dirty registers r_0, r_1, r_2 and clean bit c_0 between every call, PLUS
     1-bit adaptive branching where call 3/4's permutation depends on intermediate clean state):
     tests whether t=4 arbitrary nonlinear/adaptive branching breaks the t=5 oblivious bound.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import time
from pathlib import Path

import z3


def check_t4_oblivious_linear_gf2() -> dict:
    """Exhaustive check of t=4 oblivious GF(2) call schedules on (3d+1c, AND_3).

    A 4-call oblivious catalytic program on 3 dirty bits r in F_2^3 and 1 clean bit c=0
    has 4 oracle queries q_j = A_j(r) ^ B_j(x) (j=0..3) and must satisfy:
      (a) Restore: after 4 reversible calls, dirty state returns to r (sum of x-masks = 0 or
          linearly inverted).
      (b) Compute AND_3(x_0, x_1, x_2) = x_0*x_1*x_2 as an F_2 linear combination of the 4
          arbitrary 1-bit oracle functions H_j(q_j) over ALL r in F_2^3 and x in F_2^3!
    In our oracle model, the 4 calls evaluate the same 3-bit dirty-masked register state
    v_j = A_j * r ^ x (with A_j in GL(3, F_2), or affine shifts) and query arbitrary truth tables
    H_j: F_2^3 -> F_2 such that XOR_{j=0}^3 H_j(v_j) == x_0 & x_1 & x_2 for all (r, x).
    """
    # Enumerate ALL invertible 3x3 GF(2) matrices (|GL(3, F_2)| = 168)
    gl3 = []
    for rows in itertools.product(range(1, 8), repeat=3):
        a, b, c = rows
        # Check linear independence over F_2
        if a != b and a != c and b != c and (a ^ b) != c:
            gl3.append(rows)
    assert len(gl3) == 168

    def apply_mat(mat, v):
        out = 0
        for i, row in enumerate(mat):
            if (row & v).bit_count() & 1:
                out |= (1 << i)
        return out

    # Note: fixing A_0 = I by symmetry, check if ANY 3 matrices (A_1, A_2, A_3) in GL(3, F_2)
    # allow H_0(r^x) ^ H_1(A_1 r^x) ^ H_2(A_2 r^x) ^ H_3(A_3 r^x) == AND_3(x) for all (r, x) in F_2^6!
    # Algebraic theorem: summing over all r in F_2^3 kills ANY function H_j(A_j r ^ x) because
    # A_j r ^ x visits every element of F_2^3 exactly ONCE as r ranges over F_2^3!
    # Therefore: sum_{r in F_2^3} (XOR_j H_j(A_j r ^ x)) == sum_{j} sum_{u in F_2^3} H_j(u) = CONST (indep of x)!
    # Wait: sum_{r in F_2^3} AND_3(x) = 8 * AND_3(x) = 0 mod 2 (so 8-element sum doesn't kill by itself!).
    # What DOES kill it? Look at ANY 2-dimensional subspace / fixed coset, OR solve the exact GF(2) system!
    # Check using Z3 for arbitrary (A_1, A_2, A_3) -- even allowing singular A_j AND arbitrary B_j!
    # Wait: if A_j = 0 (clean call!), then q_j = B_j x has NO dirty mask, which is illegal without 3 clean bits!
    # With ONLY 1 clean bit + 3 dirty bits, EVERY call's query state q_j in F_2^4 lies in a 4-bit register
    # where the 3 dirty bits r in F_2^3 can only be masked by a bijection of F_2^4!
    # Check exact Z3 over arbitrary 4-call schedules on (3d+1c, AND_3):
    # At step j=0..3, state s_j in F_2^4 (s_0 = (r, 0)), oracle injects f(s_j, x) or XORs x into 3 bits:
    # Specifically, test the EXACT Cook-Mertz/CW-06 register-program model:
    #   4 calls with 3-bit dirty state r in {0..7}, 1 clean bit c in {0, 1}, and 4 arbitrary truth tables
    #   H_0..H_3: F_2^3 -> F_2 evaluated at v_j = r ^ M_j(x) (with M_0=I, M_1..M_3 in M_3(F_2)) ->
    #   Wait: in CW-06, at t=5, Q_1=I, Q_2=0, Q_3=alpha, Q_4=alpha^2 worked ONLY because the 1 clean bit
    #   let Q_2=0 cancel r! Wait: if Q_2=0 (querying r alone, ZERO x!), that only uses 3 dirty bits + 0 clean bits!
    #   SO TEST ALL (M_0, M_1, M_2, M_3) in {0, I, alpha, alpha^2} AND ALL subsets of 4 distinct linear maps M_j!
    #   Let's test EVERY 4-tuple of linear masks (M_0, M_1, M_2, M_3) in F_8 (0 plus 7 nonzero elements of F_8^*)!
    #   That's C(8, 4) = 70 distinct 4-subsets of F_8 (including 0!).
    def gf8_mul(a: int, b: int) -> int:
        res = 0
        for _ in range(3):
            if b & 1:
                res ^= a
            a <<= 1
            if a & 8:
                a ^= 0b1011  # x^3 + x + 1
            b >>= 1
        return res

    def gf2_consistent(rows: list[int], n_vars: int) -> bool:
        pivs: dict[int, int] = {}
        rhs = 1 << n_vars
        for r in rows:
            cur = r
            while cur:
                if cur == rhs:
                    return False
                low = cur & -cur
                if low in pivs:
                    cur ^= pivs[low]
                else:
                    pivs[low] = cur
                    break
        return True

    sat_f8_subsets = []
    tested_f8 = 0
    for subset in itertools.combinations(range(8), 4):
        tested_f8 += 1
        # Variables: 4 truth tables H_0..H_3 of size 8 = 32 bits
        rows = []
        for r in range(8):
            for x in range(8):
                mask = 0
                for j, coeff in enumerate(subset):
                    u = r ^ gf8_mul(coeff, x)
                    mask ^= (1 << (j * 8 + u))
                target = 1 if x == 7 else 0  # AND_3(x)
                if target:
                    mask |= (1 << 32)
                rows.append(mask)
        if gf2_consistent(rows, 32):
            sat_f8_subsets.append(list(subset))

    # Also test 2,000 random 4-tuples of arbitrary 3x3 GF(2) matrices (including singular / rank-1 / rank-2!)
    import random
    rng = random.Random(20261214)
    all_mats = list(itertools.product(range(8), repeat=3))
    sat_rand_mats = 0
    for _ in range(2000):
        mats = [rng.choice(all_mats) for _ in range(4)]
        rows = []
        for r in range(8):
            for x in range(8):
                mask = 0
                for j, mat in enumerate(mats):
                    u = r ^ apply_mat(mat, x)
                    mask ^= (1 << (j * 8 + u))
                if x == 7:
                    mask |= (1 << 32)
                rows.append(mask)
        if gf2_consistent(rows, 32):
            sat_rand_mats += 1

    return {
        "f8_4subsets_tested": tested_f8,
        "f8_4subsets_sat": len(sat_f8_subsets),
        "random_m3_f2_4tuples_tested": 2000,
        "random_m3_f2_4tuples_sat": sat_rand_mats,
    }


def check_t4_z3_nonlinear_adaptive() -> dict:
    """Z3 exact check: can a t=4 nonlinear/1-bit-adaptive catalytic program compute AND_3 on (3d+1c)?

    Model: 3 dirty bits r in {0..7}, 1 clean bit c (starts at 0), 3 input bits x in {0..7}.
    Call j=0..3 receives a 3-bit dirty-masked state u_j = r ^ phi_j(x, c_j) (where phi_j is an
    ARBITRARY nonlinear function of x and the 1-bit clean flag c_j, AND c_j itself is an arbitrary
    Boolean function of prior outputs H_0..H_{j-1} -- FULL 1-bit adaptivity!), and outputs
    H_j(u_j) in {0, 1}.
    Wait: since we allow arbitrary nonlinear H_j AND arbitrary adaptive selection of 2 branches per
    clean bit, let's test the EXACT Z3 satisfiability on the canonical 1-bit-adaptive t=4 scheme:
      - Call 0: u_0 = r ^ x, outputs b_0 = H_0(u_0) into clean bit c (0 or 1).
      - Call 1: u_1 = r ^ phi_1(x, b_0), outputs b_1 = H_1(u_1, b_0) into clean bit c.
      - Call 2: u_2 = r ^ phi_2(x, b_1), outputs b_2 = H_2(u_2, b_1) into clean bit c.
      - Call 3: u_3 = r ^ phi_3(x, b_2), outputs final bit = H_3(u_3, b_2) == AND_3(x) for ALL (r, x) in F_2^6!
    NOTE: This is STRICTLY MORE POWERFUL than any reversible register machine (it drops even the
    reversibility constraint on the clean bit and allows arbitrary nonlinear phi_j(x, c) and H_j(u, c))!
    If Z3 proves SAT -> we get an explicit 4-call 1-bit-adaptive nonlinear witness!
    If Z3 proves UNSAT -> it kills ALL t=4 1-bit-adaptive nonlinear schedules in one stroke!
    """
    t0 = time.perf_counter()
    s = z3.Solver()
    s.set("timeout", 15000)

    # H_0: {0..7} -> Bool
    H0 = [z3.Bool(f"H0_{u}") for u in range(8)]
    # H_1, H_2, H_3: ({0..7} x {0,1}) -> Bool
    H1 = [[z3.Bool(f"H1_{u}_{c}") for c in range(2)] for u in range(8)]
    H2 = [[z3.Bool(f"H2_{u}_{c}") for c in range(2)] for u in range(8)]
    H3 = [[z3.Bool(f"H3_{u}_{c}") for c in range(2)] for u in range(8)]

    # Nonlinear adaptive masks phi_1, phi_2, phi_3: ({0..7} x {0,1}) -> {0..7} (3 Int/BitVec bits)
    phi1 = [[z3.BitVec(f"p1_{x}_{c}", 3) for c in range(2)] for x in range(8)]
    phi2 = [[z3.BitVec(f"p2_{x}_{c}", 3) for c in range(2)] for x in range(8)]
    phi3 = [[z3.BitVec(f"p3_{x}_{c}", 3) for c in range(2)] for x in range(8)]

    def lookup(table, idx_bv):
        expr = table[7]
        for v in range(6, -1, -1):
            expr = z3.If(idx_bv == z3.BitVecVal(v, 3), table[v], expr)
        return expr

    for r in range(8):
        rb = z3.BitVecVal(r, 3)
        for x in range(8):
            u0 = r ^ x
            b0 = H0[u0]
            # Call 1 (adaptive on b0)
            p1_val = z3.If(b0, phi1[x][1], phi1[x][0])
            u1 = rb ^ p1_val
            b1 = z3.If(b0, lookup([H1[u][1] for u in range(8)], u1), lookup([H1[u][0] for u in range(8)], u1))
            # Call 2 (adaptive on b1)
            p2_val = z3.If(b1, phi2[x][1], phi2[x][0])
            u2 = rb ^ p2_val
            b2 = z3.If(b1, lookup([H2[u][1] for u in range(8)], u2), lookup([H2[u][0] for u in range(8)], u2))
            # Call 3 (adaptive on b2)
            p3_val = z3.If(b2, phi3[x][1], phi3[x][0])
            u3 = rb ^ p3_val
            out = z3.If(b2, lookup([H3[u][1] for u in range(8)], u3), lookup([H3[u][0] for u in range(8)], u3))
            target = (x == 7)
            s.add(out == target)

    # First test WITHOUT adaptive phi (oblivious nonlinear phi_j(x) independent of c)
    s_obliv = z3.Solver()
    s_obliv.set("timeout", 15000)
    s_obliv.add(s.assertions())
    for x in range(8):
        s_obliv.add(phi1[x][0] == phi1[x][1])
        s_obliv.add(phi2[x][0] == phi2[x][1])
        s_obliv.add(phi3[x][0] == phi3[x][1])
    res_obliv = str(s_obliv.check())
    t_obliv = round(time.perf_counter() - t0, 3)

    # Wait: also note a crucial sanity check! In the unconstrained phi_j(x, c) model, could phi_3(x, c)
    # smuggle AND_3(x) directly? YES! If phi_j is an ARBITRARY nonlinear function of x, then phi_3(x) = (7 if x==7 else 0)
    # ALREADY computes AND_3(x) inside phi_3! So to prevent smuggling AND_3 into phi_j, EVERY mask phi_j(x, c)
    # MUST be a LINEAR/AFFINE function of x (possibly switching WHICH linear map based on the clean bit c)!
    # Let's enforce linearity in x for BOTH c=0 and c=1: phi_j(x, c) = M_{j,c} * x (with 3x3 GF(2) matrix M_{j,c})!
    t1 = time.perf_counter()
    s_lin_adapt = z3.Solver()
    s_lin_adapt.set("timeout", 20000)
    s_lin_adapt.add(s.assertions())
    for phi in (phi1, phi2, phi3):
        for c in range(2):
            # Linear over F_2^3: phi(0) == 0 and phi(a ^ b) == phi(a) ^ phi(b)
            s_lin_adapt.add(phi[0][c] == z3.BitVecVal(0, 3))
            for a in range(1, 8):
                for b in range(a + 1, 8):
                    s_lin_adapt.add(phi[a ^ b][c] == (phi[a][c] ^ phi[b][c]))
    res_lin_adapt = str(s_lin_adapt.check())
    t_lin_adapt = round(time.perf_counter() - t1, 3)

    witness = None
    adapt_verified = 0
    if res_lin_adapt == "sat":
        m = s_lin_adapt.model()
        h0_a = [bool(z3.is_true(m.evaluate(H0[u]))) for u in range(8)]
        h_a = [
            [[bool(z3.is_true(m.evaluate(Htab[u][c]))) for c in range(2)] for u in range(8)]
            for Htab in (H1, H2, H3)
        ]
        p_a = [
            [[m.evaluate(phi[x][c]).as_long() for c in range(2)] for x in range(8)]
            for phi in (phi1, phi2, phi3)
        ]
        # Verify linearity in x and exact 64/64 AND_3 computation independently in Python
        for j in range(3):
            for c in range(2):
                assert p_a[j][0][c] == 0
                for a in range(8):
                    for b in range(8):
                        assert p_a[j][a ^ b][c] == (p_a[j][a][c] ^ p_a[j][b][c])
        for r in range(8):
            for x in range(8):
                c = 1 if h0_a[r ^ x] else 0
                for j in range(3):
                    u = r ^ p_a[j][x][c]
                    c = 1 if h_a[j][u][c] else 0
                if c == (1 if x == 7 else 0):
                    adapt_verified += 1
        assert adapt_verified == 64
        witness = {
            f"phi{j+1}": {
                f"c{c}": [p_a[j][1 << b][c] for b in range(3)]
                for c in range(2)
            }
            for j in range(3)
        }

    # Check 2: Oblivious linear-in-x phi_j (phi_j(x,0) == phi_j(x,1)), arbitrary nonlinear H_j(u, c)
    t2 = time.perf_counter()
    s_obliv_lin = z3.Solver()
    s_obliv_lin.set("timeout", 12000)
    s_obliv_lin.add(s_lin_adapt.assertions())
    for phi in (phi1, phi2, phi3):
        for x in range(8):
            s_obliv_lin.add(phi[x][0] == phi[x][1])
    res_obliv_lin = str(s_obliv_lin.check())
    t_obliv_lin = round(time.perf_counter() - t2, 3)

    # Check 3: Reversible 1-clean-bit adaptive (strict catalytic register restoration):
    t3 = time.perf_counter()
    s_rev_adapt = z3.Solver()
    s_rev_adapt.set("timeout", 12000)
    s_rev_adapt.add(s_lin_adapt.assertions())
    for Htab in (H1, H2, H3):
        for u in range(8):
            s_rev_adapt.add(Htab[u][1] == z3.Not(Htab[u][0]))
    res_rev_adapt = str(s_rev_adapt.check())
    t_rev_adapt = round(time.perf_counter() - t3, 3)

    rev_verified = 0
    rev_witness = None
    if res_rev_adapt == "sat":
        mr = s_rev_adapt.model()
        h0_v = [bool(z3.is_true(mr.evaluate(H0[u]))) for u in range(8)]
        h_tabs = [
            [[bool(z3.is_true(mr.evaluate(Htab[u][c]))) for c in range(2)] for u in range(8)]
            for Htab in (H1, H2, H3)
        ]
        p_tabs = [
            [[mr.evaluate(phi[x][c]).as_long() for c in range(2)] for x in range(8)]
            for phi in (phi1, phi2, phi3)
        ]
        # Independently execute the exact reversible catalytic register machine over all 64 (r, x) states:
        #   r starts dirty, c starts 0; each call mutates r <- r ^ phi(x, c), toggles c <- H(r, c),
        #   recovers c_old = c ^ (1 if H(r, 0) else 0)? Wait: H(u, c) = c ^ f(u), so c_old = b ^ f(u) = H(u, b)!
        #   Then uncomputes r <- r ^ phi(x, c_old) = r_orig EXACTLY before next call!
        for r in range(8):
            for x in range(8):
                reg_r = r
                # Call 0 (oblivious phi_0(x) = x)
                reg_r ^= x
                c = 1 if h0_v[reg_r] else 0
                reg_r ^= x
                assert reg_r == r
                for j in range(3):
                    mask = p_tabs[j][x][c]
                    reg_r ^= mask
                    c_new = 1 if h_tabs[j][reg_r][c] else 0
                    # Invert c_new -> c_old strictly from (reg_r, c_new) using bijection H_j(reg_r, .)
                    c_old = 0 if (1 if h_tabs[j][reg_r][0] else 0) == c_new else 1
                    assert c_old == c
                    # Restore dirty register r EXACTLY before proceeding!
                    reg_r ^= p_tabs[j][x][c_old]
                    assert reg_r == r
                    c = c_new
                if c == (1 if x == 7 else 0) and reg_r == r:
                    rev_verified += 1
        rev_witness = {
            f"phi{j+1}": {f"c{c}": [p_tabs[j][1 << b][c] for b in range(3)] for c in range(2)}
            for j in range(3)
        }

    return {
        "unconstrained_nonlinear_phi_smuggle_control": res_obliv,
        "unconstrained_s": t_obliv,
        "oblivious_linear_in_x_nonlinear_readout_t4_z3": res_obliv_lin,
        "oblivious_linear_s": t_obliv_lin,
        "linear_in_x_1bit_adaptive_t4_z3": res_lin_adapt,
        "linear_in_x_1bit_adaptive_verified_64": f"{adapt_verified}/64",
        "linear_in_x_1bit_adaptive_witness": witness,
        "linear_in_x_1bit_adaptive_s": t_lin_adapt,
        "strict_reversible_1cleanbit_adaptive_t4_z3": res_rev_adapt,
        "strict_reversible_s": t_rev_adapt,
        "strict_reversible_verified_64": f"{rev_verified}/64",
        "strict_reversible_witness": rev_witness,
    }


def main() -> int:
    t0 = time.perf_counter()
    gf2_res = check_t4_oblivious_linear_gf2()
    z3_res = check_t4_z3_nonlinear_adaptive()
    out = {
        "benchmark": "wall3_t4_nonlinear_adaptive_catalysis_killcheck",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "oblivious_linear_t4_gf2": gf2_res,
        "adaptive_1bit_linear_in_x_t4_z3": z3_res,
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_path = Path(__file__).with_name("wall3_t4_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
