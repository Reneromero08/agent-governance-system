"""
Stage N11-C Standalone Independent Verifier: verify_n11_f2cal.py

Independently verifies ALL claims in evidence_n11_f2cal.json and FINDINGS_N11_F2CAL.md:
  1. Exhaustive independent re-simulation of EVERY 2-block SAT witness over ALL
     2^(r + 2b) initial (R, O, y, z) assignments (checking bijection validity of U_k,
     strict passivity, exact schedule counts (t_y, t_z), exact matrix ranks for 'full'
     mode, exact catalytic reset R_final == R_init, and exact O_final == O_init ^ P(y,z)).
  2. Exhaustive independent re-simulation of EVERY single-block AND_s SAT witness
     over ALL 2^(r + s) initial (R, O, x) assignments.
  3. Exhaustive independent re-verification of ALL 15 Cook-Mertz over F_q (q=5,7,11)
     positive controls (checking catalytic reset + exact polynomial output).
  4. Independent exhaustive verification of the Universal b=2 w=5 (r=6), (4,4)
     16/16 monomial span and the closed-form Disjoint-Block F_2 Interpolation Theorem
     for d=2 (w=4, t=3) and d=3 (w=9, t=4).
  5. Independent Kissat 4.0.4 re-verification (with DRAT proof emission check) on
     representative UNSAT negative controls and gate-class boundary proofs.
  6. Pure ASCII check across all text/code/json/md artifacts in this directory.

Prints "FAIL = 0" and exits 0 iff every check passes.
"""

import json
import os
import subprocess
import sys
import tempfile
import numpy as np

DIR = os.path.dirname(os.path.abspath(__file__))


def indep_rank_f2(mat, w, b):
    rows = []
    for i in range(w):
        rv = 0
        for j in range(b):
            if mat[i][j] & 1:
                rv |= 1 << j
        rows.append(rv)
    rk = 0
    for col in range(b):
        piv = None
        for idx in range(rk, w):
            if (rows[idx] >> col) & 1:
                piv = idx
                break
        if piv is not None:
            rows[rk], rows[piv] = rows[piv], rows[rk]
            for idx in range(w):
                if idx != rk and ((rows[idx] >> col) & 1):
                    rows[idx] ^= rows[rk]
            rk += 1
    return rk


def indep_sim_2block(wit, tt):
    """Completely standalone exhaustive simulation of a 2-block passive F_2 witness."""
    b = wit["b"]
    w = wit["w"]
    r = wit["r"]
    t_y = wit["t_y"]
    t_z = wit["t_z"]
    T = wit["T"]
    sched = wit["schedule"]
    A_mats = wit["A_mats"]
    U_tables = wit["U_tables"]
    F_tables = wit["F_tables"]
    direct_out = wit.get("direct_out")
    amode = wit["access_mode"]

    if r != w + 1 or T != t_y + t_z or len(sched) != T:
        return False, 1, 0, "parameter_mismatch"
    if sched.count("Y") != t_y or sched.count("Z") != t_z:
        return False, 1, 0, "schedule_count_mismatch"
    if len(A_mats) != T or len(F_tables) != T or len(U_tables) != max(0, T - 1):
        return False, 1, 0, "table_length_mismatch"

    M = 1 << w
    NB = 1 << b
    if len(tt) != NB * NB:
        return False, 1, 0, "tt_length_mismatch"

    # Check access matrix ranks
    for k, mat in enumerate(A_mats):
        if len(mat) != w or any(len(row) != b for row in mat):
            return False, 1, 0, f"A_shape_{k}"
        rk = indep_rank_f2(mat, w, b)
        if amode == "full" and rk != b:
            return False, 1, 0, f"rank_not_full_step_{k}_got_{rk}"

    # Check U_tables are bijections and compute U_end = (U_{T-2} o ... o U_0)^{-1}
    for k, tbl in enumerate(U_tables):
        if len(tbl) != M or set(tbl) != set(range(M)):
            return False, 1, 0, f"U_not_bijection_{k}"

    comp = list(range(M))
    for tbl in U_tables:
        comp = [tbl[x] for x in comp]
    U_end = [0] * M
    for x, yv in enumerate(comp):
        U_end[yv] = x

    # Check F_tables lengths
    for k, ft in enumerate(F_tables):
        if len(ft) != M:
            return False, 1, 0, f"F_len_{k}"

    # Precompute A_k(vec)
    A_img = []
    for k in range(T):
        arr = [0] * NB
        mat = A_mats[k]
        for vec in range(NB):
            out = 0
            for i in range(w):
                bit = 0
                for j in range(b):
                    if (mat[i][j] & 1) and ((vec >> j) & 1):
                        bit ^= 1
                if bit:
                    out |= 1 << i
            arr[vec] = out
        A_img.append(arr)

    fail = 0
    total = 0
    for y in range(NB):
        for z in range(NB):
            target = tt[(y << b) | z] & 1
            d_out = 0
            if direct_out is not None:
                for j in range(b):
                    if (direct_out["c_y"][j] & 1) and ((y >> j) & 1):
                        d_out ^= 1
                    if (direct_out["c_z"][j] & 1) and ((z >> j) & 1):
                        d_out ^= 1
            for r0 in range(M):
                for o0 in (0, 1):
                    total += 1
                    R = r0
                    O = o0 ^ (F_tables[0][R] & 1)
                    for k in range(T):
                        vec = y if sched[k] == "Y" else z
                        R ^= A_img[k][vec]
                        if k < T - 1:
                            O ^= F_tables[k + 1][R] & 1
                            R = U_tables[k][R]
                    R = U_end[R]
                    O ^= d_out
                    if R != r0 or O != (o0 ^ target):
                        fail += 1

    expected_total = 1 << (r + 2 * b)
    if total != expected_total:
        return False, fail + 1, total, "state_count_mismatch"
    return (fail == 0), fail, total, "ok"


def indep_sim_1block(wit, tt):
    """Completely standalone exhaustive simulation of a 1-block passive F_2 witness."""
    s = wit["s"]
    w = wit["w"]
    r = wit["r"]
    t = wit["t"]
    A_mats = wit["A_mats"]
    U_tables = wit["U_tables"]
    F_tables = wit["F_tables"]
    amode = wit["access_mode"]
    M = 1 << w
    NX = 1 << s

    if r != w + 1 or len(A_mats) != t or len(F_tables) != t or len(U_tables) != max(0, t - 1):
        return False, 1, 0, "param_mismatch"
    for k, mat in enumerate(A_mats):
        if amode == "full" and indep_rank_f2(mat, w, s) != s:
            return False, 1, 0, f"rank_not_full_{k}"
    for k, tbl in enumerate(U_tables):
        if len(tbl) != M or set(tbl) != set(range(M)):
            return False, 1, 0, f"not_bijection_{k}"

    comp = list(range(M))
    for tbl in U_tables:
        comp = [tbl[x] for x in comp]
    U_end = [0] * M
    for x, yv in enumerate(comp):
        U_end[yv] = x

    A_img = []
    for k in range(t):
        arr = [0] * NX
        mat = A_mats[k]
        for x in range(NX):
            out = 0
            for i in range(w):
                bit = 0
                for j in range(s):
                    if (mat[i][j] & 1) and ((x >> j) & 1):
                        bit ^= 1
                if bit:
                    out |= 1 << i
            arr[x] = out
        A_img.append(arr)

    fail = 0
    total = 0
    for x in range(NX):
        target = tt[x] & 1
        for r0 in range(M):
            for o0 in (0, 1):
                total += 1
                R = r0
                O = o0 ^ (F_tables[0][R] & 1)
                for k in range(t):
                    R ^= A_img[k][x]
                    if k < t - 1:
                        O ^= F_tables[k + 1][R] & 1
                        R = U_tables[k][R]
                R = U_end[R]
                if R != r0 or O != (o0 ^ target):
                    fail += 1
    expected_total = 1 << (r + s)
    return (fail == 0 and total == expected_total), fail, total, "ok"


def check_cook_mertz_controls():
    """Independently re-run and verify all 15 Cook-Mertz over F_q controls."""
    sys.path.insert(0, DIR)
    from cook_mertz_fq import (
        boolean_table_to_multilinear_fq,
        build_cook_mertz_program,
        verify_cook_mertz_exhaustive,
        verify_fq_w1_product,
    )
    from sat_f2_cal import eval_truth_table

    fails = 0
    checked = 0
    for q in (5, 7, 11):
        v = verify_fq_w1_product(q)
        checked += 1
        if not v["passed"] or v["fail"] != 0:
            fails += 1

    tt_te2 = eval_truth_table(lambda y, z: 1 if (((y + 2 * z) % 4 == 3) or (y == 3 and z == 3)) else 0, b=2)
    terms_te2_f7 = boolean_table_to_multilinear_fq(tt_te2, b=2, q=7)
    cases = [
        (1, 5, [(1, (1,), (1,))]),
        (1, 7, [(1, (1,), (1,))]),
        (1, 11, [(1, (1,), (1,))]),
        (1, 5, [(1, (2,), (1,)), (2, (1,), (2,)), (3, (1,), (0,)), (4, (0,), (0,))]),
        (1, 7, [(1, (2,), (1,)), (2, (1,), (2,)), (3, (1,), (0,)), (4, (0,), (0,))]),
        (1, 11, [(1, (2,), (1,)), (2, (1,), (2,)), (3, (1,), (0,)), (4, (0,), (0,))]),
        (1, 7, [(1, (2,), (2,)), (3, (3,), (0,)), (2, (1,), (1,)), (5, (0,), (1,)), (1, (0,), (0,))]),
        (1, 11, [(1, (2,), (2,)), (3, (3,), (0,)), (2, (1,), (1,)), (5, (0,), (1,)), (1, (0,), (0,))]),
        (2, 5, [(1, (1, 0), (1, 0)), (1, (0, 1), (0, 1))]),
        (2, 7, [(1, (1, 0), (1, 0)), (1, (0, 1), (0, 1))]),
        (2, 7, [(1, (1, 1), (1, 1))]),
        (2, 7, terms_te2_f7),
    ]
    for b_val, q_val, terms in cases:
        prog = build_cook_mertz_program(terms, b=b_val, q=q_val)
        ver = verify_cook_mertz_exhaustive(prog)
        checked += 1
        if not ver["passed"] or ver["fail"] != 0:
            fails += 1
    return checked, fails


def check_universal_b2_16_monomials(ev):
    """Independently verify all 16/16 b=2 monomials on the fixed w=5(r=6), (4,4) full-rank trajectory."""
    # Extract the fixed trajectory (schedule, A_mats, U_tables) from the stored universal witness
    base_wit = None
    for rec in ev["phase2a_b1_b2"]["explicit_witnesses"]:
        if rec["label"] == "universal_b2_w5_4_4_G1_QUAD":
            base_wit = rec["witness"]
            break
    if base_wit is None:
        return 0, 1, 0

    sched = base_wit["schedule"]
    A_mats = base_wit["A_mats"]
    U_tables = base_wit["U_tables"]
    M_sys = np.zeros((512, 256), dtype=np.uint8)
    for y in range(4):
        for z in range(4):
            for r0 in range(32):
                row_i = ((y << 2) | z) * 32 + r0
                R = r0
                M_sys[row_i, R] ^= 1
                for k in range(8):
                    vec = y if sched[k] == "Y" else z
                    mat = A_mats[k]
                    out = 0
                    for ii in range(5):
                        if (mat[ii][0] & (vec & 1)) ^ (mat[ii][1] & ((vec >> 1) & 1)):
                            out |= 1 << ii
                    R ^= out
                    if k < 7:
                        M_sys[row_i, (k + 1) * 32 + R] ^= 1
                        R = U_tables[k][R]

    def solve_f2(A, b):
        m, n = A.shape
        aug = np.hstack([A.copy(), b.reshape(-1, 1).copy()])
        pivs = []
        rr = 0
        for c in range(n):
            piv = None
            for i in range(rr, m):
                if aug[i, c]:
                    piv = i
                    break
            if piv is None:
                continue
            aug[[rr, piv]] = aug[[piv, rr]]
            mask = aug[:, c] == 1
            mask[rr] = False
            aug[mask] ^= aug[rr]
            pivs.append((rr, c))
            rr += 1
        if np.any(aug[rr:, n]):
            return None
        sol = np.zeros(n, dtype=np.uint8)
        for ri, cj in pivs:
            sol[cj] = aug[ri, n]
        return sol

    monos_ok = 0
    fails = 0
    states = 0
    for mask in range(16):
        tt = [1 if ((yz & mask) == mask) else 0 for yz in range(16)]
        sol = solve_f2(M_sys, np.repeat(np.array(tt, dtype=np.uint8), 32))
        if sol is None:
            fails += 1
            continue
        wit = dict(base_wit)
        wit["F_tables"] = [sol[k * 32 : (k + 1) * 32].tolist() for k in range(8)]
        ok, fl, tot, _ = indep_sim_2block(wit, tt)
        states += tot
        if ok and fl == 0:
            monos_ok += 1
        else:
            fails += 1
    return monos_ok, fails, states


def check_disjoint_block_theorem():
    """Verify closed-form Disjoint-Block F_2 Interpolation Theorem at d=2 (w=4,t=3) and d=3 (w=9,t=4)."""
    fail2 = 0
    for r in range(16):
        a1, a2, b1, b2 = (r >> 0) & 1, (r >> 1) & 1, (r >> 2) & 1, (r >> 3) & 1
        F0 = (a1 & a2) ^ (a1 & b2) ^ (a2 & b1)
        for x in range(4):
            x1, x2 = x & 1, (x >> 1) & 1
            F1 = (a1 ^ x1) & (a2 ^ x2)
            F2 = (a1 & (b2 ^ x2)) ^ (a2 & (b1 ^ x1))
            if (F0 ^ F1 ^ F2) != (x1 & x2):
                fail2 += 1

    fail3 = 0
    for r in range(512):
        a1, a2, a3 = (r >> 0) & 1, (r >> 1) & 1, (r >> 2) & 1
        b1, b2, b3 = (r >> 3) & 1, (r >> 4) & 1, (r >> 5) & 1
        c1, c2, c3 = (r >> 6) & 1, (r >> 7) & 1, (r >> 8) & 1
        F0 = (
            (a1 & a2 & a3)
            ^ (a1 & b2 & b3) ^ (a2 & b1 & b3) ^ (a3 & b1 & b2)
            ^ (a1 & a2 & b3) ^ (a1 & a3 & b2) ^ (a2 & a3 & b1)
            ^ (a1 & b2 & c3) ^ (a1 & b3 & c2) ^ (a2 & b1 & c3)
            ^ (a2 & b3 & c1) ^ (a3 & b1 & c2) ^ (a3 & b2 & c1)
        )
        for x in range(8):
            x1, x2, x3 = x & 1, (x >> 1) & 1, (x >> 2) & 1
            F1 = (a1 ^ x1) & (a2 ^ x2) & (a3 ^ x3)
            B1, B2, B3 = b1 ^ x1, b2 ^ x2, b3 ^ x3
            F2 = (
                (a1 & B2 & B3) ^ (a2 & B1 & B3) ^ (a3 & B1 & B2)
                ^ (a1 & a2 & B3) ^ (a1 & a3 & B2) ^ (a2 & a3 & B1)
            )
            C1, C2, C3 = c1 ^ x1, c2 ^ x2, c3 ^ x3
            F3 = (
                (a1 & b2 & C3) ^ (a1 & b3 & C2) ^ (a2 & b1 & C3)
                ^ (a2 & b3 & C1) ^ (a3 & b1 & C2) ^ (a3 & b2 & C1)
            )
            if (F0 ^ F1 ^ F2 ^ F3) != (x1 & x2 & x3):
                fail3 += 1
    return fail2, fail3


def ensure_drat_checker():
    """Compile independent C99 DRAT/RUP checker drat_checker.c if needed."""
    src = os.path.join(DIR, "drat_checker.c")
    bin_p = os.path.join(DIR, "drat_checker")
    if not os.path.exists(bin_p) or os.path.getmtime(src) > os.path.getmtime(bin_p):
        proc = subprocess.run(
            ["gcc", "-O3", "-std=c99", "-Wall", "-Wextra", "-Werror", src, "-o", bin_p],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=30,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to compile drat_checker.c: {proc.stderr}")
    return bin_p


def run_drat_checker_selftests(checker_bin):
    """
    Verify drat_checker itself is NOT a rubber stamp:
      - Positive 1: valid RUP refutation of (x1) & (-x1 v x2) & (-x2) -> MUST PASS (rc=0)
      - Positive 2: valid RAT + deletion refutation on PHP/XOR gadget -> MUST PASS (rc=0)
      - Negative 1: SAT formula with fake trailing '0' -> MUST REJECT (rc!=0)
      - Negative 2: UNSAT formula with bogus non-RUP/non-RAT clause -> MUST REJECT (rc!=0)
    """
    fails = 0
    results = []
    with tempfile.TemporaryDirectory(prefix="n11_drat_st_") as td:
        tests = [
            (
                "pos_rup_chain",
                "p cnf 2 3\n1 0\n-1 2 0\n-2 0\n",
                "2 0\n0\n",
                True,
            ),
            (
                "pos_rat_and_del",
                # (1 v 2) & (-1 v 2) & (1 v -2) & (-1 v -2) -- add RAT/RUP steps + del
                "p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n",
                # Fresh var 3: (3 v 1) is RAT on pivot 3 (no active clause has -3)!
                "3 1 0\nd 3 1 0\n2 0\n-2 0\n0\n",
                True,
            ),
            (
                "neg_sat_fake_zero",
                "p cnf 2 2\n1 2 0\n-1 2 0\n",
                "0\n",
                False,
            ),
            (
                "neg_bogus_clause",
                "p cnf 2 4\n1 2 0\n-1 2 0\n1 -2 0\n-1 -2 0\n",
                # (1) is RUP here, wait use a SAT formula with bogus unit addition:
                "1 0\n-1 0\n0\n",
                None,
            ),
        ]
        # Replace neg_bogus_clause with a genuine SAT formula where adding "1 0" is invalid (neither RUP nor RAT)
        tests[3] = (
            "neg_bogus_add_non_rat",
            "p cnf 2 2\n-1 2 0\n-1 -2 0\n",
            # Adding "1 0" is NOT RUP and NOT RAT (resolving with -1 2 gives 2, not RUP!)
            "1 0\n0\n",
            False,
        )
        for name, cnf_txt, drat_txt, expect_ok in tests:
            cp = os.path.join(td, f"{name}.cnf")
            dp = os.path.join(td, f"{name}.drat")
            open(cp, "w", encoding="ascii").write(cnf_txt)
            open(dp, "w", encoding="ascii").write(drat_txt)
            p = subprocess.run([checker_bin, cp, dp], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15)
            passed = (p.returncode == 0) if expect_ok else (p.returncode != 0)
            if not passed:
                fails += 1
            results.append((name, expect_ok, p.returncode, passed))
    return results, fails


def check_key_unsat_drat():
    """
    Independently re-run Kissat 4.0.4 with ASCII DRAT emission on 6 key UNSAT boundaries,
    AND independently verify EVERY RUP/RAT/deletion step to empty clause '0' using
    our compiled standalone C99 checker drat_checker.c!
    """
    sys.path.insert(0, DIR)
    from sat_f2_cal import KISSAT_PATH, encode_2block_f2, eval_truth_table
    from sat_1block_diag import encode_1block_f2

    checker_bin = ensure_drat_checker()
    st_results, st_fails = run_drat_checker_selftests(checker_bin)

    tt_and11 = eval_truth_table(lambda y, z: (y & 1) & (z & 1), 1)
    tt_ip2 = eval_truth_table(lambda y, z: ((y & 1) & (z & 1)) ^ (((y >> 1) & 1) & ((z >> 1) & 1)), 2)
    tt_eq2 = eval_truth_table(lambda y, z: 1 if y == z else 0, 2)
    tt_and22 = eval_truth_table(lambda y, z: 1 if (y == 3 and z == 3) else 0, 2)
    tt_ip3 = eval_truth_table(
        lambda y, z: ((y & 1) & (z & 1)) ^ (((y >> 1) & 1) & ((z >> 1) & 1)) ^ (((y >> 2) & 1) & ((z >> 2) & 1)),
        3,
    )
    tt_and2_1b = [0, 0, 0, 1]

    checks = [
        ("AND_11_w2_t12_G_ALL_BIJ_lin", lambda: encode_2block_f2(tt_and11, 1, 2, 1, 2, "G_ALL_BIJ", "lin", allow_direct_output_input=True)),
        ("IP_2_w2_t12_G_ALL_BIJ_lin", lambda: encode_2block_f2(tt_ip2, 2, 2, 1, 2, "G_ALL_BIJ", "lin", allow_direct_output_input=True)),
        ("AND_2_1blk_w3_t3_G_ALL_BIJ_lin", lambda: encode_1block_f2(tt_and2_1b, 2, 3, 3, "G_ALL_BIJ", "lin")),
        ("EQ_2_w3_t22_G_ALL_BIJ_lin", lambda: encode_2block_f2(tt_eq2, 2, 3, 2, 2, "G_ALL_BIJ", "lin", symmetry_break_yz=True)),
        ("AND_22_w3_t22_G_ALL_BIJ_lin", lambda: encode_2block_f2(tt_and22, 2, 3, 2, 2, "G_ALL_BIJ", "lin", symmetry_break_yz=True)),
        ("IP_3_w3_t22_G_ALL_BIJ_lin", lambda: encode_2block_f2(tt_ip3, 3, 3, 2, 2, "G_ALL_BIJ", "lin", symmetry_break_yz=True)),
    ]

    fails = st_fails
    details = []
    with tempfile.TemporaryDirectory(prefix="n11_drat_") as td:
        for label, build_fn in checks:
            cnf, _ = build_fn()
            cnf_p = os.path.join(td, f"{label}.cnf")
            drat_p = os.path.join(td, f"{label}.drat")
            cnf.write_dimacs(cnf_p)
            proc = subprocess.run(
                [KISSAT_PATH, "-q", "--no-binary", cnf_p, drat_p],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
            )
            ok = False
            summary = "KISSAT_NOT_UNSAT"
            if proc.returncode == 20 and os.path.exists(drat_p):
                chk = subprocess.run(
                    [checker_bin, cnf_p, drat_p],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=120,
                )
                ok = chk.returncode == 0 and chk.stdout.strip().startswith("DRAT_VERIFIED")
                summary = chk.stdout.strip() if ok else f"CHECKER_FAIL(rc={chk.returncode}): {chk.stderr.strip()}"
            if not ok:
                fails += 1
            details.append((label, proc.returncode == 20, summary, ok))
    return st_results, details, fails


def check_pure_ascii():
    exts = {".md", ".py", ".json", ".txt", ".c", ".h"}
    bad_files = []
    checked = 0
    for fn in sorted(os.listdir(DIR)):
        _, ext = os.path.splitext(fn)
        if ext in exts:
            path = os.path.join(DIR, fn)
            if os.path.isfile(path):
                checked += 1
                data = open(path, "rb").read()
                non_ascii = [b for b in data if b >= 128]
                if non_ascii:
                    bad_files.append((fn, len(non_ascii)))
    return checked, bad_files


def main():
    ev_path = os.path.join(DIR, "evidence_n11_f2cal.json")
    with open(ev_path, "r", encoding="ascii") as f:
        ev = json.load(f)

    targets = ev["targets"]
    total_fail = 0

    print("=" * 76)
    print("STAGE N11-C STANDALONE INDEPENDENT VERIFICATION (verify_n11_f2cal.py)")
    print("=" * 76)

    # 1. Verify ALL 2-block SAT witnesses (Phase 1, Phase 2A, Phase 2B, explicit)
    w2_checked = 0
    w2_failed = 0
    w2_states = 0

    # Phase 1 Ben-Or-Cleve
    tt_and11 = targets["AND_11"]["tt"]
    for rec in ev["phase1_controls"]["positive_1_ben_or_cleve"]:
        assert rec["status"] == "SAT" and rec["witness"] is not None
        ok, fail, tot, msg = indep_sim_2block(rec["witness"], tt_and11)
        w2_checked += 1
        w2_states += tot
        if not ok:
            w2_failed += 1
            print(f"  [FAIL] Phase1 Ben-Or-Cleve {rec['gate_class']} {rec['access_mode']}: {msg}")

    # Phase 2A SAT probes + explicit witnesses
    for rec in ev["phase2a_b1_b2"]["sat_probes"]:
        if rec["status"] == "SAT":
            ok, fail, tot, msg = indep_sim_2block(rec["witness"], targets[rec["target"]]["tt"])
            w2_checked += 1
            w2_states += tot
            if not ok:
                w2_failed += 1
                print(f"  [FAIL] Phase2A SAT {rec['target']} w={rec['w']} t=({rec['t_y']},{rec['t_z']}): {msg}")
    for rec in ev["phase2a_b1_b2"]["explicit_witnesses"]:
        ok, fail, tot, msg = indep_sim_2block(rec["witness"], targets[rec["target"]]["tt"])
        w2_checked += 1
        w2_states += tot
        if not ok:
            w2_failed += 1
            print(f"  [FAIL] Phase2A Explicit {rec['label']}: {msg}")

    # Phase 2B SAT probes + explicit 2-block witnesses
    for rec in ev["phase2b_b3"]["sat_probes"]:
        if rec["status"] == "SAT":
            ok, fail, tot, msg = indep_sim_2block(rec["witness"], targets[rec["target"]]["tt"])
            w2_checked += 1
            w2_states += tot
            if not ok:
                w2_failed += 1
                print(f"  [FAIL] Phase2B SAT {rec['target']} w={rec['w']} t=({rec['t_y']},{rec['t_z']}): {msg}")
    for rec in ev["phase2b_b3"]["explicit_witnesses"]:
        if rec["target"] == "AND_3_1block":
            continue
        ok, fail, tot, msg = indep_sim_2block(rec["witness"], targets[rec["target"]]["tt"])
        w2_checked += 1
        w2_states += tot
        if not ok:
            w2_failed += 1
            print(f"  [FAIL] Phase2B Explicit {rec['label']}: {msg}")

    print(f"[1] 2-block F_2 SAT witnesses:   checked={w2_checked:3d}, total_states={w2_states:8d}, FAIL={w2_failed}")
    total_fail += w2_failed

    # 2. Verify ALL 1-block AND_s SAT witnesses
    w1_checked = 0
    w1_failed = 0
    w1_states = 0
    for rec in ev["diagnostic_1block_and_s"]["records"]:
        if rec["status"] == "SAT":
            s = rec["s"]
            tt_and = [1 if x == ((1 << s) - 1) else 0 for x in range(1 << s)]
            ok, fail, tot, msg = indep_sim_1block(rec["witness"], tt_and)
            w1_checked += 1
            w1_states += tot
            if not ok:
                w1_failed += 1
                print(f"  [FAIL] 1-block AND_{s} w={rec['w']} t={rec['t']}: {msg}")
    for rec in ev["phase2b_b3"]["explicit_witnesses"]:
        if rec["target"] == "AND_3_1block":
            tt_and3 = [1 if x == 7 else 0 for x in range(8)]
            ok, fail, tot, msg = indep_sim_1block(rec["witness"], tt_and3)
            w1_checked += 1
            w1_states += tot
            if not ok:
                w1_failed += 1
                print(f"  [FAIL] Explicit 1-block {rec['label']}: {msg}")

    print(f"[2] 1-block AND_s SAT witnesses: checked={w1_checked:3d}, total_states={w1_states:8d}, FAIL={w1_failed}")
    total_fail += w1_failed

    # 3. Verify Cook-Mertz over F_q (q = 5, 7, 11)
    cm_checked, cm_failed = check_cook_mertz_controls()
    print(f"[3] Cook-Mertz F_q controls:     checked={cm_checked:3d}, FAIL={cm_failed}")
    total_fail += cm_failed

    # 4. Verify Universal b=2 w=5(r=6), (4,4) 16/16 monomial span + Disjoint-Block Theorem
    u_ok, u_fail, u_states = check_universal_b2_16_monomials(ev)
    print(f"[4] Universal b=2 w=5 (4,4) span: {u_ok:2d}/16 monomials, states={u_states:6d}, FAIL={u_fail}")
    total_fail += u_fail

    f2_d2, f2_d3 = check_disjoint_block_theorem()
    db_fail = f2_d2 + f2_d3
    print(f"[5] Disjoint-Block F_2 Theorem:  d=2 FAIL={f2_d2}/64, d=3 FAIL={f2_d3}/4096")
    total_fail += db_fail

    # 6. Re-verify key UNSAT boundaries with Kissat 4.0.4 + REAL independent C99 DRAT/RUP checker
    st_results, drat_details, drat_fail = check_key_unsat_drat()
    print(f"[6] Independent C99 DRAT/RUP checker (4 self-tests + {len(drat_details)} Kissat proofs): FAIL={drat_fail}")
    for nm, exp_ok, rc, passed in st_results:
        print(f"      [selftest] {nm:24s} expect_ok={str(exp_ok):5s} rc={rc} [{'PASS' if passed else 'FAIL'}]")
    for lbl, is_unsat, summary, ok in drat_details:
        print(f"      {lbl:32s} {summary} [{'PASS' if ok else 'FAIL'}]")
    total_fail += drat_fail

    # 7. Pure ASCII check
    n_ascii, bad_ascii = check_pure_ascii()
    print(f"[7] Pure ASCII file audit:       checked={n_ascii:3d} files, non_ascii_files={len(bad_ascii)}")
    for fn, cnt in bad_ascii:
        print(f"      [FAIL] {fn}: {cnt} non-ASCII bytes")
    total_fail += len(bad_ascii)

    print("=" * 76)
    print(f"FINAL VERIFICATION SUMMARY: FAIL = {total_fail}")
    print("=" * 76)
    sys.exit(0 if total_fail == 0 else 1)


if __name__ == "__main__":
    main()
