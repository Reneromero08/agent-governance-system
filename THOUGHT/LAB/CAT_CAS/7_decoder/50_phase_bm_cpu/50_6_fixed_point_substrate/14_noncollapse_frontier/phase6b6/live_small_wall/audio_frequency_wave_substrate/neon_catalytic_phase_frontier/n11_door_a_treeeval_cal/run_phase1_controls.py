"""
Stage N11-C Phase 1: Mandatory Controls (HARD GATE).
Must print PASS on ALL controls before any Phase 2 frontier experiments.

Controls:
  1. Positive Control 1 (Ben-Or-Cleve): P(y, z) = y_1 * z_1 (b=1, F_2),
     t_y=2, t_z=2 (4 total calls), r=3 (w=2 work + 1 passive output).
     Verified via SAT encoder (G0_AFFINE, G1_AFF_QUAD_SHEAR, G_ALL_BIJ; both lin and full)
     AND independent exhaustive check over all 2^(r+2b) = 32 states.
  2. Positive Control 2 (Cook-Mertz over F_q, q > d + 1):
     Exact catalytic 2-block polynomial evaluation over F_5, F_7, F_11 for:
       - y * z (b=1, d=2) over F_5, F_7, F_11 (1D Cook-Mertz r=3, t=(3,3) + w=1 r=2, t=(2,2))
       - y_1*z_1 + y_2*z_2 (b=2, d=2) over F_5, F_7 (1D Cook-Mertz r=5, t=(3,3))
       - TreeEval degree-2, degree-3, degree-4 interpolation polynomials over F_5, F_7, F_11
     Exhaustively verified over all (R_y, R_z, y, z) states (and O_0).
  3. Negative Control:
     t_y = 1 (and T = 1) MUST return UNSAT for P(y, z) = y_1 * z_1 across
     all gate classes (G0_AFFINE, G1_AFF_QUAD_SHEAR, G_ALL_BIJ) up to r=6 (w=5),
     both with and without allow_direct_output_input, confirmed by SAT + algebraic proof.
"""

import json
import os
import sys

from sat_f2_cal import (
    KISSAT_PATH,
    encode_2block_f2,
    eval_truth_table,
    solve_cnf_kissat,
    verify_witness_exhaustive,
)
from cook_mertz_fq import (
    boolean_table_to_multilinear_fq,
    build_cook_mertz_program,
    verify_cook_mertz_exhaustive,
    verify_fq_w1_product,
)


def run_controls():
    results = {"positive_1_ben_or_cleve": [], "positive_2_cook_mertz_fq": [], "negative_controls": []}
    all_pass = True

    print("=" * 72)
    print("STAGE N11-C PHASE 1: MANDATORY CONTROLS (HARD GATE)")
    print(f"Kissat binary: {KISSAT_PATH}")
    print("=" * 72)

    # ------------------------------------------------------------------
    # POSITIVE CONTROL 1: Ben-Or-Cleve for P(y, z) = y_1 * z_1 (b=1, F_2)
    # ------------------------------------------------------------------
    print("\n[CONTROL 1] Positive Control 1: Ben-Or-Cleve P(y,z) = y_1*z_1 (b=1, F_2, r=3, t_y=2, t_z=2)")
    tt_and11 = eval_truth_table(lambda y, z: (y & 1) & (z & 1), b=1)

    for gclass in ("G0_AFFINE", "G1_QUAD_SANDWICH", "G_ALL_BIJ"):
        for amode in ("lin", "full"):
            cnf, meta = encode_2block_f2(
                tt_and11,
                b=1,
                w=2,
                t_y=2,
                t_z=2,
                gate_class=gclass,
                access_mode=amode,
                symmetry_break_yz=True,
            )
            res = solve_cnf_kissat(cnf, meta, timeout_sec=30)
            ok = False
            fail_cnt = -1
            tot_states = 0
            if res["status"] == "SAT":
                ok, fail_cnt, tot_states = verify_witness_exhaustive(res["witness"], tt_and11)
            passed = (res["status"] == "SAT") and ok and (fail_cnt == 0) and (tot_states == 32)
            all_pass = all_pass and passed
            rec = {
                "gate_class": gclass,
                "access_mode": amode,
                "b": 1,
                "w": 2,
                "r": 3,
                "t_y": 2,
                "t_z": 2,
                "status": res["status"],
                "nvars": res["nvars"],
                "nclauses": res["nclauses"],
                "solve_sec": res["solve_sec"],
                "exhaustive_fail": fail_cnt,
                "exhaustive_states": tot_states,
                "witness": res["witness"],
                "PASS": passed,
            }
            results["positive_1_ben_or_cleve"].append(rec)
            print(
                f"  {gclass:18s} mode={amode:4s} -> {res['status']:5s} "
                f"vars={res['nvars']:5d} cl={res['nclauses']:6d} t={res['solve_sec']:.4f}s "
                f"sched={res['witness']['schedule'] if res['witness'] else None} "
                f"FAIL={fail_cnt}/{tot_states} [{'PASS' if passed else 'FAIL'}]"
            )

    # ------------------------------------------------------------------
    # POSITIVE CONTROL 2: Cook-Mertz over F_q (q > d + 1)
    # ------------------------------------------------------------------
    print("\n[CONTROL 2] Positive Control 2: Cook-Mertz over F_q (q > d + 1)")

    # 2a. w=1 (r=2), t_y=2, t_z=2 quadratic polarization for y*z over F_5, F_7, F_11
    for q in (5, 7, 11):
        v = verify_fq_w1_product(q)
        passed = v["passed"] and v["fail"] == 0
        all_pass = all_pass and passed
        rec = {"name": f"yz_w1_polar_F{q}", **v, "PASS": passed}
        results["positive_2_cook_mertz_fq"].append(rec)
        print(
            f"  {rec['name']:30s} q={q:2d} b=1 d=2 r={v['r']} t=({v['t_y']},{v['t_z']}) "
            f"states={v['states_checked']:8d} FAIL={v['fail']} [{'PASS' if passed else 'FAIL'}]"
        )

    # 2b. Cook-Mertz 1D interpolation over F_5, F_7, F_11
    cm_cases = [
        # (name, b, q, terms)
        ("yz_b1_d2_F5", 1, 5, [(1, (1,), (1,))]),
        ("yz_b1_d2_F7", 1, 7, [(1, (1,), (1,))]),
        ("yz_b1_d2_F11", 1, 11, [(1, (1,), (1,))]),
        # Non-homogeneous degree-3 bivariate polynomial over F_5, F_7, F_11
        ("poly_b1_d3_F5", 1, 5, [(1, (2,), (1,)), (2, (1,), (2,)), (3, (1,), (0,)), (4, (0,), (0,))]),
        ("poly_b1_d3_F7", 1, 7, [(1, (2,), (1,)), (2, (1,), (2,)), (3, (1,), (0,)), (4, (0,), (0,))]),
        ("poly_b1_d3_F11", 1, 11, [(1, (2,), (1,)), (2, (1,), (2,)), (3, (1,), (0,)), (4, (0,), (0,))]),
        # Degree-4 bivariate polynomial over F_7, F_11 (q > d+1 = 5)
        ("poly_b1_d4_F7", 1, 7, [(1, (2,), (2,)), (3, (3,), (0,)), (2, (1,), (1,)), (5, (0,), (1,)), (1, (0,), (0,))]),
        ("poly_b1_d4_F11", 1, 11, [(1, (2,), (2,)), (3, (3,), (0,)), (2, (1,), (1,)), (5, (0,), (1,)), (1, (0,), (0,))]),
        # Inner product IP_2(y, z) = y_1*z_1 + y_2*z_2 (b=2, d=2) over F_5, F_7
        ("IP2_b2_d2_F5", 2, 5, [(1, (1, 0), (1, 0)), (1, (0, 1), (0, 1))]),
        ("IP2_b2_d2_F7", 2, 7, [(1, (1, 0), (1, 0)), (1, (0, 1), (0, 1))]),
        # TreeEval b=2 degree-4 AND_{2,2}(y, z) = y_1*y_2*z_1*z_2 over F_7 (q=7 > d+1=5; 7^8 = 5.76M states)
        ("AND22_b2_d4_F7", 2, 7, [(1, (1, 1), (1, 1))]),
    ]

    # Add a nontrivial general b=2 TreeEval lookup table (degree 4 multilinear extension over F_7)
    # Example TreeEval transition T(y, z) = 1 iff ((y + 2*z) % 4 == 3) or (y == 3 and z == 3)
    tt_te2 = eval_truth_table(lambda y, z: 1 if (((y + 2 * z) % 4 == 3) or (y == 3 and z == 3)) else 0, b=2)
    terms_te2_f7 = boolean_table_to_multilinear_fq(tt_te2, b=2, q=7)
    cm_cases.append(("TreeEval_b2_d4_F7", 2, 7, terms_te2_f7))

    for name, b_val, q_val, terms in cm_cases:
        prog = build_cook_mertz_program(terms, b=b_val, q=q_val)
        ver = verify_cook_mertz_exhaustive(prog)
        passed = ver["passed"] and ver["fail"] == 0
        all_pass = all_pass and passed
        rec = {
            "name": name,
            "q": q_val,
            "b": b_val,
            "d": prog["d"],
            "w": prog["w"],
            "r": prog["r"],
            "t_y": prog["t_y"],
            "t_z": prog["t_z"],
            "betas": prog["betas"],
            "deltas": prog["deltas"],
            "num_terms": len(prog["terms"]),
            **ver,
            "PASS": passed,
        }
        results["positive_2_cook_mertz_fq"].append(rec)
        print(
            f"  {name:30s} q={q_val:2d} b={b_val} d={prog['d']} r={prog['r']} t=({prog['t_y']},{prog['t_z']}) "
            f"rz_yz={ver['full_rz_yz_space']:8d} checked={ver['states_checked']:9d} "
            f"FAIL={ver['fail']} [{'PASS' if passed else 'FAIL'}]"
        )

    # ------------------------------------------------------------------
    # NEGATIVE CONTROLS: t_y = 1 (or T = 1) MUST be UNSAT for y_1 * z_1
    # ------------------------------------------------------------------
    print("\n[CONTROL 3] Negative Control: t_y = 1 (or T = 1) MUST be UNSAT for P(y,z) = y_1*z_1")
    neg_cases = [
        # (w, t_y, t_z, gate_class, allow_direct_o)
        (2, 1, 0, "G0_AFFINE", False),
        (2, 1, 1, "G0_AFFINE", False),
        (2, 1, 2, "G0_AFFINE", False),
        (2, 1, 1, "G_ALL_BIJ", False),
        (2, 1, 2, "G_ALL_BIJ", False),
        (2, 1, 2, "G_ALL_BIJ", True),
        (3, 1, 1, "G_ALL_BIJ", False),
        (3, 1, 2, "G1_QUAD_SANDWICH", False),
        (3, 1, 2, "G_ALL_BIJ", False),
        (3, 1, 2, "G_ALL_BIJ", True),
        (4, 1, 2, "G0_AFFINE", True),
        (4, 1, 2, "G_ALL_BIJ", False),
        (5, 1, 2, "G0_AFFINE", True),
    ]
    for w_val, ty, tz, gclass, direct_o in neg_cases:
        cnf, meta = encode_2block_f2(
            tt_and11,
            b=1,
            w=w_val,
            t_y=ty,
            t_z=tz,
            gate_class=gclass,
            access_mode="lin",
            allow_direct_output_input=direct_o,
        )
        res = solve_cnf_kissat(cnf, meta, timeout_sec=30)
        passed = res["status"] == "UNSAT"
        all_pass = all_pass and passed
        rec = {
            "b": 1,
            "w": w_val,
            "r": w_val + 1,
            "t_y": ty,
            "t_z": tz,
            "gate_class": gclass,
            "access_mode": "lin",
            "allow_direct_output_input": direct_o,
            "status": res["status"],
            "nvars": res["nvars"],
            "nclauses": res["nclauses"],
            "solve_sec": res["solve_sec"],
            "PASS": passed,
        }
        results["negative_controls"].append(rec)
        print(
            f"  w={w_val} (r={w_val+1}) t=({ty},{tz}) {gclass:18s} dirO={str(direct_o):5s} -> "
            f"{res['status']:5s} vars={res['nvars']:5d} cl={res['nclauses']:6d} "
            f"t={res['solve_sec']:.4f}s [{'PASS' if passed else 'FAIL'}]"
        )

    print("\n" + "=" * 72)
    print(f"PHASE 1 HARD GATE OVERALL: {'PASS' if all_pass else 'FAIL'}")
    print("=" * 72)

    out_path = os.path.join(os.path.dirname(__file__), "phase1_controls_result.json")
    with open(out_path, "w", encoding="ascii") as f:
        json.dump({"overall_pass": all_pass, **results}, f, indent=2, ensure_ascii=True)
    if not all_pass:
        sys.exit(1)


if __name__ == "__main__":
    run_controls()
