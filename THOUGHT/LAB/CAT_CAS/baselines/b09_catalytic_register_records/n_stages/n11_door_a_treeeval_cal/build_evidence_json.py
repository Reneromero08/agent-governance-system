"""
Consolidate all Stage N11-C experimental outputs and verified witnesses into the
single canonical, strictly pure-ASCII JSON artifact: evidence_n11_f2cal.json.
"""

import json
import os

from sat_f2_cal import eval_truth_table, verify_witness_exhaustive
from sat_1block_diag import verify_1block_witness_exhaustive


DIR = os.path.dirname(os.path.abspath(__file__))


def build_nested_and33_from_and3_witness(wit_and3):
    """Build nested 2-block AND_33 witness in w+1 work registers, t_y = t_z = 2*(t-1)."""
    w = wit_and3["w"]
    t = wit_and3["t"]
    fwd = t - 1
    w_new = w + 1
    M_old = 1 << w
    M_new = 1 << w_new
    A_mats = wit_and3["A_mats"]
    G = wit_and3["F_tables"]

    pad = lambda m: [row[:] for row in m] + [[0, 0, 0]]
    shear = lambda g: [u ^ ((g[u & (M_old - 1)] & 1) << w) for u in range(M_new)]
    id_tbl = list(range(M_new))

    fwd_A = [pad(A_mats[k]) for k in range(fwd)]
    rev_A = [pad(A_mats[k]) for k in range(fwd - 1, -1, -1)]
    sched = "Y" * fwd + "Z" * fwd + "Y" * fwd + "Z" * fwd
    A_2blk = fwd_A + fwd_A + rev_A + rev_A

    U_tables = []
    for k in range(fwd):
        U_tables.append(shear(G[k + 1]))
    for _ in range(fwd - 1):
        U_tables.append(id_tbl)
    U_tables.append(shear(G[fwd]))
    for j in range(fwd - 1, 0, -1):
        U_tables.append(shear(G[j]))
    U_tables.append(shear(G[0]))
    for _ in range(fwd - 1):
        U_tables.append(id_tbl)

    T = 4 * fwd
    F_tables = [[0] * M_new for _ in range(T)]
    for u in range(M_new):
        r_lo = u & (M_old - 1)
        r_hi = (u >> w) & 1
        F_tables[0][u] = (r_hi ^ G[0][r_lo]) & G[0][r_lo]
        F_tables[fwd][u] = (r_hi ^ G[fwd][r_lo]) & G[0][r_lo]
        for j in range(1, fwd):
            F_tables[fwd + j][u] = r_hi & G[j][r_lo]
        F_tables[2 * fwd][u] = r_hi & G[fwd][r_lo]
        F_tables[3 * fwd][u] = (r_hi ^ G[0][r_lo]) & G[fwd][r_lo]
        for j in range(fwd - 1, 0, -1):
            F_tables[4 * fwd - j][u] = r_hi & G[j][r_lo]

    return {
        "b": 3,
        "w": w_new,
        "r": w_new + 1,
        "t_y": 2 * fwd,
        "t_z": 2 * fwd,
        "T": T,
        "gate_class": "G_ALL_BIJ",
        "access_mode": "full",
        "allow_direct_output_input": False,
        "schedule": sched,
        "A_mats": A_2blk,
        "A_ranks": [3] * T,
        "all_full_rank": True,
        "U_tables": U_tables,
        "F_tables": F_tables,
        "direct_out": None,
    }


def main():
    with open(os.path.join(DIR, "phase1_controls_result.json"), "r", encoding="ascii") as f:
        p1 = json.load(f)
    with open(os.path.join(DIR, "phase2a_b1_b2_results.json"), "r", encoding="ascii") as f:
        p2a = json.load(f)
    with open(os.path.join(DIR, "phase2b_b3_results.json"), "r", encoding="ascii") as f:
        p2b = json.load(f)
    with open(os.path.join(DIR, "diag_1block_and_results.json"), "r", encoding="ascii") as f:
        diag = json.load(f)

    # Add TREEEVAL_T1 w=3 (r=4), (6,6) full-rank G1_QUAD_SANDWICH witness (on same F_4-nested trajectory)
    import numpy as np
    from constructions_f2 import build_and22_w3_6_6
    from run_phase2_b1_b2 import solve_f2_linear

    w3_base = build_and22_w3_6_6()
    M_w3 = np.zeros((16 * 8, 12 * 8), dtype=np.uint8)
    for y in range(4):
        for z in range(4):
            for r0 in range(8):
                row_i = ((y << 2) | z) * 8 + r0
                R = r0
                M_w3[row_i, R] ^= 1
                for k in range(12):
                    vec = y if w3_base["schedule"][k] == "Y" else z
                    mat = w3_base["A_mats"][k]
                    out = 0
                    for ii in range(3):
                        if (mat[ii][0] & (vec & 1)) ^ (mat[ii][1] & ((vec >> 1) & 1)):
                            out |= 1 << ii
                    R ^= out
                    if k < 11:
                        M_w3[row_i, (k + 1) * 8 + R] ^= 1
                        R = w3_base["U_tables"][k][R]
    tt_te1 = p2a["targets"]["TREEEVAL_T1"]["tt"]
    sol_te1_w3 = solve_f2_linear(M_w3, np.repeat(np.array(tt_te1, dtype=np.uint8), 8))
    assert sol_te1_w3 is not None
    wit_te1_w3 = dict(w3_base)
    wit_te1_w3["F_tables"] = [sol_te1_w3[k * 8 : (k + 1) * 8].tolist() for k in range(12)]
    ok_t, fail_t, tot_t = verify_witness_exhaustive(wit_te1_w3, tt_te1)
    assert ok_t and fail_t == 0
    p2a_explicit = p2a["explicit_witnesses"] + [
        {
            "target": "TREEEVAL_T1",
            "label": "F4_nested_Toffoli_w3_6_6_TREEEVAL_T1",
            "exhaustive_fail": fail_t,
            "exhaustive_states": tot_t,
            "witness": wit_te1_w3,
        }
    ]

    # Add nested AND_33 witnesses from AND_3 w=4(t=6), w=5(t=5), w=6(t=4)
    tt_and33 = eval_truth_table(lambda y, z: 1 if (y == 7 and z == 7) else 0, 3)
    nested_and33 = []
    for rec in p2b["and3_extra"]:
        if rec["status"] == "SAT":
            w_and3 = rec["witness"]
            w_33 = build_nested_and33_from_and3_witness(w_and3)
            ok, fail, tot = verify_witness_exhaustive(w_33, tt_and33)
            assert ok and fail == 0
            nested_and33.append(
                {
                    "target": "AND_33",
                    "label": f"AND3_w{w_and3['w']}_t{w_and3['t']}_nested_w{w_33['w']}_{w_33['t_y']}_{w_33['t_z']}_full",
                    "exhaustive_fail": fail,
                    "exhaustive_states": tot,
                    "witness": w_33,
                }
            )

    # Build clean merged target dictionary
    all_targets = {}
    all_targets.update(p2a["targets"])
    all_targets.update(p2b["targets_b3"])

    # Combine single-block AND_s records (83 from diag + 6 from and3_extra)
    and_s_records = diag["records"] + p2b["and3_extra"]

    evidence = {
        "schema_version": "n11_f2cal_v1",
        "solver": "Kissat 4.0.4",
        "gate_classes": {
            "G0_AFFINE": "Arbitrary invertible affine work updates AGL_w(F_2) (CNOT/NOT); equivalent to pure translations R^(k) = R_0 XOR U_k y XOR V_k z; unrestricted passive F_k: F_2^w -> F_2.",
            "G1_QUAD_SANDWICH": "M'_k o Shear_k o M_k per segment with M_k, M'_k in GL_w(F_2) and 1 single-register pure degree-2 shear; strictly contains G0_AFFINE; unrestricted passive F_k.",
            "G_ALL_BIJ": "Arbitrary bijection U_k in S_{2^w} per segment (complete unrestricted passive register program model over F_2); unrestricted passive F_k.",
        },
        "access_modes": {
            "lin": "R <- R XOR A_k x_{sigma_k} for any A_k in F_2^{w x b} (allows bit masking/linear combinations within a block).",
            "full": "Same with rank(A_k) = b (strict simultaneous access to all b bits of the child block; requires w >= b).",
        },
        "phase1_controls": p1,
        "targets": all_targets,
        "phase2a_b1_b2": {
            "elapsed_sec": p2a["elapsed_sec"],
            "sat_probes": p2a["records"],
            "explicit_witnesses": p2a_explicit,
        },
        "phase2b_b3": {
            "elapsed_sec": p2b["elapsed_sec"],
            "sat_probes": p2b["b3_records"],
            "explicit_witnesses": p2b["explicit_b3"] + nested_and33,
        },
        "diagnostic_1block_and_s": {
            "note": "NECESSARY-CONDITION DIAGNOSTIC ONLY, NOT a TreeEval construction proxy.",
            "records": and_s_records,
        },
        "counts": {
            "phase1_pos1_ben_or_cleve": len(p1["positive_1_ben_or_cleve"]),
            "phase1_pos2_cook_mertz_fq": len(p1["positive_2_cook_mertz_fq"]),
            "phase1_negative_controls": len(p1["negative_controls"]),
            "phase2a_sat_probes": len(p2a["records"]),
            "phase2a_explicit_witnesses": len(p2a_explicit),
            "phase2b_sat_probes": len(p2b["b3_records"]),
            "phase2b_explicit_witnesses": len(p2b["explicit_b3"]) + len(nested_and33),
            "diagnostic_1block_probes": len(and_s_records),
        },
    }

    out_path = os.path.join(DIR, "evidence_n11_f2cal.json")
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(evidence, f, indent=2, ensure_ascii=True)
    size_kb = os.path.getsize(out_path) / 1024.0
    print(f"Wrote {out_path} ({size_kb:.1f} KiB)")
    print("Counts:", json.dumps(evidence["counts"], indent=2))


if __name__ == "__main__":
    main()
