"""
Stage N11-C Phase 2A (Refined): Exact 2-Block P(y, z) Frontier Calibration for b=1 and b=2
over F_2 (r <= 6, w <= 5), using lossless RREF gauge-fixing across:
  - G0_AFFINE
  - G1_QUAD_SANDWICH
  - G_ALL_BIJ
and both 'lin' and 'full' access modes, plus exact verified explicit constructions.
"""

import json
import os
import time
import numpy as np

from sat_f2_cal import (
    encode_2block_f2,
    eval_truth_table,
    solve_cnf_kissat,
    verify_witness_exhaustive,
)
from sat_1block_diag import solve_1block
from constructions_f2 import (
    build_and22_w3_6_6,
    build_deg3_y1y2z1_w3_6_2,
    build_universal_b2_w5_6_6,
)


def compute_anf_f2(tt, b):
    n = 2 * b
    N = 1 << n
    a = [v & 1 for v in tt]
    for bit in range(n):
        step = 1 << bit
        for mask in range(N):
            if mask & step:
                a[mask] ^= a[mask ^ step]
    monos = []
    max_deg = 0
    for mask in range(N):
        if a[mask]:
            deg = mask.bit_count()
            if deg > max_deg:
                max_deg = deg
            y_m = mask >> b
            z_m = mask & ((1 << b) - 1)
            parts = [f"y{j+1}" for j in range(b) if (y_m >> j) & 1] + [
                f"z{j+1}" for j in range(b) if (z_m >> j) & 1
            ]
            monos.append("*".join(parts) if parts else "1")
    return monos, max_deg


def solve_f2_linear(A, rhs):
    m, n = A.shape
    aug = np.hstack([A.copy(), rhs.reshape(-1, 1).copy()])
    piv_cols = []
    r = 0
    for c in range(n):
        piv = None
        for i in range(r, m):
            if aug[i, c]:
                piv = i
                break
        if piv is None:
            continue
        aug[[r, piv]] = aug[[piv, r]]
        mask = aug[:, c] == 1
        mask[r] = False
        aug[mask] ^= aug[r]
        piv_cols.append((r, c))
        r += 1
    if np.any(aug[r:, n]):
        return None
    sol = np.zeros(n, dtype=np.uint8)
    for ri, cj in piv_cols:
        sol[cj] = aug[ri, n]
    return sol


def build_universal_b2_w5_4_4_factory():
    """Precompute the universal w=5 (r=6), (4,4) full-rank G1_QUAD_SANDWICH trajectory for ALL b=2 functions."""
    r = solve_1block([0, 0, 0, 1], 2, 4, 3, "G0_AFFINE", "full", timeout_sec=15)
    assert r["status"] == "SAT"
    A0, A1, A2 = r["witness"]["A_mats"]
    G0, G1, G2 = r["witness"]["F_tables"]

    def pad4to5(mat4):
        return [row[:] for row in mat4] + [[0, 0]]

    def shear_r4(g16):
        return [u ^ ((g16[u & 15] & 1) << 4) for u in range(32)]

    schedule = "YYZZYYZZ"
    A_mats = [
        pad4to5(A0), pad4to5(A1), pad4to5(A0), pad4to5(A1),
        pad4to5(A1), pad4to5(A0), pad4to5(A1), pad4to5(A0),
    ]
    id32 = list(range(32))
    U_tables = [shear_r4(G1), shear_r4(G2), id32, shear_r4(G2), shear_r4(G1), shear_r4(G0), id32]

    def apply_A(mat, vec):
        out = 0
        for i in range(5):
            if (mat[i][0] & (vec & 1)) ^ (mat[i][1] & ((vec >> 1) & 1)):
                out |= 1 << i
        return out

    M_rows = np.zeros((512, 256), dtype=np.uint8)
    for y in range(4):
        for z in range(4):
            for r0 in range(32):
                row_idx = ((y << 2) | z) * 32 + r0
                R = r0
                M_rows[row_idx, R] ^= 1
                for k in range(8):
                    vec = y if schedule[k] == "Y" else z
                    R ^= apply_A(A_mats[k], vec)
                    if k < 7:
                        M_rows[row_idx, (k + 1) * 32 + R] ^= 1
                        R = U_tables[k][R]

    def build_for_tt(tt):
        sol = solve_f2_linear(M_rows, np.repeat(np.array(tt, dtype=np.uint8), 32))
        assert sol is not None
        F_tables = [sol[k * 32 : (k + 1) * 32].tolist() for k in range(8)]
        return {
            "b": 2,
            "w": 5,
            "r": 6,
            "t_y": 4,
            "t_z": 4,
            "T": 8,
            "gate_class": "G1_QUAD_SANDWICH",
            "access_mode": "full",
            "allow_direct_output_input": False,
            "schedule": schedule,
            "A_mats": A_mats,
            "A_ranks": [2] * 8,
            "all_full_rank": True,
            "U_tables": U_tables,
            "F_tables": F_tables,
            "direct_out": None,
        }

    return build_for_tt


def probe(name, tt, b, w, ty, tz, gclass, amode, sym_yz=False, direct_o=False, timeout=20):
    cnf, meta = encode_2block_f2(
        tt,
        b=b,
        w=w,
        t_y=ty,
        t_z=tz,
        gate_class=gclass,
        access_mode=amode,
        symmetry_break_yz=sym_yz,
        allow_direct_output_input=direct_o,
    )
    res = solve_cnf_kissat(cnf, meta, timeout_sec=timeout)
    fail_cnt = None
    tot_states = None
    if res["status"] == "SAT":
        ok, fail_cnt, tot_states = verify_witness_exhaustive(res["witness"], tt)
        assert ok and fail_cnt == 0
    rec = {
        "target": name,
        "b": b,
        "w": w,
        "r": w + 1,
        "t_y": ty,
        "t_z": tz,
        "T": ty + tz,
        "gate_class": gclass,
        "access_mode": amode,
        "allow_direct_output_input": direct_o,
        "source": "kissat_4.0.4",
        "status": res["status"],
        "nvars": res["nvars"],
        "nclauses": res["nclauses"],
        "encode_sec": res["encode_sec"],
        "solve_sec": res["solve_sec"],
        "exhaustive_fail": fail_cnt,
        "exhaustive_states": tot_states,
        "witness": res["witness"],
    }
    extra = ""
    if res["status"] == "SAT":
        extra = f" sched={res['witness']['schedule']} rk={res['witness']['all_full_rank']} FAIL={fail_cnt}/{tot_states}"
    print(
        f"  [{name:12s}] b={b} w={w}(r={w+1}) t=({ty},{tz}) {gclass:16s} {amode:4s} "
        f"-> {res['status']:7s} vars={res['nvars']:6d} cl={res['nclauses']:7d} "
        f"t={res['solve_sec']:6.3f}s{extra}",
        flush=True,
    )
    return rec


def main():
    t0 = time.perf_counter()
    records = []
    explicit_witnesses = []

    targets_b1 = {
        "AND_11": (eval_truth_table(lambda y, z: (y & 1) & (z & 1), 1), True),
    }
    targets_b2 = {
        "IP_2": (
            eval_truth_table(lambda y, z: ((y & 1) & (z & 1)) ^ (((y >> 1) & 1) & ((z >> 1) & 1)), 2),
            True,
        ),
        "DEG2_MIXED": (
            eval_truth_table(
                lambda y, z: ((y & 1) & ((y >> 1) & 1))
                ^ ((y & 1) & (z & 1))
                ^ (((y >> 1) & 1) & ((z >> 1) & 1))
                ^ ((z & 1) & ((z >> 1) & 1)),
                2,
            ),
            True,
        ),
        "EQ_2": (eval_truth_table(lambda y, z: 1 if y == z else 0, 2), True),
        "DEG3_Y1Y2Z1": (
            eval_truth_table(lambda y, z: (y & 1) & ((y >> 1) & 1) & (z & 1), 2),
            False,
        ),
        "DEG3_SYM": (
            eval_truth_table(
                lambda y, z: ((y & 1) & ((y >> 1) & 1) & (z & 1))
                ^ ((y & 1) & (z & 1) & ((z >> 1) & 1)),
                2,
            ),
            True,
        ),
        "LT_2": (eval_truth_table(lambda y, z: 1 if y < z else 0, 2), False),
        "AND_22": (eval_truth_table(lambda y, z: 1 if (y == 3 and z == 3) else 0, 2), True),
        "TREEEVAL_T1": (
            eval_truth_table(lambda y, z: 1 if (((y + 2 * z) % 4 == 3) or (y == 3 and z == 3)) else 0, 2),
            False,
        ),
    }

    target_info = {}
    for nm, (tt, sym) in targets_b1.items():
        monos, deg = compute_anf_f2(tt, 1)
        target_info[nm] = {"b": 1, "deg": deg, "symmetric_yz": sym, "anf": " ^ ".join(monos), "tt": tt}
    for nm, (tt, sym) in targets_b2.items():
        monos, deg = compute_anf_f2(tt, 2)
        target_info[nm] = {"b": 2, "deg": deg, "symmetric_yz": sym, "anf": " ^ ".join(monos), "tt": tt}

    print("=" * 82)
    print("PHASE 2A: b = 1 (AND_11)")
    print("=" * 82)
    tt11, sym11 = targets_b1["AND_11"]
    for ty, tz in [(2, 2), (3, 3), (4, 4)]:
        records.append(probe("AND_11", tt11, 1, 1, ty, tz, "G_ALL_BIJ", "lin", sym11, direct_o=True, timeout=15))
    records.append(probe("AND_11", tt11, 1, 2, 1, 3, "G_ALL_BIJ", "lin", False, direct_o=True, timeout=15))
    for gc in ("G0_AFFINE", "G1_QUAD_SANDWICH", "G_ALL_BIJ"):
        records.append(probe("AND_11", tt11, 1, 2, 2, 2, gc, "full", sym11, timeout=15))

    print("\n" + "=" * 82)
    print("PHASE 2A: b = 2 DEGREE-2 TARGETS (IP_2, EQ_2, DEG2_MIXED)")
    print("=" * 82)
    # IP_2
    tt, sym = targets_b2["IP_2"]
    records.append(probe("IP_2", tt, 2, 1, 2, 2, "G_ALL_BIJ", "lin", sym, direct_o=True, timeout=15))
    records.append(probe("IP_2", tt, 2, 2, 1, 2, "G_ALL_BIJ", "lin", False, direct_o=True, timeout=15))
    records.append(probe("IP_2", tt, 2, 2, 2, 2, "G0_AFFINE", "lin", sym, timeout=15))
    records.append(probe("IP_2", tt, 2, 2, 2, 2, "G0_AFFINE", "full", sym, timeout=15))

    # EQ_2 and DEG2_MIXED across w = 2, 3, 4
    for nm in ("EQ_2", "DEG2_MIXED"):
        tt, sym = targets_b2[nm]
        # w=2 (S_4 == AGL_2 -> G0_AFFINE is exact unconditional!)
        for ty, tz in [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4)]:
            r = probe(nm, tt, 2, 2, ty, tz, "G0_AFFINE", "lin", sym, timeout=20)
            records.append(r)
            if r["status"] == "SAT":
                records.append(probe(nm, tt, 2, 2, ty, tz, "G0_AFFINE", "full", sym, timeout=20))
                break
        # w=3: check G0_AFFINE + G_ALL_BIJ at (2,2), (3,2), (3,3) full
        for ty, tz in [(2, 2), (3, 2), (3, 3), (4, 4)]:
            r = probe(nm, tt, 2, 3, ty, tz, "G0_AFFINE", "lin", sym, timeout=20)
            records.append(r)
            if r["status"] == "SAT":
                records.append(probe(nm, tt, 2, 3, ty, tz, "G0_AFFINE", "full", sym, timeout=20))
                break
        records.append(probe(nm, tt, 2, 3, 2, 2, "G_ALL_BIJ", "lin", sym, timeout=20))
        records.append(probe(nm, tt, 2, 3, 3, 2, "G_ALL_BIJ", "full", sym, timeout=20))
        records.append(probe(nm, tt, 2, 3, 3, 3, "G_ALL_BIJ", "full", sym, timeout=20))
        # w=4: expect (2,2) UNSAT, (3,2) UNSAT, (3,3) SAT full in G0_AFFINE!
        for ty, tz in [(2, 2), (3, 2), (3, 3)]:
            r = probe(nm, tt, 2, 4, ty, tz, "G0_AFFINE", "lin", sym, timeout=20)
            records.append(r)
            if r["status"] == "SAT":
                records.append(probe(nm, tt, 2, 4, ty, tz, "G0_AFFINE", "full", sym, timeout=20))
                break
        # Also test w=4 (2,2) in G_ALL_BIJ full!
        records.append(probe(nm, tt, 2, 4, 2, 2, "G_ALL_BIJ", "full", sym, timeout=20))

    print("\n" + "=" * 82)
    print("PHASE 2A: b = 2 DEGREE-3 TARGETS (DEG3_Y1Y2Z1, DEG3_SYM, LT_2)")
    print("=" * 82)
    for nm in ("DEG3_Y1Y2Z1", "DEG3_SYM", "LT_2"):
        tt, sym = targets_b2[nm]
        # w=2: UNSAT unconditionally (S_4 = AGL_2 deg<=2)
        records.append(probe(nm, tt, 2, 2, 3, 2, "G_ALL_BIJ", "lin", False, direct_o=True, timeout=15))
        # w=3: test (2,2) in G0_AFFINE and G_ALL_BIJ lin, plus (3,2), (3,3) in G_ALL_BIJ full!
        records.append(probe(nm, tt, 2, 3, 2, 2, "G0_AFFINE", "lin", sym, timeout=15))
        records.append(probe(nm, tt, 2, 3, 2, 2, "G_ALL_BIJ", "lin", sym, timeout=15))
        records.append(probe(nm, tt, 2, 3, 3, 2, "G_ALL_BIJ", "full", False, timeout=20))
        records.append(probe(nm, tt, 2, 3, 3, 3, "G_ALL_BIJ", "full", sym, timeout=20))
        # w=4: test G0_AFFINE at (2,2), (3,2), (3,3), (4,2), (4,3), (4,4) (and full)
        # Plus G_ALL_BIJ full at (2,2), (3,2), (3,3)
        pairs_g0 = [(2, 2), (3, 2), (3, 3), (4, 2), (4, 3), (4, 4)] if not sym else [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4)]
        for ty, tz in pairs_g0:
            r = probe(nm, tt, 2, 4, ty, tz, "G0_AFFINE", "lin", sym, timeout=15)
            records.append(r)
            if r["status"] == "SAT":
                records.append(probe(nm, tt, 2, 4, ty, tz, "G0_AFFINE", "full", sym, timeout=15))
                break
        records.append(probe(nm, tt, 2, 4, 2, 2, "G_ALL_BIJ", "full", sym, timeout=20))
        records.append(probe(nm, tt, 2, 4, 3, 2, "G_ALL_BIJ", "full", False, timeout=20))
        # w=5: test G0_AFFINE at (2,2), (3,2), (3,3), (4,2)
        for ty, tz in ([(2, 2), (3, 2), (3, 3), (4, 2)] if not sym else [(2, 2), (3, 2), (3, 3)]):
            r = probe(nm, tt, 2, 5, ty, tz, "G0_AFFINE", "lin", sym, timeout=20)
            records.append(r)
            if r["status"] == "SAT":
                records.append(probe(nm, tt, 2, 5, ty, tz, "G0_AFFINE", "full", sym, timeout=20))
                break

    print("\n" + "=" * 82)
    print("PHASE 2A: b = 2 DEGREE-4 TARGETS (AND_22, TREEEVAL_T1)")
    print("=" * 82)
    for nm in ("AND_22", "TREEEVAL_T1"):
        tt, sym = targets_b2[nm]
        # w=3: G0_AFFINE UNSAT (deg<=3); test G_ALL_BIJ lin at (2,2), full at (2,2), (3,2), (3,3), (4,2)
        records.append(probe(nm, tt, 2, 3, 2, 2, "G0_AFFINE", "lin", sym, timeout=15))
        records.append(probe(nm, tt, 2, 3, 2, 2, "G_ALL_BIJ", "lin", sym, timeout=15))
        records.append(probe(nm, tt, 2, 3, 3, 2, "G_ALL_BIJ", "full", sym, timeout=20))
        records.append(probe(nm, tt, 2, 3, 3, 3, "G_ALL_BIJ", "full", sym, timeout=20))
        # w=4: G0_AFFINE proved T>=16; confirm (2,2), (3,2); test G_ALL_BIJ full at (2,2), (3,2), (3,3)
        records.append(probe(nm, tt, 2, 4, 2, 2, "G0_AFFINE", "lin", sym, timeout=15))
        records.append(probe(nm, tt, 2, 4, 3, 2, "G0_AFFINE", "lin", sym, timeout=15))
        records.append(probe(nm, tt, 2, 4, 2, 2, "G_ALL_BIJ", "full", sym, timeout=20))
        records.append(probe(nm, tt, 2, 4, 3, 2, "G_ALL_BIJ", "full", sym, timeout=20))
        records.append(probe(nm, tt, 2, 4, 3, 3, "G_ALL_BIJ", "full", sym, timeout=20))
        # w=5: test G0_AFFINE at (2,2), (3,2), (3,3), (4,4) (and full)
        for ty, tz in [(2, 2), (3, 2), (3, 3), (4, 4)]:
            r = probe(nm, tt, 2, 5, ty, tz, "G0_AFFINE", "lin", sym, timeout=20)
            records.append(r)
            if r["status"] == "SAT":
                records.append(probe(nm, tt, 2, 5, ty, tz, "G0_AFFINE", "full", sym, timeout=20))
                break
        # Test w=5 G1_QUAD_SANDWICH full at (3,3) to see if (4,4) is tight!
        records.append(probe(nm, tt, 2, 5, 3, 3, "G1_QUAD_SANDWICH", "full", sym, timeout=20))

    print("\n" + "=" * 82)
    print("PHASE 2A: EXPLICIT VERIFIED CONSTRUCTIONS (w=3 (6,2)/(6,6) & UNIVERSAL w=5 (4,4))")
    print("=" * 82)
    build_w5_44 = build_universal_b2_w5_4_4_factory()

    # w=3 (r=4) explicit constructions
    w_d3_62 = build_deg3_y1y2z1_w3_6_2()
    ok, fail, tot = verify_witness_exhaustive(w_d3_62, targets_b2["DEG3_Y1Y2Z1"][0])
    assert ok and fail == 0
    explicit_witnesses.append({"target": "DEG3_Y1Y2Z1", "label": "F4_nested_Toffoli_w3_6_2", "exhaustive_fail": fail, "exhaustive_states": tot, "witness": w_d3_62})
    print(f"  [EXPLICIT] DEG3_Y1Y2Z1  w=3(r=4) t=(6,2) G1_QUAD_SANDWICH full -> FAIL={fail}/{tot} [PASS]")

    w_and22_66 = build_and22_w3_6_6()
    ok, fail, tot = verify_witness_exhaustive(w_and22_66, targets_b2["AND_22"][0])
    assert ok and fail == 0
    explicit_witnesses.append({"target": "AND_22", "label": "F4_nested_Toffoli_w3_6_6", "exhaustive_fail": fail, "exhaustive_states": tot, "witness": w_and22_66})
    print(f"  [EXPLICIT] AND_22       w=3(r=4) t=(6,6) G1_QUAD_SANDWICH full -> FAIL={fail}/{tot} [PASS]")

    # Universal w=5 (r=6), (4,4) full-rank G1_QUAD_SANDWICH for ALL 8 b=2 targets!
    for nm in ("DEG3_Y1Y2Z1", "DEG3_SYM", "LT_2", "AND_22", "TREEEVAL_T1"):
        tt = targets_b2[nm][0]
        wit = build_w5_44(tt)
        ok, fail, tot = verify_witness_exhaustive(wit, tt)
        assert ok and fail == 0
        explicit_witnesses.append({"target": nm, "label": "universal_b2_w5_4_4_G1_QUAD", "exhaustive_fail": fail, "exhaustive_states": tot, "witness": wit})
        print(f"  [EXPLICIT] {nm:12s} w=5(r=6) t=(4,4) G1_QUAD_SANDWICH full -> FAIL={fail}/{tot} [PASS]")

    # Also store w=5 (r=6) (4,2) full-rank for DEG3_Y1Y2Z1!
    r_and2 = solve_1block([0, 0, 0, 1], 2, 4, 3, "G0_AFFINE", "full", timeout_sec=15)
    A0, A1, A2 = r_and2["witness"]["A_mats"]
    G0, G1, G2 = r_and2["witness"]["F_tables"]
    pad4to5 = lambda m4: [row[:] for row in m4] + [[0, 0]]
    shear_r4 = lambda g16: [u ^ ((g16[u & 15] & 1) << 4) for u in range(32)]
    Az = [[1, 0], [0, 1], [0, 0], [0, 0], [0, 0]]
    wit_d3_42 = {
        "b": 2, "w": 5, "r": 6, "t_y": 4, "t_z": 2, "T": 6,
        "gate_class": "G1_QUAD_SANDWICH", "access_mode": "full",
        "allow_direct_output_input": False, "schedule": "YYZYYZ",
        "A_mats": [pad4to5(A0), pad4to5(A1), Az, pad4to5(A1), pad4to5(A0), Az],
        "A_ranks": [2] * 6, "all_full_rank": True,
        "U_tables": [shear_r4(G1), shear_r4(G2), shear_r4(G2), shear_r4(G1), shear_r4(G0)],
        "F_tables": [[0] * 32 for _ in range(6)], "direct_out": None,
    }
    for u in range(32):
        r0 = u & 1
        r03 = u & 15
        r4 = (u >> 4) & 1
        wit_d3_42["F_tables"][0][u] = r0 & (r4 ^ G0[r03])
        wit_d3_42["F_tables"][2][u] = r0 & (r4 ^ G2[r03])
        wit_d3_42["F_tables"][3][u] = r0 & r4
        wit_d3_42["F_tables"][5][u] = r0 & (r4 ^ G0[r03])
    ok, fail, tot = verify_witness_exhaustive(wit_d3_42, targets_b2["DEG3_Y1Y2Z1"][0])
    assert ok and fail == 0
    explicit_witnesses.append({"target": "DEG3_Y1Y2Z1", "label": "AND2_3call_nested_w5_4_2", "exhaustive_fail": fail, "exhaustive_states": tot, "witness": wit_d3_42})
    print(f"  [EXPLICIT] DEG3_Y1Y2Z1  w=5(r=6) t=(4,2) G1_QUAD_SANDWICH full -> FAIL={fail}/{tot} [PASS]")

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\nPhase 2A completed in {elapsed}s ({len(records)} SAT probes, {len(explicit_witnesses)} explicit witnesses).")
    out_path = os.path.join(os.path.dirname(__file__), "phase2a_b1_b2_results.json")
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(
            {"elapsed_sec": elapsed, "targets": target_info, "records": records, "explicit_witnesses": explicit_witnesses},
            f,
            indent=2,
            ensure_ascii=True,
        )


if __name__ == "__main__":
    main()
