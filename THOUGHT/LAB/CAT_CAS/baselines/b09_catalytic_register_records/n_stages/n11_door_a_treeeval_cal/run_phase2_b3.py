"""
Stage N11-C Phase 2B:
  1. b = 3 (s = 6) 2-Block P(y, z) Calibration over F_2 for r <= 6 (w <= 5):
     - IP_3(y, z) = y1*z1 ^ y2*z2 ^ y3*z3 (degree 2, bilinear rank 3)
     - DEG2_B3_MIXED = y1*y2 ^ z1*z2 ^ IP_3 (degree 2, intra+cross)
     - DEG3_B3_MONO = y1*y2*z1 (degree 3, single monomial)
     - DEG3_B3_CROSS = y1*y2*z3 ^ y3*z1*z2 (degree 3, symmetric, all 6 vars)
     - DEG3_B3_IC = y1*y2*y3 ^ z1*z2*z3 ^ IP_3 (degree 3, intra-block cubic + IP_3)
     - AND_33 = y1*y2*y3*z1*z2*z3 (degree 6, maximum degree at b=3)
  2. Explicit F_8-nested construction for b=3 AND_3 (w=3, r=4, t=8 full) and
     AND_33 (w=4, r=5, t=(14,14) full, G_ALL_BIJ cubic shear) + exact linear-algebraic
     verification over all 2^(r+2b) states.
  3. Extended single-block AND_3 probe at w=4, 5, 6 in G0_AFFINE to test whether
     the w=4, t=3 miracle for AND_2 extends to AND_3.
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
from sat_1block_diag import solve_1block, verify_1block_witness_exhaustive
from run_phase2_b1_b2 import compute_anf_f2, probe, solve_f2_linear


# F_8 = F_2[a] / (a^3 + a + 1)
def f8_mul_scalar(a, b):
    """Multiply two elements a, b in F_8 represented as 3-bit ints."""
    res = 0
    for i in range(3):
        if (b >> i) & 1:
            res ^= a << i
    # Reduce mod x^3 + x + 1 (0b1011 = 11)
    for bit in (4, 3):
        if (res >> bit) & 1:
            res ^= 0b1011 << (bit - 3)
    return res & 7


def f8_mul_mat(alpha):
    """Return 3x3 F_2 matrix for multiplication by alpha in F_8."""
    cols = [f8_mul_scalar(alpha, 1 << j) for j in range(3)]
    return [[(cols[j] >> i) & 1 for j in range(3)] for i in range(3)]


def build_f8_and3_and_and33():
    """
    Construct:
      1) Single-block AND_3 (w=3, r=4, t=8, full-rank F_8, G0_AFFINE)
      2) 2-block AND_33 (w=4, r=5, t=(14,14), full-rank F_8-nested cubic shear, G_ALL_BIJ)
    """
    # Order of 8 F_8 points: 0, 1, 2, 3, 4, 5, 6, 7 (Wait: choose an ordering where
    # consecutive differences beta[k] ^ beta[k-1] are all nonzero -> ANY ordering of 8 distinct elements!)
    betas = [0, 1, 2, 3, 4, 5, 6, 7]
    deltas = [betas[k] ^ betas[k - 1] for k in range(1, 8)] + [betas[7]]
    assert all(d != 0 for d in deltas)
    A_mats_3 = [f8_mul_mat(d) for d in deltas]

    # Build linear system over F_2 for G_0..G_7 (8 * 8 = 64 vars) across all (y, r0) in 8x8=64 states
    M_sys = np.zeros((64, 64), dtype=np.uint8)
    for y in range(8):
        for r0 in range(8):
            row = y * 8 + r0
            for k in range(8):
                st = r0 ^ f8_mul_scalar(betas[k], y)
                M_sys[row, k * 8 + st] ^= 1

    tt_and3 = [1 if y == 7 else 0 for y in range(8)]
    rhs = np.repeat(np.array(tt_and3, dtype=np.uint8), 8)
    sol = solve_f2_linear(M_sys, rhs)
    assert sol is not None, "F_8 AND_3 linear system failed!"
    G = [sol[k * 8 : (k + 1) * 8].tolist() for k in range(8)]

    wit_and3 = {
        "s": 3,
        "w": 3,
        "r": 4,
        "t": 8,
        "gate_class": "G0_AFFINE",
        "access_mode": "full",
        "A_mats": A_mats_3,
        "U_tables": [list(range(8)) for _ in range(7)],
        "F_tables": G,
    }
    ok1, fail1, tot1 = verify_1block_witness_exhaustive(wit_and3, tt_and3)
    assert ok1 and fail1 == 0

    # Now nest into w=4 (r=5), (t_y, t_z) = (14, 14), full-rank F_8-nested cubic shear for AND_33!
    # Forward 7 Y calls: deltas[0..6] (net shift betas[7]*Y), shears G[1..7] onto R_3
    # Forward 7 Z calls: deltas[0..6] (net shift betas[7]*Z), passive O ^= R_3 * G[0..7]
    # Reverse 7 Y calls: deltas[6..0], shears G[7..0] onto R_3
    # Reverse 7 Z calls: deltas[6..0], passive O ^= R_3 * G[7..0]
    def pad3to4(m3):
        return [row[:] for row in m3] + [[0, 0, 0]]

    def shear_r3(g8):
        return [u ^ ((g8[u & 7] & 1) << 3) for u in range(16)]

    fwd_mats = [pad3to4(A_mats_3[k]) for k in range(7)]
    rev_mats = [pad3to4(A_mats_3[k]) for k in range(6, -1, -1)]
    schedule = "Y" * 7 + "Z" * 7 + "Y" * 7 + "Z" * 7  # T = 28
    A_mats_28 = fwd_mats + fwd_mats + rev_mats + rev_mats
    id16 = list(range(16))

    # U_tables has length T - 1 = 27 (index k = 0..26, applied after call k):
    # k = 0..6 (after Y0..Y6): shear_r3(G[k+1])
    # k = 7..12 (after Z0..Z5): id16
    # k = 13 (after Z6, before rev Y0): shear_r3(G[7])
    # k = 14..19 (after rev Y0..Y5): shear_r3(G[20 - k]) -> G[6], G[5], G[4], G[3], G[2], G[1]
    # k = 20 (after rev Y6, before rev Z0): shear_r3(G[0])
    # k = 21..26 (after rev Z0..Z5): id16
    U_tables = []
    for k in range(7):
        U_tables.append(shear_r3(G[k + 1]))
    for _ in range(6):
        U_tables.append(id16)
    U_tables.append(shear_r3(G[7]))
    for j in range(6, 0, -1):
        U_tables.append(shear_r3(G[j]))
    U_tables.append(shear_r3(G[0]))
    for _ in range(6):
        U_tables.append(id16)
    assert len(U_tables) == 27

    # F_tables has length 28:
    # F[0]: after Z_rev6 (folds into F[0]): (r3 ^ G[0][r02]) & G[0][r02]
    # F[7] (before Z0, before U[6]=G[7]): (r3 ^ G[7][r02]) & G[0][r02]
    # F[8..13] (after Z0..Z5): r3 & G[k - 7][r02]  (G[1]..G[6])
    # F[14] (after Z6, before U[13]=G[7]): r3 & G[7][r02]
    # F[21] (after rev Y6, before U[20]=G[0]): (r3 ^ G[0][r02]) & G[7][r02]
    # F[22..27] (after rev Z0..Z5): r3 & G[28 - k][r02] (G[6]..G[1])
    F_tables = [[0] * 16 for _ in range(28)]
    for u in range(16):
        r02 = u & 7
        r3 = (u >> 3) & 1
        F_tables[0][u] = (r3 ^ G[0][r02]) & G[0][r02]
        F_tables[7][u] = (r3 ^ G[7][r02]) & G[0][r02]
        for j in range(1, 7):
            F_tables[7 + j][u] = r3 & G[j][r02]
        F_tables[14][u] = r3 & G[7][r02]
        F_tables[21][u] = (r3 ^ G[0][r02]) & G[7][r02]
        for j in range(6, 0, -1):
            F_tables[28 - j][u] = r3 & G[j][r02]

    wit_and33 = {
        "b": 3,
        "w": 4,
        "r": 5,
        "t_y": 14,
        "t_z": 14,
        "T": 28,
        "gate_class": "G_ALL_BIJ",
        "access_mode": "full",
        "allow_direct_output_input": False,
        "schedule": schedule,
        "A_mats": A_mats_28,
        "A_ranks": [3] * 28,
        "all_full_rank": True,
        "U_tables": U_tables,
        "F_tables": F_tables,
        "direct_out": None,
    }
    tt_and33 = eval_truth_table(lambda y, z: 1 if (y == 7 and z == 7) else 0, 3)
    ok2, fail2, tot2 = verify_witness_exhaustive(wit_and33, tt_and33)
    assert ok2 and fail2 == 0 and tot2 == (1 << (5 + 6))
    return (wit_and3, fail1, tot1), (wit_and33, fail2, tot2)


def main():
    t0 = time.perf_counter()
    b3_records = []
    explicit_b3 = []
    and3_extra = []

    def ip3_fn(y, z):
        return ((y & 1) & (z & 1)) ^ (((y >> 1) & 1) & ((z >> 1) & 1)) ^ (((y >> 2) & 1) & ((z >> 2) & 1))

    targets_b3 = {
        "IP_3": (eval_truth_table(ip3_fn, 3), True),
        "DEG2_B3_MIXED": (
            eval_truth_table(
                lambda y, z: ((y & 1) & ((y >> 1) & 1)) ^ ((z & 1) & ((z >> 1) & 1)) ^ ip3_fn(y, z),
                3,
            ),
            True,
        ),
        "DEG3_B3_MONO": (
            eval_truth_table(lambda y, z: (y & 1) & ((y >> 1) & 1) & (z & 1), 3),
            False,
        ),
        "DEG3_B3_CROSS": (
            eval_truth_table(
                lambda y, z: ((y & 1) & ((y >> 1) & 1) & ((z >> 2) & 1))
                ^ (((y >> 2) & 1) & (z & 1) & ((z >> 1) & 1)),
                3,
            ),
            True,
        ),
        "DEG3_B3_IC": (
            eval_truth_table(lambda y, z: (1 if y == 7 else 0) ^ (1 if z == 7 else 0) ^ ip3_fn(y, z), 3),
            True,
        ),
        "AND_33": (
            eval_truth_table(lambda y, z: 1 if (y == 7 and z == 7) else 0, 3),
            True,
        ),
    }

    target_info = {}
    print("=" * 82)
    print("STAGE N11-C PHASE 2B: b = 3 (s = 6) CALIBRATION OVER F_2 (r <= 6)")
    print("=" * 82)
    for nm, (tt, sym) in targets_b3.items():
        monos, deg = compute_anf_f2(tt, 3)
        target_info[nm] = {"b": 3, "deg": deg, "symmetric_yz": sym, "anf": " ^ ".join(monos), "tt": tt}
        print(f"  {nm:14s} b=3 deg={deg} sym={sym!s:5s} ANF = {' ^ '.join(monos)}")

    # ------------------------------------------------------------------
    # 1. IP_3 (degree 2, bilinear rank 3)
    # ------------------------------------------------------------------
    print("\n--- Target: IP_3 ---")
    tt, sym = targets_b3["IP_3"]
    # w=2 (r=3): S_4 == AGL_2
    for ty, tz in [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4)]:
        r = probe("IP_3", tt, 3, 2, ty, tz, "G0_AFFINE", "lin", sym, timeout=20)
        b3_records.append(r)
        if r["status"] == "SAT":
            break
    # w=3 (r=4): G0_AFFINE (2,2) UNSAT (3x3 alt rank<=2!), check (3,2), (3,3) + G_ALL_BIJ (2,2)
    for ty, tz in [(2, 2), (3, 2), (3, 3)]:
        r = probe("IP_3", tt, 3, 3, ty, tz, "G0_AFFINE", "lin", sym, timeout=25)
        b3_records.append(r)
        if r["status"] == "SAT":
            b3_records.append(probe("IP_3", tt, 3, 3, ty, tz, "G0_AFFINE", "full", sym, timeout=25))
            break
    b3_records.append(probe("IP_3", tt, 3, 3, 2, 2, "G1_QUAD_SANDWICH", "full", sym, timeout=25))
    b3_records.append(probe("IP_3", tt, 3, 3, 2, 2, "G_ALL_BIJ", "full", sym, timeout=25))
    b3_records.append(probe("IP_3", tt, 3, 3, 2, 2, "G_ALL_BIJ", "lin", sym, timeout=25))
    # w=4 (r=5) and w=5 (r=6): expect (2,2) SAT full in G0_AFFINE!
    b3_records.append(probe("IP_3", tt, 3, 4, 2, 2, "G0_AFFINE", "lin", sym, timeout=25))
    b3_records.append(probe("IP_3", tt, 3, 4, 2, 2, "G0_AFFINE", "full", sym, timeout=25))
    b3_records.append(probe("IP_3", tt, 3, 5, 2, 2, "G0_AFFINE", "full", sym, timeout=25))

    # ------------------------------------------------------------------
    # 2. DEG2_B3_MIXED (degree 2, intra+IP3)
    # ------------------------------------------------------------------
    print("\n--- Target: DEG2_B3_MIXED ---")
    tt, sym = targets_b3["DEG2_B3_MIXED"]
    for w in (3, 4, 5):
        for ty, tz in [(2, 2), (3, 2), (3, 3), (4, 3), (4, 4)]:
            if w == 5 and (ty + tz) > 6:
                continue
            r = probe("DEG2_B3_MIXED", tt, 3, w, ty, tz, "G0_AFFINE", "lin", sym, timeout=25)
            b3_records.append(r)
            if r["status"] == "SAT":
                b3_records.append(probe("DEG2_B3_MIXED", tt, 3, w, ty, tz, "G0_AFFINE", "full", sym, timeout=25))
                break
            if r["status"] == "TIMEOUT":
                break
    b3_records.append(probe("DEG2_B3_MIXED", tt, 3, 3, 2, 2, "G_ALL_BIJ", "full", sym, timeout=25))
    b3_records.append(probe("DEG2_B3_MIXED", tt, 3, 4, 2, 2, "G_ALL_BIJ", "full", sym, timeout=25))

    # ------------------------------------------------------------------
    # 3. Degree-3 targets at b = 3: DEG3_B3_MONO, DEG3_B3_CROSS, DEG3_B3_IC
    # ------------------------------------------------------------------
    for nm in ("DEG3_B3_MONO", "DEG3_B3_CROSS", "DEG3_B3_IC"):
        print(f"\n--- Target: {nm} ---")
        tt, sym = targets_b3[nm]
        # w=3: (2,2) G0_AFFINE and G_ALL_BIJ full
        b3_records.append(probe(nm, tt, 3, 3, 2, 2, "G0_AFFINE", "lin", sym, timeout=20))
        b3_records.append(probe(nm, tt, 3, 3, 2, 2, "G_ALL_BIJ", "full", sym, timeout=20))
        # w=4: G0_AFFINE at (2,2), (3,2), (3,3) + G_ALL_BIJ full at (2,2)
        for ty, tz in [(2, 2), (3, 2), (3, 3)]:
            r = probe(nm, tt, 3, 4, ty, tz, "G0_AFFINE", "lin", sym, timeout=25)
            b3_records.append(r)
            if r["status"] == "SAT":
                b3_records.append(probe(nm, tt, 3, 4, ty, tz, "G0_AFFINE", "full", sym, timeout=25))
                break
            if r["status"] == "TIMEOUT":
                break
        b3_records.append(probe(nm, tt, 3, 4, 2, 2, "G_ALL_BIJ", "full", sym, timeout=25))
        # w=5: G0_AFFINE at (2,2), (3,2), (3,3)
        for ty, tz in [(2, 2), (3, 2), (3, 3)]:
            r = probe(nm, tt, 3, 5, ty, tz, "G0_AFFINE", "lin", sym, timeout=30)
            b3_records.append(r)
            if r["status"] == "SAT":
                b3_records.append(probe(nm, tt, 3, 5, ty, tz, "G0_AFFINE", "full", sym, timeout=30))
                break
            if r["status"] == "TIMEOUT":
                break

    # ------------------------------------------------------------------
    # 4. AND_33 (degree 6 at b = 3): G0_AFFINE proved UNSAT for all w<=5;
    #    verify G_ALL_BIJ full at (2,2) w=3,4 AND our explicit F_8-nested (14,14) w=4 witness!
    # ------------------------------------------------------------------
    print("\n--- Target: AND_33 (degree 6) ---")
    tt_33 = targets_b3["AND_33"][0]
    b3_records.append(probe("AND_33", tt_33, 3, 3, 2, 2, "G_ALL_BIJ", "full", True, timeout=20))
    b3_records.append(probe("AND_33", tt_33, 3, 4, 2, 2, "G_ALL_BIJ", "full", True, timeout=25))

    (wit_and3, f1, t1), (wit_and33, f2, t2) = build_f8_and3_and_and33()
    explicit_b3.append({"target": "AND_3_1block", "label": "F8_norm_w3_t8_full", "exhaustive_fail": f1, "exhaustive_states": t1, "witness": wit_and3})
    explicit_b3.append({"target": "AND_33", "label": "F8_nested_cubic_w4_14_14_full", "exhaustive_fail": f2, "exhaustive_states": t2, "witness": wit_and33})
    print(f"  [EXPLICIT] 1-block AND_3  w=3(r=4) t=8       G0_AFFINE full -> FAIL={f1}/{t1} [PASS]")
    print(f"  [EXPLICIT] 2-block AND_33 w=4(r=5) t=(14,14) G_ALL_BIJ full -> FAIL={f2}/{t2} [PASS]")

    # Also build explicit w=5 (r=6), (4, 2) full-rank G1_QUAD_SANDWICH witness for DEG3_B3_MONO!
    r_and2 = solve_1block([0, 0, 0, 1], 2, 4, 3, "G0_AFFINE", "full", timeout_sec=15)
    A0, A1, _ = r_and2["witness"]["A_mats"]
    G0, G1, G2 = r_and2["witness"]["F_tables"]
    # Extend 4x2 A0, A1 to 5x3 full-rank by putting column 2 = e_3? Wait: check rank!
    # For DEG3_B3_MONO = y1*y2*z1, use lin (column 2 = 0) AND check if full-rank works by putting col 2 in R_4?
    # Wait: R_4 holds y1*y2, we don't want y3 in R_4! Keep lin (exact rank-2) for w=5, (4,2):
    pad4to5_b3 = lambda m4: [row[:] + [0] for row in m4] + [[0, 0, 0]]
    shear_r4 = lambda g16: [u ^ ((g16[u & 15] & 1) << 4) for u in range(32)]
    Az3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [0, 0, 0]]
    wit_b3_mono = {
        "b": 3, "w": 5, "r": 6, "t_y": 4, "t_z": 2, "T": 6,
        "gate_class": "G1_QUAD_SANDWICH", "access_mode": "lin",
        "allow_direct_output_input": False, "schedule": "YYZYYZ",
        "A_mats": [pad4to5_b3(A0), pad4to5_b3(A1), Az3, pad4to5_b3(A1), pad4to5_b3(A0), Az3],
        "A_ranks": [2, 2, 3, 2, 2, 3], "all_full_rank": False,
        "U_tables": [shear_r4(G1), shear_r4(G2), shear_r4(G2), shear_r4(G1), shear_r4(G0)],
        "F_tables": [[0] * 32 for _ in range(6)], "direct_out": None,
    }
    for u in range(32):
        r0 = u & 1
        r03 = u & 15
        r4 = (u >> 4) & 1
        wit_b3_mono["F_tables"][0][u] = r0 & (r4 ^ G0[r03])
        wit_b3_mono["F_tables"][2][u] = r0 & (r4 ^ G2[r03])
        wit_b3_mono["F_tables"][3][u] = r0 & r4
        wit_b3_mono["F_tables"][5][u] = r0 & (r4 ^ G0[r03])
    ok3, f3, t3 = verify_witness_exhaustive(wit_b3_mono, targets_b3["DEG3_B3_MONO"][0])
    assert ok3 and f3 == 0
    explicit_b3.append({"target": "DEG3_B3_MONO", "label": "AND2_3call_nested_b3_w5_4_2_lin", "exhaustive_fail": f3, "exhaustive_states": t3, "witness": wit_b3_mono})
    print(f"  [EXPLICIT] DEG3_B3_MONO   w=5(r=6) t=(4,2)   G1_QUAD   lin  -> FAIL={f3}/{t3} [PASS]")

    # ------------------------------------------------------------------
    # 5. Extra single-block AND_3 probe: can AND_3 beat t=8 at w=4, 5, 6 in G0_AFFINE?
    # ------------------------------------------------------------------
    print("\n--- Extra Diagnostic: Single-block AND_3 in G0_AFFINE (w=4,5,6; t=4,5,6,7) ---")
    tt_and3 = [1 if x == 7 else 0 for x in range(8)]
    for w in (4, 5, 6):
        t_vals = [4, 5, 6, 7] if w <= 5 else [4, 5]
        for t in t_vals:
            r = solve_1block(tt_and3, 3, w, t, "G0_AFFINE", "full", timeout_sec=25)
            and3_extra.append(r)
            print(f"  AND_3 w={w}(r={w+1}) t={t} G0_AFFINE full -> {r['status']:7s} cl={r['nclauses']:7d} t={r['solve_sec']:6.3f}s", flush=True)
            if r["status"] == "SAT":
                break

    elapsed = round(time.perf_counter() - t0, 2)
    print(f"\nPhase 2B completed in {elapsed}s (b3={len(b3_records)}, explicit={len(explicit_b3)}, and3_extra={len(and3_extra)}).")
    out_path = os.path.join(os.path.dirname(__file__), "phase2b_b3_results.json")
    with open(out_path, "w", encoding="ascii") as f:
        json.dump(
            {
                "elapsed_sec": elapsed,
                "targets_b3": target_info,
                "b3_records": b3_records,
                "explicit_b3": explicit_b3,
                "and3_extra": and3_extra,
            },
            f,
            indent=2,
            ensure_ascii=True,
        )


if __name__ == "__main__":
    main()
