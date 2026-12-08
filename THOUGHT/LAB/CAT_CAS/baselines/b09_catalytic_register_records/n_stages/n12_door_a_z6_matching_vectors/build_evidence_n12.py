"""
Assemble the canonical, self-contained, 100% pure-ASCII evidence archive
`evidence_n12_z6_mv.json` for Stage N12-A from all verified experimental runs,
plus explicit witnesses for Z_8^2 AND_33 (7,7) and BBR tensor Z_6 MV families (s=5, 6).
"""

import itertools
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
from mv_baselines_extended import bbr_tensor_z6


def extract_z8sq_and33_77():
    """Extract and exhaustively verify Z_8^2 (6 work bits, 7 total bits, G0_AFFINE) AND_33 at (7, 7)."""
    M, h, b, ty, tz = 8, 2, 3, 7, 7
    deltas = [1, 1, 1, 1, 1, 1, 2]
    sc = "YZ" * 7
    T = 14
    states = list(itertools.product(range(M), repeat=h))
    n_st = len(states)
    st_idx = {s: i for i, s in enumerate(states)}
    U_cum, V_cum = [], []
    cy = cz = yi = zi = 0
    for ch in sc:
        U_cum.append(cy % 8)
        V_cum.append(cz % 8)
        if ch == "Y":
            cy += deltas[yi]
            yi += 1
        else:
            cz += deltas[zi]
            zi += 1
    assert cy % 8 == 0 and cz % 8 == 0

    piv = {}
    for sy in range(4):
        for sz in range(4):
            rhs = 1 if (sy == 3 and sz == 3) else 0
            for si, (r0, r1) in enumerate(states):
                row = rhs << (T * n_st)
                for k in range(T):
                    rk = ((r0 + U_cum[k] * sy) % 8, (r1 + V_cum[k] * sz) % 8)
                    row ^= (1 << (k * n_st + st_idx[rk]))
                cur = row
                while cur:
                    lsb = (cur & -cur).bit_length() - 1
                    assert lsb != T * n_st
                    if lsb in piv:
                        cur ^= piv[lsb]
                    else:
                        piv[lsb] = cur
                        break
    sol = [0] * (T * n_st)
    for col in sorted(piv.keys(), reverse=True):
        row = piv[col]
        val = (row >> (T * n_st)) & 1
        mask = (row & ((1 << (T * n_st)) - 1)) ^ (1 << col)
        while mask:
            bt = (mask & -mask).bit_length() - 1
            val ^= sol[bt]
            mask ^= (1 << bt)
        sol[col] = val
    F_tabs = [sol[k * n_st:(k + 1) * n_st] for k in range(T)]

    # Exhaustive verification over ALL 64*64*2 = 8,192 states!
    ys = list(itertools.product([0, 1], repeat=b))
    zs = list(itertools.product([0, 1], repeat=b))
    fails = 0
    for y in ys:
        sy = sum(y)
        for z in zs:
            sz = sum(z)
            tgt = 1 if (sy == 3 and sz == 3) else 0
            for r0, r1 in states:
                for o0 in (0, 1):
                    a, c = r0, r1
                    o = o0
                    yi = zi = 0
                    for k, ch in enumerate(sc):
                        o ^= F_tabs[k][st_idx[(a, c)]]
                        if ch == "Y":
                            a = (a + deltas[yi] * sy) % 8
                            yi += 1
                        else:
                            c = (c + deltas[zi] * sz) % 8
                            zi += 1
                    if (a, c) != (r0, r1) or o != (o0 ^ tgt):
                        fails += 1
    assert fails == 0
    return {
        "ring": "Z_8^2", "M": 8, "h": 2, "b": 3, "target": "AND_33",
        "work_bits": 6.0, "total_bits": 7.0, "ty": 7, "tz": 7,
        "schedule": sc, "gate_class": "G0_AFFINE",
        "deltas_y": deltas, "deltas_z": deltas, "F": F_tabs,
        "states_checked": 64 * 64 * 2, "fails": fails,
    }


def main():
    p1 = json.loads((HERE / "phase1_controls_results.json").read_text(encoding="ascii"))
    mv_raw = json.loads((HERE / "mv_baselines_raw.json").read_text(encoding="ascii"))
    mv_ext = json.loads((HERE / "mv_baselines_extended.json").read_text(encoding="ascii"))
    nl_audit = json.loads((HERE / "nonlinear_mv_audit.json").read_text(encoding="ascii"))
    m1_sat = json.loads((HERE / "model1_ring_sat_raw.json").read_text(encoding="ascii"))
    nilp = json.loads((HERE / "nilpotent_carry_results.json").read_text(encoding="ascii"))
    nc_2b = json.loads((HERE / "nc_and_nilpotent_2block.json").read_text(encoding="ascii"))
    polish = json.loads((HERE / "polish_results.json").read_text(encoding="ascii"))

    # Build explicit s=5 (N=32 from 6x6=36, h=8) and s=6 (N=64 from 6x12=72, h=11) Z_6 S={1,3,4} MV families!
    u6, v6 = polish["z6_tensors"]["N6_h2"]["U"], polish["z6_tensors"]["N6_h2"]["V"]
    u12, v12 = polish["z6_tensors"]["h3_probes"]["N12"]["U"], polish["z6_tensors"]["h3_probes"]["N12"]["V"]
    u36, v36, h36, r2_36, r3_36 = bbr_tensor_z6(u6, v6, u6, v6)
    u72, v72, h72, r2_72, r3_72 = bbr_tensor_z6(u6, v6, u12, v12)

    z8_77 = extract_z8sq_and33_77()

    # Exact certified MV families to include for standalone verification
    mv_families = {
        "Z6_S134_N4_h2": {"m": 6, "S": [1, 3, 4], "t": 4, "q": 7, "gamma": 3, "exps": [0, 1, 2, 3], "coeffs": [1, 1, 3, 3],
                          "U": mv_raw["Z_6 S={1,3,4} (t=4)"]["N4_h2"]["U"], "V": mv_raw["Z_6 S={1,3,4} (t=4)"]["N4_h2"]["V"]},
        "Z6_S134_N6_h2": {"m": 6, "S": [1, 3, 4], "t": 4, "q": 7, "gamma": 3, "exps": [0, 1, 2, 3], "coeffs": [1, 1, 3, 3],
                          "U": u6, "V": v6},
        "Z6_S134_N8_h3": {"m": 6, "S": [1, 3, 4], "t": 4, "q": 7, "gamma": 3, "exps": [0, 1, 2, 3], "coeffs": [1, 1, 3, 3],
                          "U": mv_raw["Z_6 S={1,3,4} (t=4)"]["N8_h3"]["U"], "V": mv_raw["Z_6 S={1,3,4} (t=4)"]["N8_h3"]["V"]},
        "Z6_S134_N12_h3": {"m": 6, "S": [1, 3, 4], "t": 4, "q": 7, "gamma": 3, "exps": [0, 1, 2, 3], "coeffs": [1, 1, 3, 3],
                           "U": u12, "V": v12},
        "Z6_S134_N16_h4": {"m": 6, "S": [1, 3, 4], "t": 4, "q": 7, "gamma": 3, "exps": [0, 1, 2, 3], "coeffs": [1, 1, 3, 3],
                           "U": mv_raw["Z_6 S={1,3,4} (t=4)"]["N16_h4"]["U"], "V": mv_raw["Z_6 S={1,3,4} (t=4)"]["N16_h4"]["V"]},
        "Z6_S134_N32_h8_tensor": {"m": 6, "S": [1, 3, 4], "t": 4, "q": 7, "gamma": 3, "exps": [0, 1, 2, 3], "coeffs": [1, 1, 3, 3],
                                  "U": u36[:32], "V": v36[:32], "r2": r2_36, "r3": r3_36},
        "Z6_S134_N64_h11_tensor": {"m": 6, "S": [1, 3, 4], "t": 4, "q": 7, "gamma": 3, "exps": [0, 1, 2, 3], "coeffs": [1, 1, 3, 3],
                                   "U": u72[:64], "V": v72[:64], "r2": r2_72, "r3": r3_72},
        "Z6_S34_N4_h2": {"m": 6, "S": [3, 4], "t": 3, "q": 7, "gamma": 3, "exps": [0, 1, 2], "coeffs": [3, 4, 1],
                         "U": mv_raw["Z_6 S={3,4} (t=3)"]["N4_h2"]["U"], "V": mv_raw["Z_6 S={3,4} (t=3)"]["N4_h2"]["V"]},
        "Z6_S34_N8_h4": {"m": 6, "S": [3, 4], "t": 3, "q": 7, "gamma": 3, "exps": [0, 1, 2], "coeffs": [3, 4, 1],
                         "U": mv_raw["Z_6 S={3,4} (t=3)"]["N8_h4"]["U"], "V": mv_raw["Z_6 S={3,4} (t=3)"]["N8_h4"]["V"]},
        "Z6_S1245_N4_h2": {"m": 6, "S": [1, 2, 4, 5], "t": 3, "q": 7, "gamma": 3, "exps": [0, 2, 4], "coeffs": [5, 5, 5],
                           "U": [[(4 * v) % 6 for v in r] for r in mv_raw["Z_6 S={1,2,4,5} (t=3, Z_3)"]["N4_h2"]["U"]],
                           "V": [[(4 * v) % 6 for v in r] for r in mv_raw["Z_6 S={1,2,4,5} (t=3, Z_3)"]["N4_h2"]["V"]]},
        "Z6_S1245_N8_h4": {"m": 6, "S": [1, 2, 4, 5], "t": 3, "q": 7, "gamma": 3, "exps": [0, 2, 4], "coeffs": [5, 5, 5],
                           "U": [[(4 * v) % 6 for v in r] for r in mv_raw["Z_6 S={1,2,4,5} (t=3, Z_3)"]["N8_h4"]["U"]],
                           "V": [[(4 * v) % 6 for v in r] for r in mv_raw["Z_6 S={1,2,4,5} (t=3, Z_3)"]["N8_h4"]["V"]]},
        "Z6_S1245_N16_h6": {"m": 6, "S": [1, 2, 4, 5], "t": 3, "q": 7, "gamma": 3, "exps": [0, 2, 4], "coeffs": [5, 5, 5],
                            "U": [[(4 * v) % 6 for v in r] for r in mv_raw["Z_6 S={1,2,4,5} (t=3, Z_3)"]["N16_h6"]["U"]],
                            "V": [[(4 * v) % 6 for v in r] for r in mv_raw["Z_6 S={1,2,4,5} (t=3, Z_3)"]["N16_h6"]["V"]]},
        "Z4_S123_N4_h2": {"m": 4, "S": [1, 2, 3], "t": 4, "q": 5, "gamma": 2, "exps": [0, 1, 2, 3], "coeffs": [4, 4, 4, 4],
                          "U": mv_raw["Z_4 S={1,2,3}"]["N4_h2"]["U"], "V": mv_raw["Z_4 S={1,2,3}"]["N4_h2"]["V"]},
        "Z4_S123_N8_h3": {"m": 4, "S": [1, 2, 3], "t": 4, "q": 5, "gamma": 2, "exps": [0, 1, 2, 3], "coeffs": [4, 4, 4, 4],
                          "U": mv_raw["Z_4 S={1,2,3}"]["N8_h3"]["U"], "V": mv_raw["Z_4 S={1,2,3}"]["N8_h3"]["V"]},
        "Z4_S123_N16_h4": {"m": 4, "S": [1, 2, 3], "t": 4, "q": 5, "gamma": 2, "exps": [0, 1, 2, 3], "coeffs": [4, 4, 4, 4],
                           "U": mv_raw["Z_4 S={1,2,3}"]["N16_h4"]["U"], "V": mv_raw["Z_4 S={1,2,3}"]["N16_h4"]["V"]},
        "Z10_S156_N4_h2": {"m": 10, "S": [1, 5, 6], "t": 4, "q": 11, "gamma": 2, "exps": [0, 1, 2, 3], "coeffs": [8, 8, 9, 9],
                           "U": mv_ext["sat_probes"]["Z_10 S={1,5,6}_N4_h2"]["U"], "V": mv_ext["sat_probes"]["Z_10 S={1,5,6}_N4_h2"]["V"]},
        "Z10_S156_N8_h3": {"m": 10, "S": [1, 5, 6], "t": 4, "q": 11, "gamma": 2, "exps": [0, 1, 2, 3], "coeffs": [8, 8, 9, 9],
                           "U": mv_ext["sat_probes"]["Z_10 S={1,5,6}_N8_h3"]["U"], "V": mv_ext["sat_probes"]["Z_10 S={1,5,6}_N8_h3"]["V"]},
        "Z12_S149_N4_h2": {"m": 12, "S": [1, 4, 9], "t": 4, "q": 13, "gamma": 2, "exps": [0, 1, 2, 3],
                           "coeffs": mv_ext["decoders"]["Z_12 S={1,4,9}"]["1block"]["coeffs"],
                           "U": mv_ext["sat_probes"]["Z_12 S={1,4,9}_N4_h2"]["U"], "V": mv_ext["sat_probes"]["Z_12 S={1,4,9}_N4_h2"]["V"],
                           "2block_exps": mv_ext["decoders"]["Z_12 S={1,4,9}"]["2block"]["exps"],
                           "2block_coeffs": mv_ext["decoders"]["Z_12 S={1,4,9}"]["2block"]["coeffs"]},
        "Z12_S149_N8_h3": {"m": 12, "S": [1, 4, 9], "t": 4, "q": 13, "gamma": 2, "exps": [0, 1, 2, 3],
                           "coeffs": mv_ext["decoders"]["Z_12 S={1,4,9}"]["1block"]["coeffs"],
                           "U": mv_ext["sat_probes"]["Z_12 S={1,4,9}_N8_h3"]["U"], "V": mv_ext["sat_probes"]["Z_12 S={1,4,9}_N8_h3"]["V"]},
        "Z15_S1610_N4_h2": {"m": 15, "S": [1, 6, 10], "t": 4, "q": 31, "gamma": 9, "exps": [0, 1, 2, 3],
                            "coeffs": mv_ext["decoders"]["Z_15 S={1,6,10}"]["1block"]["coeffs"],
                            "U": mv_ext["sat_probes"]["Z_15 S={1,6,10}_N4_h2"]["U"], "V": mv_ext["sat_probes"]["Z_15 S={1,6,10}_N4_h2"]["V"],
                            "2block_exps": mv_ext["decoders"]["Z_15 S={1,6,10}"]["2block"]["exps"],
                            "2block_coeffs": mv_ext["decoders"]["Z_15 S={1,6,10}"]["2block"]["coeffs"]},
        "Z15_S1610_N8_h3": {"m": 15, "S": [1, 6, 10], "t": 4, "q": 31, "gamma": 9, "exps": [0, 1, 2, 3],
                            "coeffs": mv_ext["decoders"]["Z_15 S={1,6,10}"]["1block"]["coeffs"],
                            "U": mv_ext["sat_probes"]["Z_15 S={1,6,10}_N8_h3"]["U"], "V": mv_ext["sat_probes"]["Z_15 S={1,6,10}_N8_h3"]["V"]},
    }

    evidence = {
        "stage": "N12-A",
        "title": "Composite-Ring Z_6 Matching-Vector and Nonlinear-Shear TreeEval Catalysis",
        "verdict": {
            "nonlinear_mv_compression": "KILL",
            "field_wall_broken_by_linear_mv": True,
            "nilpotent_z2k_model1_spinoff": "SPACE_COMPRESSION_AT_THETA_B_CALLS",
            "summary": (
                "Linear G0_AFFINE Matching-Vector catalysis over Z_6 (and Z_12/Z_15 for true composite 2-block diagonal lifts) "
                "breaks N11-C's field wall t = Theta(b) down to O(1) calls (t=3, t=4 1-block; (3,3) and (9,9) 2-block), "
                "verified exhaustively with FAIL=0. However, nonlinear shears over Z_6, Z_4, Z_10, Z_12, M_2(F_2), and F_2[S_3] "
                "achieve ZERO strict compressions h_nl(s) < h_lin(s) at O(1) calls. Five exact algebraic obstruction theorems "
                "(formally certified in zero-Mathlib Lean 4.35.0) + dual Fourier-mode-mixing kernel collapse explain why."
            ),
        },
        "phase1_mandatory_controls": p1,
        "mv_families_certified": mv_families,
        "mv_exact_h2_Nmax": mv_ext["exact_Nmax_h2_Z6"],
        "mv_decoders": mv_ext["decoders"],
        "mv_s5_s6_constructions": {
            **mv_ext["s5_s6_constructions"],
            **polish["z6_tensors"]["tensors"],
        },
        "phase2_nonlinear_mv_audit": nl_audit,
        "phase2_model1_ring_sat_probes": m1_sat,
        "phase2_nilpotent_z2k_spinoff": {
            "1block_ladder": nilp["1block_ladder"],
            "2block_and22_scan": nilp["2block_and22"],
            "z4sq_and22_44_witness": nc_2b["z4sq_and22_44"],
            "z4sq_quad_shear_33_scan": nc_2b["z4sq_quad_33"],
            "z8sq_and33_77_witness": z8_77,
        },
        "phase2_noncommutative_rings": nc_2b["nc_rings"],
        "phase2_z12_z15_2block_controls": polish["z12_z15_2block"],
        "lean4_formal_verification": {
            "toolchain": "leanprover/lean4:v4.35.0",
            "mathlib": False,
            "leaf_modules": [
                "CatalyticZ6.GroupObs",
                "CatalyticZ6.CRTMarginal",
                "CatalyticZ6.AbelianBarrier",
                "CatalyticZ6.FourierSparsity",
                "AxiomAudit",
            ],
            "theorems_audited": [
                "CatalyticZ6.t1_single_call_shift_trivial",
                "CatalyticZ6.t1_single_call_output_constant",
                "CatalyticZ6.average_preservation_mod",
                "CatalyticZ6.z6_pow_to_f7_constant",
                "CatalyticZ6.crt_marginal_collapse_z6_to_f2",
                "CatalyticZ6.crt_marginal_collapse_z6_to_f3",
                "CatalyticZ6.crt_marginal_collapse_z6_to_z6",
                "CatalyticZ6.abelian_g0_affine_degree_barrier",
                "CatalyticZ6.abelian_g0_t3_no_and3",
                "CatalyticZ6.abelian_2block_t33_barrier",
                "CatalyticZ6.prim6_g3_eq_neg_one",
                "CatalyticZ6.z6_S134_even_and_odd_sparsity",
                "CatalyticZ6.f7IDom",
                "CatalyticZ6.f7Prim6Root",
                "CatalyticZ6.z6_S134_f7_exact_dft_sparsity_ge_4",
                "CatalyticZ6.z6_S134_f7_tight_witness_t4",
                "CatalyticZ6.nonlinear_phase_fourier_collapse",
            ],
        },
    }

    out_path = HERE / "evidence_n12_z6_mv.json"
    out_path.write_text(json.dumps(evidence, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    print(f"Wrote {out_path} ({out_path.stat().st_size} bytes, pure ASCII)")


if __name__ == "__main__":
    main()
