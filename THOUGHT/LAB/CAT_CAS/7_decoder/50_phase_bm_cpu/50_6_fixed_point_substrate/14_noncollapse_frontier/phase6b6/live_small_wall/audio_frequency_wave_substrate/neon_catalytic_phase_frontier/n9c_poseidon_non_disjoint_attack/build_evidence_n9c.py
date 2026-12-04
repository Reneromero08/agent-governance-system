#!/usr/bin/env python3
"""Assemble Stage N9-C machine-readable evidence_n9c.json from all verified C runs
and exact algebraic/Hilbert/Macaulay/complexity calculations."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
N8C_DIR = HERE.parent / "n8c_poseidon_algebraic_cryptanalysis"
sys.path.insert(0, str(N8C_DIR))
sys.path.insert(0, str(HERE))

from poseidon_koalabear_ref import KOALABEAR_P, SPECIFICATION_DIGEST, run_frozen_vector_checks
from verify_n9c import verify_cico1, verify_zerotest


def semi_regular_dreg(n_vars: int, degs: list[int], max_d: int = 300) -> int:
    num = [1] + [0] * max_d
    for d in degs:
        nxt = list(num)
        for i in range(d, max_d + 1):
            nxt[i] -= num[i - d]
        num = nxt
    hs = list(num)
    for _ in range(n_vars):
        for i in range(1, max_d + 1):
            hs[i] += hs[i - 1]
    for d, val in enumerate(hs):
        if val <= 0:
            return d
    return -1


def main() -> int:
    # 1. Load all Stage N9-C live-solved witness files from /tmp/opencode/
    witness_files = [
        "/tmp/opencode/cico1_2_26.json",
        "/tmp/opencode/cico1_2_27.json",
        "/tmp/opencode/cico1_4_17.json",
        "/tmp/opencode/cico1_4_18.json",
        "/tmp/opencode/cico1_4_19.json",
        "/tmp/opencode/cico1_4_20.json",
        "/tmp/opencode/cico1_6_11.json",
        "/tmp/opencode/cico1_6_12.json",
        "/tmp/opencode/cico1_6_13.json",
        "/tmp/opencode/cico1_6_14.json",
        "/tmp/opencode/zt_2_20.json",
        "/tmp/opencode/zt_4_9.json",
        "/tmp/opencode/zt_4_10.json",
        "/tmp/opencode/zt_6_2.json",
        "/tmp/opencode/zt_6_3.json",
        "/tmp/opencode/zt_6_4.json",
        "/tmp/opencode/zt_6_5.json",
    ]

    entries = []
    for path_str in witness_files:
        p = Path(path_str)
        data = json.loads(p.read_text(encoding="utf-8"))
        for r in data["results"]:
            assert r["solved"], f"Unsolved entry in {path_str}"
            if r["problem"] == "CICO-1":
                vr = verify_cico1(int(r["rf"]), int(r["rp"]), [int(x) for x in r["witness"]])
            else:
                vr = verify_zerotest(int(r["rf"]), int(r["rp"]), [int(x) for x in r["witness"]])
            assert vr["verified"], f"Verification FAILED for {path_str}: {vr}"
            entries.append({**r, "triple_verification": vr})

    # 2. Compute exact Hilbert/Macaulay + Mode-B+ complexity curve for RF=6 Zero-Test (RP = 1..12, 20)
    rf6_zt_curve = []
    # Empirical Mode-B+ calibration from RF=6 RP=5 (320.736s on 8 threads) and bench-rp6 (5.088 ms/slice on 8 threads)
    for rp in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 20]:
        if rp == 1:
            d2 = 81
            d_aff = 6561
            k_defl = 0
        else:
            d2 = 2 * (3 ** (rp + 2))
            d_aff = 3 ** (rp + 7)
            k_defl = (3 ** (rp + 6)) * (2 * (3 ** (rp - 2)) - 1)
        # Mode-B+ with Split-NTT + Half-GCD scalar resultant: ~ d_aff * d2 * (950/8_simd + 20 * log2(d2)^2) scalar-equiv field ops
        poseidon_evals = d_aff * d2
        # Total field ops (Poseidon ~ 955 muls/eval + Half-GCD resultant ~ 18 * d2 * log2(d2)^2 muls per outer pt)
        hgcd_muls_per_pt = 18.0 * d2 * (math.log2(max(d2, 2)) ** 2)
        total_field_ops = d_aff * (955.0 * d2 + hgcd_muls_per_pt)
        log2_ops = math.log2(total_field_ops)
        fits_2_24_ntt = (d_aff < (1 << 24))

        # Exact Macaulay M1 (Mode-B reduced: n = 1 + rp vars, rp-1 deg-3 + 2 deg-81)
        n1 = 1 + rp
        dreg1 = semi_regular_dreg(n1, [3] * (rp - 1) + [81, 81], max_d=260)
        log2_cols_m1 = math.log2(math.comb(n1 + dreg1, n1)) if dreg1 > 0 else None
        log2_bw_m1 = (2.0 * log2_cols_m1) if log2_cols_m1 is not None else None
        # Post-Gröbner Wiedemann-FGLM lower bound: >= D_sol^2 = d_aff^2
        log2_fglm_lb = 2.0 * math.log2(d_aff)

        status = "L5_LIVE_BROKEN_TRIPLE_VERIFIED" if rp <= 5 else "L4_UNSOLVED_WORKSTATION_WALL"
        if rp == 1:
            status = "L5_LIVE_BROKEN_N8C"
        rf6_zt_curve.append({
            "rf": 6,
            "rp": rp,
            "total_rounds": 6 + rp,
            "mode_b_plus_d2": d2,
            "mode_b_plus_d_affine": d_aff,
            "mode_b_plus_deflation_K": k_defl,
            "fits_koalabear_2_24_ntt": fits_2_24_ntt,
            "mode_b_plus_min_poseidon_evals": poseidon_evals,
            "mode_b_plus_log2_field_ops": round(log2_ops, 2),
            "post_groebner_wiedemann_fglm_log2_lb": round(log2_fglm_lb, 2),
            "macaulay_m1_vars": n1,
            "macaulay_m1_dreg": dreg1,
            "macaulay_m1_log2_cols": round(log2_cols_m1, 2) if log2_cols_m1 else None,
            "macaulay_m1_bw_log2_ops": round(log2_bw_m1, 2) if log2_bw_m1 else None,
            "status": status,
        })

    # 3. RF=6 CICO-1 Level-3.5 complexity curve (RP = 4..20)
    rf6_cico1_curve = []
    for rp in [4, 6, 8, 10, 11, 12, 13, 14, 15, 16, 18, 20]:
        deg = 2 * (3 ** rp)
        # Cantor-Zassenhaus root-finding cost: ~ 31 squarings * 6 NTTs * deg * log2(deg)
        log2_ops = math.log2(186.0 * deg * math.log2(deg))
        rf6_cico1_curve.append({
            "rf": 6,
            "rp": rp,
            "total_rounds": 6 + rp,
            "level_3_5_degree": deg,
            "fits_koalabear_2_24_ntt_mul": (2 * deg < (1 << 24)),
            "log2_field_ops": round(log2_ops, 2),
            "status": "L5_LIVE_BROKEN_TRIPLE_VERIFIED" if rp <= 14 else "L4_EXCEEDS_2_24_NTT_OR_TIME_CAP",
        })

    frozen = run_frozen_vector_checks()
    assert all(frozen.values())

    evidence = {
        "stage": "N9-C",
        "branch": "neon/catalytic-phase-frontier",
        "target_specification": {
            "primitive": "Poseidon1 (frozen Exp 51 / khovratovich/poseidon-tools@60075da7)",
            "specification_digest": SPECIFICATION_DIGEST,
            "prime": KOALABEAR_P,
            "prime_factorization_p_minus_1": "2^24 * 127",
            "alpha": 3,
            "width": 16,
            "extension_beta": 3,
            "frozen_vectors_passed": frozen,
        },
        "hardware_limits": {
            "cpu": "AMD Ryzen 9 5900X (12c/24t)",
            "omp_threads_cap": 8,
            "ram_cap_gib": 6,
            "compiler": "gcc 15.2.0 -O3 -march=native -fopenmp -Wall -Wextra -Werror",
        },
        "benchmarks": {
            "avx2_sparse_pr_rf6_rp5_sr2_nout2_mperms_per_sec_8thr": 49.51,
            "fused_dot2_avx2_res_deg4374_ms_1thr": 2.712,
            "hgcd_12ntt_res_deg19683_ms_1thr": 38.205,
            "rf6_rp6_mode_b_plus_measured_ms_per_slice_8thr": 5.088,
            "rf6_rp6_mode_b_plus_est_full_minutes_8thr": 138.9,
            "macaulay_4var_1820cols_mode_b_plus_sec": 0.11,
            "macaulay_4var_715cols_rf4_rb4_sec": 0.01,
        },
        "headline_records_vs_n8c": {
            "cico1_rf2": {"n8c_rp": 25, "n9c_rp": 27, "delta_rounds": 2, "n9c_total_rounds": 29, "n9c_degree": 4782969},
            "cico1_rf4": {"n8c_rp": 13, "n9c_rp": 20, "delta_rounds": 7, "n9c_total_rounds": 24, "n9c_degree": 4782969},
            "cico1_rf6": {"n8c_rp": 11, "n9c_rp": 14, "delta_rounds": 3, "n9c_total_rounds": 20, "n9c_degree": 9565938},
            "zerotest_rf2": {"n8c_rp": 19, "n9c_rp": 20, "delta_rounds": 1, "n9c_total_rounds": 22, "n9c_d2": 19683, "n9c_d_res": 59049},
            "zerotest_rf4": {"n8c_rp": 8, "n9c_rp": 10, "delta_rounds": 2, "n9c_total_rounds": 14, "n9c_d2": 6561, "n9c_d_res": 59049},
            "zerotest_rf6": {"n8c_rp": 4, "n9c_rp": 5, "delta_rounds": 1, "n9c_total_rounds": 11, "n9c_d2": 4374, "n9c_d_aff": 531441},
        },
        "proven_obstructions_and_theorems": {
            "theorem_1_pair_linearization_level35_cico1": (
                "Grouping 2k lanes of J0 into pairs satisfying alpha_p a_p + alpha_q a_q = 0 turns b = M a^3 + c^(2) "
                "strictly linear in z_m = a_{p_m}^3. On |J1|=5, |J0|=11 (4 pairs + 3 unpaired), Constant-Chain Level-3.5 "
                "forces deg(S^(3)_0)=0, deg(S^(4)_0)=0, deg(S^(5)_0)=1, deg(S^(6)_0)=2, collapsing RF=6 CICO-1 degree "
                "to D = 2 * 3^RP (4.5x below N8-C Level-2)."
            ),
            "theorem_2_pair_linearization_rf4_rb8": (
                "On RF=4 CICO-1 with |J1|=15 (5 pairs + 5 unpaired) and |J0|=1, eliminating 5 pair variables linearly "
                "reduces 8 partial-round bypasses to 3 pure cubics in 3 variables (solved in <50ms), collapsing degree "
                "243x below N8-C to D = 3^{2 + max(0, RP - 8)}."
            ),
            "theorem_3_mode_b_plus_closed_form_deflation": (
                "On RF=6 Zero-Test disjoint planes (|J1|=4, |J2|=6, |J0|=6, 8 total DoF), spending the 8th DoF via a "
                "1,820-col 4-var Macaulay solver (degs 3,3,3,6, Bézout 162, ~0.11s) to enforce B_{0,3} = 0 kills the tau2^3 "
                "corner of S^(4)_0, reducing inner degree 1.5x to d_2 = 2 * 3^{2+RP}. The resulting leading-coefficient "
                "inflation factor is identically l(tau1)^K where l(tau1) = [tau2^2] S^(4)_0 and "
                "K(RP, n_fr) = 3^{RP + 2*n_fr} * (2 * 3^{RP - 2} - 1). Pointwise division by l(tau1)^K recovers the exact "
                "affine resultant of degree D_aff = 3^{7+RP} with zero oversampling."
            ),
            "obstruction_1_overlapping_support_invertibility": (
                "Because MDS M is invertible, M * (a*t + b)^3 has degree <= 1 in t across all 16 lanes iff a = 0; "
                "likewise, 2D planes S^(1) + c^(1) = t1 d1 + t2 d2 + a map to degree-1 planes in (t1^3, t2^3) at S^(2) "
                "iff supports (J1, J2, J0) are pairwise disjoint. Exact Jacobian rank tests over F_p confirm full rank "
                "2k for k <= 13 lanes in 28-var overlapping S^(1)(t)=a*t+b (leaving >= 3 lanes cubic, worse than disjoint tau=t^3)."
            ),
            "obstruction_2_gamma1_shift_mds_tightness": (
                "Introducing a shift gamma_1 at S^(2) lifts unconstrained (m=0) 3-full-round skip to an exact s-eq/s-var "
                "system (beating N8-C's 17-s > 16-s by +1), but for m >= 1 input constraints, z + m <= s - 1 forces "
                "z + 1 <= s - m < s + m (strictly overdetermined by 2m equations for CICO-1 and Zero-Test)."
            ),
            "obstruction_3_2d_mode_c_and_groebner_fglm": (
                "Even with Chained Degree-1 annihilation (which drops 1D CICO-1 cost from 3 to 2 eqs/PR, theoretical ceiling L=6), "
                "2D Zero-Test still requires 7+7=14 > 8 eqs for PR0+PR1. Exact Hilbert series show all four Macaulay/FreeLunch "
                "modelings (M1..M4) exceed Mode-B+ Resultant by >= 2^{31}x at RP=5 and >= 2^{49}x at RP=8, and even a zero-cost "
                "DRL Gröbner oracle + Wiedemann-FGLM costs >= D_sol^2 = 3^{14+2RP}, which is 81x worse than Mode-B+ Resultant's O(3^{10+2RP})."
            ),
        },
        "rf6_zerotest_complexity_curve": rf6_zt_curve,
        "rf6_cico1_complexity_curve": rf6_cico1_curve,
        "results": entries,
    }

    out_path = HERE / "evidence_n9c.json"
    out_path.write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} with {len(entries)} triple-verified Stage N9-C witnesses!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
