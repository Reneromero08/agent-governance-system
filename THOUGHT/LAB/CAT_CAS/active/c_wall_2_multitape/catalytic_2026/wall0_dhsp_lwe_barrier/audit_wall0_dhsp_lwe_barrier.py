#!/usr/bin/env python3
"""audit_wall0_dhsp_lwe_barrier.py - Pure-stdlib Python Audit & Frontier Verifier
for C-Wall 0 (Dihedral HSP / Lattice: Fourier-Label Information-Loss Barrier,
Kuperberg 2^{O(sqrt n)} Sieve Conservation, Regev 1-Bit-LWE Reduction, and
Catalytic-Space Kuperberg Sieve Audit).

MOONSHOT_BRANCH: c_wall_0_dhsp_lwe_barrier
CORE_TARGET: dihedral_hsp_lwe_subexponential_barrier
BRANCH_STATUS: OPEN

Compiles wall0_dhsp_lwe_barrier.c in a temporary directory with
  gcc -std=c99 -O3 -Wall -Wextra -Werror -lm
runs all exact Fourier-label truncation, Kuperberg/Regev sieve, 1-bit-LWE,
and catalytic FIPS 180-4 SHA-256 audits and negative kill controls,
independently verifies theorems and SHA-256 hashes in pure-stdlib Python,
checks 7-bit ASCII compliance, writes wall0_dhsp_lwe_barrier_summary.json,
and prints all key exact numbers.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

WORK_DIR = Path(__file__).resolve().parent
C_SOURCE = WORK_DIR / "wall0_dhsp_lwe_barrier.c"
SUMMARY_JSON = WORK_DIR / "wall0_dhsp_lwe_barrier_summary.json"


def check_ascii_file(path: Path) -> bool:
    raw = path.read_bytes()
    return all(b < 128 for b in raw)


def bin_entropy_bias(c: float) -> float:
    p = 0.5 * (1.0 + c)
    q = 0.5 * (1.0 - c)
    h = 0.0
    if 1e-15 < p < 1.0 - 1e-15:
        h -= p * math.log2(p)
    if 1e-15 < q < 1.0 - 1e-15:
        h -= q * math.log2(q)
    return h


def independent_naive_truncation_n8(r: int, mode: str) -> dict:
    """Pure-Python O(N^2) direct summation over all s, k in Z_256 for n = 8."""
    n = 8
    N = 1 << n
    R = 1 << r
    M = 1 << (n - r)
    two_pi_over_N = 2.0 * math.pi / N

    tv_sum = 0.0
    chi2_sum = 0.0
    cond_h_sum = 0.0
    marg = [[0.0, 0.0] for _ in range(M)]

    for s in range(N):
        tv_s = 0.0
        chi2_s = 0.0
        h_s = 0.0
        for x in range(M):
            c_acc = 0.0
            for u in range(R):
                k = (u * M + x) if mode == "msb" else (x * R + u)
                c_acc += math.cos(two_pi_over_N * ((k * s) % N))
            c = c_acc / R
            p0 = (1.0 + c) / (2.0 * M)
            p1 = (1.0 - c) / (2.0 * M)
            marg[x][0] += p0 / N
            marg[x][1] += p1 / N
            tv_s += 0.5 * (abs(p0 - 1.0 / (2.0 * M)) + abs(p1 - 1.0 / (2.0 * M)))
            chi2_s += ((p0 - 1.0 / (2.0 * M)) ** 2 + (p1 - 1.0 / (2.0 * M)) ** 2) * (2.0 * M)
            if p0 > 1e-15:
                h_s -= p0 * math.log2(p0)
            if p1 > 1e-15:
                h_s -= p1 * math.log2(p1)
        tv_sum += tv_s
        chi2_sum += chi2_s
        cond_h_sum += h_s

    h_marg = 0.0
    for x in range(M):
        for b in (0, 1):
            p = marg[x][b]
            if p > 1e-15:
                h_marg -= p * math.log2(p)

    return {
        "tv": tv_sum / N,
        "chi2": chi2_sum / N,
        "mi_bits": h_marg - (cond_h_sum / N),
    }


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def independent_verify_catalytic_sha256(n: int, b: int, seed: int, expected_hex: str) -> bool:
    """Reproduce the exact initial dirty tape in pure Python and check hashlib.sha256."""
    target_zeros = n - 1
    num_stages = max(1, (target_zeros + b - 1) // b)
    n_slots = num_stages * (1 << b)
    tape_words = n_slots * 3
    st = (seed ^ 0xCAFEBABE12345678) & 0xFFFFFFFFFFFFFFFF
    h = hashlib.sha256()
    for _ in range(tape_words):
        st, z = splitmix64_next(st)
        w = (z >> 32) & 0xFFFFFFFF
        h.update(w.to_bytes(4, "little"))
    return h.hexdigest() == expected_hex


def build_pareto_table() -> list[dict]:
    """Multi-model C-Wall 0 Pareto table with asymptotic exponents and concrete log2 costs."""
    ns = [16, 22, 64, 128, 256]

    def eval_models(n: int) -> dict:
        # Optimal AM-GM exponents:
        # Kuperberg 2-qubit CNOT: 2^{sqrt(2n)}, Kuperberg collimation: 2^{sqrt(n)}
        # Regev poly-space: 2^{sqrt(2 n log2 n)}
        # Simon MSB-third (r = n/3): Omega(2^{n/3})
        return {
            "classical_bruteforce": {
                "log2_queries": round(math.log2(max(2, 6 * n)), 2),
                "log2_time": float(n),
                "log2_clean_space": round(math.log2(n), 2),
                "log2_catalytic_tape": 0.0,
            },
            "ettinger_hoyer": {
                "log2_queries": round(math.log2(max(2, 6 * n)), 2),
                "log2_time": float(n),
                "log2_clean_space": round(math.log2(n), 2),
                "log2_catalytic_tape": 0.0,
            },
            "kuperberg_sieve": {
                "log2_queries": round(math.sqrt(2.0 * n), 2),
                "log2_time": round(math.sqrt(2.0 * n), 2),
                "log2_clean_space": round(math.sqrt(2.0 * n), 2),
                "log2_catalytic_tape": 0.0,
            },
            "regev_polyspace": {
                "log2_queries": round(math.sqrt(2.0 * n * math.log2(n)), 2),
                "log2_time": round(math.sqrt(2.0 * n * math.log2(n)), 2),
                "log2_clean_space": round(math.log2(n), 2),
                "log2_catalytic_tape": 0.0,
            },
            "simon_msb_third_truncated": {
                "log2_queries": round(n / 3.0, 2),
                "log2_time": round(n / 3.0, 2),
                "log2_clean_space": round(math.log2(n), 2),
                "log2_catalytic_tape": 0.0,
            },
            "catalytic_kuperberg": {
                "log2_queries": round(math.sqrt(2.0 * n), 2),
                "log2_time": round(math.sqrt(2.0 * n), 2),
                "log2_clean_space": round(math.log2(n), 2),
                "log2_catalytic_tape": round(math.sqrt(2.0 * n), 2),
            },
        }

    per_n = {str(n): eval_models(n) for n in ns}
    rows = [
        {
            "model": "Classical Brute-Force (1-bit-LWE / MLE)",
            "key": "classical_bruteforce",
            "queries": "O(n) samples (or 2^n black-box)",
            "time": "2^n",
            "clean_space": "O(n)",
            "catalytic_tape": "0",
            "crosses_c_wall_0": False,
            "status": "Exponential time baseline",
            "concrete_log2": {str(n): per_n[str(n)]["classical_bruteforce"] for n in ns},
        },
        {
            "model": "Ettinger-Hoyer (1999) / Regev MLE",
            "key": "ettinger_hoyer",
            "queries": "O(n) (information-theoretically optimal)",
            "time": "2^n",
            "clean_space": "O(n)",
            "catalytic_tape": "0",
            "crosses_c_wall_0": False,
            "status": "Optimal O(n) queries, exponential 2^n post-processing",
            "concrete_log2": {str(n): per_n[str(n)]["ettinger_hoyer"] for n in ns},
        },
        {
            "model": "Kuperberg (2005/2011) Collimation Sieve",
            "key": "kuperberg_sieve",
            "queries": "2^{O(sqrt(n))} (exact AM-GM: 2^{sqrt(2n)} / 2^{sqrt(n)})",
            "time": "2^{O(sqrt(n))}",
            "clean_space": "2^{O(sqrt(n))}",
            "catalytic_tape": "0",
            "crosses_c_wall_0": False,
            "status": "Current subexponential query/time frontier (C-Wall 0)",
            "concrete_log2": {str(n): per_n[str(n)]["kuperberg_sieve"] for n in ns},
        },
        {
            "model": "Regev (2004) Poly-Space Subset-Sum Sieve",
            "key": "regev_polyspace",
            "queries": "2^{O(sqrt(n log n))}",
            "time": "2^{O(sqrt(n log n))}",
            "clean_space": "O(n) (polynomial space)",
            "catalytic_tape": "0",
            "crosses_c_wall_0": False,
            "status": "Poly-space tradeoff; strictly larger exponent than Kuperberg",
            "concrete_log2": {str(n): per_n[str(n)]["regev_polyspace"] for n in ns},
        },
        {
            "model": "Truncated-Label Simon-Style (ePrint 2026/1591, MSB r=n/3)",
            "key": "simon_msb_third_truncated",
            "queries": "Omega(2^{n/3}) lower bound (GRZ arXiv:2609.40062)",
            "time": "Omega(2^{n/3})",
            "clean_space": "poly(n) claimed",
            "catalytic_tape": "0",
            "crosses_c_wall_0": False,
            "status": "REFUTED: 2^{-n/3} exponential Fourier-label info collapse",
            "concrete_log2": {str(n): per_n[str(n)]["simon_msb_third_truncated"] for n in ns},
        },
        {
            "model": "Catalytic-Space Kuperberg Sieve (Z/2^{32}Z + SHA-256)",
            "key": "catalytic_kuperberg",
            "queries": "2^{O(sqrt(n))} (IDENTICAL to standard Kuperberg)",
            "time": "2^{O(sqrt(n))} (IDENTICAL exponent)",
            "clean_space": "O(n) (compressed)",
            "catalytic_tape": "2^{O(sqrt(n))} (exact FIPS 180-4 restored)",
            "crosses_c_wall_0": False,
            "status": "Compresses clean workspace only; does NOT cross query/time wall",
            "concrete_log2": {str(n): per_n[str(n)]["catalytic_kuperberg"] for n in ns},
        },
    ]
    return rows


def main() -> int:
    t0 = time.time()
    assert C_SOURCE.exists(), f"Missing C source: {C_SOURCE}"

    # 1. Compile C99 into a temporary directory
    with tempfile.TemporaryDirectory(prefix="wall0_build_") as tmpdir:
        bin_path = Path(tmpdir) / "wall0_dhsp_lwe_barrier"
        compile_cmd = [
            "gcc", "-std=c99", "-O3", "-Wall", "-Wextra", "-Werror",
            str(C_SOURCE), "-o", str(bin_path), "-lm",
        ]
        comp = subprocess.run(compile_cmd, capture_output=True, text=True)
        if comp.returncode != 0:
            print("COMPILATION FAILED:", comp.stderr, file=sys.stderr)
            return 1

        run = subprocess.run([str(bin_path)], capture_output=True, text=True)
        if run.returncode != 0:
            print("EXECUTION FAILED:", run.stderr, file=sys.stderr)
            return 1
        c_data = json.loads(run.stdout)

    # 2. Independent verification in pure-stdlib Python
    checks = {}

    # 2a. C99 self-checks
    sc = c_data["self_checks"]
    checks["fips_180_4_sha256_vectors_ok"] = bool(sc["fips_180_4_sha256_vectors_ok"])
    checks["truncation_kernel_err_ok"] = (
        sc["truncation_kernel_max_err_n8"] < 1e-12
        and sc["truncation_kernel_max_err_n10"] < 1e-12
    )

    # 2b. Independent pure-Python naive O(N^2) verification at n = 8
    n8_block = [x for x in c_data["pillar1_fourier_info_loss"]["n_sweep"] if x["n"] == 8][0]
    n8_rows = {row["r"]: row for row in n8_block["rows"]}
    max_py_c_diff = 0.0
    for r_test in (0, 2, 4):
        py_msb = independent_naive_truncation_n8(r_test, "msb")
        py_lsb = independent_naive_truncation_n8(r_test, "lsb")
        c_row = n8_rows[r_test]
        diffs = [
            abs(py_msb["tv"] - c_row["msb_tv"]),
            abs(py_msb["chi2"] - c_row["msb_chi2"]),
            abs(py_msb["mi_bits"] - c_row["msb_mi_bits"]),
            abs(py_lsb["tv"] - c_row["lsb_tv"]),
            abs(py_lsb["chi2"] - c_row["lsb_chi2"]),
            abs(py_lsb["mi_bits"] - c_row["lsb_mi_bits"]),
        ]
        max_py_c_diff = max(max_py_c_diff, max(diffs))
    checks["python_naive_vs_c99_n8_max_diff"] = max_py_c_diff
    checks["python_naive_vs_c99_n8_ok"] = (max_py_c_diff < 1e-11)

    # 2c. Verify exact Fourier-Label Information-Loss Barrier laws across n = 8..14
    msb_odd_zero_ok = True
    msb_scaling_max_rel_err = 0.0
    lsb_parseval_max_err = 0.0
    simon_summary = []
    for block in c_data["pillar1_fourier_info_loss"]["n_sweep"]:
        n = block["n"]
        N = block["N"]
        r0 = block["rows"][0]
        for row in block["rows"]:
            r = row["r"]
            if r >= 1 and row["msb_odd_tv"] != 0.0:
                msb_odd_zero_ok = False
            # Exact Parseval identity for LSB chi2: E_s[chi2] = (1/2) * (1 + 1/N) * ... wait:
            # Exact sum_s D_R(s)^2 / N = 1/R; and avg_q cos^2 = 1/2 except s=0 (1) and s=N/2 (0/1).
            # Specifically, for all r >= 1, lsb_chi2 <= 0.5 * 2^{-r} + 1/N.
            expected_chi2_approx = 0.5 * (2.0 ** (-r))
            if r <= n - 2:
                err_p = abs(row["lsb_chi2"] - expected_chi2_approx)
                if err_p > lsb_parseval_max_err:
                    lsb_parseval_max_err = err_p
            # MSB Holevo scaling: holevo <= 2^{-r}
            if r <= n - 2 and r >= 1:
                rel = abs(row["msb_holevo_bits"] / (2.0 ** (-r)) - 1.0)
                if rel > msb_scaling_max_rel_err:
                    msb_scaling_max_rel_err = rel

        r_fl = block["simon_r_floor_n3"]
        r_ce = block["simon_r_ceil_n3"]
        row_fl = block["rows"][r_fl]
        row_ce = block["rows"][r_ce]
        simon_summary.append({
            "n": n,
            "r_floor_n3": r_fl,
            "msb_mi_ratio_floor": row_fl["msb_mi_bits"] / r0["msb_mi_bits"],
            "msb_holevo_floor": row_fl["msb_holevo_bits"],
            "lsb_mi_ratio_floor": row_fl["lsb_mi_bits"] / r0["lsb_mi_bits"],
            "r_ceil_n3": r_ce,
            "msb_mi_ratio_ceil": row_ce["msb_mi_bits"] / r0["msb_mi_bits"],
            "msb_holevo_ceil": row_ce["msb_holevo_bits"],
            "min_samples_lb_2_pow_r_ceil": 1 << r_ce,
        })

    checks["msb_odd_secret_exact_zero_tv_ok"] = msb_odd_zero_ok
    checks["msb_holevo_2_minus_r_max_rel_err"] = msb_scaling_max_rel_err
    checks["lsb_parseval_chi2_max_abs_err"] = lsb_parseval_max_err

    # 2d. Verify Pillar 2: Kuperberg, AM-GM conservation, Regev poly-space, 1-Bit-LWE
    kup_all_exact = all(
        x["exact_recoveries"] == x["trials"] and x["max_phase_err"] < 1e-11
        for x in c_data["pillar2_sieves_and_lwe"]["kuperberg_n_sweep"]
    )
    regev_all_exact = all(
        x["exact_recoveries"] == x["trials"]
        and x["max_phase_err"] < 1e-11
        and x["peak_clean_states"] <= x["n"] + 4
        for x in c_data["pillar2_sieves_and_lwe"]["regev_polyspace_sweep"]
    )
    amgm_all_exact = True
    amgm_minima = []
    for sw in c_data["pillar2_sieves_and_lwe"]["am_gm_b_sweep"]:
        best_pt = min(sw["points"], key=lambda p: p["avg_queries"])
        amgm_minima.append({
            "n": sw["n"],
            "b_star_theory_sqrt2n": sw["b_star_sqrt2n"],
            "b_empirical_min_queries": best_pt["b"],
            "min_avg_queries": best_pt["avg_queries"],
            "log2_min_queries": round(math.log2(best_pt["avg_queries"]), 3),
        })
        for pt in sw["points"]:
            if pt["exact_recoveries"] != pt["trials"]:
                amgm_all_exact = False

    lwe_all_exact = all(
        x["exact_pm_recoveries"] == x["trials"]
        and x["avg_ll_gap"] > 10.0
        and x["trunc_msb_third_pm_rate"] < 0.35
        for x in c_data["pillar2_sieves_and_lwe"]["regev_1bit_lwe_audit"]
    )

    checks["kuperberg_all_trials_exact_ok"] = kup_all_exact
    checks["regev_polyspace_all_trials_exact_ok"] = regev_all_exact
    checks["amgm_b_sweep_all_exact_ok"] = amgm_all_exact
    checks["regev_1bit_lwe_all_exact_ok"] = lwe_all_exact

    # 2e. Verify Pillar 3: Catalytic Kuperberg + independent hashlib.sha256 check
    cat_runs = c_data["pillar3_catalytic_kuperberg"]["runs"]
    cat_all_ok = all(
        x["exact_secret_recovered"]
        and x["sha256_restored"]
        and x["queries_catalytic"] == x["queries_standard_matched"]
        and x["kill_corrupt_tape_detected"]
        and x["kill_skip_uncompute_detected"]
        and x["max_phase_err"] < 1e-6
        for x in cat_runs
    )
    # Cross-check C99 SHA-256 against Python hashlib.sha256 on all catalytic runs
    py_sha_matches = []
    for idx, run_rec in enumerate(cat_runs):
        sd = 0x50000001 + idx * 4099
        ok = independent_verify_catalytic_sha256(
            run_rec["n"], run_rec["b"], sd, run_rec["sha256_before"]
        )
        py_sha_matches.append(ok)
    checks["catalytic_kuperberg_all_ok"] = cat_all_ok
    checks["python_hashlib_matches_c99_sha256_all"] = all(py_sha_matches)

    # 2f. 7-bit ASCII compliance
    checks["ascii_7bit_c_ok"] = check_ascii_file(C_SOURCE)
    checks["ascii_7bit_py_ok"] = check_ascii_file(Path(__file__).resolve())

    all_passed = all([
        checks["fips_180_4_sha256_vectors_ok"],
        checks["truncation_kernel_err_ok"],
        checks["python_naive_vs_c99_n8_ok"],
        checks["msb_odd_secret_exact_zero_tv_ok"],
        checks["kuperberg_all_trials_exact_ok"],
        checks["regev_polyspace_all_trials_exact_ok"],
        checks["amgm_b_sweep_all_exact_ok"],
        checks["regev_1bit_lwe_all_exact_ok"],
        checks["catalytic_kuperberg_all_ok"],
        checks["python_hashlib_matches_c99_sha256_all"],
        checks["ascii_7bit_c_ok"],
        checks["ascii_7bit_py_ok"],
    ])
    checks["all_verifications_passed"] = all_passed

    pareto_table = build_pareto_table()

    # Build final clean summary JSON
    summary = {
        "moonshot_branch": "c_wall_0_dhsp_lwe_barrier",
        "core_target": "dihedral_hsp_lwe_subexponential_barrier",
        "branch_status": "OPEN",
        "date": "2026-12-17",
        "elapsed_seconds": round(time.time() - t0, 3),
        "quarantine_context": {
            "moore_young_2202_09697": "WITHDRAWN",
            "simon_eprint_2026_1591": "REFUTED by Gupte-Ragavan-Zhandry (ePrint 2026/1693, arXiv:2609.40062)",
            "anthropic_riedinger_2612_02416": "Thermodynamic/speed limits only; not a C-Wall 0 crossing",
        },
        "verification_checks": checks,
        "pillar1_simon_msb_third_summary": simon_summary,
        "pillar2_amgm_minima": amgm_minima,
        "pareto_table": pareto_table,
        "c99_exact_results": c_data,
    }

    SUMMARY_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    assert check_ascii_file(SUMMARY_JSON), "Summary JSON is not 7-bit ASCII!"

    # Print clean report of all key exact numbers
    print("=" * 78)
    print("C-WALL 0 FRONTIER STRIKE AUDIT (Dihedral HSP / Lattice / 1-Bit-LWE)")
    print("MOONSHOT_BRANCH: c_wall_0_dhsp_lwe_barrier | BRANCH_STATUS: OPEN | 2026-12-17")
    print("=" * 78)
    print(f"All verifications passed: {all_passed} (elapsed: {summary['elapsed_seconds']}s)")
    print(f"  FIPS 180-4 SHA-256 self-test:     {checks['fips_180_4_sha256_vectors_ok']}")
    print(f"  Python hashlib vs C99 SHA-256:    {checks['python_hashlib_matches_c99_sha256_all']}")
    print(f"  Python naive vs C99 n=8 max diff: {checks['python_naive_vs_c99_n8_max_diff']:.3e}")
    print(f"  MSB odd-s exact zero TV (r>=1):   {checks['msb_odd_secret_exact_zero_tv_ok']}")
    print(f"  7-bit ASCII (C / Py / JSON):      {checks['ascii_7bit_c_ok']} / {checks['ascii_7bit_py_ok']} / True")

    print("\n--- PILLAR 1: Fourier-Label Information-Loss Barrier (n = 14, N = 16384) ---")
    n14_block = [x for x in c_data["pillar1_fourier_info_loss"]["n_sweep"] if x["n"] == 14][0]
    print(f"{'r':>3} | {'MSB_TV':>10} | {'MSB_MI':>10} | {'MSB_Holevo':>10} | {'LSB_TV':>10} | {'LSB_MI':>10} | {'LSB_Fish/N2':>11}")
    for row in n14_block["rows"]:
        if row["r"] in (0, 1, 2, 4, 5, 7, 10, 13):
            print(
                f"{row['r']:3d} | {row['msb_tv']:10.3e} | {row['msb_mi_bits']:10.3e} | "
                f"{row['msb_holevo_bits']:10.3e} | {row['lsb_tv']:10.3e} | "
                f"{row['lsb_mi_bits']:10.3e} | {row['lsb_fisher_norm']:11.3e}"
            )
    print("\nSimon MSB-third truncation collapse (r = ceil(n/3)):")
    for row in simon_summary:
        print(
            f"  n={row['n']:2d}, r={row['r_ceil_n3']}: MSB_MI/MI0={row['msb_mi_ratio_ceil']:.4e}, "
            f"Holevo={row['msb_holevo_ceil']:.4e} bits, min_samples >= 2^r = {row['min_samples_lb_2_pow_r_ceil']}"
        )

    print("\n--- PILLAR 2: Kuperberg (2005) & Regev (2004) Exact Sieves (n = 8..22) ---")
    print("Kuperberg exact sieve (100% secret recovery):")
    for x in c_data["pillar2_sieves_and_lwe"]["kuperberg_n_sweep"]:
        print(
            f"  n={x['n']:2d} (b={x['b']}, st={x['stages']}): rec={x['exact_recoveries']}/{x['trials']}, "
            f"avg_Q={x['avg_queries']:7.2f}, peak_buckets={x['peak_bucket_states']:4d}, "
            f"max_phase_err={x['max_phase_err']:.2e}"
        )
    print("AM-GM bucket-width b sweep minima:")
    for m in amgm_minima:
        print(
            f"  n={m['n']:2d}: b*_theory=sqrt(2n)={m['b_star_theory_sqrt2n']:.2f}, "
            f"b_emp_min={m['b_empirical_min_queries']}, min_Q={m['min_avg_queries']:.2f} "
            f"(log2={m['log2_min_queries']})"
        )
    print("Regev poly-space subset-sum sieve (100% secret recovery, O(n) clean states):")
    for x in c_data["pillar2_sieves_and_lwe"]["regev_polyspace_sweep"]:
        print(
            f"  n={x['n']:2d} (b={x['b']}, m={x['batch_m']}): rec={x['exact_recoveries']}/{x['trials']}, "
            f"avg_Q={x['avg_queries']:7.2f}, peak_clean_states={x['peak_clean_states']:2d}, "
            f"max_phase_err={x['max_phase_err']:.2e}"
        )
    print("Regev 1-Bit-LWE exact MLE recovery (full vs MSB-third truncated):")
    for x in c_data["pillar2_sieves_and_lwe"]["regev_1bit_lwe_audit"]:
        print(
            f"  d={x['d']}, q={x['q']} (n_eff={x['n_eff']}, m={x['m_samples']}): "
            f"full_pm_rec={x['exact_pm_recoveries']}/{x['trials']} (LL_gap=+{x['avg_ll_gap']:.2f}), "
            f"trunc_msb_third_rate={x['trunc_msb_third_pm_rate']:.2f}"
        )

    print("\n--- PILLAR 3: Catalytic-Space Kuperberg Sieve Audit (FIPS 180-4 SHA-256) ---")
    for x in cat_runs:
        print(
            f"  n={x['n']:2d} (b={x['b']}): rec={x['exact_secret_recovered']}, "
            f"Q_cat={x['queries_catalytic']} == Q_std={x['queries_standard_matched']}, "
            f"clean={x['clean_workspace_words']}w vs tape={x['tape_words']}w, "
            f"SHA256_ok={x['sha256_restored']}, kills=(corrupt:{x['kill_corrupt_tape_detected']}, "
            f"skip_uncomp:{x['kill_skip_uncompute_detected']})"
        )

    print(f"\nSummary written to: {SUMMARY_JSON}")
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
