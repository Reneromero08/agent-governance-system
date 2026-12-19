#!/usr/bin/env python3
"""audit_wall4_sparsification_seth_leap.py - Pure-stdlib Python Verifier & Audit
for C-Wall 4 High-Leap Strike (Weak ETH / Sparse 3-SAT 2^{Omega(n)} Barrier):
  - Pillar 1: Exact IPZ Sparsification + 1-UIP CDCL Resolution Width-Size
              Tradeoff (Ben-Sasson-Wigderson) + Tseitin-3-SAT Controls +
              Schoning / Biased-Walk Hitting-Time Scaling
  - Pillar 2: Williams ACC0-SAT Split-(n/2, n/2) Batched Polynomial & Exact
              Strassen-MM Collapse Audit (Critical 3-CNF vs Bounded-Cutwidth
              vs ACC0/MOD6-Filtered Crossing)
  - Pillar 3: Catalytic-Space DPLL / Unit-Propagation Evaluator Verified
              Bit-for-Bit via FIPS 180-4 SHA-256 (cross-checked against
              Python hashlib.sha256) + Kill-Switch Integrity Controls

MOONSHOT_BRANCH: c_wall_4_sparsification_seth_leap
CORE_TARGET: weak_eth_sparse_3sat_ipz_williams_catalytic_barrier
BRANCH_STATUS: OPEN

Date: 2026-12-17
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import subprocess
import sys
import tempfile


HERE = os.path.dirname(os.path.abspath(__file__))
C_SRC = os.path.join(HERE, "wall4_sparsification_seth_leap.c")
PY_SRC = os.path.abspath(__file__)
OUT_JSON = os.path.join(HERE, "wall4_sparsification_seth_leap_summary.json")


def splitmix64_next(state: int) -> tuple[int, int]:
    state = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return state, z


def independent_tape_sha256(seed: int, nwords: int) -> str:
    h = hashlib.sha256()
    state = seed & 0xFFFFFFFFFFFFFFFF
    buf = bytearray()
    for _ in range(nwords):
        state, w = splitmix64_next(state)
        buf.extend(struct.pack(">Q", w))
    h.update(buf)
    return h.hexdigest()


def ols_fit(xs: list[float], ys: list[float]) -> dict[str, float]:
    n = len(xs)
    if n < 2:
        return {"slope": 0.0, "intercept": 0.0, "r2": 0.0}
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    syy = sum((y - my) ** 2 for y in ys)
    slope = sxy / sxx if sxx > 0.0 else 0.0
    intercept = my - slope * mx
    r2 = (sxy * sxy) / (sxx * syy) if (sxx > 0.0 and syy > 0.0) else 0.0
    return {
        "slope": round(slope, 6),
        "intercept": round(intercept, 6),
        "r2": round(r2, 6),
    }


def check_hygiene(path: str, require_headers: bool) -> dict[str, object]:
    with open(path, "rb") as f:
        raw = f.read()
    non_ascii_count = sum(1 for b in raw if b >= 128)
    text = raw.decode("ascii", errors="replace")
    forbidden_path = "/working_" + "dir"
    has_forbidden_path = forbidden_path in text
    res: dict[str, object] = {
        "non_ascii_bytes": non_ascii_count,
        "ascii_7bit_clean": non_ascii_count == 0,
        "zero_forbidden_paths": not has_forbidden_path,
    }
    if require_headers:
        res["has_moonshot_branch"] = "MOONSHOT_BRANCH: c_wall_4_sparsification_seth_leap" in text
        res["has_core_target"] = (
            "CORE_TARGET: weak_eth_sparse_3sat_ipz_williams_catalytic_barrier" in text
        )
        res["has_branch_status_open"] = "BRANCH_STATUS: OPEN" in text
    return res


def main() -> int:
    hygiene_c = check_hygiene(C_SRC, require_headers=True)
    hygiene_py = check_hygiene(PY_SRC, require_headers=True)

    with tempfile.TemporaryDirectory() as tmpdir:
        bin_path = os.path.join(tmpdir, "wall4_leap")
        compile_cmd = [
            "gcc",
            "-std=c99",
            "-O3",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-o",
            bin_path,
            C_SRC,
            "-lm",
        ]
        comp = subprocess.run(
            compile_cmd,
            capture_output=True,
            text=True,
            check=False,
        )
        if comp.returncode != 0:
            sys.stderr.write("Compilation failed:\n" + comp.stderr + "\n")
            return 1

        # 1. Run main 3-pillar benchmark
        run_main = subprocess.run(
            [bin_path],
            capture_output=True,
            text=True,
            check=False,
        )
        if run_main.returncode != 0:
            sys.stderr.write("Main C99 run failed:\n" + run_main.stderr + "\n")
            return 1
        raw_data = json.loads(run_main.stdout)

        # 2. Run both mandatory catalytic kill-switch controls
        kill_corrupt = subprocess.run(
            [bin_path, "--kill-corrupt-tape"],
            capture_output=True,
            text=True,
            check=False,
        )
        kill_skip = subprocess.run(
            [bin_path, "--kill-skip-uncompute"],
            capture_output=True,
            text=True,
            check=False,
        )

    # 3. Independent Python hashlib.sha256 verification of Pillar 3 catalytic tape
    p3 = raw_data["pillar3_catalytic_dpll_sha256"]
    seed_int = int(p3["tape_seed_hex"], 16)
    py_sha256 = independent_tape_sha256(seed_int, int(p3["tape_words"]))
    sha_before_match = py_sha256 == p3["tape_sha256_before"]
    sha_after_match = py_sha256 == p3["tape_sha256_after"]
    writes_balanced = int(p3["total_tape_writes"]) == int(p3["total_tape_uncomputes"])

    # 4. Pillar 1 quantitative fits
    p1 = raw_data["pillar1_ipz_cdcl_bsw_walk"]
    crit_rows = p1["critical_3sat_cdcl_walk"]
    p1_ns_u = [float(r["n"]) for r in crit_rows if r["unsat"] > 0]
    p1_log2_res_u = [math.log2(max(float(r["mean_res_steps_unsat"]), 1.0)) for r in crit_rows if r["unsat"] > 0]
    p1_bsw_x = [float(r["bsw_w_minus_3_sq_over_n"]) for r in crit_rows if r["unsat"] > 0]
    p1_ln_res_u = [math.log(max(float(r["mean_res_steps_unsat"]), 1.0)) for r in crit_rows if r["unsat"] > 0]

    p1_ns_s = [float(r["n"]) for r in crit_rows if r["schoning_hits"] > 0]
    p1_log2_schon = [math.log2(max(float(r["schoning_gmean_flips"]), 1.0)) for r in crit_rows if r["schoning_hits"] > 0]
    p1_log2_biased = [math.log2(max(float(r["biased_walk_gmean_flips"]), 1.0)) for r in crit_rows if r["biased_walk_hits"] > 0]

    ts_rows = p1["tseitin_3sat_controls"]
    ts_ns = [float(r["n"]) for r in ts_rows]
    ts_log2_ladder = [math.log2(max(float(r["ladder_res_steps"]), 1.0)) for r in ts_rows]
    ts_log2_exp = [math.log2(max(float(r["expander_mean_res_steps"]), 1.0)) for r in ts_rows]

    ipz_rows = p1["ipz_sparsification_blowup"]
    ipz_ns = [float(r["n"]) for r in ipz_rows]
    ipz_l2_t5 = [float(r["theta5_mean_log2_leaves"]) for r in ipz_rows]
    ipz_l2_t6 = [float(r["theta6_mean_log2_leaves"]) for r in ipz_rows]

    p1_fits = {
        "cdcl_unsat_log2_res_vs_n": ols_fit(p1_ns_u, p1_log2_res_u),
        "bsw_ln_res_vs_w_minus_3_sq_over_n": ols_fit(p1_bsw_x, p1_ln_res_u),
        "schoning_log2_flips_vs_n": ols_fit(p1_ns_s, p1_log2_schon),
        "biased_walk_log2_flips_vs_n": ols_fit(p1_ns_s, p1_log2_biased),
        "tseitin_ladder_log2_res_vs_n": ols_fit(ts_ns, ts_log2_ladder),
        "tseitin_expander_log2_res_vs_n": ols_fit(ts_ns, ts_log2_exp),
        "ipz_theta5_log2_leaves_vs_n": ols_fit(ipz_ns, ipz_l2_t5),
        "ipz_theta6_log2_leaves_vs_n": ols_fit(ipz_ns, ipz_l2_t6),
    }

    # 5. Pillar 2 quantitative fits (Crossing-Clause Rank / Degree Blowup Theorem)
    p2 = raw_data["pillar2_williams_split_strassen_mm"]
    p2_rows = p2["scaling"]
    p2_ns = [float(r["n"]) for r in p2_rows]
    p2_mcross = [float(r["critical_mean_m_cross"]) for r in p2_rows]
    p2_rank = [float(r["critical_mean_f2_rank"]) for r in p2_rows]
    p2_l2_uL = [math.log2(max(float(r["critical_mean_unique_L"]), 1.0)) for r in p2_rows]
    p2_l2_smul = [math.log2(max(float(r["critical_mean_strassen_muls"]), 1.0)) for r in p2_rows]

    last_p2 = p2_rows[-1]
    collapse_ratio_cutwidth4_n24 = (
        float(last_p2["critical_mean_strassen_muls"])
        / max(float(last_p2["cutwidth4_mean_strassen_muls"]), 1.0)
    )
    collapse_ratio_mod6_n24 = (
        float(last_p2["critical_mean_strassen_muls"])
        / max(float(last_p2["mod6_mean_strassen_muls"]), 1.0)
    )

    p2_fits = {
        "critical_m_cross_vs_n": ols_fit(p2_ns, p2_mcross),
        "critical_f2_rank_vs_n": ols_fit(p2_ns, p2_rank),
        "critical_log2_unique_L_vs_n": ols_fit(p2_ns, p2_l2_uL),
        "critical_log2_strassen_muls_vs_n": ols_fit(p2_ns, p2_l2_smul),
        "n24_strassen_collapse_ratio_cutwidth4": round(collapse_ratio_cutwidth4_n24, 2),
        "n24_strassen_collapse_ratio_mod6": round(collapse_ratio_mod6_n24, 2),
    }

    # 6. Pillar 3 quantitative fits (Time Conservation vs Clean-Space Compression)
    p3_rows = p3["scaling"]
    p3_ns_u = [float(r["n"]) for r in p3_rows if r["unsat"] > 0]
    p3_l2_u = [float(r["mean_log2_cat_nodes_unsat"]) for r in p3_rows if r["unsat"] > 0]
    p3_ns_all = [float(r["n"]) for r in p3_rows]
    p3_l2_all = [float(r["mean_log2_cat_nodes"]) for r in p3_rows]
    p3_fits = {
        "catalytic_unsat_log2_nodes_vs_n": ols_fit(p3_ns_u, p3_l2_u),
        "catalytic_all_log2_nodes_vs_n": ols_fit(p3_ns_all, p3_l2_all),
    }

    # 7. Hard audit assertions
    checks = {
        "compile_c99_werror_clean": comp.returncode == 0,
        "pillar1_ipz_sat_equivalence_100pct": (
            p1["ipz_sat_equiv_checked"] > 0
            and p1["ipz_sat_equiv_checked"] == p1["ipz_sat_equiv_passed"]
        ),
        "pillar1_tseitin_all_unsat": all(
            (r["ladder_sat"] == 0 and r["expander_all_unsat"] == 1) for r in ts_rows
        ),
        "pillar2_strassen_cdcl_agreement_100pct": (
            p2["cdcl_agreement_checked"] > 0
            and p2["cdcl_agreement_checked"] == p2["cdcl_agreement_passed"]
        ),
        "pillar2_crossing_rank_blowup_verified": (
            p2_fits["critical_m_cross_vs_n"]["slope"] > 2.5
            and p2_fits["critical_f2_rank_vs_n"]["slope"] > 1.5
            and collapse_ratio_cutwidth4_n24 > 1000.0
            and collapse_ratio_mod6_n24 > 10000.0
        ),
        "pillar3_python_hashlib_sha256_before_match": sha_before_match,
        "pillar3_python_hashlib_sha256_after_match": sha_after_match,
        "pillar3_tape_writes_equal_uncomputes": writes_balanced,
        "pillar3_cdcl_agreement_100pct": (
            p3["cdcl_agreement_checked"] > 0
            and p3["cdcl_agreement_checked"] == p3["cdcl_agreement_passed"]
        ),
        "pillar3_kill_corrupt_tape_exits_nonzero": kill_corrupt.returncode != 0,
        "pillar3_kill_skip_uncompute_exits_nonzero": kill_skip.returncode != 0,
        "hygiene_c_ascii_headers_clean": (
            bool(hygiene_c["ascii_7bit_clean"])
            and bool(hygiene_c["zero_forbidden_paths"])
            and bool(hygiene_c["has_moonshot_branch"])
            and bool(hygiene_c["has_core_target"])
            and bool(hygiene_c["has_branch_status_open"])
        ),
        "hygiene_py_ascii_headers_clean": (
            bool(hygiene_py["ascii_7bit_clean"])
            and bool(hygiene_py["zero_forbidden_paths"])
            and bool(hygiene_py["has_moonshot_branch"])
            and bool(hygiene_py["has_core_target"])
            and bool(hygiene_py["has_branch_status_open"])
        ),
    }

    summary = {
        "research_gate": (
            "diagnostic empirical barrier audit only; no Weak ETH refutation "
            "or subexponential 3-SAT claim"
        ),
        "date": "2026-12-17",
        "moonshot_branch": "c_wall_4_sparsification_seth_leap",
        "core_target": "weak_eth_sparse_3sat_ipz_williams_catalytic_barrier",
        "branch_status": "OPEN",
        "all_audit_checks_passed": all(checks.values()),
        "audit_checks": checks,
        "hygiene": {
            "c_source": hygiene_c,
            "python_verifier": hygiene_py,
        },
        "pillar1_ipz_cdcl_bsw_walk": {
            "fits": p1_fits,
            "raw": p1,
        },
        "pillar2_williams_split_strassen_mm": {
            "fits": p2_fits,
            "raw": p2,
        },
        "pillar3_catalytic_dpll_sha256": {
            "python_hashlib_sha256_expected": py_sha256,
            "kill_corrupt_tape_returncode": kill_corrupt.returncode,
            "kill_corrupt_tape_stderr": kill_corrupt.stderr.strip(),
            "kill_skip_uncompute_returncode": kill_skip.returncode,
            "kill_skip_uncompute_stderr": kill_skip.stderr.strip(),
            "fits": p3_fits,
            "raw": p3,
        },
    }

    with open(OUT_JSON, "w", encoding="ascii") as f:
        json.dump(summary, f, indent=2, ensure_ascii=True)
        f.write("\n")

    hygiene_json = check_hygiene(OUT_JSON, require_headers=False)
    if not (hygiene_json["ascii_7bit_clean"] and hygiene_json["zero_forbidden_paths"]):
        sys.stderr.write("JSON hygiene check failed!\n")
        return 1

    if not summary["all_audit_checks_passed"]:
        failed = [k for k, v in checks.items() if not v]
        sys.stderr.write("Audit checks failed: " + ", ".join(failed) + "\n")
        return 1

    print("WALL4_SPARSIFICATION_SETH_LEAP_AUDIT: ALL CHECKS PASSED")
    print(f"  Pillar 1 CDCL UNSAT log2(res) slope: {p1_fits['cdcl_unsat_log2_res_vs_n']['slope']} n (R2={p1_fits['cdcl_unsat_log2_res_vs_n']['r2']})")
    print(f"  Pillar 1 BSW ln(S) vs (w-3)^2/n:     slope={p1_fits['bsw_ln_res_vs_w_minus_3_sq_over_n']['slope']} (R2={p1_fits['bsw_ln_res_vs_w_minus_3_sq_over_n']['r2']})")
    print(f"  Pillar 1 IPZ (theta=5) log2(leaves): {p1_fits['ipz_theta5_log2_leaves_vs_n']['slope']} n (SAT equiv {p1['ipz_sat_equiv_passed']}/{p1['ipz_sat_equiv_checked']})")
    print(f"  Pillar 1 Schoning vs Biased-Walk:    c_schon={p1_fits['schoning_log2_flips_vs_n']['slope']}, c_biased={p1_fits['biased_walk_log2_flips_vs_n']['slope']}")
    print(f"  Pillar 2 Crossing-Clause Blowup:     m_cross={p2_fits['critical_m_cross_vs_n']['slope']}n, F2_rank={p2_fits['critical_f2_rank_vs_n']['slope']}n, Strassen={p2_fits['critical_log2_strassen_muls_vs_n']['slope']}n")
    print(f"  Pillar 2 n=24 Collapse Ratios:       cutwidth4={p2_fits['n24_strassen_collapse_ratio_cutwidth4']}x, mod6={p2_fits['n24_strassen_collapse_ratio_mod6']}x")
    print(f"  Pillar 3 Catalytic SHA-256:          EXACT MATCH ({py_sha256[:16]}...), compression={p3['clean_space_compression_ratio']}x, UNSAT nodes={p3_fits['catalytic_unsat_log2_nodes_vs_n']['slope']}n")
    print(f"  Pillar 3 Kill-Switches:              corrupt_rc={kill_corrupt.returncode}, skip_uncompute_rc={kill_skip.returncode}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
