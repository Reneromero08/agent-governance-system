#!/usr/bin/env python3
"""verify_holo_and_ablations.py - Load-Bearing Catalytic Tape, .holo v1.4.0 Seal, and Matched Torus Ablation.

FRAME: bridge
CARRIER: catalytic_tape
REPRO: .venv-linux/bin/python THOUGHT/LAB/CAT_CAS/active/c_wall_4_weak_eth/verify_holo_and_ablations.py
MOONSHOT_BRANCH: branch_3_wall4_sub_ks_kikuchi
CORE_TARGET: MISSION_MOONSHOT_below_KS_3SAT_higher_order_cavity
BRANCH_STATUS: OPEN

CONSTRUCTION INPUTS:
  Raw public DIMACS 3-CNF files in LAW/CONTRACTS/_runs/_tmp/sat_bench/holo_cnfs/ only.
  Zero witness or metadata access by kikuchi_torus_avx2.
VERIFICATION INPUTS:
  1. Pure-Python clause check on every witness (0 false positives).
  2. Adversarial load-bearing tape controls (--corrupt-tape must destroy witness & restoration;
     --skip-uncompute must fail restoration and be rejected by _lib/holo_schema.py with H6).
  3. Canonical CAT_CAS_HOLO_GEOMETRY v1.4.0 emission (wall4_kikuchi_torus.holo) validated by
     THOUGHT/LAB/CAT_CAS/_lib/holo_schema.py (0 errors + tamper controls).
  4. Honest matched --torus-steps 40 vs --torus-steps 0 ablation answering COMPASS-20261214035343
     across n in {500, 800, 1000, 1500} under zero-flip, tight-flip (200), and full-flip (10*n) budgets.
"""
from __future__ import annotations

import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
CAT_CAS_LIB = os.path.join(REPO_ROOT, "THOUGHT", "LAB", "CAT_CAS", "_lib")
sys.path.insert(0, HERE)
sys.path.insert(0, CAT_CAS_LIB)

import holo_schema  # noqa: E402
from race_avx2_vs_kissat import (  # noqa: E402
    AVX2_BIN,
    AVX2_SRC,
    SCRATCH_ROOT,
    count_unsat,
    gen_barthel_3sat,
    overlap,
    write_dimacs,
)

HOLO_OUT = os.path.join(HERE, "wall4_kikuchi_torus.holo")
HOLO_CNF_DIR = os.path.join(SCRATCH_ROOT, "holo_cnfs")


def compile_avx2() -> None:
    os.makedirs(SCRATCH_ROOT, exist_ok=True)
    os.makedirs(HOLO_CNF_DIR, exist_ok=True)
    cmd = [
        "gcc", "-O3", "-march=native", "-std=c99",
        "-Wall", "-Wextra", "-Werror",
        AVX2_SRC, "-lm", "-o", AVX2_BIN,
    ]
    subprocess.run(cmd, check=True)


def call_avx2(
    cnf_path: str,
    torus_steps: int = 40,
    max_flips: int = -1,
    seed: int = 1337,
    max_cycles: int = 4,
    corrupt_tape: bool = False,
    skip_uncompute: bool = False,
) -> Dict[str, Any]:
    cmd = [
        AVX2_BIN, cnf_path,
        "--mode", "coupled",
        "--seed", str(seed),
        "--max-cycles", str(max_cycles),
        "--torus-steps", str(torus_steps),
    ]
    if max_flips >= 0:
        cmd.extend(["--max-flips", str(max_flips)])
    if corrupt_tape:
        cmd.append("--corrupt-tape")
    if skip_uncompute:
        cmd.append("--skip-uncompute")
    out = subprocess.check_output(cmd, text=True)
    return json.loads(out)


def main() -> int:
    t0 = time.perf_counter()
    compile_avx2()

    # ---------- 1. Load-bearing catalytic tape kill-controls ----------
    tape_rows: List[Dict[str, Any]] = []
    normal_unsats: List[int] = []
    corrupt_unsats: List[int] = []
    ref_holo_run: Dict[str, Any] = {}
    ref_cnf_sha = ""

    for n in (500, 600, 800, 1000):
        m = int(round(0.26 * (n ** 1.5)))
        cl, xs = gen_barthel_3sat(n, m, 0.240, seed=9100 + n + 240)
        cp = os.path.join(HOLO_CNF_DIR, f"tape_n{n}.cnf")
        write_dimacs(cp, n, cl)

        r_ok = call_avx2(cp, torus_steps=40, seed=1337)
        w_ok = [1 if ch == "1" else -1 for ch in r_ok["witness"]]
        u_ok = count_unsat(cl, w_ok)
        assert u_ok == 0 and r_ok["catalytic_sha256_restored"] is True
        assert r_ok["tape_pre_sha256"] == r_ok["tape_post_sha256"]
        assert r_ok["tape_mid_sha256"] != r_ok["tape_pre_sha256"]

        r_cor = call_avx2(cp, torus_steps=40, seed=1337, corrupt_tape=True)
        w_cor = [1 if ch == "1" else -1 for ch in r_cor["witness"]]
        u_cor = count_unsat(cl, w_cor)
        assert u_cor > 0 and r_cor["catalytic_sha256_restored"] is False
        assert r_cor["tape_post_sha256"] != r_cor["tape_pre_sha256"]

        r_skp = call_avx2(cp, torus_steps=40, seed=1337, skip_uncompute=True)
        assert r_skp["catalytic_sha256_restored"] is False
        assert r_skp["tape_post_sha256"] != r_skp["tape_pre_sha256"]

        normal_unsats.append(u_ok)
        corrupt_unsats.append(u_cor)
        tape_rows.append({
            "n": n,
            "m": m,
            "tape_bytes": r_ok["tape_bytes"],
            "normal_unsat": u_ok,
            "normal_ov": round(overlap(w_ok, xs), 4),
            "normal_restored": r_ok["catalytic_sha256_restored"],
            "corrupt_tape_unsat": u_cor,
            "corrupt_tape_ov": round(overlap(w_cor, xs), 4),
            "corrupt_tape_restored": r_cor["catalytic_sha256_restored"],
            "skip_uncompute_restored": r_skp["catalytic_sha256_restored"],
        })
        if n == 1000:
            ref_holo_run = r_ok
            with open(cp, "rb") as f:
                ref_cnf_sha = hashlib.sha256(f.read()).hexdigest()

    # ---------- 2. Emit & strictly validate .holo v1.4.0 object ----------
    src_sha = hashlib.sha256(open(AVX2_SRC, "rb").read()).hexdigest()
    holo_obj = holo_schema.seal_holo_object({
        "schema_family": holo_schema.SCHEMA_FAMILY,
        "schema_version": holo_schema.SCHEMA_VERSION,
        "integrity_profile": holo_schema.INTEGRITY_PROFILE,
        "claim_level": "software_reference",
        "materialization_mode": "hybrid",
        "lifecycle_state": "restored",
        "geometry": {
            "geometry_basis": "wall4.kikuchi_k2_torus_s1.v1",
            "neutral_reference": "zero_phase_displacement_mod_2^32",
            "relation_graph": "3-CNF clause hypergraph lifted to sparse pivot-pair K_2 and 3-body S^1 cavity",
            "coordinates": {
                "n": ref_holo_run["n"],
                "m": ref_holo_run["m"],
                "p0_regime": "sub_ks_0.240_m_0.26_n1.5",
                "public_dimacs_sha256": ref_cnf_sha,
                "engine_source_sha256": src_sha,
                "lanczos_iters": ref_holo_run["lanczos_iters"],
                "cycles_used": ref_holo_run["cycles_used"],
                "winning_ritz_rank": ref_holo_run["winning_ritz_rank"],
                "k2_lambda_max": ref_holo_run["k2_lambda_max"],
                "verified_unsat": ref_holo_run["final_unsat"],
            },
            "constraint_set": [
                "zero_witness_access_raw_dimacs_only",
                "exact_sparse_k2_pivot_pair_contraction_O_n2_ram",
                "load_bearing_z_mod_2^32_borrowed_phase_tape",
            ],
        },
        "carrier": {
            "carrier_type": "catalytic_tape",
            "substrate_status": "software_reference",
        },
        "evolution": {
            "operator_id": "wall4.thick_restart_k2_s1_modular_cavity.v1",
            "path_history": [
                {
                    "index": 0,
                    "operator": "borrow_s1_modular_phase_and_evolve_cavity",
                    "pre_digest": ref_holo_run["tape_pre_sha256"],
                    "post_digest": ref_holo_run["tape_mid_sha256"],
                },
                {
                    "index": 1,
                    "operator": "exact_inverse_modular_uncompute_mod_2^32",
                    "pre_digest": ref_holo_run["tape_mid_sha256"],
                    "post_digest": ref_holo_run["tape_post_sha256"],
                },
            ],
        },
        "projection": {
            "operator": "antipodal_cos_sign_readout",
            "collapse_boundary": "cos(2*pi*(dirty_u32[i] - base_ref[i]) / 2^32) >= 0 -> spin in {+1, -1}",
            "boundary_crossed": False,
        },
        "invariant_family": {
            "relations": [
                "public_cubic_energy_E3_positive_orientation",
                "bit_exact_modular_loan_return_sha256",
            ],
            "controls": [
                "corrupt_tape_destroys_witness_and_restoration",
                "skip_uncompute_fails_h6_restoration_gate",
            ],
        },
        "restoration": {
            "restored": bool(ref_holo_run["catalytic_sha256_restored"]),
            "substrate_type": "catalytic_tape",
            "borrowed_bytes": int(ref_holo_run["tape_bytes"]),
            "pre_hash": ref_holo_run["tape_pre_sha256"],
            "mid_hash": ref_holo_run["tape_mid_sha256"],
            "post_hash": ref_holo_run["tape_post_sha256"],
            "closure_law": "subtract_exact_forward_modular_displacements_mod_2^32",
        },
    })
    errs_valid = holo_schema.validate_holo_object(holo_obj)
    assert not errs_valid, f".holo validation failed: {errs_valid}"

    # Verify holo_schema rejects an un-restored skip_uncompute packet with H6
    bad_holo = json.loads(json.dumps(holo_obj))
    bad_holo["restoration"]["restored"] = False
    bad_holo = holo_schema.seal_holo_object(bad_holo)
    errs_skip = holo_schema.validate_holo_object(bad_holo)
    assert any("H6:" in e for e in errs_skip), f"Expected H6 rejection, got: {errs_skip}"

    with open(HOLO_OUT, "w", encoding="ascii") as f:
        json.dump(holo_obj, f, indent=2, sort_keys=True)
        f.write("\n")

    # ---------- 3. Matched --torus-steps 40 vs 0 ablation (answering COMPASS-20261214035343) ----------
    ablation_rows: List[Dict[str, Any]] = []
    for n in (500, 800, 1000, 1500):
        m = int(round(0.26 * (n ** 1.5)))
        n_seeds = 3
        for flips_label, flips_val in (("flips_0", 0), ("flips_200", 200), ("flips_10n", 10 * n)):
            t40_ok = 0
            t0_ok = 0
            t40_ms: List[float] = []
            t0_ms: List[float] = []
            t40_u_pre: List[int] = []
            t0_u_pre: List[int] = []
            for s_idx in range(n_seeds):
                cl, _xs = gen_barthel_3sat(n, m, 0.240, seed=9100 + n + 240 + 1000 * s_idx)
                cp = os.path.join(HOLO_CNF_DIR, f"abl_n{n}_s{s_idx}.cnf")
                if not os.path.isfile(cp):
                    write_dimacs(cp, n, cl)
                r40 = call_avx2(cp, torus_steps=40, max_flips=flips_val, seed=1337)
                r0 = call_avx2(cp, torus_steps=0, max_flips=flips_val, seed=1337)
                u40 = count_unsat(cl, [1 if ch == "1" else -1 for ch in r40["witness"]])
                u0 = count_unsat(cl, [1 if ch == "1" else -1 for ch in r0["witness"]])
                assert u40 == r40["final_unsat"] and u0 == r0["final_unsat"]
                if u40 == 0:
                    t40_ok += 1
                if u0 == 0:
                    t0_ok += 1
                t40_ms.append(float(r40["total_ms"]))
                t0_ms.append(float(r0["total_ms"]))
                t40_u_pre.append(int(r40["after_torus_unsat"]))
                t0_u_pre.append(int(r0["after_torus_unsat"]))
            ablation_rows.append({
                "n": n,
                "m": m,
                "budget": flips_label,
                "seeds": n_seeds,
                "torus40_solved": f"{t40_ok}/{n_seeds}",
                "torus0_solved": f"{t0_ok}/{n_seeds}",
                "torus40_pre_polish_unsat_mean": round(statistics.mean(t40_u_pre), 1),
                "torus0_pre_polish_unsat_mean": round(statistics.mean(t0_u_pre), 1),
                "torus40_ms_mean": round(statistics.mean(t40_ms), 1),
                "torus40_ms_std": round(statistics.stdev(t40_ms), 1) if n_seeds > 1 else 0.0,
                "torus0_ms_mean": round(statistics.mean(t0_ms), 1),
                "torus0_ms_std": round(statistics.stdev(t0_ms), 1) if n_seeds > 1 else 0.0,
            })

    report = {
        "script": "verify_holo_and_ablations.py",
        "branch_status": "OPEN",
        "load_bearing_catalytic_tape": {
            "normal_solved": f"{sum(1 for u in normal_unsats if u == 0)}/{len(normal_unsats)}",
            "corrupt_tape_solved": f"{sum(1 for u in corrupt_unsats if u == 0)}/{len(corrupt_unsats)}",
            "corrupt_unsat_mean": round(statistics.mean(corrupt_unsats), 1),
            "corrupt_unsat_std": round(statistics.stdev(corrupt_unsats), 1),
            "rows": tape_rows,
        },
        "holo_v1_4_0": {
            "path": os.path.relpath(HOLO_OUT, REPO_ROOT),
            "object_digest": holo_obj["object_digest"],
            "validation_errors": len(errs_valid),
            "skip_uncompute_h6_rejected": True,
        },
        "matched_torus40_vs_torus0_ablation": ablation_rows,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
