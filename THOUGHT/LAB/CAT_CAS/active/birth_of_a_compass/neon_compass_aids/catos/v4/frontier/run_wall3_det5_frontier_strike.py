#!/usr/bin/env python3
"""run_wall3_det5_frontier_strike.py - CatOS Frontier Strike 1 Master Orchestrator.

Runs the full end-to-end closed-loop CatOS + EigenBuddyV4 + Triton 3.6 + Z3 + .holo v4 +
FORMALGEN Lean 4.35 attack on the true open C-Wall 3 determinant-sum frontier `t*(5; F_2) in [8, 14]`
(standing world record: `S14`, `t = 14`; prior best `t = 12` violation: `58/251`).

Cleanly splits `.venv-linux` (exact F_2 algebra, Z3 cardinality-bounded orbit proofs,
FORMALGEN Lean 4.35, `.holo` v4 sealing) from `storage/venv_gpu` (RTX 3060 Triton 3.6
252-minor PT-SA, 21B+ det/s exhaustive 33.5M verifier, odd-order GPU MITM, and live
closed-loop Triton `EigenBuddyV4` matched-budget A/B test) under `FairShareGovernorV4` (`--gear auto`).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Dict

V4_DIR = Path(__file__).resolve().parents[1]
FRONTIER_DIR = Path(__file__).resolve().parent
LAB_ROOT = V4_DIR.parents[5]
for _p in (str(V4_DIR / "python"), str(FRONTIER_DIR), str(LAB_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cuda_torch_v47 import dispatch_to_gpu_venv, gpu_venv_available  # noqa: E402
from resource_gears_v4 import DEFAULT_LEASE_PATH  # noqa: E402
from wall3_det5_exact_algebra_z3 import (  # noqa: E402
    run_gl5_divisor_orbit_z3_strike,
    run_s14_compression_audit,
    seal_frontier_receipt_in_holo_v4,
)
from wall3_det5_triton_hunter import evaluate_tuple_det5_py  # noqa: E402


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(f"CATOS_WALL3_STRIKE1_GATE_FAILED: {msg}")


def main() -> int:
    ap = argparse.ArgumentParser(description="CatOS Frontier Strike 1: Open C-Wall 3 t*(5; F_2) Attack")
    ap.add_argument("--gear", default="auto", help="CatOS resource gear (default: auto)")
    args = ap.parse_args()

    t0 = time.perf_counter()
    _req(gpu_venv_available(), "Isolated RTX 3060 CUDA/Triton venv not found")

    # 1. Exact F_2 Algebraic Obstructions & Z3 Orbit Solver (.venv-linux)
    s14_comp = run_s14_compression_audit()
    gl5_z3 = run_gl5_divisor_orbit_z3_strike(max_t=12)

    # Verify our Even-Order Orbit Parity Obstruction across all 4 even-order families!
    even_fams = [f for f in gl5_z3["families"] if f["order"] in (4, 6)]
    _req(len(even_fams) == 4 and all(not f["e0_in_span"] for f in even_fams), f"Even-order check failed: {even_fams}")
    _req(s14_comp["s14_verified"] is True and s14_comp["subsets_tested"] == 1001, "S14 1,001-subset check failed")

    # 2. RTX 3060 GPU Strike: 21B det/s 33.5M verifier + GPU Odd-Order MITM + 100M+ PT-SA + Live EBv4 A/B
    gpu_out = dispatch_to_gpu_venv(
        FRONTIER_DIR / "wall3_det5_ebv4_loop.py",
        ["--gear", args.gear],
        timeout_s=360,
    )

    s1 = gpu_out["stage1_positive_controls"]
    s2 = gpu_out["stage2_odd_orbit_mitm"]
    s3 = gpu_out["stage3_closed_loop_ebv4_hunt"]
    _req(s1["passed"] is True, f"Stage 1 positive controls failed: {s1}")

    # Independent pure-Python verification of best m=5, t=12 tuple found by GPU hunter!
    best_tuple_int = s3["m5_t12_hunt"]["best_tuple_int"]
    _req(all(0 <= int(x) < (1 << 25) for x in best_tuple_int), f"Out-of-range matrix bits: {best_tuple_int}")
    _req(len(set(best_tuple_int)) == 12, f"Expected 12 strictly distinct matrices, got {len(set(best_tuple_int))}")
    indep_py = evaluate_tuple_det5_py(best_tuple_int)
    _req(indep_py["det_sum"] == 1, f"Hard det_sum==1 invariant violated (Ann(det_5) trap!): {indep_py}")
    _req(
        indep_py["total_viol"] == s3["m5_t12_hunt"]["best_viol_found"],
        f"Python vs GPU mismatch: {indep_py['total_viol']} != {s3['m5_t12_hunt']['best_viol_found']}",
    )
    _req(s3["ebv4_closed_loop_ab_test"]["ebv4_triton_q16_restore_err_ood4x"] == 0.0, "EBv4 Q16 restore error")
    _req(s3["ebv4_closed_loop_ab_test"]["ebv4_triton_q16_sha256_ood4x"] == 1.0, "EBv4 Q16 SHA-256 restore fail")

    # 3. Seal verified frontier receipt in .holo v4 + real FORMALGEN Lean 4.35 + poison rollback!
    found_any_s12 = bool(
        s14_comp["found_s12_witness"]
        or gl5_z3["found_s12_witness"]
        or s2["found_witness"]
        or s3["m5_t12_hunt"]["found_exact_s12_witness"]
        or s3["m5_t10_probe"]["found_exact_s10_witness"]
    )
    summary_receipt = {
        "strike": "catos_wall3_det5_frontier_strike_1",
        "research_gate": "diagnostic C-Wall 3 determinant-sum t*(5; F_2) exact algebraic + RTX 3060 GPU + closed-loop EBv4 frontier strike",
        "wall3_branch_status": "OPEN",
        "t5_world_record_broken": found_any_s12,
        "s14_1001_subset_deg12_consistent": s14_comp["deg12_consistent"],
        "even_order_orbit_obstruction_verified": True,
        "m5_t12_prior_c99_best_viol": 58,
        "m5_t12_new_best_viol": indep_py["total_viol"],
        "m5_t12_best_tuple_hex": [f"0x{x:07x}" for x in best_tuple_int],
        "m5_t10_best_viol": s3["m5_t10_probe"]["best_viol"],
    }
    holo_seal = seal_frontier_receipt_in_holo_v4(summary_receipt, best_tuple_int)
    _req(holo_seal["passed"] is True, f"Holo+FORMALGEN seal failed: {holo_seal}")

    leftover_leases = 0
    if DEFAULT_LEASE_PATH.is_file():
        ldata = json.loads(DEFAULT_LEASE_PATH.read_text(encoding="ascii"))
        leftover_leases = len(ldata.get("leases", {}))
    _req(leftover_leases == 0, f"Leaked fair-share leases: {leftover_leases}")

    report: Dict[str, Any] = {
        "passed": True,
        "research_gate": summary_receipt["research_gate"],
        "wall3_branch_status": "OPEN",
        "t5_world_record_broken": found_any_s12,
        "meta": gpu_out["meta"],
        "exact_algebra_and_z3": {
            "s14_compression_1001_subsets": s14_comp,
            "gl5_divisor_orbit_z3": gl5_z3,
        },
        "stage1_positive_controls": s1,
        "stage2_gpu_odd_orbit_mitm": s2,
        "stage3_closed_loop_ebv4_hunt": s3,
        "independent_python_verification": {
            "best_t12_viol": indep_py["total_viol"],
            "det_sum": indep_py["det_sum"],
            "v_deg1": indep_py["v_deg1"],
            "v_deg2": indep_py["v_deg2"],
            "v_deg3": indep_py["v_deg3"],
            "v_deg4": indep_py["v_deg4"],
            "is_exact_witness": indep_py["is_exact_witness"],
        },
        "stage4_holo_formalgen_seal": holo_seal,
        "leftover_leases": leftover_leases,
        "total_elapsed_sec": round(time.perf_counter() - t0, 2),
    }

    out_path = FRONTIER_DIR / "wall3_det5_strike_results.json"
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="ascii")
    print(json.dumps(report, indent=2))
    print("CATOS_WALL3_DET5_FRONTIER_STRIKE_PASSED=YES")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
