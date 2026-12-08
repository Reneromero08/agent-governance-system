#!/usr/bin/env python3
"""Compare the continuous pi-native torus lift with finite-field Newton.

The exact Poseidon circuit is lifted to R/pZ and is bit-for-bit correct on every
integer lattice point in the tested fields.  Continuous starts evolve without
intermediate integer projection.  Only one final snap is allowed, and the snapped
coefficient vector must pass the exact field verifier.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

from evidence_paths import artifact_output_path
from poseidon_reference import PoseidonParameters
from torus_zero_closure import TorusSolverResult, torus_newton_solve
from zero_closure import Fp2, SolverResult, ZeroClosureObject, exhaustive_fixed_points, newton_solve


RUN_ID = "exp51_torus_zero_closure_v1"
PUBLIC_SEED = "exp51-torus-zero-closure-prospective-v4-20260718"
SPECIFICATION_DIGEST = "d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648"
PRIMES = (17, 29, 41, 53)
PARTIAL_ROUNDS = (0, 1, 2, 3)
QUOTIENT_CASES = 2
START_COUNT = 64
FULL_ROUNDS = 6
WIDTH = 4
ALPHA = 3
BETA = 3
TORUS_ITERATION_LIMIT = 64
FINITE_ITERATION_LIMIT = 32


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def digest_json(value: Any) -> str:
    return hashlib.sha256(canonical_json(value)).hexdigest()


def git_value(*args: str) -> str:
    try:
        return subprocess.check_output(
            ["git", *args],
            cwd=Path(__file__).resolve().parents[5],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return "UNKNOWN"


def deterministic_quotient(case_id: str, prime: int) -> tuple[Fp2, ...]:
    raw = hashlib.sha256(f"{PUBLIC_SEED}|{case_id}|quotient".encode("utf-8")).digest()
    value = (int.from_bytes(raw[:16], "big") % prime, int.from_bytes(raw[16:], "big") % prime)
    return (value if value != (0, 0) else (1, 0),)


def continuous_starts(case_id: str, prime: int, count: int) -> tuple[tuple[float, float], ...]:
    starts: list[tuple[float, float]] = []
    for index in range(count):
        raw = hashlib.sha256(f"{PUBLIC_SEED}|{case_id}|start|{index}".encode("utf-8")).digest()
        first = int.from_bytes(raw[:8], "big") / float(2**64)
        second = int.from_bytes(raw[8:16], "big") / float(2**64)
        starts.append((first * prime, second * prime))
    return tuple(starts)


def snapped_starts(starts: tuple[tuple[float, float], ...], prime: int) -> tuple[Fp2, ...]:
    return tuple((int(round(value[0])) % prime, int(round(value[1])) % prime) for value in starts)


def summarize_torus(results: list[TorusSolverResult], ground_roots: set[Fp2]) -> dict[str, Any]:
    accepted = [result for result in results if result.snapped_root is not None]
    found = sorted({result.snapped_root for result in accepted if result.snapped_root is not None})
    cumulative = 0
    first_cost: int | None = None
    first_index: int | None = None
    for index, result in enumerate(results):
        cumulative += result.evaluations
        if result.snapped_root is not None:
            first_cost = cumulative
            first_index = index
            break
    off_lattice = [result for result in results if result.status == "CONTINUOUS_ROOT_OFF_LATTICE"]
    return {
        "starts": len(results),
        "status_counts": dict(sorted(Counter(result.status for result in results).items())),
        "accepted_starts": len(accepted),
        "distinct_roots_found": [list(root) for root in found],
        "false_roots": [list(root) for root in found if root not in ground_roots],
        "missed_roots": [list(root) for root in sorted(ground_roots.difference(found))],
        "continuous_off_lattice_roots": len(off_lattice),
        "minimum_off_lattice_residual": min((result.residual_norm for result in off_lattice), default=None),
        "first_success_start_index": first_index,
        "first_success_cumulative_evaluations": first_cost,
        "total_evaluations": sum(result.evaluations for result in results),
        "median_final_residual_norm": statistics.median(result.residual_norm for result in results),
        "all_accepted_restorations_verified": all(result.restoration_verified for result in accepted),
    }


def summarize_finite(results: list[SolverResult], ground_roots: set[Fp2]) -> dict[str, Any]:
    accepted = [result for result in results if result.root is not None]
    found = sorted({result.root for result in accepted if result.root is not None})
    cumulative = 0
    first_cost: int | None = None
    first_index: int | None = None
    for index, result in enumerate(results):
        cumulative += result.evaluations
        if result.root is not None:
            first_cost = cumulative
            first_index = index
            break
    return {
        "starts": len(results),
        "status_counts": dict(sorted(Counter(result.status for result in results).items())),
        "accepted_starts": len(accepted),
        "distinct_roots_found": [list(root) for root in found],
        "false_roots": [list(root) for root in found if root not in ground_roots],
        "missed_roots": [list(root) for root in sorted(ground_roots.difference(found))],
        "first_success_start_index": first_index,
        "first_success_cumulative_evaluations": first_cost,
        "total_evaluations": sum(result.evaluations for result in results),
        "all_accepted_restorations_verified": all(result.restoration_verified for result in accepted),
    }


def case_result(prime: int, partial_rounds: int, quotient_index: int) -> dict[str, Any]:
    case_id = f"p{prime}_rf{FULL_ROUNDS}_rp{partial_rounds}_q{quotient_index}"
    process = ZeroClosureObject(
        PoseidonParameters(prime, ALPHA, WIDTH, FULL_ROUNDS, partial_rounds),
        quotient=deterministic_quotient(case_id, prime),
        beta=BETA,
        operator_mode="hybrid",
    )
    ground_tuple, exhaustive_evaluations = exhaustive_fixed_points(process)
    ground_roots = set(ground_tuple)
    starts = continuous_starts(case_id, prime, START_COUNT)
    torus_results = [
        torus_newton_solve(process, start, max_iterations=TORUS_ITERATION_LIMIT)
        for start in starts
    ]
    finite_results = [
        newton_solve(process, start, max_iterations=FINITE_ITERATION_LIMIT)
        for start in snapped_starts(starts, prime)
    ]
    torus = summarize_torus(torus_results, ground_roots)
    finite = summarize_finite(finite_results, ground_roots)
    for summary in (torus, finite):
        cost = summary["first_success_cumulative_evaluations"]
        summary["exhaustive_to_first_success_ratio"] = exhaustive_evaluations / cost if cost else None

    if not ground_roots:
        result_class = "RESTRICTED_FIBER_HAS_NO_FIXED_POINT"
    elif torus["distinct_roots_found"]:
        result_class = "TORUS_LIFT_EXPOSED_EXACT_FIXED_POINT"
    elif finite["distinct_roots_found"]:
        result_class = "FINITE_NEWTON_EXPOSED_FIXED_POINT_TORUS_MISSED"
    elif torus["continuous_off_lattice_roots"]:
        result_class = "TORUS_CONVERGED_ONLY_OFF_LATTICE"
    else:
        result_class = "EXACT_FIXED_POINT_EXISTS_BOTH_LOCAL_ROUTES_MISSED"

    return {
        "case_id": case_id,
        "parameters": {
            "prime": prime,
            "beta": BETA,
            "full_rounds": FULL_ROUNDS,
            "partial_rounds": partial_rounds,
            "quotient": [list(value) for value in process.quotient],
        },
        "continuous_start_digest": digest_json([[value[0], value[1]] for value in starts]),
        "ground_truth": {
            "roots": [list(root) for root in ground_tuple],
            "root_count": len(ground_tuple),
            "exhaustive_evaluations": exhaustive_evaluations,
        },
        "torus": torus,
        "finite_newton": finite,
        "result_class": result_class,
    }


def aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    soluble = [case for case in cases if case["ground_truth"]["root_count"] > 0]
    torus_found = [case for case in soluble if case["torus"]["distinct_roots_found"]]
    finite_found = [case for case in soluble if case["finite_newton"]["distinct_roots_found"]]
    torus_ratios = [
        case["torus"]["exhaustive_to_first_success_ratio"]
        for case in torus_found
        if case["torus"]["exhaustive_to_first_success_ratio"] is not None
    ]
    finite_ratios = [
        case["finite_newton"]["exhaustive_to_first_success_ratio"]
        for case in finite_found
        if case["finite_newton"]["exhaustive_to_first_success_ratio"] is not None
    ]

    if soluble and len(torus_found) == len(soluble) and all(value > 1 for value in torus_ratios):
        result_class = "TORUS_ZERO_CLOSURE_TOY_ADVANTAGE_CANDIDATE"
    elif torus_found:
        result_class = "TORUS_ZERO_CLOSURE_TOY_PARTIAL"
    else:
        result_class = "TORUS_ZERO_CLOSURE_TOY_NOT_ESTABLISHED"

    return {
        "cases": len(cases),
        "soluble_cases": len(soluble),
        "torus_success_cases": len(torus_found),
        "finite_newton_success_cases": len(finite_found),
        "torus_case_recall": len(torus_found) / len(soluble) if soluble else None,
        "finite_newton_case_recall": len(finite_found) / len(soluble) if soluble else None,
        "torus_median_exhaustive_to_first_success_ratio": statistics.median(torus_ratios) if torus_ratios else None,
        "finite_median_exhaustive_to_first_success_ratio": statistics.median(finite_ratios) if finite_ratios else None,
        "off_lattice_continuous_roots": sum(case["torus"]["continuous_off_lattice_roots"] for case in cases),
        "all_torus_roots_exact": all(not case["torus"]["false_roots"] for case in cases),
        "all_finite_roots_exact": all(not case["finite_newton"]["false_roots"] for case in cases),
        "all_success_restorations_verified": all(
            case[method]["all_accepted_restorations_verified"]
            for case in cases
            for method in ("torus", "finite_newton")
        ),
        "result_class": result_class,
        "claim_ceiling": "E1 exact toy evidence for a piecewise-smooth pi-native lift whose outputs are accepted only after one final field-lattice collapse. No C5, official-RP, or physical claim.",
    }


def main() -> int:
    output = artifact_output_path(RUN_ID)
    cases = [
        case_result(prime, partial_rounds, quotient_index)
        for prime in PRIMES
        for partial_rounds in PARTIAL_ROUNDS
        for quotient_index in range(QUOTIENT_CASES)
    ]
    payload: dict[str, Any] = {
        "schema_version": "exp51.torus_zero_closure.v1",
        "run_id": RUN_ID,
        "public_seed": PUBLIC_SEED,
        "specification_digest": SPECIFICATION_DIGEST,
        "repository": {
            "branch": git_value("branch", "--show-current"),
            "commit": git_value("rev-parse", "HEAD"),
            "working_tree_clean_before_artifact": git_value("status", "--porcelain") == "",
        },
        "frozen_design": {
            "primes": list(PRIMES),
            "partial_rounds": list(PARTIAL_ROUNDS),
            "quotient_cases": QUOTIENT_CASES,
            "start_count": START_COUNT,
            "torus_iteration_limit": TORUS_ITERATION_LIMIT,
            "finite_iteration_limit": FINITE_ITERATION_LIMIT,
            "damping_schedule": [1.0, 0.5, 0.25, 0.125, 0.0625],
        },
        "cases": cases,
        "aggregate": aggregate(cases),
        "forbidden_inferences": [
            "official Zero-test solved",
            "continuous root equals field witness without exact collapse verification",
            "analog hardware advantage established",
            "infinite compute established",
            "Small Wall crossed",
        ],
    }
    payload["artifact_digest"] = digest_json(payload)
    output.write_bytes(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))
    print(f"artifact={output}")
    print(f"artifact_digest={payload['artifact_digest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
