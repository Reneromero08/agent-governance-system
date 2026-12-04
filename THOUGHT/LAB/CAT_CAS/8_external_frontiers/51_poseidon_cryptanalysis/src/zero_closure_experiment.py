#!/usr/bin/env python3
"""Run the first prospectively frozen Exp 51 ZeroClosure toy ladder.

This is an E1 mechanism experiment, not a bounty attack.  It compares exhaustive
fixed-point enumeration with two non-enumerative local dynamics over a restricted
root-factor fiber.  The public seed and the complete ladder are constants in source;
there is no retry or case selection after results are observed.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any, Callable, Iterable

from evidence_paths import artifact_output_path
from poseidon_reference import PoseidonParameters
from zero_closure import (
    Fp2,
    SolverResult,
    ZeroClosureObject,
    exhaustive_fixed_points,
    fixed_point_iterate,
    newton_solve,
)


RUN_ID = "exp51_zero_closure_toy_ladder_v1"
PUBLIC_SEED = "exp51-zero-closure-prospective-v2-20260718"
SPECIFICATION_DIGEST = "d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648"
PRIMES = (17, 29, 41, 53)
PARTIAL_ROUNDS = (0, 1, 2, 3)
QUOTIENT_CASES = 2
START_COUNT = 64
FULL_ROUNDS = 6
WIDTH = 4
ALPHA = 3
BETA = 3
NEWTON_LIMIT = 32
ITERATION_LIMIT = 256


def canonical_json(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def sha256_json(value: Any) -> str:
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


def deterministic_pair(label: str, prime: int) -> Fp2:
    digest = hashlib.sha256(f"{PUBLIC_SEED}|{label}".encode("utf-8")).digest()
    pair = (
        int.from_bytes(digest[:16], "big") % prime,
        int.from_bytes(digest[16:], "big") % prime,
    )
    return pair if pair != (0, 0) else (1, 0)


def deterministic_starts(case_id: str, prime: int, count: int) -> tuple[Fp2, ...]:
    target = min(count, prime * prime)
    starts: list[Fp2] = []
    seen: set[Fp2] = set()
    counter = 0
    while len(starts) < target:
        pair = deterministic_pair(f"{case_id}|start|{counter}", prime)
        counter += 1
        if pair not in seen:
            starts.append(pair)
            seen.add(pair)
    return tuple(starts)


def serialize_result(result: SolverResult) -> dict[str, Any]:
    payload = asdict(result)
    payload["path"] = [list(point) for point in result.path]
    payload["start"] = list(result.start) if result.start is not None else None
    payload["root"] = list(result.root) if result.root is not None else None
    payload["witness"] = list(result.witness) if result.witness is not None else None
    return payload


def summarize_solver(
    results: Sequence[SolverResult],
    ground_roots: set[Fp2],
) -> dict[str, Any]:
    statuses = Counter(result.status for result in results)
    successful = [result for result in results if result.root is not None]
    distinct_found = sorted({result.root for result in successful if result.root is not None})
    false_roots = sorted(root for root in distinct_found if root not in ground_roots)
    cumulative = 0
    first_success_cost: int | None = None
    first_success_index: int | None = None
    for index, result in enumerate(results):
        cumulative += result.evaluations
        if result.root is not None:
            first_success_cost = cumulative
            first_success_index = index
            break
    successful_costs = [result.evaluations for result in successful]
    return {
        "status_counts": dict(sorted(statuses.items())),
        "starts": len(results),
        "successful_starts": len(successful),
        "distinct_roots_found": [list(root) for root in distinct_found],
        "false_roots": [list(root) for root in false_roots],
        "missed_roots": [list(root) for root in sorted(ground_roots.difference(distinct_found))],
        "first_success_start_index": first_success_index,
        "first_success_cumulative_evaluations": first_success_cost,
        "minimum_success_evaluations": min(successful_costs) if successful_costs else None,
        "median_success_evaluations": statistics.median(successful_costs) if successful_costs else None,
        "maximum_success_evaluations": max(successful_costs) if successful_costs else None,
        "total_evaluations": sum(result.evaluations for result in results),
        "all_accepted_restorations_verified": all(result.restoration_verified for result in successful),
    }


def run_solver_schedule(
    solver: Callable[..., SolverResult],
    process: ZeroClosureObject,
    starts: Iterable[Fp2],
    limit: int,
) -> list[SolverResult]:
    return [solver(process, start, max_iterations=limit) for start in starts]


def case_result(prime: int, partial_rounds: int, quotient_index: int) -> dict[str, Any]:
    case_id = f"p{prime}_rf{FULL_ROUNDS}_rp{partial_rounds}_q{quotient_index}"
    quotient = (deterministic_pair(f"{case_id}|quotient", prime),)
    process = ZeroClosureObject(
        PoseidonParameters(prime, ALPHA, WIDTH, FULL_ROUNDS, partial_rounds),
        quotient=quotient,
        beta=BETA,
        operator_mode="hybrid",
    )
    starts = deterministic_starts(case_id, prime, START_COUNT)
    ground_roots_tuple, exhaustive_evaluations = exhaustive_fixed_points(process)
    ground_roots = set(ground_roots_tuple)

    newton_results = run_solver_schedule(newton_solve, process, starts, NEWTON_LIMIT)
    iteration_results = run_solver_schedule(fixed_point_iterate, process, starts, ITERATION_LIMIT)
    newton_summary = summarize_solver(newton_results, ground_roots)
    iteration_summary = summarize_solver(iteration_results, ground_roots)

    for summary in (newton_summary, iteration_summary):
        cost = summary["first_success_cumulative_evaluations"]
        summary["exhaustive_to_first_success_ratio"] = (
            exhaustive_evaluations / cost if cost else None
        )

    if not ground_roots:
        result_class = "RESTRICTED_FIBER_HAS_NO_FIXED_POINT"
    elif newton_summary["distinct_roots_found"]:
        result_class = "NEWTON_EXPOSED_EXACT_FIXED_POINT"
    elif iteration_summary["distinct_roots_found"]:
        result_class = "DIRECT_ITERATION_EXPOSED_EXACT_FIXED_POINT"
    else:
        result_class = "FIXED_POINT_EXISTS_BUT_LOCAL_DYNAMICS_MISSED"

    return {
        "case_id": case_id,
        "parameters": {
            "prime": prime,
            "beta": BETA,
            "alpha": ALPHA,
            "width": WIDTH,
            "full_rounds": FULL_ROUNDS,
            "partial_rounds": partial_rounds,
            "polynomial_degree": process.polynomial_degree,
            "quotient": [list(value) for value in quotient],
        },
        "start_schedule_digest": sha256_json([list(start) for start in starts]),
        "ground_truth": {
            "fixed_points": [list(root) for root in ground_roots_tuple],
            "fixed_point_count": len(ground_roots_tuple),
            "exhaustive_evaluations": exhaustive_evaluations,
        },
        "newton": newton_summary,
        "direct_iteration": iteration_summary,
        "result_class": result_class,
        "accepted_witness_examples": [
            serialize_result(result)
            for result in newton_results
            if result.root is not None
        ][:2],
    }


def log_log_slope(points: list[tuple[float, float]]) -> float | None:
    if len(points) < 2:
        return None
    xs = [math.log(value[0]) for value in points]
    ys = [math.log(value[1]) for value in points]
    mean_x = statistics.mean(xs)
    mean_y = statistics.mean(ys)
    denominator = sum((value - mean_x) ** 2 for value in xs)
    if denominator == 0:
        return None
    return sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys, strict=True)) / denominator


def aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    soluble = [case for case in cases if case["ground_truth"]["fixed_point_count"] > 0]
    newton_found = [case for case in soluble if case["newton"]["distinct_roots_found"]]
    iteration_found = [case for case in soluble if case["direct_iteration"]["distinct_roots_found"]]
    newton_ratios = [
        case["newton"]["exhaustive_to_first_success_ratio"]
        for case in newton_found
        if case["newton"]["exhaustive_to_first_success_ratio"] is not None
    ]
    iteration_ratios = [
        case["direct_iteration"]["exhaustive_to_first_success_ratio"]
        for case in iteration_found
        if case["direct_iteration"]["exhaustive_to_first_success_ratio"] is not None
    ]
    newton_scaling = [
        (
            case["ground_truth"]["exhaustive_evaluations"],
            case["newton"]["first_success_cumulative_evaluations"],
        )
        for case in newton_found
        if case["newton"]["first_success_cumulative_evaluations"]
    ]

    if soluble and len(newton_found) == len(soluble) and all(ratio > 1 for ratio in newton_ratios):
        result_class = "TOY_FIXED_POINT_CLOSURE_ADVANTAGE_CANDIDATE"
    elif newton_found:
        result_class = "TOY_FIXED_POINT_CLOSURE_PARTIAL"
    else:
        result_class = "TOY_FIXED_POINT_CLOSURE_NOT_ESTABLISHED"

    return {
        "cases": len(cases),
        "cases_with_fixed_points": len(soluble),
        "newton_cases_with_discovery": len(newton_found),
        "direct_iteration_cases_with_discovery": len(iteration_found),
        "newton_case_recall": len(newton_found) / len(soluble) if soluble else None,
        "direct_iteration_case_recall": len(iteration_found) / len(soluble) if soluble else None,
        "newton_median_exhaustive_to_first_success_ratio": statistics.median(newton_ratios) if newton_ratios else None,
        "direct_iteration_median_exhaustive_to_first_success_ratio": statistics.median(iteration_ratios) if iteration_ratios else None,
        "newton_log_cost_slope_against_exhaustive_space": log_log_slope(newton_scaling),
        "all_reported_newton_roots_are_ground_truth": all(not case["newton"]["false_roots"] for case in cases),
        "all_reported_iteration_roots_are_ground_truth": all(not case["direct_iteration"]["false_roots"] for case in cases),
        "all_accepted_restorations_verified": all(
            case[method]["all_accepted_restorations_verified"]
            for case in cases
            for method in ("newton", "direct_iteration")
        ),
        "result_class": result_class,
        "claim_ceiling": "E1 exact toy evidence for a restricted root-factor closure mechanism. No asymptotic C5 advantage, official RP witness, prize claim, or physical substrate claim.",
    }


def main() -> int:
    output_path = artifact_output_path(RUN_ID)

    cases = [
        case_result(prime, partial_rounds, quotient_index)
        for prime in PRIMES
        for partial_rounds in PARTIAL_ROUNDS
        for quotient_index in range(QUOTIENT_CASES)
    ]
    payload: dict[str, Any] = {
        "schema_version": "exp51.zero_closure_toy_ladder.v1",
        "run_id": RUN_ID,
        "public_seed": PUBLIC_SEED,
        "specification_digest": SPECIFICATION_DIGEST,
        "repository": {
            "commit": git_value("rev-parse", "HEAD"),
            "branch": git_value("branch", "--show-current"),
            "working_tree_clean_before_artifact": git_value("status", "--porcelain") == "",
        },
        "frozen_ladder": {
            "primes": list(PRIMES),
            "partial_rounds": list(PARTIAL_ROUNDS),
            "quotient_cases_per_cell": QUOTIENT_CASES,
            "start_count": START_COUNT,
            "full_rounds": FULL_ROUNDS,
            "width": WIDTH,
            "newton_limit": NEWTON_LIMIT,
            "direct_iteration_limit": ITERATION_LIMIT,
        },
        "cases": cases,
        "aggregate": aggregate(cases),
        "forbidden_inferences": [
            "official Zero-test solved",
            "current RP record beaten",
            "infinite compute established",
            "physical fixed-point substrate established",
            "Small Wall crossed",
        ],
    }
    payload["artifact_digest"] = sha256_json(payload)
    output_path.write_bytes(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n")

    print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))
    print(f"artifact={output_path}")
    print(f"artifact_digest={payload['artifact_digest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
