#!/usr/bin/env python3
"""Test fixed-point continuation through one frozen target round schedule.

The target Poseidon constants are generated once for RF=6, RP=6.  Stage k executes
all full rounds but only the first k target partial rounds, preserving the target's
terminal full-round constants.  A root discovered at stage k is carried, with a frozen
local neighborhood, into stage k+1.

This is a toy mechanism test.  Lower-stage work and every residual evaluation are
counted.  Ground-truth scans are diagnostics and are reported separately from the
mechanism cost.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any, Iterable

from evidence_paths import artifact_output_path
from poseidon_reference import PoseidonParameters
from zero_closure import Fp2, SolverResult, ZeroClosureObject, exhaustive_fixed_points, newton_solve


RUN_ID = "exp51_round_prefix_continuation_v1"
PUBLIC_SEED = "exp51-round-prefix-continuation-prospective-v3-20260718"
SPECIFICATION_DIGEST = "d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648"
PRIMES = (17, 29, 41, 53)
QUOTIENT_CASES = 2
TARGET_PARTIAL_ROUNDS = 6
FULL_ROUNDS = 6
WIDTH = 4
ALPHA = 3
BETA = 3
INITIAL_STARTS = 64
NEWTON_LIMIT = 32
NEIGHBOR_OFFSETS: tuple[Fp2, ...] = (
    (0, 0),
    (1, 0),
    (-1, 0),
    (0, 1),
    (0, -1),
    (1, 1),
    (1, -1),
    (-1, 1),
    (-1, -1),
)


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


def deterministic_pair(label: str, prime: int) -> Fp2:
    raw = hashlib.sha256(f"{PUBLIC_SEED}|{label}".encode("utf-8")).digest()
    pair = (int.from_bytes(raw[:16], "big") % prime, int.from_bytes(raw[16:], "big") % prime)
    return pair if pair != (0, 0) else (1, 0)


def unique_starts(label: str, prime: int, count: int) -> tuple[Fp2, ...]:
    starts: list[Fp2] = []
    seen: set[Fp2] = set()
    index = 0
    while len(starts) < min(count, prime * prime):
        point = deterministic_pair(f"{label}|{index}", prime)
        index += 1
        if point not in seen:
            starts.append(point)
            seen.add(point)
    return tuple(starts)


def expand_neighborhood(roots: Iterable[Fp2], prime: int) -> tuple[Fp2, ...]:
    points: list[Fp2] = []
    seen: set[Fp2] = set()
    for root in sorted(set(roots)):
        for offset in NEIGHBOR_OFFSETS:
            point = ((root[0] + offset[0]) % prime, (root[1] + offset[1]) % prime)
            if point not in seen:
                points.append(point)
                seen.add(point)
    return tuple(points)


def solve_starts(process: ZeroClosureObject, starts: Iterable[Fp2]) -> tuple[list[SolverResult], set[Fp2]]:
    results = [newton_solve(process, start, max_iterations=NEWTON_LIMIT) for start in starts]
    roots = {result.root for result in results if result.root is not None}
    return results, {root for root in roots if root is not None}


def result_summary(results: list[SolverResult], ground_roots: set[Fp2]) -> dict[str, Any]:
    found = sorted({result.root for result in results if result.root is not None})
    return {
        "starts": len(results),
        "status_counts": dict(sorted(Counter(result.status for result in results).items())),
        "evaluations": sum(result.evaluations for result in results),
        "found_roots": [list(root) for root in found],
        "false_roots": [list(root) for root in found if root not in ground_roots],
        "missed_roots": [list(root) for root in sorted(ground_roots.difference(found))],
        "all_success_restorations_verified": all(
            result.restoration_verified for result in results if result.root is not None
        ),
    }


def process_for(prime: int, quotient: tuple[Fp2, ...], active: int) -> ZeroClosureObject:
    return ZeroClosureObject(
        parameters=PoseidonParameters(
            prime=prime,
            alpha=ALPHA,
            width=WIDTH,
            full_rounds=FULL_ROUNDS,
            partial_rounds=TARGET_PARTIAL_ROUNDS,
        ),
        quotient=quotient,
        beta=BETA,
        operator_mode="hybrid",
        active_partial_rounds=active,
    )


def run_case(prime: int, quotient_index: int) -> dict[str, Any]:
    case_id = f"p{prime}_target_rp{TARGET_PARTIAL_ROUNDS}_q{quotient_index}"
    quotient = (deterministic_pair(f"{case_id}|quotient", prime),)
    initial_starts = unique_starts(f"{case_id}|stage0", prime, INITIAL_STARTS)
    active_starts = initial_starts
    carried_roots: set[Fp2] = set()
    stages: list[dict[str, Any]] = []
    mechanism_evaluations = 0

    for active in range(TARGET_PARTIAL_ROUNDS + 1):
        process = process_for(prime, quotient, active)
        ground_tuple, ground_evaluations = exhaustive_fixed_points(process)
        ground_roots = set(ground_tuple)
        results, found_roots = solve_starts(process, active_starts)
        summary = result_summary(results, ground_roots)
        mechanism_evaluations += summary["evaluations"]
        stages.append(
            {
                "active_partial_rounds": active,
                "start_schedule_digest": digest_json([list(point) for point in active_starts]),
                "ground_truth": {
                    "roots": [list(root) for root in ground_tuple],
                    "root_count": len(ground_tuple),
                    "diagnostic_exhaustive_evaluations": ground_evaluations,
                },
                "continuation": summary,
            }
        )
        carried_roots = found_roots
        active_starts = expand_neighborhood(carried_roots, prime)

    target_process = process_for(prime, quotient, TARGET_PARTIAL_ROUNDS)
    target_ground = {
        tuple(root)
        for root in stages[-1]["ground_truth"]["roots"]
    }
    fresh_starts = unique_starts(f"{case_id}|fresh-target", prime, INITIAL_STARTS)
    fresh_results, fresh_roots = solve_starts(target_process, fresh_starts)
    fresh_summary = result_summary(fresh_results, target_ground)

    continuation_target_roots = {
        tuple(root)
        for root in stages[-1]["continuation"]["found_roots"]
    }
    if not target_ground:
        result_class = "TARGET_RESTRICTED_FIBER_HAS_NO_FIXED_POINT"
    elif continuation_target_roots:
        result_class = "ROUND_CONTINUATION_REACHED_TARGET_FIXED_POINT"
    elif fresh_roots:
        result_class = "FRESH_NEWTON_REACHED_TARGET_CONTINUATION_FAILED"
    else:
        result_class = "TARGET_FIXED_POINT_EXISTS_LOCAL_DYNAMICS_MISSED"

    return {
        "case_id": case_id,
        "prime": prime,
        "quotient": [list(value) for value in quotient],
        "target_partial_rounds": TARGET_PARTIAL_ROUNDS,
        "initial_start_schedule_digest": digest_json([list(point) for point in initial_starts]),
        "stages": stages,
        "mechanism_evaluations_including_bootstrap": mechanism_evaluations,
        "target_exhaustive_space": prime * prime,
        "continuation_target_roots": [list(root) for root in sorted(continuation_target_roots)],
        "fresh_target_baseline": fresh_summary,
        "continuation_to_target_exhaustive_ratio": (
            (prime * prime) / mechanism_evaluations if continuation_target_roots and mechanism_evaluations else None
        ),
        "fresh_to_target_exhaustive_ratio": (
            (prime * prime) / fresh_summary["evaluations"] if fresh_roots and fresh_summary["evaluations"] else None
        ),
        "result_class": result_class,
    }


def aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    target_soluble = [case for case in cases if case["stages"][-1]["ground_truth"]["root_count"] > 0]
    continuation = [case for case in target_soluble if case["continuation_target_roots"]]
    fresh = [case for case in target_soluble if case["fresh_target_baseline"]["found_roots"]]
    ratios = [
        case["continuation_to_target_exhaustive_ratio"]
        for case in continuation
        if case["continuation_to_target_exhaustive_ratio"] is not None
    ]

    if target_soluble and len(continuation) == len(target_soluble) and all(ratio > 1 for ratio in ratios):
        result_class = "ROUND_CONTINUATION_TOY_ADVANTAGE_CANDIDATE"
    elif continuation:
        result_class = "ROUND_CONTINUATION_TOY_PARTIAL"
    else:
        result_class = "ROUND_CONTINUATION_TOY_NOT_ESTABLISHED"

    return {
        "cases": len(cases),
        "target_soluble_cases": len(target_soluble),
        "continuation_target_success_cases": len(continuation),
        "fresh_target_success_cases": len(fresh),
        "continuation_case_recall": len(continuation) / len(target_soluble) if target_soluble else None,
        "fresh_case_recall": len(fresh) / len(target_soluble) if target_soluble else None,
        "median_continuation_to_target_exhaustive_ratio": statistics.median(ratios) if ratios else None,
        "all_continuation_roots_exact": all(
            not stage["continuation"]["false_roots"]
            for case in cases
            for stage in case["stages"]
        ),
        "all_success_restorations_verified": all(
            stage["continuation"]["all_success_restorations_verified"]
            for case in cases
            for stage in case["stages"]
        ) and all(case["fresh_target_baseline"]["all_success_restorations_verified"] for case in cases),
        "result_class": result_class,
        "claim_ceiling": "E1 toy evidence for or against target-constant round-prefix continuation. No official witness, C5 asymptotic advantage, or physical claim.",
    }


def main() -> int:
    output = artifact_output_path(RUN_ID)
    cases = [
        run_case(prime, quotient_index)
        for prime in PRIMES
        for quotient_index in range(QUOTIENT_CASES)
    ]
    payload: dict[str, Any] = {
        "schema_version": "exp51.round_prefix_continuation.v1",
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
            "quotient_cases": QUOTIENT_CASES,
            "target_partial_rounds": TARGET_PARTIAL_ROUNDS,
            "initial_starts": INITIAL_STARTS,
            "neighbor_offsets": [list(value) for value in NEIGHBOR_OFFSETS],
            "newton_limit": NEWTON_LIMIT,
        },
        "cases": cases,
        "aggregate": aggregate(cases),
        "forbidden_inferences": [
            "official Zero-test solved",
            "round continuation scales to KoalaBear",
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
