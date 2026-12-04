#!/usr/bin/env python3
"""Characterize the exact public Zero-test fixed-point map on complete toy spaces."""

from __future__ import annotations

import bisect
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
from typing import Any

from evidence_paths import artifact_output_path
from zero_test_verifier import (
    IndependentZeroTestVerifier,
    PublicZeroTestFixedPointMap,
    ZeroTestParameters,
)


RUN_ID = "exp51_public_zero_test_fixed_point_map_v1"
PUBLIC_SEED = "exp51-public-map-prospective-v5-20260718"
SPECIFICATION_DIGEST = "d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648"
PRIMES = (17, 29)
FULL_ROUNDS = 6
PARTIAL_ROUNDS = 0
MAX_DEGREE = 1
ELL = 2
BETA = 3
START_COUNT = 32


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


def index_to_vector(index: int, prime: int, width: int) -> tuple[int, ...]:
    values: list[int] = []
    remaining = index
    for _ in range(width):
        values.append(remaining % prime)
        remaining //= prime
    if remaining:
        raise ValueError("index exceeds vector space")
    return tuple(values)


def vector_to_index(vector: tuple[int, ...], prime: int) -> int:
    multiplier = 1
    index = 0
    for value in vector:
        index += value * multiplier
        multiplier *= prime
    return index


def deterministic_start_indices(prime: int, state_space: int, count: int) -> tuple[int, ...]:
    values: list[int] = []
    seen: set[int] = set()
    counter = 0
    while len(values) < count:
        raw = hashlib.sha256(f"{PUBLIC_SEED}|p{prime}|start|{counter}".encode("utf-8")).digest()
        counter += 1
        index = int.from_bytes(raw, "big") % state_space
        if index not in seen:
            values.append(index)
            seen.add(index)
    return tuple(values)


def next_accepted_distance(start: int, accepted: list[int], state_space: int) -> int:
    position = bisect.bisect_left(accepted, start)
    target = accepted[position] if position < len(accepted) else accepted[0] + state_space
    return target - start


def run_case(prime: int) -> dict[str, Any]:
    parameters = ZeroTestParameters(
        prime=prime,
        beta=BETA,
        max_degree=MAX_DEGREE,
        ell=ELL,
        full_rounds=FULL_ROUNDS,
        partial_rounds=PARTIAL_ROUNDS,
    )
    verifier = IndependentZeroTestVerifier(parameters)
    mapping = PublicZeroTestFixedPointMap(verifier)
    state_space = prime ** parameters.coefficient_length

    accepted_indices: list[int] = []
    started = time.perf_counter()
    for index in range(state_space):
        vector = index_to_vector(index, prime, parameters.coefficient_length)
        if verifier.verify(vector):
            accepted_indices.append(index)
    enumeration_seconds = time.perf_counter() - started
    if not accepted_indices:
        raise RuntimeError("toy complete space unexpectedly contains no accepted witnesses")

    cyclic_gaps = [
        accepted_indices[index + 1] - accepted_indices[index]
        for index in range(len(accepted_indices) - 1)
    ]
    cyclic_gaps.append(accepted_indices[0] + state_space - accepted_indices[-1])

    start_indices = deterministic_start_indices(prime, state_space, START_COUNT)
    forward_runs: list[dict[str, Any]] = []
    for start_index in start_indices:
        expected_steps = next_accepted_distance(start_index, accepted_indices, state_space)
        result = mapping.forward_to_fixed_point(
            index_to_vector(start_index, prime, parameters.coefficient_length),
            max_steps=expected_steps,
        )
        fixed_index = vector_to_index(result.fixed_point, prime) if result.fixed_point is not None else None
        forward_runs.append(
            {
                "start_index": start_index,
                "expected_steps_from_ground_truth": expected_steps,
                "status": result.status,
                "steps": result.steps,
                "evaluations": result.evaluations,
                "fixed_point_index": fixed_index,
                "restoration_verified": result.restoration_verified,
            }
        )

    description = mapping.compact_description()
    description_bytes = len(canonical_json(description))
    accepted_density = len(accepted_indices) / state_space
    return {
        "prime": prime,
        "parameters": description,
        "map_description_digest": mapping.description_digest(),
        "map_description_bytes": description_bytes,
        "state_space": state_space,
        "state_space_to_description_byte_ratio": state_space / description_bytes,
        "accepted_fixed_points": len(accepted_indices),
        "accepted_density": accepted_density,
        "inverse_density": 1.0 / accepted_density,
        "accepted_index_digest": digest_json(accepted_indices),
        "gap_statistics": {
            "minimum": min(cyclic_gaps),
            "median": statistics.median(cyclic_gaps),
            "mean": statistics.mean(cyclic_gaps),
            "maximum": max(cyclic_gaps),
        },
        "complete_enumeration": {
            "evaluations": state_space,
            "seconds": enumeration_seconds,
        },
        "forward_start_schedule_digest": digest_json(start_indices),
        "forward_runs": forward_runs,
        "all_forward_runs_match_ground_truth_gap": all(
            run["status"] == "PUBLIC_MAP_FIXED_POINT_ACCEPTED"
            and run["steps"] == run["expected_steps_from_ground_truth"]
            for run in forward_runs
        ),
        "all_forward_restorations_verified": all(run["restoration_verified"] for run in forward_runs),
        "result_class": "PUBLIC_FIXED_POINT_MAP_EXACTLY_BOUND__FORWARD_TRAVERSAL_REMAINS",
    }


def aggregate(cases: list[dict[str, Any]]) -> dict[str, Any]:
    inverse_densities = [case["inverse_density"] for case in cases]
    expected_quadratic = [case["prime"] ** 2 for case in cases]
    density_ratios = [
        observed / expected
        for observed, expected in zip(inverse_densities, expected_quadratic, strict=True)
    ]
    return {
        "cases": len(cases),
        "all_maps_exactly_bound": all(case["all_forward_runs_match_ground_truth_gap"] for case in cases),
        "all_forward_restorations_verified": all(case["all_forward_restorations_verified"] for case in cases),
        "median_inverse_density_over_p_squared": statistics.median(density_ratios),
        "result_class": "PUBLIC_ZERO_TEST_FIXED_POINT_TARGET_ESTABLISHED__C5_NOT_ESTABLISHED",
        "claim_ceiling": "E2 complete toy-space evidence that a compact public verifier-successor map has fixed points exactly at accepted Zero-test witnesses, while ordinary forward execution retains the sparse-witness traversal cost. No fixed-point substrate advantage or official witness is established.",
    }


def main() -> int:
    output = artifact_output_path(RUN_ID)
    cases = [run_case(prime) for prime in PRIMES]
    payload: dict[str, Any] = {
        "schema_version": "exp51.public_fixed_point_map.v1",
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
            "full_rounds": FULL_ROUNDS,
            "partial_rounds": PARTIAL_ROUNDS,
            "max_degree": MAX_DEGREE,
            "ell": ELL,
            "start_count": START_COUNT,
            "successor_order": "little-endian base-p lexicographic",
        },
        "cases": cases,
        "aggregate": aggregate(cases),
        "transfer_target": {
            "old_boundary": "forward verifier-plus-successor traversal",
            "working_boundary": "self-consistency of the complete public map",
            "preserved_object": "compact exact verifier circuit plus successor law",
            "required_C5_result": "accepted fixed point exposed with cost not scaling as inverse witness density",
        },
        "forbidden_inferences": [
            "the compact map description is itself a compute speedup",
            "a software forward run crossed the Small Wall",
            "official RP9 witness produced",
            "infinite compute established",
        ],
    }
    payload["artifact_digest"] = digest_json(payload)
    output.write_bytes(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n")
    print(json.dumps(payload["aggregate"], indent=2, sort_keys=True))
    for case in cases:
        print(
            f"p={case['prime']} state_space={case['state_space']} "
            f"fixed_points={case['accepted_fixed_points']} "
            f"mean_gap={case['gap_statistics']['mean']:.3f} "
            f"seconds={case['complete_enumeration']['seconds']:.3f}"
        )
    print(f"artifact={output}")
    print(f"artifact_digest={payload['artifact_digest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
