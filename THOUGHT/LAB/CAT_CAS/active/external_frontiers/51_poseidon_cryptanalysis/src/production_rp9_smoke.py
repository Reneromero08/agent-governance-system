#!/usr/bin/env python3
"""Exact production-parameter RP9 smoke and forward-cost baseline."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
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


RUN_ID = "exp51_production_rp9_smoke_v1"
PUBLIC_SEED = "exp51-production-rp9-smoke-v1-20260718"
SPECIFICATION_DIGEST = "d0c77aea734d90ae5583e82a27162a0b55cb0a6a2e414133db2bd06021abf648"
PRIME = 2130706433
BETA = 3
MAX_DEGREE = 7
ELL = 8
FULL_ROUNDS = 6
PARTIAL_ROUNDS = 9
SAMPLE_COUNT = 256
LOW_BIT_LEVELS = tuple(range(1, 9))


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


def deterministic_vector(index: int, length: int) -> tuple[int, ...]:
    values: list[int] = []
    for position in range(length):
        raw = hashlib.sha256(
            f"{PUBLIC_SEED}|vector|{index}|position|{position}".encode("utf-8")
        ).digest()
        values.append(int.from_bytes(raw, "big") % PRIME)
    if values[-2:] == [0, 0]:
        values[-2] = 1
    return tuple(values)


def low_zero_bits(value: int) -> int:
    if value == 0:
        return PRIME.bit_length()
    return (value & -value).bit_length() - 1


def main() -> int:
    output = artifact_output_path(RUN_ID)
    parameters = ZeroTestParameters(
        prime=PRIME,
        beta=BETA,
        max_degree=MAX_DEGREE,
        ell=ELL,
        full_rounds=FULL_ROUNDS,
        partial_rounds=PARTIAL_ROUNDS,
    )
    verifier = IndependentZeroTestVerifier(parameters)
    mapping = PublicZeroTestFixedPointMap(verifier)
    vectors = [deterministic_vector(index, parameters.coefficient_length) for index in range(SAMPLE_COUNT)]

    evaluations = []
    started = time.perf_counter()
    for vector in vectors:
        evaluations.append(verifier.evaluate_fast(vector))
    elapsed = time.perf_counter() - started
    rate = SAMPLE_COUNT / elapsed

    evidence = verifier.evaluate_with_evidence(vectors[0])
    low_bit_counts = Counter()
    exact_count = 0
    minimum_residual_integer = None
    residual_bit_profiles: list[dict[str, int]] = []
    for evaluation in evaluations:
        c0, c1 = evaluation.polynomial_residual
        profile = {
            "component0_low_zero_bits": low_zero_bits(c0),
            "component1_low_zero_bits": low_zero_bits(c1),
        }
        residual_bit_profiles.append(profile)
        for level in LOW_BIT_LEVELS:
            mask = (1 << level) - 1
            if (c0 & mask) == 0 and (c1 & mask) == 0:
                low_bit_counts[level] += 1
        if evaluation.accepted:
            exact_count += 1
        combined = c0 + PRIME * c1
        if minimum_residual_integer is None or combined < minimum_residual_integer:
            minimum_residual_integer = combined

    expected_random_evaluations = PRIME**2 / MAX_DEGREE
    projected_seconds = expected_random_evaluations / rate
    description = mapping.compact_description()
    state_space_log2 = parameters.coefficient_length * math.log2(PRIME)
    payload: dict[str, Any] = {
        "schema_version": "exp51.production_rp9_smoke.v1",
        "run_id": RUN_ID,
        "public_seed": PUBLIC_SEED,
        "specification_digest": SPECIFICATION_DIGEST,
        "repository": {
            "branch": git_value("branch", "--show-current"),
            "commit": git_value("rev-parse", "HEAD"),
            "working_tree_clean_before_artifact": git_value("status", "--porcelain") == "",
        },
        "parameters": description,
        "target": {
            "current_public_record": "RF=6, RP=8",
            "money_bearing_goal": "RF=6, RP>=9 exact witness",
            "first_phase_deadline": "2026-08-01",
        },
        "sample": {
            "count": SAMPLE_COUNT,
            "vector_digest": digest_json([list(vector) for vector in vectors]),
            "exact_witnesses": exact_count,
            "low_bit_accept_counts": {str(level): low_bit_counts[level] for level in LOW_BIT_LEVELS},
            "minimum_combined_residual_integer": minimum_residual_integer,
            "median_component0_low_zero_bits": statistics.median(
                profile["component0_low_zero_bits"] for profile in residual_bit_profiles
            ),
            "median_component1_low_zero_bits": statistics.median(
                profile["component1_low_zero_bits"] for profile in residual_bit_profiles
            ),
        },
        "exact_engine": {
            "evaluations": SAMPLE_COUNT,
            "seconds": elapsed,
            "evaluations_per_second": rate,
            "first_vector_hash_output": list(evaluations[0].hash_output),
            "first_vector_residual": list(evaluations[0].polynomial_residual),
            "first_vector_trace_digest": evidence.trace_digest,
            "first_vector_trace_semantic_valid": evidence.trace_semantic_valid,
            "first_vector_restoration_verified": evidence.restoration_verified,
        },
        "forward_random_baseline": {
            "best_attack_success_probability_upper_bound": MAX_DEGREE / (PRIME**2),
            "expected_evaluations": expected_random_evaluations,
            "projected_seconds_at_measured_python_rate": projected_seconds,
            "projected_years_at_measured_python_rate": projected_seconds / (365.25 * 24 * 3600),
        },
        "public_fixed_point_map": {
            "description_digest": mapping.description_digest(),
            "description_bytes": len(canonical_json(description)),
            "coefficient_state_space_log2": state_space_log2,
            "fixed_point_law": "T(P)=P iff the exact RP9 Zero-test verifier accepts P",
        },
        "result_class": "PRODUCTION_RP9_EXACT_ENGINE_OPERATIONAL__FORWARD_RANDOM_ROUTE_INFEASIBLE",
        "claim_ceiling": "E2 exact production-parameter engine and public fixed-point target. No RP9 witness, cryptanalytic break, C5 advantage, or bounty acceptance.",
        "forbidden_inferences": [
            "RP9 solved",
            "low-bit residual is an exact witness",
            "Python timing is a hardware lower bound",
            "compact fixed-point map description is a speedup",
            "infinite compute established",
        ],
    }
    payload["artifact_digest"] = digest_json(payload)
    output.write_bytes(json.dumps(payload, indent=2, sort_keys=True).encode("utf-8") + b"\n")

    print(json.dumps({
        "evaluations_per_second": rate,
        "exact_witnesses": exact_count,
        "low_bit_accept_counts": payload["sample"]["low_bit_accept_counts"],
        "projected_random_years": payload["forward_random_baseline"]["projected_years_at_measured_python_rate"],
        "result_class": payload["result_class"],
    }, indent=2, sort_keys=True))
    print(f"artifact={output}")
    print(f"artifact_digest={payload['artifact_digest']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
