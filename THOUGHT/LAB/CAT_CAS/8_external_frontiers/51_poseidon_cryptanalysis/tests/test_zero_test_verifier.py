from __future__ import annotations

from pathlib import Path
import sys


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from poseidon_reference import KOALABEAR_P, PoseidonParameters  # noqa: E402
from zero_closure import ZeroClosureObject  # noqa: E402
from zero_test_verifier import (  # noqa: E402
    IndependentZeroTestVerifier,
    PublicZeroTestFixedPointMap,
    ZeroTestParameters,
)


def official_parameters(partial_rounds: int) -> ZeroTestParameters:
    return ZeroTestParameters(
        prime=KOALABEAR_P,
        beta=3,
        max_degree=7,
        ell=8,
        full_rounds=6,
        partial_rounds=partial_rounds,
    )


def toy_verifier() -> IndependentZeroTestVerifier:
    return IndependentZeroTestVerifier(
        ZeroTestParameters(
            prime=17,
            beta=3,
            max_degree=1,
            ell=2,
            full_rounds=2,
            partial_rounds=0,
        )
    )


def toy_witness() -> tuple[int, ...]:
    process = ZeroClosureObject(
        PoseidonParameters(17, 3, 4, 2, 0),
        quotient=((2, 1),),
    )
    evaluation = process.evaluate((3, 15))
    assert evaluation.official_witness
    return evaluation.coefficient_vector


def test_independent_rp6_vector_matches_frozen_official_runtime() -> None:
    evaluation = IndependentZeroTestVerifier(official_parameters(6)).evaluate_fast(range(16))
    assert evaluation.hash_output == (
        1377421126, 1952047813, 789669138, 879083513,
        577566293, 1650756940, 1935679649, 1034281611,
        653106434, 1565472062, 1954549277, 358969159,
        1462377036, 1445307390, 440619893, 1954271645,
    )


def test_independent_rp8_vector_matches_frozen_official_runtime() -> None:
    evaluation = IndependentZeroTestVerifier(official_parameters(8)).evaluate_fast(range(16))
    assert evaluation.hash_output == (
        215111973, 143224140, 2054179868, 719497755,
        1069770500, 607567985, 2117344797, 3961705,
        302125361, 1534654880, 104502070, 1691733937,
        7090664, 207166221, 1190195936, 258334384,
    )


def test_factor_fiber_witness_passes_independent_verifier() -> None:
    verifier = toy_verifier()
    evaluation = verifier.evaluate_with_evidence(toy_witness())
    assert evaluation.accepted
    assert evaluation.polynomial_residual == (0, 0)
    assert evaluation.trace_semantic_valid
    assert evaluation.restoration_verified


def test_public_map_fixed_points_are_exact_witnesses() -> None:
    verifier = toy_verifier()
    mapping = PublicZeroTestFixedPointMap(verifier)
    witness = toy_witness()
    assert mapping.is_fixed_point(witness)
    assert verifier.verify(witness)

    invalid = list(witness)
    invalid[0] = (invalid[0] + 1) % 17
    assert mapping.is_fixed_point(invalid) == verifier.verify(invalid)


def test_public_map_forward_reaches_next_exact_witness() -> None:
    verifier = toy_verifier()
    mapping = PublicZeroTestFixedPointMap(verifier)
    witness = toy_witness()
    predecessor = list(witness)
    index = 0
    while predecessor[index] == 0:
        predecessor[index] = 16
        index += 1
    predecessor[index] -= 1
    result = mapping.forward_to_fixed_point(predecessor, max_steps=4)
    assert result.status == "PUBLIC_MAP_FIXED_POINT_ACCEPTED"
    assert result.fixed_point == witness
    assert result.steps == 1
    assert result.restoration_verified
