from __future__ import annotations

from pathlib import Path
import sys

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from poseidon_reference import PoseidonParameters  # noqa: E402
from zero_closure import (  # noqa: E402
    ZeroClosureObject,
    exhaustive_fixed_points,
    fixed_point_iterate,
    fp2_eval,
    multiply_root_factor,
    newton_solve,
)


def small_process() -> ZeroClosureObject:
    return ZeroClosureObject(
        PoseidonParameters(prime=17, alpha=3, width=4, full_rounds=2, partial_rounds=0),
        quotient=((2, 1),),
    )


def test_root_factor_polynomial_vanishes_at_declared_root() -> None:
    coefficients = multiply_root_factor(((2, 1),), (3, 15), 17, 3)
    assert fp2_eval(coefficients, (3, 15), 17, 3) == (0, 0)


def test_known_fixed_point_is_exact_witness_and_restores_trace() -> None:
    evaluation = small_process().evaluate((3, 15))
    assert evaluation.fixed_point
    assert evaluation.official_witness
    assert evaluation.hash_root == (3, 15)
    assert evaluation.trace_semantic_valid
    assert evaluation.restoration_verified
    assert len(evaluation.coefficient_vector) == 4


def test_exhaustive_ground_truth_has_one_fixed_point() -> None:
    roots, evaluations = exhaustive_fixed_points(small_process())
    assert roots == ((3, 15),)
    assert evaluations == 17 * 17


def test_finite_field_newton_reaches_fixed_point_from_nonanswer_start() -> None:
    result = newton_solve(small_process(), (8, 2), max_iterations=16)
    assert result.status == "FIXED_POINT_ACCEPTED"
    assert result.root == (3, 15)
    assert result.evaluations == 2
    assert result.start != result.root
    assert result.restoration_verified
    assert result.witness is not None


def test_direct_iteration_has_only_a_narrow_basin() -> None:
    result = fixed_point_iterate(small_process(), (16, 0), max_iterations=16)
    assert result.status == "FIXED_POINT_ACCEPTED"
    assert result.root == (3, 15)
    assert result.evaluations == 2


def test_jacobian_path_fails_closed_when_singular() -> None:
    result = newton_solve(small_process(), (0, 0), max_iterations=16)
    assert result.status in {"SINGULAR_JACOBIAN", "FIXED_POINT_ACCEPTED", "CYCLE"}
    if result.status != "FIXED_POINT_ACCEPTED":
        assert result.witness is None


def test_process_rejects_wrong_width_and_residue() -> None:
    with pytest.raises(ValueError, match="does not match"):
        ZeroClosureObject(PoseidonParameters(17, 3, 6, 2, 0), quotient=((1, 0),))
    with pytest.raises(ValueError, match="non-residue"):
        ZeroClosureObject(PoseidonParameters(23, 3, 4, 2, 0), quotient=((1, 0),), beta=3)
