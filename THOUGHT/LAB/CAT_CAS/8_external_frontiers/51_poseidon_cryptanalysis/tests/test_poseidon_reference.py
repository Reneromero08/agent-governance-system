from __future__ import annotations

from pathlib import Path
import sys

import pytest


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from poseidon_reference import (  # noqa: E402
    KOALABEAR_P,
    GrainLFSR,
    PoseidonParameters,
    PoseidonReference,
    apply_mds,
    cauchy_mds,
)


def test_grain_lfsr_is_deterministic() -> None:
    params = PoseidonParameters(KOALABEAR_P, 3, 16, 8, 20)
    first = GrainLFSR(params)
    second = GrainLFSR(params)
    assert [first.field_element() for _ in range(24)] == [second.field_element() for _ in range(24)]


def test_cauchy_mds_shape_and_action() -> None:
    matrix = cauchy_mds(4, 17)
    assert len(matrix) == 4
    assert all(len(row) == 4 for row in matrix)
    assert apply_mds([1, 2, 3, 4], matrix, 17) != [1, 2, 3, 4]


def test_frozen_koalabear_permutation_vector_matches_official_reference() -> None:
    engine = PoseidonReference(PoseidonParameters(KOALABEAR_P, 3, 16, 8, 20))
    assert engine.permutation([0] * 16)[0] == 1393439926


def test_zero_test_compression_vector_matches_frozen_official_runtime() -> None:
    engine = PoseidonReference(PoseidonParameters(KOALABEAR_P, 3, 16, 6, 6))
    assert engine.compression_mode_hash(range(16)) == [
        1377421126, 1952047813, 789669138, 879083513,
        577566293, 1650756940, 1935679649, 1034281611,
        653106434, 1565472062, 1954549277, 358969159,
        1462377036, 1445307390, 440619893, 1954271645,
    ]


def test_compression_mode_is_permutation_plus_feedforward() -> None:
    engine = PoseidonReference(PoseidonParameters(17, 3, 4, 2, 1))
    state = [1, 2, 3, 4]
    permuted = engine.permutation(state)
    expected = [(permuted[index] + state[index]) % 17 for index in range(4)]
    assert engine.compression_mode_hash(state) == expected


def test_invalid_parameters_fail_closed() -> None:
    with pytest.raises(ValueError, match="even"):
        PoseidonParameters(17, 3, 4, 3, 0).validate()
    with pytest.raises(ValueError, match="cubic"):
        PoseidonParameters(17, 5, 4, 2, 0).validate()


def test_noncanonical_input_is_rejected() -> None:
    engine = PoseidonReference(PoseidonParameters(17, 3, 4, 2, 0))
    with pytest.raises(ValueError, match="canonical"):
        engine.permutation([0, 1, 2, 17])
