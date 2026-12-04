from __future__ import annotations

from pathlib import Path
import sys


SRC = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC))

from poseidon_reference import PoseidonParameters  # noqa: E402
from torus_zero_closure import (  # noqa: E402
    lifted_factor_polynomial,
    lifted_poseidon_compression,
    torus_newton_solve,
)
from zero_closure import ZeroClosureObject  # noqa: E402


def process() -> ZeroClosureObject:
    return ZeroClosureObject(
        PoseidonParameters(17, 3, 4, 2, 0),
        quotient=((2, 1),),
    )


def test_torus_lift_is_exact_on_field_lattice() -> None:
    target = process()
    for root in ((0, 0), (3, 15), (8, 2), (16, 16)):
        lifted = lifted_poseidon_compression(
            target,
            lifted_factor_polynomial(target, (float(root[0]), float(root[1]))),
        )
        exact_root, _, _ = target.materialized_hash_root(root)
        assert int(round(lifted[0].value)) % 17 == exact_root[0]
        assert int(round(lifted[1].value)) % 17 == exact_root[1]


def test_torus_solver_accepts_only_exact_collapsed_witness() -> None:
    result = torus_newton_solve(process(), (3.0, 15.0), max_iterations=4)
    assert result.status == "TORUS_FIXED_POINT_ACCEPTED"
    assert result.snapped_root == (3, 15)
    assert result.witness is not None
    assert result.restoration_verified
