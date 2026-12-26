"""Run only hash-pinned Haar leaf functions, never a wave suite."""
import ast
import math
from pathlib import Path

import numpy as np
import pytest

from _lib.experiments import inputs
from _lib.numerics import haar
from _tools.adapter_links import EXAMPLES, HAAR

ROOT = Path(__file__).resolve().parents[2]
PINS = {path: digest for path, (digest, routes) in EXAMPLES.items()
        if any(target == HAAR for target, _ in routes.values())}
PINS.update({
    "QCAT_HOLO/wave5/qcat_v5_hyperbolic_holo_stack_suite.py":
        "56dd1461f83f01829baa9afa6336002efe9f12827827a4bc15f6de48d951f577",
    "QCAT_HOLO/wave7_gr/qcat_v7_holographic_gr_suite.py":
        "61bd88d8bb9ce2fab0ee800ad3503ea43718760a4ea6f125755518ba30618e41",
    "QCAT_HOLO/wave8_meaning_waves/qcat_v8_meaning_waves_suite.py":
        "65593ef316d57a4c05f09fa242822509388e9ea039680d94b7d9c5a3d89f1d20",
})


@pytest.mark.parametrize("seed", [0, 1977, 20261226])
def test_pinned_draws_and_rng_position(seed):
    count = 0
    for path, data in inputs(ROOT, PINS).items():
        for fn in ast.parse(data).body:
            if not isinstance(fn, ast.FunctionDef) or fn.name not in ("haar_isometry", "haar_unitary"):
                continue
            assert not fn.decorator_list
            namespace = dict(np=np, math=math)
            exec(compile(ast.Module(body=[fn], type_ignores=[]), path, "exec"), namespace)
            left, right = (np.random.default_rng(seed) for _ in range(2))
            target = getattr(haar, fn.name)
            if "/wave4/" in path:
                target = haar.wave4_isometry
            if "/wave9_" in path:
                target = haar.wave9_unitary
            for n in (1, 2, 5):
                def draw(method, rng):
                    if fn.name == "haar_unitary":
                        return method(n, rng)
                    if "/wave4/" in path:
                        return method(rng, n + 2, n)
                    return method(n + 2, n, rng)
                old = draw(namespace[fn.name], left)
                new = draw(target, right)
                assert old.shape == new.shape and old.dtype == new.dtype
                assert old.tobytes() == new.tobytes(), path
                assert left.random() == right.random()
                np.testing.assert_allclose(new.conj().T @ new, np.eye(n), atol=1e-14, rtol=0)
            count += 1
    assert count == 9


def test_small_diagonal_and_invalid_draws():
    with np.errstate(all="raise"):
        got = haar._phases(np.array([0j, 1e-15j, 2e-15j, -1j]))
    np.testing.assert_array_equal(got, [1, 1, 1j, -1j])
    rng = np.random.default_rng(123)
    for args in [(2, 3), (0, 0), (True, 1), (3.5, 2), (2, -1)]:
        with pytest.raises(ValueError):
            haar.haar_isometry(*args, rng)
    with pytest.raises(ValueError):
        haar.haar_unitary(2, None)
    assert rng.random() == np.random.default_rng(123).random()
