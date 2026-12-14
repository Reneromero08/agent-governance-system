"""Small exact controls for the shared estimators. No experiment entry points."""
from fractions import Fraction
from itertools import product
import math
import random
import statistics

import numpy as np
import pytest

from _lib.modular_rank import gf2_rank_bits, gf2_rank_indices, rank_mod
from _lib.spectral import participation_ratio
from _lib.stats import bootstrap_ci


def test_binary_rank_against_every_three_by_three_span():
    # Count all linear combinations independently of any pivoting strategy.
    for rows in product(range(8), repeat=3):
        span = {0}
        for mask in rows:
            span |= {x ^ mask for x in span}
        expected = len(span).bit_length() - 1
        dense = [[(x >> j) & 1 for j in range(3)] for x in rows]
        sparse = ([j for j, bit in enumerate(row) if bit] for row in dense)
        assert gf2_rank_bits(iter(rows)) == gf2_rank_indices(3, sparse) == rank_mod(dense, 2) == expected


def test_dense_and_sparse_parity_at_word_boundaries():
    rows = [[0, 7, 8], [7, 8, 129], [0, 129], [4, 4], []]
    packed = [1 | (1 << 7) | (1 << 8), (1 << 7) | (1 << 8) | (1 << 129), 1 | (1 << 129), 0, 0]
    assert gf2_rank_bits(packed) == gf2_rank_indices(130, rows) == 2
    dense = np.zeros((5, 130), dtype=np.int64)
    for row, positions in zip(dense, rows):
        for column in positions:
            row[column] -= 3
    saved = dense.copy()
    assert rank_mod(dense, 2) == rank_mod(dense[:, ::-1], 2) == 2
    assert rank_mod((dense & 1).astype(bool), 2) == 2
    np.testing.assert_array_equal(dense, saved)
    assert rank_mod([[2**400 + 1, 0], [0, -2]], 2) == 1
    assert rank_mod([[1, 1, 0], [1, 0, 1], [0, 1, 1]], 3) == 3
    assert rank_mod([[1, 1, 0], [1, 0, 1], [0, 1, 1]], 2) == 2
    for shape in ((0, 2), (4, 0), (0, 0)):
        assert rank_mod(np.empty(shape, dtype=np.uint64), 2) == 0


def test_binary_rank_rejects_ambiguous_inputs():
    assert gf2_rank_bits([]) == gf2_rank_indices(0, [[]]) == 0
    with pytest.raises(ValueError):
        gf2_rank_bits([-1])
    with pytest.raises(TypeError):
        gf2_rank_bits([3.0])
    for width, rows in ((-1, []), (3, [[-1]]), (3, [[3]])):
        with pytest.raises(ValueError):
            gf2_rank_indices(width, rows)
    with pytest.raises(TypeError):
        rank_mod([[1.5]], 2)
    with pytest.raises(ValueError):
        rank_mod([[1], [1, 2]], 2)


def test_participation_ratio_uses_a_strict_floor_in_original_units():
    spectrum = [8, 4, 2, 1]
    assert participation_ratio(spectrum) == pytest.approx(float(Fraction(225, 85)))
    assert participation_ratio(spectrum, atol=2) == participation_ratio(spectrum, rtol=0.25) == 1.8
    assert participation_ratio(spectrum, atol=4, rtol=0.25) == 1
    assert math.isnan(participation_ratio([1e-10, 0, None], atol=1e-10))
    assert math.isnan(participation_ratio(spectrum, rtol=1))
    for floor in (-1, True, math.nan, math.inf):
        with pytest.raises(ValueError):
            participation_ratio(spectrum, atol=floor)
        with pytest.raises(ValueError):
            participation_ratio(spectrum, rtol=floor)


def test_concentration_is_scale_invariant_including_extreme_units():
    for scale in (1e-300, 1.0, 1e300):
        assert participation_ratio([scale, scale * 2]) == pytest.approx(1.8)
        assert participation_ratio([scale, scale * 2], rtol=0.5) == 1.0
    assert participation_ratio([1e308, 1e308]) == 2


def test_bootstrap_uses_the_same_draws_for_different_estimators():
    values = [1, 2, 4, 8, 100]
    before = random.getstate()
    rng = random.Random(57)
    samples = rng.choices(values, k=71 * len(values))
    draws = np.asarray(samples).reshape(71, len(values))
    for fn, estimates in ((None, draws.mean(axis=1)), (statistics.median, np.median(draws, axis=1))):
        actual = bootstrap_ci(values, n_boot=71, alpha=0.1, seed=57, statistic=fn)
        np.testing.assert_allclose(actual, np.quantile(estimates, [0.05, 0.95]), rtol=1e-14)
    assert random.getstate() == before


def test_custom_bootstrap_edge_cases():
    assert bootstrap_ci([3, None, math.nan], statistic=lambda xs: xs[0] ** 2) == (9, 9)
    assert all(math.isnan(x) for x in bootstrap_ci([], statistic=max))
    with pytest.raises(TypeError):
        bootstrap_ci([1, 2], statistic="median")
    for value in (math.inf, math.nan, "missing", True):
        with pytest.raises(ValueError):
            bootstrap_ci([1, 2], statistic=lambda xs: value)
