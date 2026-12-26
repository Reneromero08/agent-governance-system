import random
from unittest.mock import patch

import numpy as np
import pytest
import torch

from _lib.numerics import geometry
from _tools import geometry_replay as replay


def test_all_originals_and_random_streams():
    before = random.getstate()
    state = torch.random.get_rng_state()
    assert replay.verify() == (5, 8)
    assert before == random.getstate()
    assert state.equal(torch.random.get_rng_state())


def test_reject_pin_and_numeric_drift_before_acceptance():
    with patch.dict(replay.PINS, {next(iter(replay.PINS)): "0" * 64}):
        with pytest.raises(ValueError, match="Changed input"):
            replay.verify()
    with pytest.raises(ValueError, match="parity"):
        replay._same(np.array([0.0]), np.array([-0.0]))


def test_sample_covariance_floor_and_order():
    matrix = np.array([[-2., 0.], [0., 0.], [2., 0.]])
    assert geometry.get_eigenspectrum(matrix).tolist() == [4.0, 1e-10]


def test_generator_defaults_equal_isolated_draws():
    state = random.getstate()
    try:
        with torch.random.fork_rng(devices=[]):
            random.seed(11)
            torch.random.default_generator.manual_seed(12)
            observed = geometry.gen_transforms(10)
            expected = geometry.gen_transforms(10, rng=random.Random(11),
                                                generator=torch.Generator().manual_seed(12))
            assert all(x.equal(y) for x, y in zip(observed, expected))
    finally:
        random.setstate(state)
