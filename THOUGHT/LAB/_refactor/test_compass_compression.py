"""Regression tests against the unmodified Compass and Lost Origin readers."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compass_compression as replay
import cube
import lap_law
from _lib.modular_rank import rank_mod


class RankTests(unittest.TestCase):
    def test_frozen_rank_agreement(self):
        rng = np.random.default_rng(20261212)
        for p in (2, 101, 1_000_003):
            for shape in ((0, 4), (3, 0), (5, 2), (5, 8), (6, 6)):
                a = rng.integers(-100, 100, shape)
                if a.size:
                    a[-1] = a[0]
                saved = a.copy()
                self.assertEqual(rank_mod(a, p), cube.rank_mod(a, p))
                self.assertEqual(rank_mod(a, p), lap_law.rank(a, p))
                np.testing.assert_array_equal(a, saved)

    def test_mod_before_cast_and_prime_specific_rank(self):
        a = np.array([[2**160, -3], [0, 101]], dtype=object)
        self.assertEqual(rank_mod(a), lap_law.rank(a))
        self.assertEqual(rank_mod(a), 2)
        self.assertEqual(rank_mod(a, 101), 1)
        for p in (1, 9, 2**61-1):
            with self.assertRaises(ValueError):
                rank_mod(a, p)
        with self.assertRaises(TypeError):
            rank_mod([[0.1]])

    def test_exact_pool_compares_ratios(self):
        a = np.array([[5, -2], [15, -6], [15, -2], [7, 0], [8, 0]], dtype=object)
        ids = replay.proportional(a)
        np.testing.assert_array_equal(ids, [0, 0, 1, 2, 2])
        np.testing.assert_array_equal(replay.pool(a, ids), [[20, -8], [15, -2], [15, 0]])

    def test_full_calibration_and_noisy_observation(self):
        replay.verify()
        result = replay.diagnostics()
        self.assertEqual(result["507"]["min_fisher"], 1.0)
        self.assertGreater(result["34"]["min_fisher"], .996)
        self.assertLess(result["34"]["max_fisher"], 1.0)
        self.assertEqual(result["126"]["rank"], 1)
