"""Independent controls for shared observations and the Compass trust witnesses."""
from itertools import combinations_with_replacement
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path[:0] = [str(Path(__file__).resolve().parent), str(Path(__file__).resolve().parents[1])]
import observability_study as study
from _lib.clock_signatures import (autocorrelation, claim_loss, fourth_correlation,
                                   moment_gram, sparse_signatures)
from _lib.invariants import anonymous_scores, cyclic_correlation, walsh
from _lib.observability import conflict, least_cost, mixture_kernel


class ObservationTests(unittest.TestCase):
    def test_transforms(self):
        x = np.arange(16, dtype=np.int8).reshape(2, 8)
        matrix = [[(-1)**(i & j).bit_count() for i in range(8)] for j in range(8)]
        np.testing.assert_array_equal(walsh(x), x @ matrix)
        np.testing.assert_array_equal(walsh(walsh(x)), 8*x)
        for a in (x, np.pad(x, ((0, 0), (0, 3)))):
            spectrum = np.abs(np.fft.fft(a))**2
            expected = np.fft.ifft(spectrum).real[:, :a.shape[1]//2+1]
            np.testing.assert_allclose(cyclic_correlation(a), expected, atol=1e-10)
        with self.assertRaises(ValueError):
            walsh(x[:, :7])
        with self.assertRaises(TypeError):
            walsh(x*1.0)
        for transform in (walsh, cyclic_correlation):
            with self.assertRaises(OverflowError):
                transform(np.array([[0, 2**63]], dtype=np.uint64))

    def test_partition_overlap(self):
        letters = [[1, 1, 2, 2], [9, 9, 4, 4], [8, 7, 8, 7]]
        np.testing.assert_allclose(anonymous_scores(letters), [2, 1, 1])

    def test_feature_search_and_witness(self):
        x = [(0, 0, 0), (1, 0, 1), (2, 1, 0), (3, 1, 1)]
        self.assertEqual(least_cost(x, range(4), [3, 1, 1]), (2, (1, 2)))
        self.assertEqual(least_cost(x, range(4), [2, 1, 1]), (2, (0,)))
        self.assertEqual(least_cost(x, [0]*4, [2, 1, 1]), (0, ()))
        self.assertIsNone(least_cost([(0,), (0,)], [0, 1], [1]))
        self.assertEqual(conflict([0, 1, 0], [1, 1, 2]), (0, 2))
        with self.assertRaises(ValueError):
            conflict([1, 1], [0, 1, 2])
        with self.assertRaises(ValueError):
            least_cost(x, range(4), [1, 2, -1])

    def test_exact_rank_even_with_a_bad_prime(self):
        self.assertEqual(mixture_kernel([[0, 1_000_003]]).shape, (0, 2))
        a = np.array([[2**100, 0, 2**99]], dtype=object)
        b = mixture_kernel(a)
        self.assertEqual(b.shape, (1, 3))
        self.assertFalse((a @ b.T).any())
        self.assertFalse(b.sum(1).any())
        with self.assertRaises(TypeError):
            mixture_kernel([[0.1, 0.5]])


class TrustTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.words, ids, _ = study.trial.sparse()
        cls.labels = ids["triple"]
        cls.reps = cls.words[np.unique(cls.labels, return_index=True)[1]]

    def test_all_pairs_and_claims(self):
        x = self.reps
        self.assertEqual(len(np.unique(sparse_signatures(x), axis=0)), 230)
        np.testing.assert_array_equal(autocorrelation(x[[23]]), autocorrelation(x[[45]]))
        np.testing.assert_array_equal(fourth_correlation(x[[23, 45]]), [-1, 0])
        loss = claim_loss(x)
        self.assertEqual(loss[23, 45], 1)
        np.testing.assert_array_equal(loss > 0, ~np.eye(230, dtype=bool))
        for y in (x, -x[:, ::-1]):
            np.testing.assert_array_equal(sparse_signatures(np.roll(y, 3, axis=1)),
                                          sparse_signatures(x))
        with self.assertRaises(ValueError):
            claim_loss(x[[1, 1]])
        with self.assertRaises(ValueError):
            sparse_signatures(study.trial.alphabet()[0])

    def test_orbit_average_including_short_orbits(self):
        x, ids = self.words, self.labels
        for order in (0, 1, 2, 4, 6, 8):
            # Sum distinct words in each class instead of applying the 44 group actions.
            actual = moment_gram(self.reps, order)
            for j in (0, 23, 45, 58):
                words = x[ids == j]
                expected = ((1+self.reps @ words.T)**order).sum(1)*(44//len(words))
                np.testing.assert_array_equal(actual[:, j], expected)
        with self.assertRaises(ValueError):
            moment_gram(self.reps, -1)

    def test_direct_moments_of_saved_counterexamples(self):
        # Bypass the Gram construction. Uniform in each class. The first factor
        # can be shifted to site 0 and the remaining factors sorted. Include repeats.
        receipt = json.loads(study.RECEIPT.read_text())
        for key, x, ids, last in (("dense", *study.trial.alphabet(), 4),
                                  ("sparse", self.words, self.labels, 6)):
            ex = receipt[key]["last_ambiguity"]
            counts = np.array([ex["signed_counts"].get(str(i), 0) for i in range(ids.max()+1)])
            self.assertEqual(counts[counts > 0].sum(), ex["denominator"])
            self.assertEqual(counts.sum(), 0)
            weights = (counts*(44//np.bincount(ids)))[ids]
            words, weights = x[weights != 0], weights[weights != 0]
            def separable(h):
                for cols in combinations_with_replacement(range(11), h-1):
                    if weights @ words[:, (0, *cols)].prod(1):
                        return True
                return False
            for h in range(2, last+1, 2):
                self.assertFalse(separable(h))
            self.assertTrue(separable(last+2))
        self.assertEqual((ex["packet"], ex["accuracy"]), (58, ["1/6", "0"]))
        self.assertEqual(6*counts[58], ex["denominator"])


if __name__ == "__main__":
    unittest.main()
