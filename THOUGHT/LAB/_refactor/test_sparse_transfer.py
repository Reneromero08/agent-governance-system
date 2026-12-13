"""Check the shared statistics and the independent sparse Compass benchmark."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sparse_transfer as trial
from _lib.clock_signatures import autocorrelation, signatures, triple_energy
from _lib.likelihood import classes, exact_pool, pool
from phase_code import alphabet, evidence, packet, posterior


class LikelihoodTests(unittest.TestCase):
    def test_large_and_negative_coefficients(self):
        n = np.int64(2**62)
        a = np.array([[n, -n], [n, -n], [2**140, 1]], dtype=object)
        ids, pooled = exact_pool(a)
        self.assertEqual(ids.tolist(), [0, 0, 1])
        self.assertEqual(pooled.tolist(), [[2**63, -2**63], [2**140, 1]])
        self.assertEqual(int(classes((i,) for i in range(65537))[-1]), 65536)

    def test_invalid_laws_and_group_maps(self):
        for a in ([], [[0, 2]], [[-1, 3]], [[5]], [1, 2]):
            with self.assertRaises(ValueError):
                exact_pool(a)
        with self.assertRaises(TypeError):
            exact_pool([[1, 0.2]])
        for ids in ([0], [0, -1], [1, 1], [0, 2], [0, 0.5]):
            with self.assertRaises(ValueError):
                pool([[2, 1], [4, 2]], ids)


class TransferTests(unittest.TestCase):
    def test_sign_reversal_roll_and_batch_independence(self):
        a = np.array([[-1, -1, -1, 0, 1, 0, 1, 0, 0, 0, 1],
                      [-1, -1, 0, -1, 1, 0, 0, 0, 1, 1, 0]])
        self.assertEqual(*autocorrelation(a).tolist())
        self.assertNotEqual(*triple_energy(a).tolist())
        for w in (a, a[:, ::-1], -a, -a[:, ::-1]):
            for i in range(11):
                np.testing.assert_array_equal(signatures(np.roll(w, i, axis=1)), signatures(a))
        np.testing.assert_array_equal(signatures(a[:1])[0], signatures(a)[0])
        with self.assertRaises(ValueError):
            signatures(2*a)
        with self.assertRaises(ValueError):
            signatures(a[:, :10])

    def test_all_signed_words_and_qgt(self):
        self.assertEqual(trial.census(), dict(words=177147, orbits=4270, pair_groups=4020,
                                             augmented_groups=4270, qgt_checked=495,
                                             published_groups=71))
        a, ids, tied = trial.sparse()
        self.assertEqual(len(tied), 20)
        self.assertFalse(trial.same_partition(ids["pair"], ids["triple"]))
        self.assertTrue(trial.same_partition(ids["triple"], trial.canonical(a)))

    def test_frozen_reader_on_published_alphabet(self):
        trial.verify()
        a, ids = alphabet()
        panel = 8613001
        bias = a[80]
        logs, u, _ = trial.observation(panel, bias, a, (32, 256))
        prior, _ = trial.lower(*trial.private(panel), seed=panel+1)
        model = trial.Instrument(prior)
        raw = trial.draw(panel, model.action, bias, 256)
        frame, old = evidence(model, raw, [32, 256])
        np.testing.assert_array_equal(frame, u)
        for n in (32, 256):
            np.testing.assert_allclose(logs[n], old[n], atol=1e-9, rtol=0)
            code = trial.packet(logs[n], ids)
            self.assertEqual(code, packet(old[n]))
            np.testing.assert_array_equal(trial.predict(a, u, logs[n], ids == code),
                                          posterior(old[n], frame, code))
