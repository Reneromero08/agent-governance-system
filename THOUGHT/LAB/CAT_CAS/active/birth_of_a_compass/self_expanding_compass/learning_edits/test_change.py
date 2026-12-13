"""Negative checks of locality, learning, abstention and tape restoration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn how to change a measurement from failed attempts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-variable phase decks and learned edit proposals
"""
import unittest
import numpy as np

from anchor import ROOT, digest
from assessment import score
from compete import direct
from edits import LENGTH, buckets, quality, statistics
from enroll import restart
from install import Installation, catalogue
from measure_edit import acquire, compile_probe, decks, masks, tables
from learning_edits.propose import simplify, select


def sample(rd, n, seed):
    rng = np.random.default_rng(seed)
    law = catalogue(rd, n, rng)
    start = 2*rng.integers(0, 2, (3, 256), dtype=np.int32)-1
    moves = np.stack([rng.choice(768, 16, replace=False) for _ in range(16)])
    return Installation(law, moves, rng.integers(0, 3, size=16) == 0, start, seed, 1)


class ProcedureChecks(unittest.TestCase):
    def test_all_768_edits_against_full_recomputation(self):
        for rd, n in enumerate((140, 200, 650), 1):
            w = sample(rd, n, 11200+rd)
            raw = w.start @ w.law.T
            signed = np.vstack((w.law, -w.law, np.zeros((1, 256), dtype=np.int32)))
            features, _ = statistics(buckets(raw), signed, w.start, np.arange(768))
            prior = score(raw)
            self.assertEqual(prior, quality(raw))
            for ix, predicted in enumerate(features @ direct()):
                a, b = divmod(ix, 256)
                new = w.start.copy()
                new[a, b] *= -1
                self.assertEqual(int(predicted), score(new @ w.law.T)[1]-prior[1])

    def test_silence_when_everything_is_known(self):
        zero = np.zeros(LENGTH, np.int32)
        w = sample(1, 1, 8201)
        current, evidence = select([w], [], zero)
        self.assertIsNone(evidence["diagnosis"])
        self.assertFalse(current.any())
        self.assertFalse(evidence["proposals"])

    def test_ambiguous_and_malformed_probes(self):
        w = sample(3, 32, 8190)
        with self.assertRaisesRegex(ValueError, "Collision"):
            compile_probe(w.law, [0, 0, 0])
        with self.assertRaisesRegex(ValueError, "Malformed"):
            tables([0, 1, 2**256])
        with self.assertRaisesRegex(ValueError, "Deck size"):
            acquire(w.start[0], np.array([0, 1]), 200)

    def test_marginals_and_fresh_phases(self):
        w = sample(3, 12, 8177)
        targets = masks(w.seed, "example", len(w.law))
        for key, deck in zip(targets, decks(w, targets), strict=True):
            freq = np.bincount(deck, minlength=512).reshape(16, 16, 2)
            self.assertTrue((freq.sum(axis=0) == 64).all())
            self.assertTrue((freq.sum(axis=1) == 64).all())
            self.assertTrue((freq.sum(axis=2) == 8).all())
            for table in w.start:
                expected = 2*int(np.sign(key))*(w.law[abs(key)-1] @ table)
                self.assertEqual(acquire(table, deck, 900)[0], expected)

    def test_corruption(self):
        raw = (ROOT/"edit3.holo").read_bytes()
        with self.assertRaisesRegex(ValueError, "Reader substituted"):
            restart(raw+b" ", digest(raw))

    def test_rule_learning_reverses_with_feedback(self):
        x = np.zeros(LENGTH, np.int32)
        x[73] = 1
        for sign in (1, -1):
            path, info = simplify([(x, sign)], np.zeros_like(x))
            self.assertEqual(int(path[-1][73]), sign)
            self.assertEqual(info["after"], 0)


if __name__ == "__main__":
    unittest.main()
