"""Exercise all local predicates and challenge the independent verifier.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 bound the binary communication needed to correct one bad observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one faulty peer and unknown common drift on finite trays
OFF-FRAME: calibration audit of systematic errors in composition
"""
from hashlib import sha256
from random import Random
import unittest

from inspection import answer, prefixes, transcript
from predicate import report
from purchases import peers
from synthesis import construct, decide


class DepthTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tree = construct()[0]

    def test_all_predicates(self):
        rng = Random(2381002)
        digest = sha256()
        t = 13
        for orientation in (0, 1):
            row = (1, t+32*orientation, t+32*orientation+1)
            for gap in range(64):
                for code in range(1, 127):
                    law = tuple(rng.sample(range(64), 64))
                    pair = (rng.randrange(64), rng.randrange(64))
                    actual, cost, _ = peers.operate(
                        row, law, pair, gap+t,
                        lambda ask: report(code, orientation, ask), digest)
                    self.assertEqual(actual, answer(t, code, gap+t))
                    self.assertGreaterEqual(cost["ordinary_pulses"], 2)
                    self.assertGreaterEqual(cost["operation_pulses"], 2)

    def test_wrong_leaf(self):
        def damage(node):
            if isinstance(node, int):
                return 1-node
            p, mask, no, yes = node
            return p, mask, damage(no), yes

        with self.assertRaisesRegex(ValueError, "Unsafe stop"):
            prefixes(damage(self.tree))

    def test_fourth_copy(self):
        node = 1
        for _ in range(4):
            node = 0, 2, node, 1
        with self.assertRaisesRegex(ValueError, "Bank exhausted"):
            decide(node, lambda *_: 0)

    def test_bad_message(self):
        with self.assertRaisesRegex(ValueError, "Nonbinary"):
            decide(self.tree, lambda *_: 2)

    def test_two_errors(self):
        faults = [(-15, 0), (-11, 0)]
        for sample in ([], faults[:1], faults[1:]):
            self.assertEqual(transcript(self.tree, -15, 0, sample)[0], 0)
        self.assertEqual(transcript(self.tree, -15, 0, faults)[0], 1)


if __name__ == "__main__":
    unittest.main()
