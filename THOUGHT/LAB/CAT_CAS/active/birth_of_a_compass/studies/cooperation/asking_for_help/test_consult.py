"""Falsifiers for paired pricing, hidden thresholds and the joint score solver.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_consult.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 decide when another observer can improve an inquiry
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite simulated observers with anonymous sign panels
"""
from itertools import product
from random import Random
import unittest

from audit import parts, tree
from certify import bindings, dependencies
from generate_worlds import panel, recorded, tail
from invent import binary_instruments, completions, distinguish, project, spectrum
from orders import gross
from panels import check_history, read
from policy import FEES, WIDTHS, cell, decide, decode, fee_mask, menu, quote, send, values
from score import deliver, partner
from worlds import old_control


class Consultation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = read("fit.json")

    def test_memory_boundary(self):
        for s in (3000, 3384-1, 3400, 3783, 4000, 4191):
            check_history(s)

    def test_all_sign_conventions(self):
        for a, b in product(range(256), repeat=2):
            self.assertEqual(parts(a, b), cell(a, b))

    def test_unrelated_party(self):
        for k in WIDTHS:
            offer = menu((15, 23, 47, 51, 85))
            self.assertEqual(quote(offer, self.fit["model"][str(k)], 16)[2], 0)

    def test_equivalent_partitions(self):
        for k in WIDTHS:
            for e in (0, 12, 16, 29, 32):
                order = decide((15, 240, 15, 240), k, e, self.fit["model"], {})
                self.assertEqual(order, [0]*7)

    def test_strict_fee(self):
        for i, fee in enumerate(FEES):
            self.assertEqual(fee_mask(fee, 256), (1 << i)-1)

    def test_inversion(self):
        self.assertEqual(decode(35, 0, 1), 3)
        self.assertEqual(decode(35, 32, 1), 2)
        with self.assertRaises(ValueError):
            decode(35, 1, 3)
        with self.assertRaises(ValueError):
            quote(menu([1, 7]), self.fit["model"]["1"], 33)

    def test_joint_price(self):
        for a, b, c, d in product(range(5), repeat=4):
            left, right = a+c, b+d
            hi, lo = max(a, b)+max(c, d), min(a, b)+min(c, d)
            spread = abs(a-b)+abs(c-d)
            plus = max(0, a-b)+max(0, c-d)
            minus = max(0, b-a)+max(0, d-c)
            for e in range(3):
                got = (4-e)*hi+e*lo
                self.assertEqual(got-4*max(left, right), 4*min(plus, minus)-e*spread)
                self.assertEqual(2*got, 4*(left+right)+(4-2*e)*spread)

    def test_adaptive_truth_tree(self):
        rng = Random(68)
        for s in range(8):
            first, middle = (rng.sample(range(256), 16) for _ in range(2))
            scores = tree(first, middle, (15, 51, 85))
            self.assertEqual(values(first, middle), scores)
            a, m = partner(s, 1, first, middle)
            for k, v in zip(WIDTHS, scores, strict=True):
                for rate, e in ((0, 0), (1, 7), (2, 12), (4, 32), (1, 28)):
                    self.assertEqual(deliver(18, e, rate, v, a, m[:k]), gross(v, 18, e, rate))

    def test_earlier_witness(self):
        self.assertEqual(old_control(), dict(solo=15, pair=16, blind=15))
        self.assertEqual(send(15, 51, [30]), 1)
        self.assertEqual(send(15, 51, [54]), 0)

    def test_histogram_solutions(self):
        for k in range(1, 8):
            actual = [int(x.bit_count() % 2 == 1) for x in range(1 << k)]
            twin = [1-x for x in actual]
            self.assertEqual(project(actual, k), project(twin, k))
            models = list(completions(project(actual, k)))
            self.assertEqual(models, [actual, twin])
            self.assertEqual(distinguish(models, k), [(1 << k)-1])

    def test_unequal_histograms(self):
        population = [2, 3, 0, 0]
        self.assertEqual(list(completions(project(population, 2))), [population])
        self.assertEqual(list(completions([{0: 0, 2: 0}, {0: 1, 1: 0}])), [])
        with self.assertRaises(ValueError):
            list(completions([{}]))
        self.assertFalse(distinguish([[1, 1], [1, 0]], 1))

    def test_binary_search(self):
        result = recorded()
        self.assertEqual(result["binary"], [105, 150])
        self.assertEqual(result["capacity"], [[28, 30, 30], [28, 30, 32]])
        with self.assertRaises(ValueError):
            binary_instruments([[1, 0], [0, 1]])

    def test_generator(self):
        for weak in range(16):
            test, signs = panel(4, weak)
            self.assertEqual(sum(signs), 8)
            for i in range(4):
                questions = tail(4, 1 << i, test, weak)
                self.assertTrue(all((q & weak).bit_count() % 2 == 0 for q in questions))
        with self.assertRaises(ValueError):
            panel(2, 3)

    def test_binding(self):
        bindings()
        with self.assertRaises(ValueError):
            dependencies("Advice", ["'Advice.totals' depends on axioms: [sorryAx]"])


if __name__ == "__main__":
    unittest.main()
