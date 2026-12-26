"""Regression checks on the two instruments, exact policies and the common message.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_link.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 select a missing relation and Q34 transfer a decision across hidden clocks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: noisy questions on the two unknown interleavings of each phase offset
"""
from fractions import Fraction
import unittest

import numpy as np

from link_source import UNIT, bits, graphs, read, rows
from boundary import price
from list_prices import EDGES, index
from phase_map import offset
from shape_certificate import describe
from two_queries import solve, stencil


class Checks(unittest.TestCase):
    def test_charts(self):
        g = graphs()
        # The independent enumerator orders by head then sign (-,+).
        order = [v for j in range(11) for v in (11+j, j)]
        np.testing.assert_array_equal(g[:, order], EDGES)
        self.assertEqual(len(set(map(tuple, g.T))), 22)
        self.assertTrue(np.all(g.sum(axis=1) == 4))
        self.assertTrue(np.all(g.reshape(11, 11, 22).sum(axis=0) == 2))
        self.assertTrue(np.all(g.reshape(11, 11, 22).sum(axis=1) == 2))
        self.assertEqual(read("boundary.json")["charts"], 32)

    def test_mixed_programs(self):
        programs, _, _, second, first = index()
        self.assertEqual((len(first), len(second), len(programs)), (23, 1848, 55902))
        self.assertEqual(len(set(programs)), len(programs))
        self.assertIn((0, 22, 22), programs)
        self.assertIn((0, 0, 22), programs)
        self.assertIn((88, 89, 6), programs)
        self.assertIn((12, 0, 33), programs)

    def test_blind(self):
        for s in range(9):
            self.assertEqual(11*Fraction(4, 22)*s*(8-s)-32, -2*(s-4)**2)
        for r in read("pair.json")["cases"]:
            self.assertEqual(r["exact"]["read_first"], r["exact"]["planned"])
            self.assertEqual(r["exact"]["link_first"], r["exact"]["planned"])
        for h in (0, 1, 3, 7, 11, 17, 23, 67, 1023, 2047):
            self.assertEqual(solve(h, 1, 2)[0]["best"], 0)

    def test_exact_cutoff(self):
        data = read("boundary.json")
        q = Fraction(data["cutoff"])
        self.assertEqual(len(data["pairs"]), 78)
        self.assertEqual(len(data["breaks"]), 14)
        self.assertEqual(data["cutoff_at"], [3, 8])
        self.assertEqual(price(7, q, 0)[0], 0)
        self.assertGreater(price(7, q-Fraction(1, 10**25), 0)[0], 0)
        self.assertEqual(max(price(h, q, 0)[0] for h in range(2048)), 0)

    def test_phase(self):
        d = offset()
        self.assertEqual(Fraction(d["1"][5]+d["1"][6], sum(d["1"])), Fraction(2, 3))
        self.assertEqual(Fraction(d["10"][5], sum(d["10"])), Fraction(81, 163))
        self.assertEqual(Fraction(d["11"][6], sum(d["11"])), Fraction(81, 107))
        self.assertEqual([j for j, v in enumerate(stencil(3)) if v == 3], [0, 1])
        self.assertEqual(stencil(3)[6], 0)
        self.assertEqual(stencil(3)[(6-5) % 11]+stencil(3)[(6+5) % 11], 6)

    def test_published_example(self):
        e = next(r for r in rows("stopping.jsonl") if r["h"] == 3)
        self.assertEqual(e["best_first"], [88])
        self.assertEqual(e["best_two_links"], [22, 33, 88])
        self.assertEqual(len(e["leaves"]), 7)
        self.assertEqual(sum(p["weight"] for p in e["leaves"]), e["weight"])
        money = sum(p["signed"]*p["buy"]-10*len(p["replies"])*p["weight"] for p in e["leaves"])
        self.assertEqual(money, e["feedback"])
        self.assertLess(e["fixed"], e["stopping"])
        self.assertLess(e["stopping"], money)

    def test_compression(self):
        data = read("messages.json")
        self.assertEqual(data["messages"], [26, 19, 36])
        self.assertEqual(len(data["encoder"]), 2048)
        self.assertEqual(sum(c["count"] for c in data["codes"]), 2048)
        self.assertEqual(describe(5)[0], describe(9)[0])
        self.assertEqual(describe(15)[0], describe(27)[0])
        z = [data["codes"][data["encoder"][h]]["exact"] for h in (5, 9, 15, 27)]
        self.assertEqual(z[0][:4], z[1][:4])
        self.assertNotEqual(z[0][4], z[1][4])
        self.assertNotEqual(z[2][3], z[3][3])
        self.assertEqual(bits(5)[:4], (1, 0, 1, 0))

    def test_accounting(self):
        rec = read("stopping.json")
        self.assertEqual(rec["trees"], 1512)
        self.assertEqual(rec["unit"], UNIT)
        self.assertEqual(rec["totals"]["strict_restricted"], 0)
        self.assertEqual(read("boundary.json")["totals"]["strict_records"], 374)
        cases = read("budget.json")["cases"]
        self.assertEqual(cases[-1]["sums"]["net"], 0)
        self.assertEqual(cases[-1]["sums"]["spent"], 0)
        self.assertEqual(cases[5]["sums"]["net"], rec["totals"]["feedback"])
