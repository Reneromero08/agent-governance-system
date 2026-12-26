"""Regression tests for the paid alphabet, local rule, and timing controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_cadence.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose when to measure to separate opposing decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: balanced 22-position clocks and an anchored binary probe
"""
from fractions import Fraction
from itertools import combinations
import unittest

import numpy as np

from cadence_plan import records
from cadence_source import POP, SCALE, bits, profile, read, tables
from local_rule import rule
from payoff_audit import priced
from time_prices import frontier


class Tests(unittest.TestCase):
    def test_one_tick_ticket(self):
        for c in range(8):
            self.assertEqual(11*(246+196*c)-8978, 196*(11*c-32))
        for s in range(9):
            self.assertEqual(2*s*(8-s)-32, -2*(s-4)**2)

    def test_even_mixture(self):
        n, g = tables()
        self.assertEqual(sum(n[:, 22]), POP*67**11)
        self.assertTrue(all(x < 0 for x in g[:, 22, 22]))
        self.assertTrue(all(len(set(row[1:22:2])) == 1 for row in n))

    def test_isolated(self):
        self.assertEqual(rule(bits(2))[:3], ([3, 0, 0, 2], [2, 3, 1, 12], {0, 4}))
        self.assertEqual(records()[2]["choices"]["planned2"], [3, 2, 2, 8])
        x = read("rule.json")["example"]
        self.assertEqual(x["fixed_first"]["hit"], x["chosen"]["hit"])
        self.assertLess(Fraction(x["fixed_first"]["if_hit"]), 0)
        self.assertGreater(Fraction(x["chosen"]["if_hit"]), 0)

    def test_literal_witness(self):
        # Reconstruct the isolated-hit policy's four leaves directly
        # on full 22-bit subsets, without moments or posterior tables.
        out = [0]*4
        total = 0
        for word in combinations(range(22), 8):
            x = set(word)
            s = sum(z % 2 == 0 for z in x)
            multiplicity = (30 if 2 in x else 2)*37**(s-(2 in x))*65**(10-s+(2 in x))
            c = sum((j+1) % 22 in x for j in x)
            net = (11*c-32)*multiplicity
            total += multiplicity
            for a in (0, 1):
                ta = 30 if 0 in x else 2
                tb = 30 if (1 if a else 3) in x else 2
                base = net*(ta if a else 67-ta)
                out[a] += base*(67-tb)
                out[a+2] += base*tb
        self.assertEqual(total, tables()[0][2, 22])
        ex = read("rule.json")["example"]
        self.assertEqual(out, ex["leaves"])
        self.assertEqual(sum(max(0, x) for x in out), max(ex["feedback"]))

    def test_rotation(self):
        for h in range(2048):
            alt = ((h << 1) & 2047) | (h >> 10)
            choices = {(j+2) % 22 for j in rule(bits(h))[2]}
            self.assertEqual(choices, rule(bits(alt))[2])

    def test_geometric_difference(self):
        x, y = rule(bits(3)), rule(bits(5))
        self.assertEqual(sum(bits(3)), sum(bits(5)))
        self.assertNotEqual(max(profile(3)), max(profile(5)))
        self.assertTrue(all(i % 2 for i in x[2]))
        self.assertTrue(all(i % 2 == 0 for i in y[2]))

    def test_feedback_strict(self):
        strict = read("audit.json")["strict"]
        self.assertEqual(strict["must_even_first_histories"], 132)
        self.assertEqual(strict["strict_feedback_histories"], 583)
        self.assertEqual(strict["strict_feedback_mass"], read("ghost.json")["strict_mass"]["planned"])
        self.assertLess(Fraction(read("ghost.json")["exact"]["ghost"]),
                        Fraction(read("ghost.json")["exact"]["best_same_start"]))

    def test_deadline_thresholds(self):
        d = read("deadlines.json")
        for key, label, lower, upper in (("one", "planned", 3, 22), ("two", "feedback", 5, 44)):
            other = "fixed" if key == "one" else "planned"
            self.assertEqual([r["ticks"] for r in d[key] if r[label] > r[other]],
                             list(range(lower, upper+1)))

    def test_deadlines_by_absolute_position(self):
        # Exhaust all 43 budgets for one history from every profile.
        # Price the leaves from absolute positions and constrain the
        # second wait directly, without cumulative maximum indexing.
        done = set()
        x = (20+np.arange(1, 23)[:, None]) % 22
        y = (x+np.arange(1, 23)[None, :]) % 22
        for h, row in enumerate(tables()[1]):
            key = rule(bits(h))[3]
            if key in done:
                continue
            done.add(key)
            a, b, c, e = frontier(row)
            single = sum(np.maximum(priced(row, x[:, 0], z), 0) for z in range(2))
            self.assertEqual(a.tolist(), [max(single[:t]) for t in range(1, 23)])
            w = [sum(np.maximum(priced(row, x, z, y, r), 0) for r in range(2)) for z in range(2)]
            for t in range(2, 45):
                planned, adaptive = [], []
                for d in range(1, min(23, t)):
                    left, right = [u[d-1, :t-d] for u in w]
                    planned.append(max(left+right))
                    adaptive.append(max(left)+max(right))
                self.assertEqual(b[t-2], max(planned))
                self.assertEqual(c[t-2], max(adaptive))
                self.assertEqual(e[t-2], max(adaptive) > max(adaptive[::2]))
        self.assertEqual(len(done), 20)

    def test_wait_matching(self):
        d = read("deadlines.json")
        for key, x in d["yoke"].items():
            k = 1 if key == "planned1" else 2
            a = np.array(x["weights"], dtype=object)
            self.assertEqual(a.sum(), SCALE*67**(k-1))
            self.assertEqual(x["ticks"]*67**(3-k), read("audit.json")["totals"][key]["ticks"])
            self.assertGreater(Fraction(x["difference"]), 0)

    def test_ideal(self):
        t = read("ideal.json")["totals"]
        self.assertEqual(t["worlds"], POP)
        self.assertEqual(t["blind_worlds"], 312180)
        self.assertEqual([t[k] for k in ("adaptive", "planned", "chronological", "learn")],
                         [1145078, 1163338, 2119620, 2849561])
        self.assertEqual(t["worst_adaptive"], 7)
