"""Exercise prequential timing, independent path sums, alarm envelopes and aliased clocks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_ticks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 transfer a decision under uncertain elapsed time
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration after a regularly sampled prefix
"""
from collections import Counter
from itertools import product
from math import prod
import unittest

from elapsed import (GAPS, STEPS, TRAIN, cases, public, read, scenario, untagged)
import alarm_ticks as alarm
from audit_accounts import floor_log
from blind import fit as initial_fit
import filter_ticks as f
import gap_laws
import gap_trials
import location
from moments import classes, rotate


class TestTicks(unittest.TestCase):
    def test_training(self):
        row, fit, actual = cases()[1]
        paid, hidden, _ = untagged.scenario(1, row["truth"])
        fit2 = initial_fit(paid["forward"][:TRAIN])
        self.assertEqual(fit["word"], tuple(hidden["forward"][:len(actual)]))
        self.assertEqual((fit["word"], fit["chart"]), (fit2["word"], fit2["chart"]))

    def test_inputs(self):
        paid, receipt, steps, hidden = scenario(1)
        self.assertEqual(receipt["after"], receipt["before"])
        self.assertEqual(steps["single"].index(1)+1, 29)
        self.assertTrue(all(a <= b for a, b in zip(steps["sparse"], steps["dense"])))
        for s in paid:
            self.assertEqual([a for a, b in paid[s]], [a for a, b in paid["single"]])
            for t in range(STEPS):
                if hidden[s][t] == hidden["regular"][t]:
                    self.assertEqual(paid[s][t], paid["regular"][t])

    def test_timeline_access(self):
        row, fit, _ = cases()[1]
        paid, _, steps, _ = scenario(1)
        for k in ("tracking", "open", "fixed"):
            with self.assertRaises(ValueError):
                f.observe(public(row), fit, paid["sparse"], k, steps["sparse"])
        with self.assertRaises(ValueError):
            f.observe(public(row), fit, paid["sparse"], "timed")
        c = f.Clock(fit["word"])
        with self.assertRaises(ValueError):
            c.see(1)
        c.predict()
        with self.assertRaises(ValueError):
            c.predict()

    def test_literal_paths(self):
        word = (1, 0, 1, 0, 0)
        obs = [1, 0, 0, 0, 1, 1, 0, 1]
        c = f.Clock(word)
        for t in range(len(obs)):
            pred, updated = [0, 0], [0]*(t+2)
            for path in product(range(2), repeat=t+1):
                weight = sum(prod((r if g else 64-r) for g in path) for r in f.RATES)
                for i in range(t+1):
                    bit = word[(TRAIN+i+sum(path[:i+1])) % len(word)]
                    if i == t:
                        pred[bit] += weight
                    weight *= (15 if bit else 1) if obs[i] else (1 if bit else 9)
                updated[sum(path)] += weight
            self.assertEqual(c.predict(), (176*pred[1]+sum(pred))//(2*sum(pred)))
            self.assertEqual(c.see(obs[t]), updated)

    def test_period_fold(self):
        for word in ((1,), (0,), (0, 0, 1), cases()[0][1]["word"]):
            hits = [int((t**2+2) % 7 < 3) for t in range(120)]
            c = f.Clock(word)
            odds, alarm_at = [], None
            for i, v in enumerate(hits[:96]):
                odds.append(c.predict())
                weights = c.see(v)
                if 10*weights[0] <= sum(weights) and alarm_at is None:
                    alarm_at = i+1
            folded, a = alarm.fold(word, hits[:96])
            self.assertEqual((odds, alarm_at), (folded, a))
            self.assertEqual(alarm.fold(word, hits)[0][:96], odds)

    def test_prices(self):
        _, table = f.accounts()
        for h in range(89):
            a, b = f.prices(h)
            self.assertEqual(a*4+b*7, 88*67)
            for overlap in range(5):
                for close in (0, 1):
                    count = overlap if close else 4-overlap
                    size = 4 if close else 7
                    code = close*5+overlap
                    for hit in (0, 1):
                        if (count if hit else size-count):
                            self.assertEqual(int(table[h, hit, code]),
                                             floor_log(size*(a if hit else b), count*a+(size-count)*b))
        self.assertEqual(f.prices(32)[0], f.prices(32)[1])

    def test_causality(self):
        row, fit, _ = cases()[1]
        paid = scenario(1)[0]["single"]
        alternate = paid[:43]+[(0, 1)]*53
        original = f.observe(public(row), fit, paid, "tracking")
        altered = f.observe(public(row), fit, alternate, "tracking")
        self.assertEqual(original[0].record["move"], [139, False, 30])
        self.assertEqual(altered[0].record["move"], original[0].record["move"])
        self.assertEqual(altered[1]["high"][:88], original[1]["high"][:88])

    def test_position_equivalence(self):
        for i in (0, 1, 11, 25):
            x = cases()[i][2]
            histories = {j: tuple(x[(TRAIN+t+int(t >= j)) % len(x)] for t in range(STEPS))
                         for j in GAPS}
            self.assertEqual(len(set(histories.values())), 1+location.shape(x)[1])
            if i == 1:
                self.assertEqual([j+1 for j in GAPS if histories[j] == histories[28]], [28, 29])

    def test_balanced_shapes(self):
        # Independent rotation census of the shorter periods.
        for p in (11, 22):
            counts = Counter()
            factors = [pow(2, i) for i in range(p)]
            weights = Counter((96+8+j) % p for j in range(55))
            for x in classes(p):
                diff = x ^ rotate(x, p, 1)
                for t in range(p):
                    d = rotate(diff, p, t)
                    changes = sum(n for j, n in weights.items() if d & factors[j])
                    counts[(x >> ((104+t) % p)) & 1, changes] += 1
            self.assertEqual(counts, location.census(p))

    def test_prefix_envelope(self):
        hits = [1, 1, 0, 1, 0, 0, 0, 1, 1]
        odds = [2, 10, 88, 16, 70, 0, 14, 55, 33]
        for p in range(1, 5):
            broad, informed = alarm.boundaries(hits, odds, p)
            for n in range(1, len(hits)+1):
                upper = []
                for r in range(0, 49, 2):
                    q = (432-8*r, 48+14*r)
                    for x in product(range(2), repeat=p):
                        likelihood = [q[x[t % p]] for t in range(n)]
                        upper.append(sum(-floor_log(804, w if hits[t] else 804-w)
                                         for t, w in enumerate(likelihood)))
                total = sum(floor_log(4*(88+14*h) if v else 7*(792-8*h), 5896)
                            for v, h in zip(hits[:n], odds))
                self.assertEqual(total-max(upper), informed[n-1])
                self.assertLessEqual(broad[n-1], informed[n-1])

    def test_alias(self):
        witness = gap_laws.alias()
        words = [[int(i in h) for i in range(22)] for h in witness["high"]]
        for w in words:
            self.assertEqual(sum(w), 8)
        for t in range(22):
            a = (t+10*(t % 2)) % 22
            for j in range(50):
                self.assertEqual(words[0][(a+2*j) % 22], words[1][(t+2*j) % 22])
        self.assertEqual(witness["single_numerators"], [1618, 246])

    def test_grid_ambiguity(self):
        # Step two no longer has an invertible lag matrix for even p.
        pairs, _ = gap_laws.laws(cases()[1][2], 64)
        self.assertLessEqual(max(pairs), 24)
        a, b = gap_laws.alias()["high"]
        X, Y = [[int(j in word) for j in range(22)] for word in (a, b)]
        for x, y in zip(gap_laws.laws(X, 64), gap_laws.laws(Y, 64)):
            self.assertTrue((x == y).all())
        self.assertNotEqual(gap_laws.exact(X)[0][1], gap_laws.exact(Y)[0][1])

    def test_thresholds(self):
        d = read("scores.json")
        s = d["results"]["disputed"]["sparse"]
        self.assertTrue(d["passed"])
        self.assertEqual(s["tracking"]["move"]["correct"], 98)
        self.assertEqual(s["tracking"]["move"]["wrong"], 0)
        self.assertEqual(s["tracking"]["move"]["deferred"], 79)
        self.assertEqual(read("audit.json")["counts"]["accounts"], 4560)
        self.assertEqual(read("audit.json")["differences"], [])
        a = read("alarm_scores.json")
        self.assertTrue(a["passed"])
        self.assertEqual(a["results"]["all"]["regular"]["broad"][-1]["total"], 0)
        self.assertEqual(len(gap_trials.records()), 240)
