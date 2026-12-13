"""Check information, protocol, scoring, chronology and reporting on the untagged streams.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_hidden.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 recover a clock and translate an action from ordered observations alone
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite periodic emissions on privately relabeled three-action cubes
"""
from collections import Counter
from itertools import combinations, product
from math import comb
from random import Random
import unittest

import numpy as np

from untagged import (ADJ, ARMS, CAP, EDGES, LIMIT, N, PERIODS, TRAIN, assignment,
                      packets, primitive, public, read, scenario, sensor, universe)
import audit_hidden
import blind
import measure
import moments


class HiddenTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = packets()
        cls.records = measure.records()

    def test_geometry(self):
        # The full incidence law under the supplied anchors is injective.
        names = universe()[0]
        cols = [ADJ[names[:, u], names[:, v]] for u, v in combinations(range(12), 2)]
        keys = np.packbits(np.stack(cols, axis=1), axis=1)
        self.assertEqual(len({row.tobytes() for row in keys}), N)
        self.assertTrue(cols[0].all())
        self.assertEqual(sensor.ticket_audit(), 8844)

    def test_assignment(self):
        self.assertEqual(Counter(assignment()), Counter({p: 80 for p in PERIODS}))
        for i, r in enumerate(self.records):
            p = assignment()[i]
            w = r["forward"]["actual"]
            self.assertEqual((len(w), sum(w), primitive(w)), (p, 4*p//11, True))
            self.assertEqual(r["reverse"]["actual"], [w[(LIMIT-1-j) % p] for j in range(p)])
            self.assertEqual(set(public(self.rows[i])), {"offer", "once", "twice", "mass", "menus"})

    def test_arms(self):
        for i in (0, 41, 121, 222):
            paid, hidden, receipt = scenario(i, self.rows[i]["truth"])
            self.assertEqual(receipt["before"], receipt["after"])
            f = paid["forward"]
            self.assertEqual(f, paid["reverse"][::-1])
            self.assertEqual(Counter(f), Counter(paid["shuffled"]))
            self.assertEqual([a for a, b in f], [a for a, b in paid["independent"]])
            self.assertEqual(set(hidden), {"forward", "reverse"})

    def test_score(self):
        # Literal likelihood alternatives on the individual events.
        # Verify every score for selected maps, all periods, and all
        # binary programs through length six on the winning map.
        for i in (1, 42, 84):
            row = self.rows[i]
            s = scenario(i, row["truth"])[0]["forward"][:TRAIN]
            proposal = blind.fit(s)
            self.assertEqual(list(proposal["word"]), self.records[i]["forward"]["fit"]["word"])
            scores = proposal["scores"]
            best = scores.index(max(scores))+1
            self.assertEqual(best, len(proposal["word"]))
            for j in (proposal["chart"], row["truth"], 0, N-1):
                edges = [set(EDGES[e]) for e in universe()[0][j]]
                y = [bool(edges[u] & edges[v]) for u, v in s]
                for p in range(1, CAP+1):
                    events = [y[k::p] for k in range(p)]
                    choices = [(13*h.count(False), 16*h.count(True)) for h in events]
                    value = sum(map(max, choices))-4*p
                    self.assertLessEqual(value, scores[p-1])
                    if j == proposal["chart"] and p == best:
                        self.assertEqual(tuple(int(b > a) for a, b in choices), proposal["word"])
                        self.assertEqual(value, max(scores))
                    if j == proposal["chart"] and p <= 6:
                        brute = max(sum((16 if hit else 13) if w[t % p] == hit else 0
                                        for t, hit in enumerate(y))-4*p
                                    for w in product((0, 1), repeat=p))
                        self.assertEqual(value, brute)

    def test_bounds_and_ties(self):
        with self.assertRaises(ValueError):
            blind.fit([(0, 1)]*(TRAIN+1))
        with self.assertRaises(ValueError):
            blind.test_block({}, {}, [(0, 1)]*(TRAIN-1))
        # This star edge is common to all maps. Exercises byte overflow,
        # smallest map on a tie and minimum period.
        r = blind.fit([(0, 1)]*TRAIN)
        self.assertEqual((r["chart"], r["word"]), (0, (1,)))
        self.assertEqual(r["scores"], [16*TRAIN-4*p for p in range(1, CAP+1)])

    def test_past_release(self):
        i = 42
        row = self.rows[i]
        trail = scenario(i, row["truth"])[0]["forward"]
        prop = self.records[i]["forward"]["fit"]
        alt = trail[TRAIN:152]+[(0, 1)]*(LIMIT-152)
        track, _ = blind.test_block(public(row), prop, alt)
        for key in ("move", "forecast"):
            self.assertEqual(track.record[key], self.records[i]["forward"]["releases"][key])

    def test_symmetric_word(self):
        for p in PERIODS:
            x = (1 << (4*p//11))-1
            self.assertEqual(moments.reflect(x, p), x)
            self.assertGreater(moments.collision(x, p, p), moments.collision(x, p, 1))

    def test_collision(self):
        for p in PERIODS:
            x = sum(1 << j for j in Random(p).sample(range(p), 4*p//11))
            for lag in range(1, p+1):
                def masses(i):
                    return (15, 1) if x >> (i % p) & 1 else (1, 9)
                dot = sum(48*a*c+84*b*d for i in range(p)
                          for (a, b), (c, d) in [(masses(i), masses(i+lag))])
                self.assertEqual(dot, moments.collision(x, p, lag))

    def test_nonmirror(self):
        a, b = 1751, 9193
        self.assertNotIn(b, {moments.rotate(z, 22, i) for i in range(22)
                              for z in (a, moments.reflect(a, 22))})
        self.assertEqual(moments.moments(a, 22, 2), moments.moments(b, 22, 2))
        self.assertNotEqual(moments.moments(a, 22, 3), moments.moments(b, 22, 3))
        for x, total in ((a, 5454), (b, 10942)):
            self.assertEqual(moments.law(x, 22, (0, 1)), 1030)
            self.assertEqual(moments.law(x, 22, (0, 1, 2)), total)

    def test_field(self):
        for row in read("algebra.json")["tables"]:
            p, b = row["p"], row["b"]
            self.assertEqual(row["primitive_classes"]*p, comb(p, 4*p//11)-(330 if p > 11 else 0))
            for r in self.records:
                if r["period"] == p:
                    x = r["forward"]["actual"]
                    for k in row["good"]:
                        c = [0]*11
                        for j, bit in enumerate(x):
                            c[k*j % 11] += bit*pow(b, k*j, 7)
                        self.assertGreater(len({a % 7 for a in c}), 1)

    def test_trail(self):
        rec = read("audit.json")
        self.assertEqual(rec["different"], [])
        self.assertEqual(rec["cutoff"], blind.THRESHOLD)
        self.assertEqual(rec["cutoff"], audit_hidden.CUT)
        self.assertEqual(len(rec["errors"]), 1)
        trace = rec["errors"][0]["detail"]
        self.assertEqual(trace["steps"]["171"]["alive"], [28128, 28142])
        self.assertEqual(trace["steps"]["172"]["alive"], [28142])
        self.assertEqual(trace["offered_edges"], [3, 3])

    def test_release(self):
        panel = read("comparison.json")
        self.assertTrue(panel["passed"])
        for key in ARMS:
            r = panel["report"]["disputed"][key]
            net = sum(self.records[i][key]["releases"].get("move", [0])[0] > 0
                      for i in range(240))
            self.assertEqual(net+r["move"]["missing"], 177)
            self.assertEqual(r["move"]["wrong"], 0)
            self.assertEqual(r["move"]["correct"], net)
            self.assertEqual(net, {"forward": 153, "reverse": 151}.get(key, 0))
