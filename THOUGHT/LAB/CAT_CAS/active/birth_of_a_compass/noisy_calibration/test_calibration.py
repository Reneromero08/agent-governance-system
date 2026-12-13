"""Check the two reading laws, decision filter and fork with independent counting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_calibration.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 certify an action through noisy alignment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite three-action readings on independently relabeled cubes
"""
from collections import Counter
from itertools import permutations, product
from random import Random
import unittest

import numpy as np

from family_maps import (ALL, ARMS, EDGES, MATCH, N, ROUNDS, SEED, agreements,
                         basis, packed, read, recount, step, unanimous, unpacked)
from handshake import calibrate, cases, sensor, votes
from interrogate import reports, schedule, trace
from proof_calibration import HOME, bind, dependencies


class CalibrationTest(unittest.TestCase):
    def test_unanimity(self):
        self.assertIsNone(unanimous(0, 1))
        self.assertIsNone(unanimous(7, 2))
        self.assertIs(unanimous(7, 8), False)
        self.assertIs(unanimous(2, 3), True)
        for pairs in product(((10, 0), (0, 4), (0, 0), (11, 7)), repeat=2):
            zero = one = ALL
            for i, j in pairs:
                zero, one = step(zero, one, agreements()[i][j])
            self.assertEqual((zero, one), recount(pairs))

    def test_dictionary_numbers(self):
        for i in (0, 7, 8, 31039, 71110, N-1):
            bits = np.zeros(N, dtype=bool)
            bits[i] = True
            self.assertEqual(packed(bits), 1 << i)
            self.assertTrue(np.array_equal(unpacked(1 << i), bits))
        self.assertEqual([agreements()[i][j].bit_count() for i, j in
                          ((0, 1), (10, 11), (10, 0), (7, 7))], [N, N, 30240, 0])

    def test_sender(self):
        for k in range(5):
            a, e = sensor(Random(SEED+k))
            labels = tuple(e[i] for i in MATCH)
            self.assertIsNone(calibrate(a[:-1], labels))
            recovered = calibrate(a, labels)
            self.assertEqual([recovered[u] for u in e], list(range(12)))

    def test_orbits(self):
        for row in read("certificates.json")["orbits"]:
            self.assertEqual((row["clean"]["minimum"], row["one"]["minimum"]), (8, 12))
            for k, j in (("clean", 0), ("one", 1)):
                s = row[k]["example"]
                self.assertEqual(recount(s)[j].bit_count(), 1)
                for i in range(len(s)):
                    self.assertGreater(recount(s[:i]+s[i+1:])[j].bit_count(), 1)

    def test_channel_tapes(self):
        packets = read("packets.json")["cases"]
        runs = read("trials.json")["runs"]
        for i, ((h, edge, index), row, r) in enumerate(zip(cases(), packets, runs, strict=True)):
            self.assertEqual((list(h), edge, index), (row["prefix"], row["edge"], row["truth"]))
            self.assertEqual(row["receipt"]["before"], row["receipt"]["after"])
            events, fault, loan = schedule(i, index)
            self.assertEqual(loan, r["tape"])
            self.assertEqual(fault, r["fault"])
            self.assertEqual(loan["before"], loan["after"])
            for arm in ARMS:
                for t, pair in enumerate(trace(r[arm])):
                    self.assertIn(list(pair), events[t][:1] if arm == "first" else events[t])
        summary = reports(packets, runs)
        summary["budgets"] = list(summary["budgets"])
        self.assertEqual(summary, read("trials.json")["summary"])

    def test_inherited_phase_word(self):
        for row in read("packets.json")["cases"]:
            weights = [0 if z == -1 else 2**z for z in basis.exact(tuple(row["prefix"]))]
            self.assertEqual(sum(weights), row["mass"])
            for e, endpoints in enumerate(EDGES):
                counts = [len(set(w) & set(endpoints)) for w in basis.BOXES]
                for power, key in ((1, "once"), (2, "twice")):
                    self.assertEqual(sum(w*k**power for w, k in zip(weights, counts)), row[key][e])

    def test_fork_by_literal_endpoints(self):
        # Enumerate from the target star, using no array of dictionaries,
        # bit sets, adjacency lookup, subset transform or atlas.
        data = read("separation.json")
        setup = data["selected"]
        self.assertEqual((setup["probe"], setup["responses"]), (7, [3, 11]))
        edges = [set(e) for e in EDGES]
        census, left, right = Counter(), Counter(), Counter()
        tested = 0
        for c in range(8):
            star = tuple(i for i, e in enumerate(edges) if c in e)
            if 10 in star or 11 in star:
                continue
            for head in permutations(star):
                for rest in permutations([i for i in range(10) if i not in star]):
                    tested += 1
                    d = head+rest+(10, 11)
                    n = sum(edges[d[i]].isdisjoint(edges[d[j]]) for i, j in setup["shared"])
                    if n <= 1:
                        census[c, d[0]] += 1
                        for j, out in ((3, left), (11, right)):
                            cost = n+int(edges[d[7]].isdisjoint(edges[d[j]]))
                            if cost <= 1:
                                out[c, d[0], cost] += 1
        self.assertEqual((tested, sum(census.values())), (151200, 52))
        self.assertEqual(left, {(0, 0, 0): 4, (0, 0, 1): 4, (3, 3, 1): 8})
        self.assertEqual(right, {(0, 0, 0): 4, (0, 0, 1): 4, (1, 0, 1): 8})
        self.assertTrue(all(len(edges[7] & edges[i]) == 1 for i in (3, 11)))

    def test_own_true_map_and_mistakes(self):
        for i in (0, 2, 19, 191, 249):
            row = read("packets.json")["cases"][i]
            r = read("trials.json")["runs"][i]
            for arm in ARMS:
                pairs = trace(r[arm])
                first = r[arm]["move"]
                self.assertLessEqual(first, ROUNDS)
                z, o = recount(pairs[:first])
                self.assertTrue(o >> row["truth"] & 1)
                buy = votes(row["menus"], row["offer"])
                self.assertEqual(unanimous(o, buy), row["margin"] >= 0)
                if first:
                    self.assertIsNone(unanimous(recount(pairs[:first-1])[1], buy))

    def test_two_errors(self):
        one = [(10, 0)]
        row = read("packets.json")["cases"][191]
        buy = votes(row["menus"], row["offer"])
        self.assertEqual(recount(one)[1], ALL)
        self.assertIs(unanimous(recount(one*2)[1], buy), False)
        self.assertEqual(buy >> 30240 & 1, 1)
        self.assertEqual(recount(one*2)[1] >> 30240 & 1, 0)

    def test_proof_binding(self):
        source = (HOME/"Calibration.lean").read_text()
        self.assertEqual(len(bind(source)), 8)
        for old, new in (("130 < 214", "130 < 215"), ("true, true, 4", "true, true, 5")):
            with self.assertRaises(ValueError):
                bind(source.replace(old, new))
        with self.assertRaises(ValueError):
            dependencies("'Calibration.invariant' depends on axioms: [sorryAx]")
