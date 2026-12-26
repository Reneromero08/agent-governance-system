"""Check case generation, separation, single-read deployment and capacity.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_independent
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 independent discovery of equivalent instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import ast
from collections import Counter
from itertools import product
import json
from pathlib import Path
import unittest

import numpy as np

from evaluate_cuts import balanced, cut, degree, population, score, transition
from followup import chance, fresh
import switches
import third
import waves
from worlds import (RATES, STATES, TIED, coordinates, exchange, loans,
                    observe, paired, physical, sample, spectra)


class IndependentTests(unittest.TestCase):
    def test_no_shared_search_code(self):
        for name in ("switches", "waves", "third"):
            code = Path(__file__).with_name(name+".py").read_text(encoding="ascii")
            roots = {"numpy", "dataclasses", "itertools"}
            if name == "third":
                roots.add("switches")
            for node in ast.walk(ast.parse(code)):
                if isinstance(node, ast.Import):
                    self.assertTrue(all(alias.name in roots for alias in node.names))
                if isinstance(node, ast.ImportFrom):
                    self.assertIn(node.module, roots)

    def test_all_bipartitions(self):
        old = [paired(x, 4) for x in STATES]
        truth = set()
        for tail in product((0, 1), repeat=15):
            bits = (0,) + tail
            if len(set(zip(old, bits, strict=True))) == 16:
                truth.add(cut(bits))
        values, valid, _ = balanced()
        self.assertEqual(truth, set(map(cut, values[valid])))
        self.assertEqual(count_by_degree(truth), [0, 8, 56, 64, 0])
        for key in truth:
            complement = [1 ^ (key >> i & 1) for i in STATES]
            self.assertEqual(cut(complement), key)

    def test_disagreement_distances(self):
        report = json.loads(Path(__file__).with_name("results.json").read_bytes())
        for name, expected in (("cubic", {2: 25}), ("swap", {8: 32})):
            distances = Counter()
            for *_, a, b in report["arms"][name]["results"]:
                if a is None or b is None:
                    continue
                difference = a ^ b
                for x in STATES:
                    self.assertEqual((difference >> x) & 1, (difference >> (15-x)) & 1)
                distances[min(difference.bit_count(), 16-difference.bit_count())] += 1
            self.assertEqual(distances, expected)

    def test_degree_and_orbits(self):
        data = chance()
        self.assertEqual(data["maps"], 1344)
        self.assertEqual(data["distinct"], [8, 56, 56])
        self.assertEqual(data["same_independent_target"], ["1/8", "1/56", "1/56"])
        for n in (1, 2, 3):
            z = coordinates(130, n)
            self.assertEqual(degree(cut(z & 1)), n)
            self.assertEqual(sorted(z.tolist()), list(STATES))
            self.assertTrue(np.all(z[::-1] == (z ^ 15)))

    def test_exact_loss_by_scalar_edges(self):
        z = coordinates(917700, 3)
        kernel = transition(RATES).tolist()
        report = population(z, RATES)
        self.assertEqual(report["all"]["ties"], 1)
        self.assertEqual(population(z, TIED)["all"]["ties"], 4)
        best = 16*100**4
        for mask in range(1, 16):
            value = sum(kernel[int(z[i] ^ z[j])] for i in STATES for j in STATES
                        if ((i ^ j) & mask).bit_count() % 2)
            best = min(value, best)
        self.assertEqual(best, report["parity"]["best"])
        self.assertLess(best, report["parity"]["best_valid"])
        self.assertEqual(report["all"]["best"], 16*4000000)

    def test_single_input_and_unseen_loans(self):
        seed = 910000
        a, b, old, audit = physical(seed)
        self.assertEqual(audit["pre"], audit["post"])
        self.assertEqual(audit["original"]["pre"], audit["original"]["post"])
        z = coordinates(seed, 2)
        seen_a, seen_b = loans(seed+5), loans(seed+6)
        x = observe(a, sample(seed+3, z, RATES), seen_a)
        y = observe(b, sample(seed+4, z, RATES), seen_b)
        self.assertFalse(np.array_equal(seen_a, seen_b))
        for sensor, observed, chosen in ((a, seen_a, switches.fit(x, True)),
                                         (b, seen_b, waves.fit(y))):
            withheld = sorted(set(STATES)-set(observed.ravel().tolist()))
            self.assertEqual(len(withheld), 11)
            self.assertTrue(score(chosen, sensor, old, cut(z & 1))["hit"])
            result = chosen.read(sensor)
            self.assertTrue(np.all(result[:, withheld] == result[:, :1]))
            for s in STATES:
                one = chosen.read(sensor[s:s+1, withheld[:1]])
                self.assertEqual(int(one.item()), int(result[s, 0]))
        wave = waves.fit(y)
        self.assertLess(np.ptp(wave.response(b), axis=1).max(), 1e-8)
        self.assertFalse(score(switches.fit(x, False), a, old, cut(z & 1))["valid"])

    def test_counterfactual_alignment(self):
        seed = 910000
        z = coordinates(seed, 1)
        perm = exchange(z)
        self.assertEqual(perm[perm].tolist(), list(STATES))
        pair = sample(seed+4, z, RATES)
        spectra(pair, perm[pair], perm)
        _, b, old, _ = physical(seed)
        r = loans(seed+6)
        m = waves.fit(observe(b, pair, r))
        n = waves.fit(observe(b, perm[pair], r))
        self.assertTrue(score(m, b, old, cut(z & 1))["hit"])
        self.assertTrue(score(n, b, old, cut((z >> 1) & 1))["hit"])
        self.assertNotEqual(cut(m.read(b[:, 0])), cut(n.read(b[:, 0])))
        self.assertEqual(cut(m.read(b[:, 0])), cut(n.read(b[perm, 0])))

    def test_sealed_and_cubic(self):
        a, b, old, _ = physical(920000)
        fold = np.minimum(np.arange(16), 15-np.arange(16))
        self.assertTrue(np.array_equal(a[fold], a[fold[::-1]]))
        self.assertTrue(np.array_equal(b[fold], b[fold[::-1]]))
        self.assertEqual(len(set(old)), 8)
        run = fresh(0)
        self.assertFalse(run["old_pair"]["agree"])
        self.assertTrue(run["new_pair"]["agree"])
        self.assertEqual(run["extended"]["degree"], 3)
        self.assertEqual(run["real"]["degree"], 3)

    def test_binary_truth_tables(self):
        ids = np.arange(16, dtype=np.uint8)
        features = third.monomials(ids, 4)
        self.assertEqual(features.shape, (16, 14))
        self.assertTrue(np.array_equal(features[:, :10], switches.features(ids, 4, True)))
        for col in features.T:
            self.assertIn(degree(cut(col)), (1, 2, 3))


def count_by_degree(keys):
    degrees = [degree(k) for k in keys]
    return [degrees.count(d) for d in range(5)]


if __name__ == "__main__":
    unittest.main()
