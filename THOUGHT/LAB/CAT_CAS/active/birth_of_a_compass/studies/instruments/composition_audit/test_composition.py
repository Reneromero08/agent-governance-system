"""Small exhaustive checks for the composition, transfer and fault protocols.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_composition.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect faults in composition using independently calibrated instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays with a systematic composition offset
OFF-FRAME: calibration audit of systematic errors in composition
"""
from functools import lru_cache
from itertools import combinations, permutations, product
import json
from math import gcd
from random import Random
import unittest

import shifted_lab as lab
import identities
import messages
import outliers
import resilient
import witness_bit


def source(law, origin, left, right, offset):
    positions = (left, right, left+right+offset)
    m = len(law)

    def ask(side, word):
        return int((positions[side]+sum(law[i] for i in word)-origin) % m == 0)
    return ask


def exhaustive_depth(radius):
    """Try every binary partition of the valuation classes at every peer."""
    cases = [(a, d) for a in (0, 32) for d in range(-radius, radius+1)]
    n = len(cases)
    full = (1 << n)-1
    zero = (1 << (n//2))-1
    masks = set()
    for z in range(64):
        grouped = {}
        for i, (a, d) in enumerate(cases):
            level = gcd(z+a+d, 64)
            grouped[level] = grouped.get(level, 0) | (1 << i)
        masks_here = {0}
        for block in grouped.values():
            masks_here.update({m | block for m in masks_here})
        masks.update(min(m, full ^ m) for m in masks_here if m not in (0, full))

    @lru_cache(None)
    def possible(live, depth):
        if live & zero in (0, live):
            return True
        if depth == 0:
            return False
        for m in masks:
            x, y = live & m, live & ~m
            if x and y and possible(x, depth-1) and possible(y, depth-1):
                return True
        return False

    return next(f for f in range(1, 7) if possible(full, f))


class Composition(unittest.TestCase):
    def test_virtual_identity(self):
        """All channels up through width five, all inputs and offsets."""
        for m in range(2, 6):
            for law in permutations(range(m)):
                for z, r, d, c in product(range(m), repeat=4):
                    ask = source(law, z, r, d, c)
                    t = identities.identity(m, ask)
                    self.assertEqual((r+law[t]+c) % m, 0)
                    # Complete residual checks cover every suffix sum.
                    self.assertEqual([ask(0, (t, i)) for i in range(m)],
                                     [int((v-c-z) % m == 0) for v in law])

    def test_projection_join(self):
        # For two possible triples the three pair projections determine
        # the entire triple relation. Check every depth in a six-level chain.
        for pair in combinations(product(range(7), repeat=3), 2):
            pairs = [set((t[i], t[j]) for t in pair) for i, j in ((0, 1), (0, 2), (1, 2))]
            self.assertEqual(set(identities.join(*pairs)), set(pair))
        with self.assertRaises(ValueError):
            identities.join({(0, 0)}, {(0, 0)}, {(1, 1)})

    def test_peer_eligibility_and_direct(self):
        rng = Random(913)
        for z in range(64):
            pre = rng.sample(range(64), 64)
            registered = witness_bit.register(source(pre, z, 0, 0, 0))
            expected = {0: "zero", 32: "half"}.get(z, "bounded" if z % 2 == 0 else "uncertified")
            self.assertEqual(registered.mode, expected)
            for c in range(64):
                law = rng.sample(range(64), 64)
                ask = source(law, z, rng.randrange(64), rng.randrange(64), c)
                self.assertEqual(witness_bit.direct(ask), int((z+c) % 64 == 0))
                if c in (0, 32) and z in (0, 32):
                    self.assertEqual(witness_bit.report(registered, ask), int(c == 0))


class Communication(unittest.TestCase):
    def test_word_implementation(self):
        rng = Random(9131)
        for t, level, bit, residual in product(range(-15, 16), range(5), (0, 1), range(64)):
            q = messages.Query(t, level, bit)
            expected = outliers.reference(q, t+residual)
            params = (rng.randrange(64), rng.randrange(64), t+residual)
            law = rng.sample(range(64), 64)
            ask = source(law, -t, *params)
            self.assertEqual(messages.reply(q, ask), expected)
            self.assertEqual(resilient.reply(q, 0, ask), expected)
            reversed_ask = source(law, 32-t, *params)
            self.assertEqual(resilient.reply(q, 1, reversed_ask), expected)

    def test_complete_small_decision_space(self):
        for r in range(5):
            self.assertEqual(exhaustive_depth(r), (2*r+1).bit_length())

    def test_overlapping_ranges(self):
        with self.assertRaises(ValueError):
            messages.decide(16, lambda q: 0)
        for i in range(-15, 16):
            for k, v in product(range(5), (0, 1)):
                q = messages.Query(i, k, v)
                self.assertEqual(outliers.reference(q, 0+16), outliers.reference(q, 32-16))

    def test_corruption_scope(self):
        for c in (0, 32):
            def run(errors):
                return resilient.correct(lambda q, k: outliers.reference(
                    q, c-15+32*(q.pivot == -15 and k in errors)))
            self.assertEqual(run({0}), int(c == 0))
            self.assertEqual(run({1}), int(c == 0))
            self.assertNotEqual(run({0, 1}), int(c == 0))


class Receipts(unittest.TestCase):
    def test_inputs_and_outcomes(self):
        for file in ("identity", "transfer", "drift", "verification", "outliers", "correction"):
            evidence = json.loads((lab.HERE/(file+".json")).read_bytes())
            self.assertEqual(lab.sources(evidence["sources"]), evidence["sources"])
            if "primary" in evidence:
                self.assertTrue(evidence["primary"])
            else:
                self.assertEqual(evidence["status"], "lean_kernel_verified")
        multiple = json.loads((lab.HERE/"outliers.json").read_bytes())
        installed = [i for group in multiple["inventory"]["members"].values() for i, _ in group]
        self.assertEqual(len(set(installed)), 93)


if __name__ == "__main__":
    unittest.main()
