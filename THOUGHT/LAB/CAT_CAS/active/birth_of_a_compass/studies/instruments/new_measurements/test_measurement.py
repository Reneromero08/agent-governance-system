"""Full-integer checks of the purchased bits and small independent searches.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_measurement.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesize a measurement for a surviving alternative
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
from hashlib import sha256
from itertools import product
import json
from math import gcd, lcm, prod
from random import Random
import unittest

import experiment as exp
import invent
import rig


class MeasurementTests(unittest.TestCase):
    def test_cascade_is_one_measurement(self):
        for length in range(1, 5):
            for word in product((2, 3, 5), repeat=length):
                width = prod(word)
                for t in range(2*width+1):
                    self.assertEqual(invent.passes(word, t), t % width == 0)
        # Repeating the output bit and forwarding the exact quotient differ.
        self.assertEqual(invent.passes((2,), 80), invent.passes((2,), 82))
        self.assertNotEqual(invent.passes((2, 2), 80), invent.passes((2, 2), 82))

    def test_full_integer_replay(self):
        rng = Random(892010)
        for a in (1, 2, 3, 6, 17, 210):
            for word in ((2, 2), (2, 2, 2), (3, 3), (3, 5), (7, 7), (59,), (2,)*6):
                m = prod(word)
                law = tuple(rng.sample(range(m), m))
                b = 2*a+1+a*prod(exp.P)
                local = rig.train(word, a, b, law)
                # Use ordinary integer addition on the full preparation.
                # The independent sensor has no access to intermediate quotients.
                raw = bytearray()

                def ask(total, first, second):
                    value = a+b if total else b
                    value += law[first]*a
                    if second is not None:
                        value += law[second]*a
                    reply = value % m == 0
                    raw.extend((total, first, 255 if second is None else second, reply))
                    return reply

                chart = rig.observer.calibrate(m, ask)
                self.assertEqual(local.digest, sha256(raw).digest())
                self.assertEqual(local.chart, chart)
                if gcd(a, m) == 1:
                    self.assertEqual(chart.root, (-b*pow(a, -1, m)) % m)
                    self.assertEqual(chart.inverse, tuple(law.index(i) for i in range(m)))
                else:
                    self.assertIsNone(chart)

    def test_exact_bound_and_missing_detectors(self):
        prior = ((2, invent.MATCH), (3, invent.MATCH), (5, invent.DARK))
        for bound, result in ((None, invent.UNKNOWN), (6, invent.UNKNOWN), (5, invent.ZERO)):
            out = invent.decide("Sealed", prior, bound, 20, self.fail)
            self.assertEqual(out.verdict, result)
            self.assertEqual(out.period, 6)
        out = invent.decide("Open", prior, 6, 20, lambda word: invent.MATCH)
        self.assertEqual(out.steps, ((6, (2, 2), invent.MATCH),))
        self.assertEqual(out.verdict, invent.ZERO)
        dark = tuple((m, invent.DARK) for m in (2, 3, 5, 7))
        out = invent.decide("Open", dark, None, 14, lambda word: invent.DIFFER)
        self.assertEqual(out.steps, ((1, (11,), invent.DIFFER),))

    def test_brute_force_survivors(self):
        for a, bound in product((1, 2, 3, 5, 6, 30, 210), (0, 1, 12, 60, 105)):
            for delta in range(bound+1):
                def answer(m):
                    if gcd(m, a) != 1:
                        return invent.DARK
                    return invent.MATCH if delta % m == 0 else invent.DIFFER
                prior = tuple((m, answer(m)) for m in (2, 3, 5))
                out = invent.decide("Open", prior, bound, 12, lambda w: answer(prod(w)))
                if any(r == invent.DIFFER for _, r in prior):
                    self.assertEqual(out, invent.Decision(invent.DIFFER, 0, ()))
                    continue
                live = [k for k in range(bound+1) if all(
                        k % m == 0 for m, r in prior if r == invent.MATCH)]
                for before, word, reply in out.steps:
                    self.assertEqual(live[1], before)
                    if reply == invent.DIFFER:
                        self.assertNotEqual(delta % prod(word), 0)
                    elif reply == invent.MATCH:
                        live = [k for k in live if k % prod(word) == 0]
                best = next((m for m in range(2, 13) if answer(m) == invent.DIFFER), None)
                if best is not None:
                    self.assertEqual(out.verdict, invent.DIFFER)
                    self.assertEqual(prod(out.steps[-1][1]), best)
                else:
                    self.assertEqual(out.verdict, invent.ZERO if live == [0] else invent.UNKNOWN)

    def test_prime_power_frontier_without_prime_oracle(self):
        from unittest.mock import patch
        prior = tuple((m, invent.MATCH) for m in exp.P)
        with patch.object(invent, "prime", side_effect=AssertionError("Primality leak")):
            decision = invent.decide("Open", prior, None, 128, lambda w: invent.MATCH)
        # A completely usable synthetic panel yields the full LCM.
        widths = [prod(word) for _, word, _ in decision.steps]
        self.assertEqual(widths[:9], [4, 8, 9, 16, 25, 27, 32, 49, 59])
        self.assertEqual(decision.period, lcm(*range(1, 129)))
        for before, word, _ in decision.steps:
            m = prod(word)
            jump = lcm(before, m)//before
            self.assertTrue(invent.prime(jump))
            while m % jump == 0:
                m //= jump
            self.assertEqual(m, 1)

    def test_results(self):
        report = json.loads((exp.HERE/"results.json").read_bytes())
        self.assertEqual(report["sources"], exp.sources())
        self.assertTrue(all(report["checks"].values()))
        self.assertEqual(report["indistinguishable"], 128)
        self.assertEqual(report["tape"]["loans"], 32)
        rows = report["results"]
        for name in ("Open", "Next"):
            self.assertEqual(rows["bounded"][name]["differ"], 1524)
            self.assertEqual(rows["bounded"][name]["bounded_zero"], 12)
        self.assertEqual(rows["bounded"]["Cascade"]["unresolved"], 4)
        self.assertEqual(rows["original_product"]["Open"]["separating_widths"], {"4": 12})
        self.assertEqual(rows["original_next_hidden"]["Open"]["separating_widths"], {"4": 12})
        self.assertEqual(rows["original_dense"]["Cascade"]["separating_widths"], {"64": 12})
        for name in invent.POLICIES:
            for family, size in (("original", 12), ("transfer", 20)):
                for kind in ("equal", "saturated"):
                    self.assertEqual(rows[family+"_"+kind][name]["unresolved"], size)
        cert = json.loads((exp.HERE/"verification.json").read_bytes())
        self.assertEqual(cert["code"], sha256((exp.HERE/"Measurement.lean").read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
