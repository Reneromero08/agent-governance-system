"""Check the family of surviving maps, the acquisition budget and the registered controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_hidden
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering which readings can calibrate one another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from fractions import Fraction
from itertools import product
import json
import unittest

import numpy as np

from run import RECORDS, RESULT, static
from certificates import ROLES, risks, unpack
from laboratory import METHODS, phase_meter
from observer import ALL, LIMIT, N, canonical, compatible, infer, purchase, select


class HiddenGroups(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]
        cls.summary = json.loads(RESULT.read_bytes())["summary"]

    def test_census(self):
        self.assertEqual(len(set(ALL)), 203)
        self.assertEqual(static(), dict(partitions=203, mixed=173, pure=30,
                                        possible=[64, 64], ambiguous=64))
        self.assertEqual(compatible(infer([[] for _ in range(N)])), ALL)

    def test_offset_invariance(self):
        for group in ALL:
            codes = [[(x >> i) & 1 for i in range(4)] for x in group]
            for signs in product((0, 1), repeat=N):
                rows = [[bit ^ flip for bit in code] for flip, code in zip(signs, codes)]
                self.assertEqual(infer(rows), group)
                self.assertEqual(infer(rows[::-1]), canonical(reversed(group)))

    def test_compatible_family(self):
        # Enumerate independent splits inside each block using Bell numbers.
        bell = [1, 1, 2, 5, 15, 52, 203]
        for group in ALL:
            count = 1
            for block in set(group):
                count *= bell[group.count(block)]
            family = compatible(group)
            self.assertIn(group, family)
            self.assertIn(tuple(range(N)), family)
            self.assertEqual(len(family), count)
            if select(group, ROLES) is None:
                self.assertTrue(all(select(p, ROLES) is None for p in family))

    def test_probability_by_enumeration(self):
        for width in (1, 2, 3):
            exact, false, pure = Fraction(), Fraction(), 0
            for group in ALL:
                k = len(set(group))
                codes = 2**(width-1)
                for word in product(range(codes), repeat=k):
                    estimate = tuple(word[i] for i in group)
                    if len(set(estimate)) == k:
                        exact += Fraction(1, codes**k)
                    if select(group, ROLES) is None and select(estimate, ROLES) is not None:
                        false += Fraction(1, codes**k)
                pure += int(select(group, ROLES) is None)
            self.assertEqual(risks(width)["expected_exact"], float(exact/len(ALL)))
            self.assertEqual(risks(width)["expected_false_mixed_if_pure"], float(false/pure))

    def test_meter_restores(self):
        signals = np.array(list(product((0, 1), repeat=N)), dtype=np.uint8)
        before = signals.copy()
        measured, receipt = phase_meter(np.random.default_rng(35), signals)
        self.assertEqual(receipt["pre"], receipt["post"])
        self.assertEqual(receipt["cells"], signals.size)
        np.testing.assert_array_equal(signals, before)
        np.testing.assert_array_equal(measured, before)

    def test_charges_and_no_unused_suffix(self):
        def votes():
            yield from [1]*14
            self.fail("Sampled past the first crossing")

        self.assertEqual(purchase(None, None, 72), (None, 72, "no_link"))
        self.assertEqual(purchase((0, 1), [votes(), votes()], 72), (0, 100, "answer"))
        self.assertEqual(purchase((0, 1), [votes(), votes()], LIMIT-14), (None, LIMIT, "cap"))

    def test_blind_splits_and_accounting(self):
        self.assertEqual(len(self.rows), 812)
        for index, row in enumerate(self.rows):
            self.assertEqual(row["seed"], 1610000 + 100*index)
            self.assertEqual(row["learned"], row["roles"])
            self.assertEqual(sorted(sum(row["handles"], []) + row["test"]), list(range(16)))
            self.assertEqual(len(row["test"]), 4)
            streams = [[(int(s, 16) >> i) & 1 for i in range(LIMIT)] for s in row["streams"]]
            for key in METHODS:
                answer, cost, why, estimate, pair, size = row["outcomes"][key]
                if key == "oracle":
                    self.assertEqual(estimate, row["groups"])
                    self.assertEqual(size, 1)
                    paid = 0
                else:
                    ticks = {"pulse4": 4, "pulse8": 8, "assume": 0}.get(key, 12)
                    pulses = unpack(row["pulses"].get(key, row["pulses"]["pulse12"]))
                    self.assertEqual(tuple(estimate), infer([r[:ticks] for r in pulses]))
                    self.assertEqual(size, len(compatible(tuple(estimate))))
                    paid = N*ticks
                self.assertEqual(tuple(pair) if pair else None, select(estimate, row["learned"]))
                self.assertEqual((answer, cost, why), purchase(pair, streams, paid))
                self.assertLessEqual(cost, LIMIT)

    def test_registered_predictions(self):
        main = self.summary["all"]["pulse12"]
        yes = self.summary["mixed"]["pulse12"]
        no = self.summary["pure"]["pulse12"]
        self.assertGreaterEqual(main["exact"]/main["n"], .97)
        self.assertGreaterEqual(main["classification"]/main["n"], .98)
        self.assertGreaterEqual(no["withheld"]/no["n"], .95)
        self.assertGreaterEqual(yes["correct"]/yes["n"], .80)
        self.assertLessEqual(yes["wrong"]/yes["n"], .01)
        self.assertGreater(yes["correct"], self.summary["mixed"]["assume"]["correct"])
        self.assertGreaterEqual(self.summary["all"]["independent"]["withheld"]/main["n"], .98)
        wrong = self.summary["all"]["permuted"]["wrong"]
        self.assertGreaterEqual(wrong, 5*main["wrong"])
        self.assertGreaterEqual(wrong/main["n"], .05)

    def test_counterfactual_forecast(self):
        # On a pure partition, change which forecast is true and flip
        # just disagreement groups. Compensate in the private offsets.
        # This preserves every noiseless task bit and every pulse.
        ambiguous = impossible = 0
        for r in self.rows:
            estimate = tuple(r["outcomes"]["pulse12"][3])
            family = compatible(estimate)
            roles = r["learned"]
            options = {select(p, roles) is not None for p in family}
            self.assertIn(False, options)
            ambiguous += len(options) == 2
            impossible += options == {False}
            if r["solvable"]:
                continue
            flip = np.array(r["flips"])
            role = np.array(roles)
            other = flip ^ role
            for g in set(r["groups"]):
                self.assertEqual(len(set(other[np.array(r["groups"]) == g])), 1)
            task = np.array(r["first"]) < 0
            np.testing.assert_array_equal(task ^ flip, (task ^ role) ^ other)
            tape = np.array(unpack(r["pulses"]["pulse12"]))
            # Construct one realization with every group pulse starting at 0.
            offsets = tape[:, 0] ^ flip
            pulse = tape ^ tape[:, :1]
            for g in set(r["groups"]):
                members = pulse[np.array(r["groups"]) == g]
                self.assertTrue((members == members[0]).all())
            np.testing.assert_array_equal(pulse ^ (other ^ offsets ^ role)[:, None], tape)
        self.assertEqual((impossible, ambiguous), (119, 693))

    def test_false_link_and_corruption(self):
        wrong = [r for r in self.rows if not r["solvable"] and r["outcomes"]["pulse12"][4]]
        self.assertEqual([r["seed"] for r in wrong], [1688500])
        row = wrong[0]
        answer, _, _, _, (i, j), _ = row["outcomes"]["pulse12"]
        self.assertNotEqual(row["groups"][i], row["groups"][j])
        self.assertEqual(row["flips"][i], row["flips"][j])
        self.assertTrue(row["scores"][answer][0])
        self.assertEqual(self.summary["mixed"]["noisy"]["reasons"]["no_link"], 156)


if __name__ == "__main__":
    unittest.main()
