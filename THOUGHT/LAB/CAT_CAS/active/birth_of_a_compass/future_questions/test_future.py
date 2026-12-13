"""Finite counterexamples, cost conventions, observation limits and regression checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_future.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 forecast the future ambiguity created by a question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: matched interventions in finite reversible sign worlds
"""
from copy import deepcopy
from fractions import Fraction as F
from hashlib import sha256
from itertools import product
import json
import unittest

from branching import HOME, TEST, TRAIN, frozen_policy, paid_only, read
from bank import TEST_IDS, model
from future_bank import IDS
from imagine import next_mask
from ranking import visible, predict, solve
from matched import outcome, SCALE, DEN
from assess import cells
from transfer_clock import check_clock, pack
from CAT_CAS._lib.compass_replay import buyer


class FutureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fit = model()
        cls.data = cells("test")

    def test_no_reused_trajectories(self):
        self.assertFalse(set(TEST) & set(TRAIN))
        self.assertEqual(len(set(range(1900, 1964)) | set(TEST_IDS) | set(IDS)), 224)
        self.assertEqual(len(self.data), 64*9)

    def test_payment_limit(self):
        read_bit = buyer([20]*64, 4)
        self.assertEqual(read_bit(2), 236)
        with self.assertRaises(ValueError):
            read_bit(0)

    def test_redaction_rejects_moved_payment(self):
        with (HOME/"test_paid.jsonl").open() as src:
            ledger = json.loads(next(src))
        encoded = bytearray.fromhex(ledger["paid"])
        encoded[0] ^= 1
        ledger["paid"] = encoded.hex()
        with self.assertRaisesRegex(ValueError, "payment"):
            paid_only(ledger, TEST, frozen_policy(), sha256())

    def test_redaction_rejects_missing_payment(self):
        with (HOME/"test_paid.jsonl").open() as src:
            ledger = json.loads(next(src))
        ledger["paid"] = ledger["paid"][:32]
        with self.assertRaisesRegex(ValueError, "payment"):
            paid_only(ledger, TEST, frozen_policy(), sha256())

    def test_future_not_required(self):
        c = deepcopy(self.data[10])
        base = predict(visible(c), self.fit, "blind")
        for key in ("t", "s", "i", "aliases", "scores", "later", "mask"):
            del c[key]
        self.assertEqual(predict(visible(c), self.fit, "blind"), base)
        self.assertEqual(set(visible(c)), {"d", "x", "q", "challenge", "split"})

    def test_centering_and_cyclic_tie(self):
        row = dict(x=[[73]*5]*16, d=2, q=6)
        chosen, centered = predict(row, self.fit, "error")
        self.assertEqual((chosen, centered), (6, [F(0)]*16))

    def test_reject_negative_curvature(self):
        with self.assertRaises(ValueError):
            solve([[0]*6]*5)

    def test_threshold_boundary(self):
        for r in range(9):
            for d in (1, 2, 3):
                for bits in product([0, 1], repeat=d):
                    k = r
                    for hit in bits:
                        k = k+1 if hit else 0
                    self.assertEqual(k >= r+d, all(bits))

    def test_weighted_score_does_not_include_pivot(self):
        # One live error and one archive error, each wrong on all 16 sites.
        path = [(99, (DEN,)*16, 65535, 0, 1), (2, (DEN,)*16, 0, 0, 1),
                (3, (0,)*16, 65535, 0, 1)]
        self.assertEqual(outcome(path, (0, 0, 0), 3), [32*SCALE, 16*SCALE, 1, 2])

    def test_balance(self):
        for mask in range(16):
            cols = tuple([mask]*8 + [15 ^ k for k in range(8)])
            j = next_mask(15, cols, 5)
            self.assertEqual(j.bit_count(), 2)

    def test_clock_ages(self):
        check_clock()
        self.assertEqual(len(pack([0, 1, 2, 3]*24)), 24)
        with self.assertRaises(ValueError):
            pack([4]*96)

    def test_witness_and_transfer(self):
        ex = read("forgetting.json")["example"]
        p, q = ex["alternatives"]
        self.assertEqual(p["immediately"], q["immediately"])
        self.assertNotEqual(p["final"], q["final"])
        self.assertEqual(p["kept_final"], q["kept_final"])
        self.assertEqual(read("clock.json")["counts"]["plans"], 9216)

    def test_registered_results(self):
        report = read("results.json")["criteria"]
        self.assertTrue(report["blind"]["predicts"])
        self.assertFalse(report["blind"]["joint"] or report["error"]["joint"])
        probe = read("probe_results.json")
        self.assertEqual(probe["tied"]["passed"], {"simulated": True, "fewest": True, "added_value": False})
        self.assertFalse(any(probe["free"]["passed"].values()))


if __name__ == "__main__":
    unittest.main()
