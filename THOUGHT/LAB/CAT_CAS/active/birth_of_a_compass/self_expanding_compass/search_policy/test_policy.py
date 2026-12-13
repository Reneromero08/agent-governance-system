"""Negative controls for the native search reader and independent scorer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover search policies by editing inherited weights
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated finite paid support queries
"""
import unittest
from unittest.mock import patch

from lineage import BASE, checked, decode
from agenda import read
from market import Bench, Device
from search_policy.acquire import study
from search_policy.checkpoint import certify, reopen
from search_policy.editor import infer
from search_policy.remote import instrument
from search_policy.score_policy import TRIALS, audit, reference
from search_policy.transfer_policy import PIN


class SearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (BASE/"candidate.holo").read_bytes()
        cls.proposal = decode(cls.raw)["geometry"]["coordinates"]["proposal"]
        cls.policy = cls.proposal["policy"]
        cls.episode = checked("trials.json", TRIALS)
        cls.case = cls.episode["cases"][0]
        cls.ref = reference(cls.case)

    def test_quiet_reader(self):
        b = Bench([(Device([1, 2, 3], 1, 2), 0)], 65534)
        with patch("search_policy.acquire.fit", side_effect=AssertionError("Unnecessary update")):
            self.assertFalse(study(b, b, 65534, 0x6666, {})["trigger"])

    def test_corruption(self):
        with self.assertRaisesRegex(ValueError, "Wrong external pin"):
            reopen(self.raw+b" ", PIN)
        with self.assertRaisesRegex(ValueError, "Lost inherited"):
            infer(self.proposal["weights"], 0)
        broken = dict(self.proposal["weights"], **{"head.weight": "00"*8})
        with self.assertRaisesRegex(ValueError, "Damaged native"):
            infer(broken, 0x6666)

    def test_proof_binding(self):
        forecast, order = self.policy
        for p in ((forecast ^ 1, order), (forecast, order[::-1]), (forecast, [0]*16)):
            with self.assertRaisesRegex(ValueError, "Uncertified"):
                certify(p)

    def test_no_secret_metadata(self):
        for args in (dict(rows=[1]), dict(tags=[-1]), dict(phase=1), dict(budget=True)):
            msg = dict(dict(tags=[0], budget=5), **args)
            with self.assertRaisesRegex(ValueError, "Unauthorized"):
                instrument(msg, 65534, 0x6666, self.policy)

    def test_exhaustion(self):
        m = Device([1]*5, 83, 0).ticket(0)
        r = read(m.open(), 65534, 0x6666, self.policy)
        self.assertEqual((r["status"], r["balance"], r["family"], r["words"]),
                         ("unknown", 0, [], []))
        self.assertIsNone(r["trace"][-1][2])
        with self.assertRaisesRegex(ValueError, "Invalid purchase"):
            m.request(1)

    def test_repeated_buttons(self):
        for n in range(2, 11):
            d = Device([3]*n, 309+n, 1 << n)
            r = read(d.ticket(2).open(), 65534, 0x6666, self.policy)
            self.assertEqual(len(r["leaves"]), n-1)
            self.assertEqual(r["family"], [m for m in range(1 << n) if m.bit_count() == 2])

    def test_bad_account(self):
        first = self.episode["edited"][0]
        audit(self.case, self.ref, 0, first, self.policy)
        for i in range(5):
            trace = [list(t) for t in first["trace"]]
            trace[0][i] = 0 if i != 0 else 1
            with self.assertRaises(ValueError):
                audit(self.case, self.ref, 0, dict(first, trace=trace), self.policy)
        with self.assertRaises(ValueError):
            audit(self.case, self.ref, 0, dict(first, balance=-1), self.policy)
        with self.assertRaises(ValueError):
            audit(self.case, self.ref, 0, dict(first, words=[[0]]), self.policy)


if __name__ == "__main__":
    unittest.main()
