"""Falsify claimed separation, tape receipts, price compliance and code admission.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover what to measure to learn a new decision rule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite public calibration laws and reversible four-frame software decks
"""
import unittest
from random import Random

from inquiry_base import HOME, FIRST, SOURCE, digest
from inquiry_core import BASE, encode, reopen, unpack
from inquiry_update import probe
from panels_inquiry import draw
from plan_inquiry import Planner, decide, menu
from meter_inquiry import acquire, deploy
from audit_inquiry import dictionary, replay


class InquiryTests(unittest.TestCase):
    def test_disappearing_frame_and_constructed_taps(self):
        w = draw(1, 6793304)
        live = list(range(len(w.roles)))
        self.assertFalse(Planner(menu(w)).build(BASE, ())["success"])
        discovery = probe(w, live, ())
        self.assertEqual(discovery["orbit"], [1,1,1,1])
        self.assertEqual(set(discovery["readings"]), {-128,128})
        self.assertEqual(dictionary(w, False), [(i,m,c,list(v)) for i,m,c,v in menu(w).questions])

    def test_orientation_and_uncompute_every_parity(self):
        w = draw(2, 6793305)
        rng = Random(8813)
        deck = w.decks[0][0]
        for mask in range(1, 256):
            total = sum((-1)**((i&mask).bit_count()) for i in range(256) if deck>>i & 1)
            for loan in [0, (1<<128)-1, rng.getrandbits(128)]:
                value, stamp = acquire(deck, mask, loan)
                self.assertEqual(stamp, digest(loan.to_bytes(16, "big")))
                self.assertEqual(value, total)

    def test_context_ambiguity(self):
        self.assertIsNone(decide([(1,2),(1,3)], [0,1]))
        self.assertEqual(decide([(1,2),(2,3)], [0,1]), [(1,2),(2,3)])
        self.assertEqual(decide([(1,2),(1,2)], [0,1]), [(1,2)])

    def test_corruption(self):
        with self.assertRaisesRegex(ValueError, "Invalid external pin"):
            reopen((HOME/SOURCE).read_bytes()+b" ", FIRST)
        malformed = encode(BASE, ())
        malformed[-1] = 2
        with self.assertRaisesRegex(ValueError, "Illegal"):
            unpack(malformed)

    def test_budget_and_receipt(self):
        w = draw(3, 6793306)
        opts = dictionary(w, False)
        grant = ((1,1,1,1),)
        plan = Planner(menu(w)).build((0,1,-1,1), grant)
        addresses = [s[:3] for s in opts]
        report = deploy(w, addresses, plan, "proof")
        self.assertEqual(replay(w, opts, plan, report, "proof", False), 2)
        with self.assertRaisesRegex(ValueError, "Mismatched cold"):
            replay(w, opts, plan, dict(report,receipt="bad"), "proof", False)
        with self.assertRaisesRegex(ValueError, "Exceeded"):
            deploy(w, [(k,m,3) for k,m,c in addresses], plan, "proof")
        with self.assertRaisesRegex(ValueError, "Old access"):
            replay(w, opts, plan, report, "proof", True)


if __name__ == "__main__":
    unittest.main()
