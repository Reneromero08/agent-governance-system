"""Probe accidental channels, forged confirmations, damage, flat responses and replay refusal.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a joint phase observation from measured ambiguities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible two-frame software decks with exact histograms
"""
import unittest

from base_joint import HERE, BOOK, check, decode, digest
from instrument import Reader, parity
from seal_joint import reopen
from wave_certificate import source
from wave_readout import Aperture, atlas, readout, signs, stimulus
from audit_deck import members, predict


class Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = (HERE/"reader.holo").read_bytes()
        c = decode(cls.raw)["geometry"]["coordinates"]
        cls.bits = signs(readout(Aperture.reopen(c["weights"]), stimulus(c["summary"]["bank"]))[87:])
        cls.reader = Reader(0x6666, cls.bits)

    def test_tamper(self):
        with self.assertRaisesRegex(ValueError, "external pin"):
            reopen(self.raw+b" ", digest(self.raw))
        damaged = self.bits.copy()
        damaged[1, 0] *= -1
        with self.assertRaisesRegex(ValueError, "emitted spectrum"):
            source(damaged)
        with self.assertRaisesRegex(ValueError, "Ambiguous"):
            atlas(self.bits*0+1)

    def test_two_indistinguishable_decks(self):
        for mask in BOOK[1]:
            different = []
            for sign in range(2):
                deck = members(mask, sign)
                self.assertFalse(any(predict(deck, parity(q)) for q in BOOK[0]))
                different.append(tuple(predict(deck, v) for v in self.reader.probes))
            self.assertNotEqual(*different)

    def test_wrong_law_or_confirmation(self):
        deck = members(BOOK[0][0], 0)
        def buy(slot, table):
            return predict(deck, table)
        self.assertEqual(self.reader.calibrate(1, [0, 1], buy)["status"], "unknown")
        def forge(slot, table):
            return buy(slot, table) if table in self.reader.probes else -128
        self.assertEqual(self.reader.calibrate(0, [0, 1], forge)["status"], "unknown")
        # An injective rotation cannot map both cues to the same mask.
        self.assertIsNone(self.reader.calibrate(0, [0, 1], buy)["rule"])

    def test_no_guess_or_reuse(self):
        unknown = self.reader.calibrate(1, [0, 2], lambda slot, v: 999)
        with self.assertRaisesRegex(ValueError, "Not certified"):
            self.reader.follow(unknown, [3, 4], None)
        with self.assertRaisesRegex(ValueError, "Invalid calibration"):
            self.reader.calibrate(1, [0, 3], None)
        valid = self.reader.calibrate(0, [0, 1],
                   lambda slot, v: predict(members(BOOK[0][slot], slot), v))
        self.assertEqual(valid["rule"], 0)
        with self.assertRaisesRegex(ValueError, "Old cue"):
            self.reader.follow(dict(valid, family=0), [1, 3], None)


if __name__ == "__main__":
    unittest.main()
