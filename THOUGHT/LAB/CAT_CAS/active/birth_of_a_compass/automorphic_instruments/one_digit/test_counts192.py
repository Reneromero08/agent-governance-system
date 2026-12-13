"""Check short wave signatures and corrupt each of the three available lengths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score192.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 reject impossible prime weights before buying precision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from copy import deepcopy
import unittest

from band192 import check
from counts192 import Enclosure, short


class ShortPackets(unittest.TestCase):
    def test_short(self):
        lengths = []
        for item in check("predictions.json")["outcomes"]:
            cert = item["screen"]
            n = cert["count"]
            if n is None or not 0 < n < 4:
                continue
            lengths.append(n)
            wave = Enclosure(item["b"])
            isolated = item["triple"]
            self.assertEqual(len(short(wave, cert, isolated)), n)
            missing = deepcopy(isolated)
            missing["roots"].pop()
            with self.assertRaisesRegex(ValueError, "Missing root"):
                short(wave, cert, missing)
            changed = deepcopy(isolated)
            changed["roots"][0] += .001
            with self.assertRaisesRegex(ValueError, "Reported rounding"):
                short(wave, cert, changed)
            swapped = deepcopy(cert)
            next(leaf for leaf in swapped["leaves"] if leaf[2] == 1)[2] = 0
            with self.assertRaisesRegex(ValueError, "Wrong leaf verdict"):
                short(wave, swapped, isolated)
        self.assertEqual(set(lengths), {1, 2, 3})


if __name__ == "__main__":
    unittest.main()
