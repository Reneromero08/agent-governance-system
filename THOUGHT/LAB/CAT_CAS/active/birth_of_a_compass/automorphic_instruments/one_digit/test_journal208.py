"""Check first-pass restart and rejection of changed input and output records.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_journal208.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from io import BytesIO
import unittest

from direct208 import entry, read


class Journal(unittest.TestCase):
    def setUp(self):
        self.forms = {i: dict(index=i, value=i+2) for i in (0, 1)}
        self.rows = {i: dict(index=i, searches=[1, 2], ratios=[[], []]) for i in self.forms}
        self.lines = [entry("first", v, self.rows[k]) for k, v in self.forms.items()]

    def test_resume(self):
        saved = read(BytesIO(self.lines[1]), "first", self.forms)
        self.assertEqual(saved, {1: self.rows[1]})
        self.assertEqual(read(BytesIO(b"".join(self.lines[::-1])), "first", self.forms), self.rows)

    def test_new_references(self):
        changed = dict(self.forms)
        changed[0] = dict(index=0, value=88)
        for key, forms in (("second", self.forms), ("first", changed)):
            with self.assertRaises(ValueError):
                read(BytesIO(self.lines[0]), key, forms)

    def test_wrong_result(self):
        for line in (self.lines[0]*2, self.lines[0][:-1], self.lines[0].replace(b"[1,2]", b"[1,3]")):
            with self.assertRaises(ValueError):
                read(BytesIO(line), "first", self.forms)


if __name__ == "__main__":
    unittest.main()
