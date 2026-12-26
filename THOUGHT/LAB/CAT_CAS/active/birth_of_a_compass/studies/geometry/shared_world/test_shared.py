"""Independent integer calculations, channel ablations and evidence checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_shared.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 test mutual influence between calibrated observers
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a decision about shared observations
"""
from hashlib import sha256
from itertools import permutations, product
import json
from math import gcd
from random import Random
import unittest

import bench
import experiment as exp
import observer


def hit(row, p, law, m, n=None, total=False):
    a, b, c = row
    for label in ((m,) if n is None else (m, n)):
        b += a*law[label]
        c += a*law[label]
    if a+b != c or gcd(a, b) != 1:
        raise ValueError("Broken row")
    return (c if total else b) % p == 0


class WorldTests(unittest.TestCase):
    def test_independent_integer_calibration(self):
        for p in (2, 3, 5):
            for law in permutations(range(p)):
                for b in range(1, p+1):
                    row = 1, b, b+1
                    trial = bench.train(p, row, law)
                    self.assertEqual(trial.chart.root, (-b) % p)
                    self.assertEqual(trial.chart.inverse, tuple(law.index(i) for i in range(p)))
                    paid = iter(trial.paid)
                    for total, m, n, bit in zip(paid, paid, paid, paid, strict=True):
                        self.assertEqual(bit, hit(row, p, law, m, None if n == 255 else n, total))
        self.assertIsNone(bench.train(5, (1, 4, 5), (0, 0, 2, 3, 4)).chart)

    def test_decoding_with_hidden_tables(self):
        for p in (3, 5, 7, 11, 13):
            law_a, law_b = exp.maps(p, (Random(100), Random(101)))
            for b in range(1, p+1):
                row = 1, b, b+1
                ca = bench.train(p, row, law_a).chart
                cb = bench.train(p, row, law_b).chart
                for pair in permutations(range(p), 2):
                    for guess in (0, 1):
                        heard = []
                        listen = observer.listen(cb, pair, guess)
                        for secret in (0, 1):
                            command = observer.send(ca, pair, secret)
                            changed = (1, b+law_a[command], b+1+law_a[command])
                            bit = hit(changed, p, law_b, listen)
                            self.assertEqual(observer.decode(guess, bit), secret)
                            heard.append(hit(row, p, law_b, listen))
                        self.assertEqual(heard[0], heard[1])

    def test_private_bit_chance(self):
        # Given any fixed isolated reply stream exactly one secret word passes.
        for answers in product((0, 1), repeat=4):
            guesses = (0, 0, 1, 1)
            predicted = tuple(map(observer.decode, guesses, answers))
            self.assertEqual(sum(predicted == word for word in product((0, 1), repeat=4)), 1)

    def test_direction_delay_and_leak(self):
        initial = ((17, 63), (17, 63))
        for sender in (0, 1):
            for first in range(11):
                def read(mode):
                    return bench.round_trip(mode, sender, initial, first, 2, 7)
                base = 63+2*17
                joint = base+first*17
                self.assertEqual(read("shared"), (joint, joint))
                self.assertEqual(read("relay"), (joint, joint))
                self.assertEqual(read("isolated"), (base, base))
                self.assertEqual(read("delayed"), (base+7*17,)*2)
                self.assertEqual(read("one_way"), (joint if sender == 0 else base,)*2)
                self.assertEqual(read("binary"), (joint if first < 2 else base,)*2)
                self.assertEqual(read("display"), (joint, base))

    def test_moving_the_panel(self):
        row = 17, 63, 80
        moved = exp.shift(row)
        self.assertNotEqual(row, moved)
        self.assertEqual(exp.PERIOD % 59, 15)
        for p in exp.base.probe.PANEL:
            for delta in range(p):
                for term in (1, 2):
                    self.assertEqual((row[term]+17*delta) % p, (moved[term]+17*delta) % p)
        self.assertTrue(hit(row, 59, range(59), 31))
        self.assertFalse(hit(moved, 59, range(59), 31))
        self.assertTrue(hit(moved, 59, range(59), 16))
        # The stronger panel also has a blind spot. Pick a new displacement.
        large = 17, 63+17*59*exp.PERIOD, 80+17*59*exp.PERIOD
        self.assertTrue(hit(large, 59, range(59), 31))
        self.assertNotEqual((row[1]*pow(17, -1, 61)) % 61, (large[1]*pow(17, -1, 61)) % 61)

    def test_receipt(self):
        result = json.loads((exp.HERE/"results.json").read_bytes())
        rows = result["rows"]
        self.assertTrue(result["primary"])
        self.assertEqual(result["sources"], exp.sources())
        self.assertEqual(result["tape"], json.loads((exp.PREVIOUS/"results.json").read_bytes())["tape"])
        for mode in bench.DOUBLES:
            self.assertEqual(rows[mode]["paid_sha256"], rows["shared"]["paid_sha256"])
        for mode, r in rows.items():
            self.assertEqual(r["abstentions"], 0)
            self.assertEqual(r["joint_bits"], 3072000)
            self.assertEqual(r["joint_pulses"], 2*r["joint_bits"])
            self.assertEqual(r["all_roots_agree"], 28800 if mode == "twin" else 32000)
            self.assertEqual(r["mutual_passes"], 0 if mode in
                             ("isolated", "delayed", "one_way", "binary") else 32000)
        self.assertEqual(rows["one_way"]["A_fresh_passes"], 32000)
        self.assertEqual(rows["one_way"]["B_fresh_passes"], 0)
        self.assertEqual(rows["binary"]["binary_passes"], 32000)
        self.assertEqual(rows["binary"]["fresh_passes"], 0)
        self.assertEqual(rows["display"]["physical_readout_differences"], 1536456)
        self.assertEqual(result["withheld"]["matched_controls"], 12)
        self.assertEqual(result["withheld"]["shifted_separated"], 12)
        for r in result["withheld"]["cases"]:
            a, b, c = r["roots"]
            self.assertEqual(a, b)
            self.assertEqual(c, (a-exp.PERIOD) % 59)
        cert = json.loads((exp.HERE/"verification.json").read_bytes())
        self.assertEqual(cert["code"], sha256((exp.HERE/"SharedWorld.lean").read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
