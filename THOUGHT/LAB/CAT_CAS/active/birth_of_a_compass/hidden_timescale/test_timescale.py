"""Check lag evidence by enumeration, trace isolation, timing controls and exact replay counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_timescale
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning the time separation of informative interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from fractions import Fraction
from itertools import product
import json
import unittest

import numpy as np

from observer_time import (CUTOFF, DELAYS, HIT, LOOKS, MISS, PARITY, RATIO, STEP, SUBSETS,
                           assess, checkpoint, predict, residuals, scores, survivors, weights)
from time_world import (BALANCED, CHECKS, CONTROLS, COUNT, FOCUS, design, interleave,
                        setup, unpack)
from timescale import RECORDS, RESULT, digest
from revisit import EXTRA, task_family, wide


def brute_force(word, n, d):
    """Enumerate every possible latent sign at every time, with no filter."""
    total = 0
    for hidden in product(range(2), repeat=n):
        mass = 1
        for t, current in enumerate(hidden):
            mass *= 8 if t < d else (15 if current == hidden[t-d] else 1)
            mass *= HIT if current == ((word >> t) & 1) else MISS
        total += mass
    return total


class TimingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]
        cls.data = json.loads(RESULT.read_bytes())

    def test_complete_design(self):
        self.assertEqual(len(self.rows), COUNT)
        self.assertEqual(self.data["records_sha256"], digest(RECORDS))
        self.assertEqual(self.data["valid"], COUNT)
        for i, row in enumerate(self.rows):
            self.assertEqual((row["seed"], row["k"], row["d"]), design(i))
            self.assertTrue(row["correct_roles"] and row["slow"])
            self.assertEqual(len(row["trace"]), 512)
            self.assertEqual(len(row["validation"]), 384)
            self.assertEqual(set(row.get("controls", {})), set(CHECKS) if i < CONTROLS else set())
        for rows, lags, size in ((self.rows[:BALANCED], DELAYS, 2), (self.rows[BALANCED:], FOCUS, 32)):
            counts = Counter((r["k"], r["d"]) for r in rows)
            self.assertEqual(counts, {pair: size for pair in product(SUBSETS, lags)})

    def test_interleaved_lanes(self):
        for d in (1, 2, 7, 100, 128, 129, 600):
            draws = np.random.default_rng(801).integers(16, size=512, dtype=np.uint8)
            expected = []
            for t, x in enumerate(draws):
                expected.append(int(x % 2) if t < d else expected[t-d] ^ int(x == 0))
            self.assertEqual(interleave(801, d, 512).tolist(), expected)

    def test_exact_likelihoods(self):
        self.assertEqual(2*MISS, 25**4 - 23**4)
        for n in range(1, 7):
            mass = [weights(word, n) for word in range(1 << n)]
            for word, values in enumerate(mass):
                for d in range(1, n+1):
                    self.assertEqual(values[d-1], brute_force(word, n, d))
                self.assertEqual(set(values[n-1:]), {(STEP//2)**n})
            for column in zip(*mass, strict=True):
                self.assertEqual(sum(column), STEP**n)

    def test_repeat_score_and_balance(self):
        for k, h, base in product(SUBSETS, SUBSETS, range(2)):
            z = residuals([(x, base ^ PARITY[k][x]) for x in SUBSETS])[h]
            self.assertEqual(z.bit_count(), 8*base if k == h else 4)
        for n in range(1, 9):
            calculated = [scores(z, n) for z in range(1 << n)]
            for j in range(1, n+1):
                for z, row in enumerate(calculated):
                    r = sum(((z >> t) ^ (z >> (t-j))) % 2 == 0 for t in range(j, n))
                    self.assertEqual(row[j-1], 3**r * 2**j)
                self.assertEqual(sum(row[j-1] for row in calculated), 4**n)
        self.assertLess(Fraction(8*128, CUTOFF) + Fraction(127, RATIO), Fraction(1, 100))

    def test_causality_and_freezing(self):
        row = self.rows[1002]
        trace = unpack(row["trace"])
        stream = iter(trace)
        result = assess(stream, LOOKS[:2])
        self.assertEqual(next(stream), trace[128])
        self.assertEqual(result["128"]["joint"][:2], (2, 18))
        self.assertEqual(assess(trace)["512"]["joint"], result["128"]["joint"])
        self.assertEqual(checkpoint(trace[:256])["joint"][:2], (2, 126))
        self.assertEqual(survivors(residuals(trace[:128])[2], 128), (18,))
        self.assertEqual(survivors(residuals(trace[:256])[2], 256), (126,))
        for example in self.rows[::151]:
            trace = unpack(example["trace"])
            history = assess(trace)
            self.assertEqual(json.loads(json.dumps(history)), example["decisions"])
            for rules in history.values():
                for c in rules.values():
                    self.assertEqual(c.cost, sum(1+x.bit_count() for x, _ in trace[:c.readings]))

    def test_meter_twins_and_clock(self):
        row, tape, _ = setup(5)
        panels = dict(tape.controls(row["k"]))
        self.assertEqual(tape.start, tape.banks)
        for t, ((x, y), (_, z)) in enumerate(zip(panels["clock_fixed"], panels["clock_random"], strict=True)):
            self.assertEqual((x, y), (t % 8, z))
        for name, panel in panels.items():
            self.assertEqual(panel, unpack(self.rows[5]["controls"][name]))
        self.assertEqual(task_family((5, 7), True), ((5, 7),))
        self.assertEqual(len(task_family((5, 7), False)), 1024)
        self.assertIn((0, 7), task_family((5, 7), False))
        with self.assertRaises(ValueError):
            tape.events(100, 7)
        with self.assertRaises(ValueError):
            tape.random(90)

    def test_holdout(self):
        totals = Counter()
        for row in self.rows[:BALANCED]:
            k, d = row["decisions"]["256"]["joint"][:2]
            if row["d"] == 1 or d is None:
                continue
            examples = unpack(row["validation"])
            for label, lag in (("chosen", d), ("adjacent", 1), ("double", 2*d)):
                for t in range(128):
                    x, y = examples[t]
                    u, v = examples[t+lag]
                    totals[label] += int(((x ^ u) & k).bit_count() % 2 == (y ^ v))
            totals["pairs"] += 128
        observed = self.data["validation"]["delayed"]["all"]
        for k, n in totals.items():
            self.assertEqual(observed[k], n)
        self.assertEqual(totals["pairs"], 199680)
        choice = assess(unpack(self.rows[1002]["trace"]))["256"]["joint"]
        with self.assertRaises(ValueError):
            predict(choice, [0]*100)

    def test_ledger(self):
        for panel in self.data["summary"].values():
            for n, by_rule in panel.items():
                for value in by_rule.values():
                    self.assertEqual(value["worlds"], value["right"]+value["wrong"]+value["withheld"])
                    self.assertEqual(value["withheld"], sum(value[k] for k in
                                     ("setup", "no_mask", "multiple_masks", "unresolved_delay")))
                    self.assertLessEqual(value["mean_cost"], 4*int(n))
        for n in map(str, LOOKS):
            rows = self.data["delay_profile"]
            counts = [sum(column) for column in zip(*(r[n] for r in rows.values()), strict=True)]
            tab = self.data["summary"]["balanced"][n]["joint"]
            self.assertEqual(counts, [tab[k] for k in ("right", "wrong", "withheld")])
        last = {k: v["512"]["joint"] for k, v in self.data["summary"].items()}
        self.assertEqual(last["clock_fixed"]["multiple_masks"], 389)
        self.assertEqual(last["clock_random"]["false_contact"], 0)
        self.assertEqual(last["clock_random"]["wrong"], 19)
        self.assertEqual(last["proxy"]["false_contact"], 509)

    def test_exploratory_extension(self):
        followup = json.loads(EXTRA.read_bytes())
        self.assertEqual(digest(RESULT), followup["primary_sha256"])
        self.assertEqual(followup["expanded_512"]["outside"], dict(right=510, wrong=0, held=2))
        self.assertEqual(followup["expanded_512"]["flat"]["held"], CONTROLS)
        for row in self.rows[:4]:
            self.assertIsNone(wide(unpack(row["controls"]["flat"])))
            self.assertEqual(wide(unpack(row["controls"]["outside"])), (row["k"], 129))


if __name__ == "__main__":
    unittest.main()
