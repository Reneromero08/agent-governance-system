"""Test paired identifiability, independent geometry, data separation and deployed predictions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_invent
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 constructing a transferable coordinate when existing readings fail
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from collections import Counter
from hashlib import sha256
import json
import unittest

import numpy as np

from census import ACTIVE, EXTRA, enumerate_family, evaluate
from device import CHECK, COUNT, TRAIN, Lab, Sensor, chart, setup
from invent import PROTOCOL, HERE, RECORDS, RESULT, digest, run
from synthesis import Fit, bits, complete, fit, indices, mask_of, pack, resolve, transform


def consistent(support, labels, degree):
    # Row reduction on packet constraints, independently of column fitting.
    permitted = sum(1 << i for i in range(256) if i.bit_count() <= degree)
    pivots = {}
    for x in indices(support):
        row = ACTIVE[x] & permitted
        value = labels >> x & 1
        while row:
            position = row & -row
            if position not in pivots:
                pivots[position] = row, value
                break
            old, rhs = pivots[position]
            row ^= old
            value ^= rhs
        if not row and value:
            return False, None
    return True, len(pivots)


class TestCoordinate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = list(map(json.loads, RECORDS.read_bytes().splitlines()))
        cls.data = json.loads(RESULT.read_bytes())
        cls.extra = json.loads(EXTRA.read_bytes())

    def test_frozen_design(self):
        self.assertEqual(digest(HERE / "PROTOCOL.md"), PROTOCOL)
        self.assertEqual(digest(RECORDS), self.data["records_sha256"])
        self.assertEqual(len(self.rows), COUNT)
        for i, row in enumerate(self.rows):
            self.assertEqual((i, 6300000+1000*i, i % 8, 1+4*i+(i+i//8) % 4, 2+(i//8) % 2),
                             tuple(row[k] for k in ("index", "seed", "k", "delay", "degree")))
            self.assertTrue(row["valid"] and row["correct_roles"])

    def test_basis_and_round_trips(self):
        for i in range(256):
            t = transform(1 << i)
            self.assertEqual(t, evaluate(1 << i))
            self.assertEqual(transform(t), 1 << i)
            self.assertEqual(pack(bits(t)), t)

    def test_identical_familiar_distributions(self):
        for row in self.rows:
            h, truths = chart(row["seed"]+60, row["degree"])
            self.assertEqual(h, int(row["hidden"], 16))
            self.assertEqual(truths, tuple(int(s, 16) for s in row["truth"]))
            a, b, stress = [Sensor(h, f) for f in truths]
            np.testing.assert_array_equal(a.pool[0], b.pool[0])
            np.testing.assert_array_equal(a.pool[0], stress.pool[0])
            np.testing.assert_array_equal(a.pool[1], b.pool[1][::-1])
            self.assertEqual((truths[0] ^ truths[2]).bit_count(), 16)
            self.assertEqual(sum(s.census() for s in (a, b, stress)), 552)

    def test_minimum_degree_and_dimension(self):
        for row in self.rows:
            f = row["full"]
            s, y = (int(f[k], 16) for k in ("support", "labels"))
            self.assertFalse(consistent(s, y, row["degree"]-1)[0])
            self.assertEqual(consistent(s, y, row["degree"]), (True, f["rank"]))
            self.assertTrue(row["prefix"]["passed"])
            self.assertFalse(row["prefix"]["familiar_exact"])
            self.assertFalse(row["shuffled"]["passed"])

    def test_cube_of_answers_and_prediction_axes(self):
        for row, log in zip(self.rows, self.extra["plans"], strict=True):
            tables, hidden = enumerate_family(row)
            chosen = log["chosen"]
            codes = {sum((t >> x & 1) << j for j, x in enumerate(chosen)) for t in tables}
            self.assertEqual(codes, set(range(1 << len(chosen))))
            if row["degree"] == 3:
                # Direct signed inner products without any use of the Hamming spectrum.
                matrix = 1-2*np.array([[t >> x & 1 for x in indices(hidden)]
                                       for t in tables], dtype=np.int16)
                gram = matrix @ matrix.T
                self.assertTrue(np.all(np.diag(gram) == 64))
                self.assertTrue(np.all((gram == -64).sum(axis=1) == 1))
                self.assertTrue(np.all((gram == 0).sum(axis=1) == 126))

    def test_which_hidden_words_become_determined(self):
        # Post-run diagnostic. Follow only actual purchases and retain all
        # answers when a vote misses the threshold.
        correct = Counter()
        failures = Counter()
        for row in self.rows:
            if row["degree"] != 3:
                continue
            tables, hidden = enumerate_family(row)
            pivot = next(indices(int(row["full"]["support"], 16)))
            for j, name in enumerate(("base", "twin", "stress")):
                target = int(row["truth"][j], 16)
                if target >> pivot & 1:
                    target ^= (1 << 256)-1
                live = tables
                for k, (x, ones) in enumerate(row["devices"][name]["queries"], start=1):
                    if max(ones, 256-ones) < 165:
                        break
                    live = [t for t in live if (t >> x & 1) == (ones > 128)]
                    fixed = hidden
                    for t in live:
                        fixed &= ~(t ^ live[0])
                    self.assertEqual((len(live), fixed.bit_count()), (128 >> k, 1 << (k-1)))
                    errors = (target ^ live[0]) & fixed
                    if name == "stress":
                        failures[k] += int(errors != 0)
                    else:
                        self.assertEqual(errors, 0)
                        correct[k] += 1
        self.assertEqual([correct[i] for i in range(1, 8)], [96, 96, 96, 96, 96, 95, 94])
        self.assertEqual([failures[i] for i in range(1, 8)], [0, 0, 4, 7, 12, 26, 48])

    def test_exact_vote_cut_and_bad_inputs(self):
        f = self.rows[3]["full"]
        s, y = (int(f[k], 16) for k in ("support", "labels"))
        model = Fit(s, y, 354, complete(s, y))
        one, zero = next(indices(y)), next(indices(s ^ y))
        for votes in (91, 92, 128, 164, 165):
            answer, log = resolve(model, lambda x: np.array([one]*votes + [zero]*(256-votes)))
            self.assertEqual(log, [(68, votes)])
            self.assertEqual(answer is not None, votes in (91, 165))
            if answer is not None:
                self.assertEqual(transform(answer) >> 68 & 1, int(votes == 165))
        with self.assertRaises(ValueError):
            resolve(model, lambda x: np.full(256, x, dtype=np.uint8))
        with self.assertRaises(ValueError):
            resolve(model, lambda x: np.full(255, one, dtype=np.uint8))
        with self.assertRaises(ValueError):
            model.family.constrain(one, 0)

    def test_measured_example(self):
        replay, receipt = run(3)
        row = self.rows[3]
        self.assertEqual(json.loads(json.dumps(replay)), row)
        self.assertEqual(receipt["pre"], receipt["post"])
        self.assertEqual(receipt["before"], receipt["after"])
        a, b = (row["devices"][k] for k in ("base", "twin"))
        self.assertEqual((a["queries"], b["queries"]), ([[68, 70]], [[68, 185]]))
        for x in range(256):
            p, q, _, r, s, t, u, v = [x >> j & 1 for j in range(8)]
            self.assertEqual((int(a["table"], 16) >> x) & 1,
                             p ^ q ^ r ^ s ^ t ^ (r & v) ^ (u & v))
        for device in (a, b):
            self.assertEqual(device["transfer"]["policies"]["learned"]["choice"], [3, 16])

    def test_disjoint_validation_and_loan(self):
        row, tape, _ = setup(8)
        lab = Lab(row, tape)
        pairs, check = lab.familiar(80, TRAIN), lab.familiar(85, CHECK)
        self.assertEqual(sha256(pairs.tobytes()+check.tobytes()).hexdigest(),
                         self.rows[8]["calibration"])
        model = fit(pairs, check)
        polynomial, queries = resolve(model, lab.buyer(0))
        self.assertEqual(polynomial, int(self.rows[8]["devices"]["base"]["poly"], 16))
        used = {x for x, _ in queries}
        for sealed in (False, True):
            samples = lab.validate(0, used, sealed)
            self.assertFalse(used.intersection(samples[:, 0]))
            self.assertEqual(mask_of(samples[:, 0]) & model.support, 0)
            self.assertEqual(mask_of(samples[:, 1]) & ~model.support, 0)
        with self.assertRaises(ValueError):
            lab.rng(83)
        with self.assertRaises(ValueError):
            lab.buyer(1)(next(indices(model.support)))
        self.assertTrue(lab.randomness.isdisjoint(tape.used))
        receipt = lab.receipt()
        self.assertEqual(receipt["pre"], receipt["post"])
        self.assertEqual(receipt["before"], receipt["after"])

    def test_deployments_and_controls(self):
        missed, stress = [], Counter()
        fresh, totals = Counter(), Counter()
        for row in self.rows:
            dev = row["devices"]
            self.assertFalse(dev["stress"]["passed"])
            stress[dev["stress"]["hidden_correct"]] += 1
            self.assertEqual(dev["base"]["free_zero_correct"] + dev["twin"]["free_zero_correct"], 64)
            expected = [row["k"], row["delay"]]
            for name in ("base", "twin"):
                item = dev[name]
                out = item["transfer"]
                ps = out["policies"]
                self.assertEqual(ps["ceiling"]["choice"], expected)
                self.assertTrue(all(ps[f"tap{i}"]["choice"] is None for i in range(8)))
                self.assertEqual(ps["free_zero"]["choice"],
                                 expected if item["free_zero_correct"] == 64 else None)
                self.assertFalse(item["sealed_passed"])
                totals["purchases"] += len(item["queries"])
                if not item["passed"]:
                    self.assertNotIn("learned", ps)
                    self.assertIsNone(out["forecast"])
                    votes = item["queries"][-1][1]
                    missed.append((row["index"], name, max(votes, 256-votes)))
                    continue
                self.assertTrue(item["exact"])
                self.assertEqual(item["novel_correct"], item["reserved"])
                self.assertEqual(ps["learned"]["choice"], expected)
                self.assertEqual(out["forecast"]["task"], out["forecast"]["measured"])
                totals["novel"] += item["novel_correct"]
                totals["readings"] += ps["learned"]["discovery"] + ps["learned"]["audit"]
                totals["cost"] += ps["learned"]["cost"]
                if row["delay"] > 1:
                    fresh.update(out["forecast"])
                    fresh["devices"] += 1
        self.assertEqual(missed, [(91, "twin", 158), (92, "base", 163)])
        self.assertEqual(stress, {48: 87, 16: 9})
        self.assertEqual(totals, dict(novel=11406, purchases=767, readings=437950, cost=1094805))
        self.assertEqual(fresh, self.data["prediction"]["delayed"])


if __name__ == "__main__":
    unittest.main()
