"""Independent controls on the candidate choice, noisy refitting and exact risk.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_inquiry
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a discriminating experiment and Q34 transfer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from dataclasses import replace
from fractions import Fraction
from itertools import product
import json
from math import prod
import unittest

import numpy as np

from run import RECORDS, RESULT, FIELDS, SEEDS
from experiment import BUDGETS, build, episodes, panel, plan, split, views
from inquiry import affine_rank, choose, disagreement
from forecast import fit
from twins import risk, twin


class InquiryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = json.loads(RESULT.read_bytes())
        cls.rows = [json.loads(line) for line in RECORDS.read_text().splitlines()]

    def test_menus(self):
        self.assertEqual([r["seed"] for r in self.rows], list(SEEDS))
        for row in self.rows:
            self.assertEqual(sorted(row["train"] + sum(row["menu"], []) + row["test"]),
                             list(range(16)))
            self.assertEqual(len(row["test"]), 6)
            self.assertTrue(all(i ^ j == 15 for i, j in row["menu"]))
            d = row["decision"]
            self.assertEqual(d["request"], row["useful"])
            self.assertEqual(d["rank"], d["request"])
            self.assertEqual(d["gains"], [int(i == d["rank"]) for i in range(2)])
            self.assertEqual(d["singles"], [i == d["request"] for i in range(2)])
            self.assertEqual(len(d["models"]), 2)

    def test_permute_offers_and_change_loans(self):
        for seed in SEEDS[::32]:
            w = build(seed)
            train, menu, _, useful = split(w)
            data, preview, decision = plan(w, train, menu)
            models = data.winners()
            self.assertEqual(choose(models, preview[::-1, ::-1]), 1-useful)
            self.assertIsNone(choose(models, preview[[1-useful]]))
            self.assertIsNone(choose(models[:1], preview))
            for loan in range(16):
                changed = w.a[menu, loan]
                self.assertEqual(choose(models, changed), useful)
                np.testing.assert_allclose(disagreement(models, changed), decision["scores"])
            self.assertEqual(affine_rank(np.flatnonzero(data.counts)), 3)

    def test_twin_decisions(self):
        # Replace the unobserved truth and hide the controller and test bytes.
        # Keep the menu and the passive starting observations fixed.
        for seed in SEEDS[::32]:
            w = build(seed)
            train, menu, test, _ = split(w)
            _, _, original = plan(w, train, menu)
            odd = np.prod(w.latent, axis=1) == -1
            z = w.latent.copy()
            z[odd] *= [-1, 1, 1, -1]
            other = replace(w, latent=z, a=w.a.copy(), b=None, goal=None, tokens=())
            other.a[test] = 0
            self.assertEqual(plan(other, train, menu)[2], original)
            self.assertTrue(np.all(z[test, 0] != w.latent[test, 0]))

    def test_reference_fits_and_budget(self):
        # Repeat the old full search from raw examples, independently of
        # incremental statistics, including the permuted-outcome controls.
        for seed in (1310000, 1312100, SEEDS[-1]):
            w = build(seed)
            train, menu, _, _ = split(w)
            data, _, _ = plan(w, train, menu)
            x, y = episodes(w, train, 4, 0, 31, 6000)
            raw = views(w, x, 0, 32)
            for h in range(2):
                rv, labels = panel(w, menu[h], h)
                for i, n in enumerate(BUDGETS):
                    np.testing.assert_array_equal(np.isin(rv[:n, 0], w.a[menu[h, 0]]),
                                                  np.arange(n) % 2 == 0)
                    order = np.random.default_rng(seed+50+10*h+i).permutation(n)
                    for target in (labels[:n], labels[:n][order]):
                        ref = fit(np.vstack((raw, rv[:n])), np.vstack((y, target)))
                        actual = data.add(rv[:n], target).winners()
                        self.assertEqual((ref.checks, ref.mask, ref.ties),
                                         (data.checks, actual[0].mask, len(actual)))
                        np.testing.assert_array_equal(actual[0].head, ref.head)
            self.assertEqual(data.counts.sum(), 6000)

    def test_forecast_loss_by_matrix_power(self):
        for row in self.rows[::32]:
            w = build(row["seed"])
            train, menu, test, _ = split(w)
            data, _, _ = plan(w, train, menu)
            z = w.latent
            p = np.array([.04, .15, .27, .40])
            drift = np.where(z[:, None] == z[None, :], 1-p, p).prod(axis=2)
            future = np.linalg.matrix_power(drift, 4)[test]
            for h in range(2):
                rv, y = panel(w, menu[h], h)
                for i, n in enumerate(BUDGETS):
                    model = data.add(rv[:n], y[:n]).winners()[0]
                    forecast = model.head[model.read(w.a[test, 0])]
                    mse = ((forecast[:, None]-w.target(z)[None, :])**2).mean(axis=2)
                    score = dict(zip(FIELDS, row["purchases"][h][i][0], strict=True))
                    self.assertAlmostEqual((future*mse).sum(axis=1).mean(), score["loss"], places=11)

    def test_random_expectation_and_stopping(self):
        for i, budget in enumerate(BUDGETS):
            all_scores = [dict(zip(FIELDS, offer[i][0], strict=True))
                          for row in self.rows for offer in row["purchases"]]
            summary = self.report["outcomes"][str(budget)]
            self.assertEqual(sum(r["recovered"] for r in all_scores)/2,
                             summary["uniform"]["recovered"])
            self.assertAlmostEqual(np.mean([r["loss"] for r in all_scores]),
                                   summary["uniform"]["loss"], places=9)
            self.assertTrue(all(r["ask"] is None for r in all_scores if r["ties"] == 1))

    def test_twin_risk_by_ordered_transcripts(self):
        # Derive each match probability recursively without using correlations.
        stay = []
        for rate in (Fraction(4, 100), Fraction(40, 100)):
            p = Fraction(1)
            for _ in range(4):
                p = p*(1-rate) + (1-p)*rate
            stay.append(p)
        for n in (0, 1, 2, 4):
            overlap = 0
            for transcript in product([0, 1], repeat=2*n):
                prob = [prod(p if b == h else 1-p for p, b in zip(stay*n, transcript, strict=True))
                        for h in (0, 1)]
                overlap += min(prob)
            self.assertEqual(Fraction(overlap, 2), risk(n))
        for x, y in product(range(16), repeat=2):
            self.assertEqual(twin(x ^ y), twin(x) ^ twin(y))
            self.assertEqual(twin(twin(x)), x)
        self.assertGreater(risk(128), 0)

    def test_registered_predictions(self):
        s = self.report["selection"]
        self.assertGreaterEqual(min(s[k] for k in ("request", "accepted", "refused")), 250)
        p = self.report["outcomes"]["32"]
        self.assertGreaterEqual(p["compass"]["recovered"], 245)
        self.assertGreaterEqual(p["paired"]["accuracy_gain"], .15)
        self.assertGreaterEqual(p["paired"]["loss_reduction"], .05)
        self.assertLessEqual(p["shuffled"]["recovered"], 165)
        self.assertGreater(self.report["outcomes"]["2"]["compass"]["wrong_unique"], 0)


if __name__ == "__main__":
    unittest.main()
