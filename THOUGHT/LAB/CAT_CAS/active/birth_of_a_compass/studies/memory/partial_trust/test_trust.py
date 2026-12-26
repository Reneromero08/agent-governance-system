"""Test the information boundary, scalar coupling, error decomposition and preregistered outcomes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_trust
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 measuring residual reliability after contradictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from fractions import Fraction
import json
import unittest

from surfaces import RECORDS, alternatives, buyer, experiment, plan, view
from beliefs import BASE, Forecast, update
from tracker import MODES, ODDS, forecast, initialize, learn, reference, refresh
from scoring import SCALE, score
from diagnostic import observation_gain
from trust import RESULT


def probabilities(prediction):
    return [Fraction(n, prediction.denominator) for n in prediction.numerators]


class Tests(unittest.TestCase):
    def setUp(self):
        self.rules = tuple(experiment(600, 40)[1])
        self.warm = update(BASE, self.rules, 3, 1)
        self.ref = reference(self.warm)

    def test_one_check(self):
        ask = buyer({"zero": [64]*64}, 1)
        self.assertRaises(ValueError, ask, 16)
        self.assertEqual(ask(0), 192)
        self.assertRaises(ValueError, ask, 1)

    def test_rate_grid(self):
        self.assertEqual(sum(ODDS), 16*16)
        self.assertFalse(set(ODDS).intersection(range(0, 33, 2)))
        self.assertEqual(ODDS, tuple(32-n for n in reversed(ODDS)))

    def test_equal_initial_predictions(self):
        values = []
        for m in ("current", "decoy", "partial"):
            w = initialize(m, self.warm)
            self.assertEqual(sum(w), sum(self.warm))
            self.assertEqual(sum(refresh(m, w)), 4096*sum(w))
            values.append(probabilities(forecast(m, w, self.rules, self.ref).prediction))
        self.assertEqual(values[0], values[1])
        self.assertEqual(values[0], values[2])

    def test_repeated_hits_and_misses(self):
        estimates = []
        for flip in (0, 1):
            w = initialize("rate", self.warm)
            for _ in range(10):
                d = forecast("rate", w, self.rules, self.ref)
                w = learn("rate", d, self.rules, self.ref, 0, (self.rules[self.ref] & 1) ^ flip)
            estimates.append(Fraction(sum(n*x for n, x in zip(ODDS, w, strict=True)), 32*sum(w)))
        self.assertGreater(estimates[0], Fraction(4, 5))
        self.assertEqual(sum(estimates), 1)

    def test_exact_permutation_coupling(self):
        p = plan(600)
        words, q, k = alternatives(600, 40, self.rules, p)
        a, b, alt = (words[name] for name in ("stable", "replace", "shuffle"))
        self.assertEqual((a ^ b).bit_count(), (a ^ alt).bit_count())
        self.assertEqual((a >> q & 1, b >> q & 1), (a >> k & 1, alt >> k & 1))
        d = forecast("rate", initialize("rate", self.warm), self.rules, p["a"])
        self.assertEqual(learn("rate", d, self.rules, p["a"], q, b >> q & 1),
                         learn("rate", d, self.rules, p["a"], k, alt >> k & 1))

    def test_exceptions_and_return(self):
        p = plan(600)
        for i in [p["start"]-1, p["start"], p["back"]]:
            words, _, _ = alternatives(600, i, self.rules, p)
            a = words["stable"]
            for arm, n in zip(("two", "four", "six", "eight", "fourteen"), [2, 4, 6, 8, 14], strict=True):
                self.assertEqual((a ^ words[arm]).bit_count(), n if i >= p["start"] else 0)
                self.assertEqual(words[arm].bit_count(), 8)
            if i >= p["back"]:
                self.assertEqual(words["replace"], words["shuffle"])
                self.assertEqual(words["step"], words["eight"])

    def test_survival_decomposition(self):
        pred = Forecast((7,)*16, 8)
        totals, low = score(pred, 0x3fff, 0xffff)
        self.assertFalse(low)
        self.assertEqual(totals["mse"], 0)
        self.assertEqual(totals["brier"], totals["floor"])
        self.assertEqual(totals["brier"], 7*SCALE//64)

    def test_paid_gain_estimates_full_gain(self):
        word, anchor = self.rules[4], self.rules[80]
        pred = Forecast(tuple(range(16)), 16)
        mean = sum(observation_gain(pred, anchor, j, word >> j & 1) for j in range(16))/16
        c, _ = score(pred, word, anchor)
        self.assertLessEqual(abs(mean*SCALE-(c["floor"]+c["mse"]-c["brier"])), 2)

    def test_no_location_gain_when_flat(self):
        w = initialize("rate", self.warm)
        d = forecast("rate", w, self.rules, self.ref)
        w = learn("rate", d, self.rules, self.ref, 4, 0)
        pred = forecast("rate", w, self.rules, self.ref).prediction
        for j in range(16):
            for y in range(2):
                self.assertEqual(observation_gain(pred, self.rules[self.ref], j, y), 0)

    def test_held_out_invariants(self):
        d = json.loads(RESULT.read_bytes())
        self.assertEqual(d["scores"]["replace"]["rate"], d["scores"]["shuffle"]["rate"])
        self.assertEqual(d["counts"]["paired_sensors"], d["counts"]["paired_learned"])
        self.assertEqual(d["counts"]["purchases"], 32*80*9)
        self.assertEqual(set(d["scores"]["primary"]), set(MODES))
        for area in d["scores"].values():
            for row in area.values():
                self.assertEqual(row["confident_correct"]+row["confident_wrong"]+row["abstain"],
                                 row["devices"]*16)

    def test_worked_pair(self):
        rows = list(map(json.loads, RECORDS.read_bytes().splitlines()[:47]))
        for arm, key, expected in [("replace", "q", "0011100011110001"),
                                   ("shuffle", "mapped", "1101100011110001")]:
            w = BASE
            hits = []
            for i, row in enumerate(rows):
                rules = tuple(experiment(600, i)[1])
                self.assertEqual(row["public"], view(row))
                if i == 16:
                    ref = reference(w)
                    w = initialize("partial", w)
                if i >= 16:
                    decision = forecast("partial", w, rules, ref)
                if i == 46:
                    p = decision.prediction
                    self.assertEqual("".join(str(int(2*n >= p.denominator)) for n in p.numerators), expected)
                    break
                j = row[key]
                y = int(buyer(row, row["truth"][arm])(j) >= 144)
                if i >= 33:
                    hits.append(str(int((rules[ref] >> j & 1) == y)))
                w = (update(w, rules, j, y) if i < 16 else
                     learn("partial", decision, rules, ref, j, y))
            self.assertEqual("".join(hits), "1110011011100")


if __name__ == "__main__":
    unittest.main()
