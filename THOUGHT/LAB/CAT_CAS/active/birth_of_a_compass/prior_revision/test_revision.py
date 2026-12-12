"""Check purchase isolation, probability arithmetic, timing and the matched limit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_revision
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing and revising learned preferences across equivalent sensor fits
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from fractions import Fraction
import json
import unittest

from beliefs import BASE, MASK, Forecast, mix, predict, take, translations, update, visible, vote
from crosscheck import degree_five
from revision import RECORDS, RESULT, digest
from scores import SCALE, measures, streak, tails
from shift_world import Panel, counterpart, experiment, plan


class Tests(unittest.TestCase):
    def setUp(self):
        self.public, self.library, self.q, _, self.rng = experiment(1, 17)
        self.rules = translations(self.public)
        self.zero = [70]*64
        self.one = [186]*64

    def test_input_limits(self):
        for n in (-1, 257):
            self.assertRaises(ValueError, vote, n)
        self.assertEqual([vote(n) for n in (112, 113, 143, 144)], [0, None, None, 1])
        self.assertRaises(ValueError, visible, [0]*49)
        self.assertIsNone(visible([112]*47+[120]))
        self.assertEqual(visible([144]*48), 2**48-1)

    def test_single_purchase(self):
        buy = Panel((self.zero, self.one), 1).buyer()
        self.assertRaises(ValueError, buy, 16)
        self.assertEqual(buy(0), 186)
        self.assertRaises(ValueError, buy, 0)
        self.assertRaises(ValueError, buy, 1)

    def test_equal_degree_and_equal_priors(self):
        self.assertEqual(len(set(self.rules)), 96)
        self.assertEqual(list(self.rules), self.library)
        self.assertTrue(all(degree_five(self.public | (w << 48)) for w in self.rules))
        forecasts = predict(BASE, self.rules)
        self.assertEqual(forecasts.numerators, (forecasts.denominator//2,)*16)
        self.assertEqual(forecasts.dispute(), 0)

    def test_mass(self):
        w = update(BASE, self.rules, 2, 1)
        after = mix(w)
        self.assertEqual(sum(after), 4096*sum(w))
        for v, orig, fresh in zip(after, w, BASE, strict=True):
            self.assertEqual(Fraction(v, sum(after)),
                             (31*Fraction(orig, sum(w))+Fraction(fresh, 128))/32)

    def test_balanced_fallback(self):
        for y in (0, 1):
            baseline = predict((0,)*96+(100,), self.rules, y)
            self.assertEqual(Fraction(baseline.numerators[0], baseline.denominator),
                             Fraction(8-y, 15))

    def test_skipped_update(self):
        for m in ("cumulative", "random", "adaptive", "frozen"):
            w, (_, _, _, after, post) = take(m, BASE, self.rules, self.q, lambda j: 128)
            self.assertIsNone(after)
            self.assertEqual(post, BASE)
            self.assertEqual(w, BASE)

    def test_frozen(self):
        w, (_, _, _, _, transient) = take("frozen", BASE, self.rules, self.q, lambda j: 177)
        self.assertEqual(w, BASE)
        self.assertNotEqual(w, transient)

    def test_negative_control(self):
        w = update(BASE, self.rules, 5, 0)
        same = self.rules[9]
        def run(word):
            return take("adaptive", w, self.rules, self.q, Panel((self.zero, self.one), word).buyer())
        base = run(same)
        j = base[1][0]
        twin = counterpart(self.rng, same, j)
        self.assertEqual((same ^ twin).bit_count(), 8)
        self.assertEqual(base, run(twin))
        self.assertNotEqual(base, run(same ^ MASK))

    def test_tail_thresholds(self):
        p = plan(3)
        w = [0]*97
        w[p["a"]], w[p["b"]] = 80, 20
        self.assertEqual(tails(w, p), (1, -1, -1))
        self.assertIsNone(streak([True, True, False, True]))
        self.assertEqual(streak([True, False, True, True, True]), 5)

    def test_exclude_purchase(self):
        f = Forecast((5, 1, 9, 5), 10)
        c = measures(f, 10, 15, (1, 2, 3))
        self.assertEqual((c["confident_wrong"], c["correct"], c["abstain"]), (2, 1, 1))
        self.assertEqual(c["loss_scaled"], 187*SCALE//100)
        self.assertEqual(c["flips_missed"], 1)

    def test_registered_comparisons(self):
        d = json.loads(RESULT.read_bytes())
        self.assertEqual(d["records_sha256"], digest(RECORDS))
        self.assertEqual(d["observation"]["test_bought"], 4*4*16*80)
        self.assertEqual(d["scores"]["stationary"]["adaptive"]["positions"], 16*80*16)
        self.assertEqual(d["scores"]["switch_B"]["adaptive_common"]["positions"],
                         d["scores"]["switch_B"]["random_common"]["positions"])
        self.assertEqual(d["scores"]["matched_after"]["adaptive"]["confident_wrong"]*2,
                         d["scores"]["matched_after"]["adaptive"]["positions"])


if __name__ == "__main__":
    unittest.main()
