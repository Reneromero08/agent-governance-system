"""Check the decision boundary, paired observations, causal order and scoring conventions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest test_online
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing how much to trust the map of exceptions from past observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from fractions import Fraction
import json
from types import SimpleNamespace
import unittest

from paired_views import HERE, ARMS, alternatives, coherent, schedule
from blind_replay import OBSERVED, observer
from map_scores import delay, evaluate, fixed_loss, groups, hindsight
from shrinkage import (AREA, T, UNIT, FIXED, Memory, advance, align, choose, clipped, nearest)


class Weights(unittest.TestCase):
    def setUp(self):
        self.p = (T//8, 7*T//8, T//4, 3*T//4)*4
        self.c = choose(self.p, (T//2,)*16, Memory(), Memory())

    def test_round_and_sign(self):
        self.assertEqual(nearest(5, 2), 3)
        self.assertEqual(clipped(1, 2*UNIT), 1)
        self.assertEqual(clipped(0, 1), 0)
        self.assertEqual(clipped(7, 4), UNIT)
        raw = SimpleNamespace(denominator=8, numerators=(1,)*16)
        self.assertEqual(align(raw, 0x5555), (T//8, 7*T//8)*8)

    def test_fixed_preserves_total(self):
        for name, weight in FIXED.items():
            q = self.c.predictions[name]
            self.assertEqual(sum(q), UNIT*sum(self.p))
            self.assertEqual(q, tuple(weight*a+(UNIT-weight)*T//2 for a in self.p))
        self.assertEqual(self.c.predictions["online"], self.c.predictions["half"])

    def test_discount_and_clipping(self):
        self.assertEqual(Memory().weight(), UNIT//2)
        self.assertEqual(Memory(AREA).weight(), UNIT)
        self.assertEqual(Memory(-AREA).weight(), 0)
        short, long = Memory(), Memory()
        g, v = Fraction(), Fraction()
        for site, hit in [(0, 0), (1, 0), (3, 1), (4, 0)]:
            short, long, signal = advance(self.c, short, long, site, hit)
            g, v = Fraction(3, 4)*g+signal, Fraction(3, 4)*v+self.c.spread
            self.assertEqual((Fraction(short.g, short.z), Fraction(short.v, short.z)), (g, v))
            opt = Fraction(1, 2)+g/(2*(v+AREA//16))
            self.assertEqual(short.weight(), clipped(opt.numerator, opt.denominator))
        self.assertNotEqual(long.weight(), short.weight())
        with self.assertRaises(ValueError):
            short.next(1, 1, False)

    def test_uniform_signal_and_all_fixed_losses(self):
        for true in (0, 0xaaaa, 0x3f07, 0x1234):
            signed = evaluate(self.c, 0xffff, true, 0)
            paid = [self.c.evidence(j, true >> j & 1) for j in range(16)]
            self.assertEqual(sum(paid), 16*signed["gain"])
            best = fixed_loss(signed, hindsight(signed))
            for m, w in FIXED.items():
                self.assertEqual(fixed_loss(signed, Fraction(w, UNIT)), signed[m])
                self.assertLessEqual(best, signed[m])

    def test_degenerate_map(self):
        c = choose((T//2,)*16, self.p, Memory(AREA), Memory())
        score = evaluate(c, 0xaaaa, 0xffff, 0)
        self.assertEqual((c.spread, c.evidence(5, 1), score["gain"]), (0, 0, 0))
        self.assertEqual((score["online_correct"], score["online_held"]), (16, 16))
        for j, x in ((16, 0), (-1, 1), (1, None), (3, 2)):
            with self.assertRaises(ValueError):
                self.c.evidence(j, x)

    def test_windows_and_censoring(self):
        half = UNIT//2
        self.assertEqual(delay([UNIT, half, UNIT, UNIT, UNIT], True), 5)
        self.assertIsNone(delay([0, 0, half, 0, 0], False))
        self.assertIn("late_shuffled", groups("forward", False, 1, 12))
        self.assertNotIn("late_shuffled", groups("forward", False, 1, 11))
        self.assertNotIn("first4_coherent", groups("reverse", True, 0, 1))


class ObservationOrder(unittest.TestCase):
    def test_complementary_windows(self):
        for s in range(800, 832):
            plan = schedule(s)
            self.assertGreaterEqual(min(plan["first"]-16, plan["second"]-plan["first"],
                                        96-plan["second"]), 20)
            for i in range(16, 96):
                self.assertNotEqual(coherent("forward", i, plan), coherent("reverse", i, plan))

    def test_same_sign_and_hit(self):
        a, b = 0x020f, 0x1c51
        different = False
        for i in range(16, 96):
            words, j, k = alternatives(800, i, [a, b], dict(a=0, b=1))
            different |= j != k
            self.assertEqual((a >> j & 1, b >> j & 1), (a >> k & 1, words[1] >> k & 1))
            self.assertEqual((a ^ words[0]).bit_count(), (a ^ words[1]).bit_count())
        self.assertTrue(different)

    def test_blind_prefix(self):
        with OBSERVED.open() as source:
            observations = [json.loads(next(source)) for _ in range(18)]
        def warmed():
            player = observer()
            next(player)
            for public, answers in observations[:16]:
                self.assertEqual(len(answers), len(ARMS))
                player.send((public, *answers[0]))
            return player
        a, b = warmed(), warmed()
        public, answers = observations[16]
        first, other = a.send(public), b.send(public)
        self.assertEqual(first, other)
        j, bit = answers[0]
        a.send((j, bit))
        b.send((j, 1-bit))
        self.assertEqual(first.weights["online"], UNIT//2)
        self.assertNotEqual(a.send(observations[17][0]), b.send(observations[17][0]))

    def test_published_endpoints(self):
        data = json.loads((HERE / "results.json").read_bytes())
        self.assertTrue(data["tracking_pass"] and data["forecast_pass"])
        self.assertEqual(data["summary"]["primary"]["n"], 5120)
        self.assertEqual(data["paired"]["hindsight"]["wins"], 32)
        r = data["summary"]["random"]["methods"]
        self.assertLess(r["half"]["brier"], r["online"]["brier"])


if __name__ == "__main__":
    unittest.main()
