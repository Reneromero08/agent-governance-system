"""Check the information boundary, value estimator, routing, and paired controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_strategy
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to audit a preferred question
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

import unittest
from fractions import Fraction

from arena import buyer
from beliefs import Forecast, BASE, mix, translations, predict
from policy import certainty, fit, reward, route, rates


class Tests(unittest.TestCase):
    def test_one_purchase(self):
        row = dict(zero=[65]*64)
        buy = buyer(row, 4)
        self.assertRaises(ValueError, buy, -1)
        self.assertEqual(buy(2), 191)
        self.assertRaises(ValueError, buy, 2)
        self.assertRaises(ValueError, buy, 5)

    def test_blind_answer(self):
        # Index 15 never changes in the pair. Index 7 does.
        row = dict(zero=[69]*64)
        a, b = 0x00ff, 0x0f0f
        self.assertEqual((a ^ b).bit_count(), 8)
        self.assertEqual(buyer(row, a)(15), buyer(row, b)(15))
        self.assertNotEqual(buyer(row, a)(7), buyer(row, b)(7))

    def test_gain_sign_and_uniform_expectation(self):
        old = Forecast((1,)*16, 2)
        new = Forecast(tuple(range(16)), 16)
        signs = [int(j >= 7) for j in range(16)]
        rewards = [reward(old, new, j, y) for j, y in enumerate(signs)]
        self.assertLess(rewards[7], 0)
        self.assertGreater(rewards[0], 0)
        self.assertEqual(rewards[8], 0)
        actual = sum((Fraction(j, 16)-y)**2 for j, y in enumerate(signs))/16
        self.assertEqual(Fraction(sum(rewards), 16*10**9), Fraction(1, 4)-actual)

    def test_no_skipped_transition_leak(self):
        x = [[5, 0, 20], [5, 1, 10]]*105
        self.assertEqual(fit(x)["chosen"], fit(x+[[98, 0, None]]*300)["chosen"])
        self.assertRaises(ValueError, fit, [[98, 0, None]])

    def test_choose_split_in_either_direction(self):
        for flip in [0, 1]:
            data = [[level, act, int(act == (flip ^ int(level >= 50)))]
                    for level in [15, 75] for act in [0, 1]]*100
            model = fit(data)
            self.assertEqual(model["chosen"]["cut"], 25)
            self.assertEqual(model["rate"], 32768)
            self.assertEqual(route(model["chosen"], 24), flip)
            self.assertEqual(route(model["chosen"], 25), 1-flip)
            self.assertEqual(rates(model, 25)["learned"]+rates(model, 25)["reverse"], 65536)

    def test_no_forced_threshold(self):
        data = [[level, act, act] for level in [10, 91] for act in [0, 1]]*110
        model = fit(data)
        self.assertEqual(model["chosen"]["cut"], 0)
        self.assertEqual(model["rate"], 65536)
        constant = fit([[level, a, 0] for level, a, _ in data])
        self.assertEqual(constant["chosen"]["cut"], 0)
        self.assertEqual(constant["rate"], 0)

    def test_support_requirement(self):
        model = fit([[level, act, int(act == (level >= 50))]
                     for level in [10, 91] for act in [0, 1]]*99)
        self.assertEqual(len(model["candidates"]), 2)

    def test_feature_excludes_fallback(self):
        self.assertEqual(certainty((20, 5, 75)), 20)
        self.assertEqual(certainty((7999, 0, 2001)), 79)
        self.assertEqual(certainty((8000, 0, 2000)), 80)

    def test_exact_ties(self):
        rules = translations(0x6996f00faa55)
        self.assertEqual(predict(mix(BASE), rules).dispute(), 0)


if __name__ == "__main__":
    unittest.main()
