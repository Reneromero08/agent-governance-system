"""Challenge the policy with two worlds sharing the same negative transcript.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_observer.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 distinguish unsupported inference from unaffordable action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: hand-constructed counterexample
"""
from itertools import combinations
import unittest

from benchmark import AXES, STATES, bit, invisible
from observer import decide


class AmbiguityTests(unittest.TestCase):
    def make_case(self, other, stuck, budget, limit=1):
        # Public bit masks in axis order (2, 3, 5, 7).
        start, menu = (3, 5), (9, 10, 12, 6, 1, 2, 4, 8)
        def measure(n, mask):
            return bit(n, tuple(p for i, p in enumerate(AXES) if mask & (1 << i)))
        raw = tuple(tuple(measure(n, m) for m in start) for n in (6, other))
        log = []
        def read(i):
            self.assertNotIn(i, [j for j, _ in log])
            value = raw if i == -1 else tuple(measure(6 if i in stuck else n, menu[i])
                                              for n in (6, other))
            log.append((i, value))
            return value
        d = decide(4, start, menu, tuple(map(sum, raw)), read, budget, limit)
        return d, log

    def test_one_miss_cannot_certify(self):
        real = self.make_case(35, set(), 1)
        faulty = self.make_case(42, {0}, 1)
        self.assertEqual(real, faulty)
        self.assertEqual(real[0].action, "abstain")
        self.assertEqual(real[0].diagnosis, "unresolved")
        self.assertEqual(real[0].viable, (7, 8, 15))

    def test_two_misses_and_cost(self):
        cheap, _ = self.make_case(42, {0}, 2)
        blocked, _ = self.make_case(35, set(), 5)
        full, _ = self.make_case(35, set(), 6)
        self.assertEqual((cheap.action, cheap.cost), ("observe", 2))
        self.assertEqual((blocked.diagnosis, blocked.action, blocked.viable),
                         ("structural", "abstain", (15,)))
        self.assertEqual((full.action, full.cost), ("intervene", 6))

    def test_unbounded_failures_hide_the_difference(self):
        real = self.make_case(35, set(), 6, 4)
        faulty = self.make_case(42, {0, 1, 2, 3}, 6, 4)
        self.assertEqual(real, faulty)
        self.assertEqual(real[0].action, "abstain")

    def test_order_recovery_costs_no_new_observations(self):
        decision, log = self.make_case(10, set(), 0)
        self.assertEqual((decision.action, decision.cost), ("reinterpret", 0))
        self.assertEqual([j for j, _ in log], [-1])

    def test_all_complements(self):
        self.assertEqual([(x, y) for x, y in combinations(STATES, 2) if invisible(x, y)],
                         [(x, 210//x) for x in STATES if x*x < 210])


if __name__ == "__main__":
    unittest.main()
