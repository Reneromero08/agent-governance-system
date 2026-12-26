"""Regression checks for timing, anti-symmetry, forecasts, counterexamples and proof audits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_steering.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 choose an attainable missing observation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated adaptive observers on anonymous sign panels
"""
import unittest

from bank import read
from learner import ALL, TABLE, Model, Tables, choice, row_patterns, target_sets
from shared import rank, select, upper
from cover import check_chart, winners
from bounds import ideal, initial, attainable
from audit_routes import availability, tasks, best
from two_futures import example_history
from proofs_steering import audit_lean_certificate, dependencies


class TestSteering(unittest.TestCase):
    def test_exact_unknown(self):
        history = example_history(read("two_futures.json")["chosen"])
        table = Tables()
        for i, c in enumerate(history):
            accepted = ALL
            for bad in history[max(0, i-4):i+1]:
                accepted &= ~bad
            gaps = table.update(c, accepted if i >= 9 else None)
        self.assertEqual(gaps, 1 << 8)
        self.assertEqual([bits.bit_count() for bits, _ in target_sets(history, 8, 3)], [0, 0, 8])

    def test_opposite_rows(self):
        counts = set()
        u = ALL//3
        for age in range(10):
            table = Tables()
            history = []
            for i in range(22):
                bad = u if i % 4 else ALL ^ u
                history.append(bad)
                holes = table.update(bad, ALL ^ history[i-age] if i >= 9 else None)
                counts.add(holes.bit_count())
                self.assertEqual(holes.bit_count() % 2, 0)
                self.assertEqual(holes, int(format(holes, "01024b")[::-1], 2))
        self.assertGreater(len(counts), 1)

    def test_approval_conflict(self):
        table = Tables()
        self.assertEqual(table.update(0, None), TABLE)
        table.update(0, ALL)
        with self.assertRaises(ValueError):
            table.update(0, 0)

    def test_prediction_conservation(self):
        cols = tuple(range(16))
        p = row_patterns(cols)
        for strength in range(5):
            model = Model.start([ALL-1]*12, strength)
            for j in (3, 10, 12):
                nums, denominator = model.forecast(cols, p)
                self.assertEqual(model.observe(p, cols[j] ^ ALL).mass(), nums[j])
                self.assertEqual(model.observe(p, cols[j]).mass(), denominator-nums[j])
                model = model.observe(p, cols[j])

    def test_broken_warmup(self):
        with self.assertRaises(ValueError):
            Model.start([ALL]*12, 4)

    def test_timing(self):
        u = ALL//3
        for n in range(1, 5):
            for gap in (0, 1, 2, 8, 1016, 1023):
                past = [u]*9+[ALL ^ u]
                needs = tasks(past, gap, n)
                for t, (rows, goal) in enumerate(target_sets(past, gap, n), 1):
                    matched = sum(1 << h for h, bits in needs if len(bits) == t and bits[0] == goal)
                    self.assertEqual(matched, rows)

    def test_zero_capacity(self):
        self.assertEqual(ideal((0, 0, 0, 0), 7, []), (0, 0))
        self.assertEqual(attainable((0, 0, 0, 0), 7, []), 0)

    def test_one_route_fair(self):
        panels = [[j % 2 for j in range(16)]]*4
        for i in range(4):
            alive = tuple(int(j == i) for j in range(4))
            both = ideal(alive, 3, panels)
            self.assertEqual(both, (8 >> i, (8 >> i)*65536))

    def test_two_independent_oracles(self):
        boards = [[j+r for j in range(16)] for r in range(4)]
        past = [ALL ^ 3]*10
        replies = [[j % 2 for j in range(16)] for _ in range(4)]
        signs = [[c ^ (y*ALL) for c, y in zip(cols, answers, strict=True)]
                 for cols, answers in zip(boards, replies, strict=True)]
        for gap in (0, 2, 7, 31, 1016):
            live, needs = initial(past, gap), tasks(past, gap, 4)
            self.assertEqual(ideal(live, gap, boards), best(needs, boards))
            self.assertEqual(attainable(live, gap, signs), availability(needs, boards, replies))

    def test_relabel(self):
        layers = [(9, 0), (23, 1), (7, 0)]
        cols = list(range(16))
        check_chart(layers, cols, list(reversed(range(96))), list(reversed(range(16))), 23131)
        with self.assertRaises(ValueError):
            check_chart(layers, cols, [0]*96, list(range(16)), 0)

    def test_repeated_rows(self):
        # Two eligible rows at each of three deadlines. Splitting
        # them on the first question bundles conflicting requirements.
        layers = [(0, 0), (3, 1), (3, 0), (3, 0)]
        cols = [0, 1]*8
        self.assertEqual(winners(layers, cols), tuple(range(1, 16, 2)))
        self.assertEqual(rank(layers, cols, 2), (0, 14, [14, 12]*8))

    def test_full_tie(self):
        self.assertEqual(choice("forecast", [0]*16, 0, [(1, 1)], ([1]*16, 2)), (0, 16))
        self.assertEqual(upper((), 0, 3), 0)
        self.assertEqual(upper(None, 0, 3), 8)

    def test_opposite_optima(self):
        f = read("two_futures.json")
        past = f["synthetic_history"][-10:]
        self.assertEqual(f["optimal_first"], [[11], [4]])
        self.assertEqual([f["causal"], f["full"]], [15, 16])
        self.assertEqual(select(past, 8, 3, [0]*16)[1], 4)

    def test_proof_integrity(self):
        self.assertTrue(audit_lean_certificate("theorem invalid : False := by sorry"))
        with self.assertRaises(ValueError):
            dependencies("Paths", ["'Paths.deadline' depends on axioms: [sorryAx]"])
        with self.assertRaises(ValueError):
            dependencies("Limit", [])
