"""Independent finite checks and counterexamples for the anonymous experiments.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_blind.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 learn a measurement basis from anonymous observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision about a fixed set of readings
"""
import itertools
import json
from math import gcd, lcm
from random import Random
import unittest

import active
import audit
import challenge
import experiment as exp
import learner
import population as pop
import pulse
import pulse_test
import reuse
import screen


class BlindTests(unittest.TestCase):
    def test_incomplete_or_cyclic_table(self):
        for rows in ([], [b""], [bytes([0]), bytes([0, 1])], [bytes([2])]):
            with self.assertRaises(ValueError):
                learner.fit(rows)
        for rows in (((0,), (0,)), ((0, 0), (1, 1)), ((0, 1), (1, 0)),
                     tuple((x, y, x ^ y) for x, y in itertools.product((0, 1), repeat=2))):
            self.assertIsNone(learner.fit(rows))

    def test_missing_input_combination(self):
        rows = ((0, 0, 0), (0, 1, 1), (1, 0, 1))
        self.assertEqual(learner.tables(learner.group(rows), 7), [[], [], []])

    def test_local_witnesses_against_whole_period(self):
        board = pop.device(tuple(range(2, 11)), Random(81))
        period = lcm(*board.widths)
        all_rows = [board.measure(d) for d in range(1, period+1)]
        for count in (2, 3):
            for group in itertools.combinations(range(len(board.widths)), count):
                earliest = {}
                for d, row in enumerate(all_rows, 1):
                    earliest.setdefault(tuple(row[i] for i in group), d)
                self.assertEqual(dict(audit.local_cases(board, group)), earliest)

    def test_every_divisor_closed_subpanel_through_nine(self):
        # An independent test for irreducibility compares all pairs of rows
        # with identical answers outside the candidate button.
        for mask in range(1, 256):
            panel = tuple(i+2 for i in range(8) if mask & (1 << i))
            if any(k not in panel for m in panel for k in range(2, m) if m % k == 0):
                continue
            board = pop.device(panel, Random(mask))
            data = [board.measure(d) for d in range(max(panel)+1)]
            self.assertEqual(active.collect(iter(data).__next__, 9), tuple(data))
            plan = learner.fit(data[::-1])
            rows = {board.measure(d) for d in range(lcm(*panel))}
            irreducible = {i for i in range(len(panel))
                           if len({r[:i]+r[i+1:] for r in rows}) < len(rows)}
            self.assertEqual(set(learner.indices(plan.kept)), irreducible)
            self.assertIsNone(audit.check_model(plan, board)[1])
            for method in exp.STRATEGIES:
                policy = learner.planner(plan, method)
                for row in rows:
                    prediction, bought = exp.run_paid(policy, row.__getitem__)
                    self.assertEqual(prediction, row)
                    self.assertLessEqual(set(bought), irreducible)

    def test_audit_can_detect_corrupted_program(self):
        board = pop.Device((2, 3, 6), bytes(3))
        good = learner.fit([board.measure(d) for d in range(7)])
        self.assertEqual(good.gates, ((2, 0, 1, 8),))
        bad = good._replace(gates=((2, 0, 1, 0),))
        self.assertEqual(audit.check_model(bad, board)[1], (6, "gate", 2, 3, 6))
        with self.assertRaises(ValueError):
            audit.check_model(bad._replace(gates=()), board)

    def test_stopping_rule_and_early_trap(self):
        board = pop.device(pop.MAIN, Random(922000))
        data = [board.measure(d) for d in range(98)]
        self.assertIsNone(active.collect(iter(data).__next__, 96))
        self.assertEqual(active.collect(iter(data).__next__, 97), tuple(data))
        bad = learner.fit(data[:-1])
        self.assertEqual(audit.check_model(bad, board)[1], (97, "gate", 69, 24, 97))
        self.assertNotEqual(learner.planner(bad, "fixed")(data[-1].__getitem__), data[-1])
        no_zero = learner.fit(data[1:])
        self.assertTrue(exp.structure(no_zero, board)["exact_set"])
        self.assertFalse(audit.check_model(no_zero, board)[0]["valid_adaptive"])

    def test_implication_paths_and_censoring(self):
        board = pop.Device((2, 4, 8), bytes([1, 0, 1]))
        model = learner.fit([board.measure(d) for d in range(9)])
        partial = screen.restrict(model, {(0, 1), (1, 2)})
        self.assertEqual(active.closure(partial).effects, model.effects)
        rows = ((0, 0), (0, 1), (1, 0))*64
        censored = learner.fit(rows)
        edges = screen.screen(censored, rows)
        self.assertEqual(edges, {(0, 1): (1, 1)})
        self.assertEqual(screen.challenge(edges, (1, 1).__getitem__), {})
        self.assertEqual(screen.challenge(edges, (1, 0).__getitem__), edges)
        self.assertFalse(screen.unlikely(2048, 1, 1, 595))

    def test_replay_and_duplicate_rejection(self):
        with self.assertRaises(ValueError):
            exp.run_paid(lambda ask: (ask(0), ask(0)), lambda _: 1)
        seq = iter((0, 1))
        with self.assertRaises(ValueError):
            exp.run_paid(lambda ask: ask(next(seq)), lambda _: 0)

    def test_every_command_permutation_through_six(self):
        for n in range(2, 7):
            for law in itertools.permutations(range(n)):
                for b in range(n):
                    def fire(word):
                        return (b + sum(law[j] for j in word)) % n == 0
                    local = pulse.discover(n, fire)
                    self.assertTrue(fire((local.anchor,)))
                    self.assertEqual(gcd(law[local.step], n), 1)
                    for t in range(2*n+1):
                        self.assertEqual(fire(pulse.comparison(local, t)), t % n == 0)

    def test_dark_and_broken_are_distinct(self):
        dark = pulse.discover(4, lambda word: pulse_test.hit((2, 1, 3), 0, range(4), word))
        self.assertIsNone(dark)
        short = pulse.discover(8, lambda word: pulse_test.hit((1, 2, 3), 0, (0, 2, 4, 6)*2, word))
        self.assertIsNotNone(short)
        self.assertIsNone(short.step)
        with self.assertRaises(ValueError):
            pulse.comparison(short, 1)

    def test_pinned_controls_and_disjoint_repeat_streams(self):
        streams = [seed+i for seed in challenge.REPEAT for i in range(7)]
        self.assertEqual(len(streams), len(set(streams)))
        for name in ("results", "challenge", "repeat", "sweep", "pulses"):
            result = json.loads((exp.HERE/(name+".json")).read_bytes())
            self.assertTrue(result["primary"])
        sweep = json.loads((exp.HERE/"sweep.json").read_bytes())
        for entry in sweep["devices"]:
            self.assertEqual(entry["steps"], entry["ceiling"])
            self.assertEqual(entry["methods"]["sweep"]["scores"]["exact"], 512)
            for arm in ("early", "double", "no_reference"):
                self.assertFalse(entry["methods"][arm]["scores"]["pass"])

    def test_reuse_requires_a_complete_cycle(self):
        local = pulse.Local(2, 0)
        trace = {(2,): True, (2, 0): False, (2, 0, 0): False}
        with self.assertRaises(ValueError):
            reuse.cycle(local, trace)
        trace[(2, 0, 0, 0)] = True
        self.assertEqual(reuse.cycle(local, trace), (True, False, False))
        trace[(2,)] = False
        with self.assertRaises(ValueError):
            reuse.cycle(local, trace)

    def test_payback_includes_common_anchor_cost(self):
        result = json.loads((exp.HERE/"reuse.json").read_bytes())
        t = result["scores"]
        self.assertEqual(t["exact"], 24)
        self.assertEqual(sum(len(d["invisible_faults"]) for d in result["devices"]), 24)
        for report in result["methods"].values():
            def difference(n):
                return (report["setup"] + n*t["deployment"]) - (t["anchors"] + n*t["full"])
            first = report["first_strict_saving_batch"]
            self.assertGreaterEqual(difference(first-1), 0)
            self.assertLess(difference(first), 0)


if __name__ == "__main__":
    unittest.main()
