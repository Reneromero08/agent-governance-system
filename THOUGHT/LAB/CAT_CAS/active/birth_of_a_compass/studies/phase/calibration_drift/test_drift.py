"""Independent exhaustive checks for detector changes and scheduling.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_drift.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 detect and repair changes to previously learned measurements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated command changes on primitive sums
OFF-FRAME: resolves a calibration decision on a shifted primitive sum
"""
from itertools import combinations, combinations_with_replacement, product
import json
from math import lcm
from random import Random
import unittest

import bench
import deadline
import guard
import renewal
import witness

PANELS = ((2, 3, 4, 6, 8), (2, 3, 5, 6, 10, 15, 30), (2, 3, 4, 6, 8, 9, 12, 18))


def model_and_rows(panel, seed):
    board = bench.pop.device(panel, Random(seed))
    rows = sorted({board.measure(d) for d in range(lcm(*panel))})
    model = guard.learner.fit([board.measure(d) for d in range(max(panel)+1)])
    return model, rows


def differences(one, two):
    return {i for i, (a, b) in enumerate(zip(one, two, strict=True)) if a != b}


def subset_prices(size, weights):
    return sorted((sum(weights[i] for i in subset), frozenset(subset))
                  for n in range(size+1) for subset in combinations(range(size), n))


def cheapest(prices, needed):
    return next(cost for cost, subset in prices if all(subset & delta for delta in needed))


def run(controller, method, truth, kinds):
    # 0 correct, 1 stale but happens to agree on task, 2 stale and disagrees.
    state, failed = list(kinds), set()

    def read(kind, i):
        if kind == guard.TASK:
            return truth[i] ^ (state[i] == 2)
        if kind == guard.REFERENCE:
            if state[i]:
                failed.add(i)
            return state[i] == 0
        if kind != guard.REPAIR or i not in failed:
            raise ValueError("Unjustified repair")
        failed.remove(i)
        state[i] = 0
        return True

    answer = controller(method, read)
    if failed or any(state[i] for i in answer.repairs):
        raise ValueError("Unfinished repair")
    return answer


class DriftTests(unittest.TestCase):
    def test_full_period_and_optimal_prices(self):
        for panel in PANELS:
            for seed in (12, 31):
                model, rows = model_and_rows(panel, seed)
                buyer = guard.controller(model)
                verified = witness.controller(model)
                bits = [0]*len(panel)
                for truth in rows:
                    cover = run(buyer, "cover", truth, bits)
                    result = run(verified, "joint", truth, bits)
                    paid = set(result.purchases)
                    self.assertEqual(paid, set(cover.purchases))
                    deltas = [differences(truth, r) for r in rows if r != truth]
                    rivals = [d for d in deltas if len(paid & d) == 1]
                    self.assertTrue(all(paid & d for d in deltas))
                    self.assertEqual(cover.alternatives, len(rivals))
                    self.assertEqual(len(cover.checks), cheapest(
                        subset_prices(model.size, [1]*model.size), rivals))
                    self.assertTrue(all({t.handle for t in cover.checks} & d for d in rivals))
                    costs = [1 if i in paid else 2 for i in range(model.size)]
                    expected = cheapest(subset_prices(model.size, costs), deltas)
                    self.assertEqual(sum(costs[i] for i in result.checked), expected)
                    self.assertEqual(result.proof.lower, expected)
                    self.assertTrue(all(set(result.checked) & d for d in deltas))

    def test_all_single_changes_on_small_panels(self):
        for panel in PANELS:
            model, rows = model_and_rows(panel, 201)
            old = guard.controller(model)
            for truth, i, kind in product(rows, range(model.size), (1, 2)):
                modes = [0]*len(panel)
                modes[i] = kind
                answer = run(old, "cover", truth, modes)
                self.assertEqual(answer.prediction, truth)

    def test_every_static_fault_pattern(self):
        for panel in PANELS[:2]:
            model, rows = model_and_rows(panel, 512)
            controller = witness.controller(model)
            for truth in rows:
                for states in product(range(3), repeat=model.size):
                    for mode in ("joint", "boundary"):
                        reply = run(controller, mode, truth, states)
                        self.assertEqual(reply.prediction, truth)
                        self.assertTrue(all(states[i] for i in reply.repairs))

    def test_reference_on_actual_permutations(self):
        for m in range(2, 13):
            row = (1, 2, 3)
            law = list(range(m))
            anchor = (-2) % m
            for j in range(m):
                changed = law.copy()
                changed[anchor], changed[j] = changed[j], changed[anchor]
                predictions = [bench.rig.hit(row, d, changed, (anchor,)) for d in range(m)]
                self.assertEqual(predictions[0], anchor == j)
                self.assertEqual(sum(predictions), 1)
                self.assertEqual(predictions == [True]+[False]*(m-1), predictions[0])

    def test_no_alarm_does_not_establish_stationarity(self):
        model, rows = model_and_rows(PANELS[1], 77)
        controller = witness.controller(model)
        truth = rows[0]
        clean = run(controller, "joint", truth, [0]*model.size)
        hidden = next(i for i in range(model.size)
                      if i not in set(clean.purchases+clean.checked))
        fault = [0]*model.size
        fault[hidden] = 2
        self.assertEqual(clean, run(controller, "joint", truth, fault))

    def test_all_feasible_short_calendars(self):
        # Independently try every subset of current renewals. Place the
        # survivors in the earliest future slots in due-date order.
        count = 0
        for window, budget in product(range(1, 6), range(1, 4)):
            for size in range(1, min(8, budget*window)+1):
                for slack in combinations_with_replacement(range(window), size):
                    if any(k//budget > due for k, due in enumerate(slack)):
                        continue
                    count += 1
                    last = tuple(x+1 for x in slack)
                    plan = deadline.choose(last, window+1, (), window, budget)

                    def valid(indices):
                        future = [d for i, d in enumerate(slack) if i not in indices]
                        return all(k//budget+1 <= d for k, d in enumerate(future))

                    self.assertTrue(valid(plan))
                    self.assertLessEqual(len(plan), budget)
                    self.assertEqual(len(plan), next(
                        n for n in range(size+1)
                        if any(valid(ids) for ids in combinations(range(size), n))))
                    self.assertEqual(plan, renewal.due(last, window+1, range(size), window, budget))
        self.assertGreater(count, 1000)

    def test_compulsory_checks_expand_capacity(self):
        self.assertEqual(deadline.horizon(96, 25, 4), 18)
        self.assertEqual(deadline.horizon(4, 4, 3), 1)
        with self.assertRaises(ValueError):
            deadline.choose([0]*96, 1, range(25), 17, 4)
        with self.assertRaises(ValueError):
            deadline.choose([0]*6, 3, set(), 3, 2)
        with self.assertRaises(ValueError):
            deadline.choose([0]*2, 4, set(), 3, 2)

    def test_all_repeated_witnesses(self):
        report = json.loads((bench.HERE/"speed.json").read_bytes())
        self.assertEqual(len(report["devices"]), 12)
        for row in report["devices"]:
            self.assertEqual(len(row["repeated"]), 6)
            for r in row["repeated"]:
                gap = row["size"]-row["mandatory"]
                self.assertLess((r["horizon"]-1)*r["budget"], gap)
                self.assertGreaterEqual(r["horizon"]*r["budget"], gap)
                self.assertTrue(r["invisible"] and r["complete"] and r["exact"])
                self.assertEqual(r["horizon"], r["delay"])

    def test_no_hidden_health_feedback(self):
        totals = json.loads((bench.HERE/"streams.json").read_bytes())["totals"]
        moving = totals["moving"]
        self.assertGreater(moving["none"]["scores"]["unrepaired"], 0)
        self.assertEqual(moving["none"]["scores"]["correct"], 4608)
        for method in renewal.METHODS:
            self.assertEqual(totals["stable"][method]["scores"]["repaired"], 0)
        for method in ("fixed", "oldest", "deadline"):
            self.assertEqual(moving[method]["scores"]["incomplete_windows"], 0)
            self.assertEqual(moving[method]["scores"]["on_time"], 576)


if __name__ == "__main__":
    unittest.main()
