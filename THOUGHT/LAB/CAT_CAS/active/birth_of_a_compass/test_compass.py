"""Independent scalar checks of the saved certificates and intervention limits.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_compass
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: challenge sign handling, input separation and restoration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite audit
"""
from fractions import Fraction
from hashlib import sha256
from itertools import combinations
import json
from random import Random
import unittest

import numpy as np

from access import choices
from compass_eval import check_answers, references, replay_world24, verify_panel
from compass_policy import Table, certificates, decide, responses
from compass_world import (Audit, Case, GROUP, HERE, IDS, N, PAIR_VALUES, STATES,
                           act, draw, measure, menu_key, panel, predict, recode)


def scalar_answers(m, x):
    # Use Python integers and compare signs directly instead of looking up
    # the vectorized values used by the planner.
    z = tuple((1 if v > 0 else -1)*x[abs(v)-1] for v in m)
    return tuple(1 if a == b else -1 for a, b in combinations(z, 2)) + z


def matches(a, b, m):
    # Test a m = m b rather than constructing an inverse.
    return act(GROUP[a], m) == act(m, GROUP[b])


def load(name):
    return json.loads((HERE / name).read_bytes())


class CompassTests(unittest.TestCase):
    def test_world_24(self):
        demo = replay_world24()
        self.assertEqual([v["maps"] for v in demo.values()], [384, 32, 12, 2])
        self.assertEqual(demo["1"]["prior_successes_of_384"], [0, 192, 0, 0, 192, 0])
        self.assertEqual(demo["2"]["prior_successes_of_384"], [96, 0, 96, 0, 96, 0])
        self.assertEqual(demo["12"]["answers"], [-1, -1, -1, 1, 1, 1])
        self.assertEqual(demo["12"]["prior_successes_of_384"], [384]*6)

    def test_all_routes_through_the_tape(self):
        audit = Audit()
        self.assertEqual([measure(audit, route) for route in GROUP], list(range(N)))
        self.assertEqual(audit.calls, 64*N)
        self.assertEqual(audit.calls, audit.disturbed)
        self.assertEqual(audit.pre.digest(), audit.post.digest())

    def test_broken_inverse_rejected(self):
        with self.assertRaises(RuntimeError):
            Audit().observe(bytearray([1, 1, 3, 3, 1, 2]), ["V"], ["V"])

    def test_forgery_rejected(self):
        w = draw(Random(99), set())
        readings = panel(Audit(), w)
        with self.assertRaises(ValueError):
            verify_panel(w, w.state, ((readings[0]+1) % N, *readings[1:]))
        with self.assertRaises(ValueError):
            check_answers(np.array([0, 1]), np.array([1, -1]))
        with self.assertRaises(ValueError):
            certificates(np.empty((0, 6)))

    def test_no_lookahead_leakage(self):
        w = draw(Random(42), set())
        other = Case(w.routes, (w.secret+123) % N, w.state)
        self.assertNotEqual(panel(Audit(), w), panel(Audit(), other))
        model = Table.restore(load("results.json")["source_counts"])
        for h in (1, 2):
            a, b = [decide(u.routes, u.state, h, {"learned": model}) for u in (w, other)]
            for name in a.weights:
                np.testing.assert_array_equal(a.weights[name], b.weights[name])

    def test_coordinate_changes_and_ties(self):
        case = draw(Random(31003), set())
        order = [3, 2, 0, 1]
        w, _ = recode(case, 117, 251, order)
        self.assertEqual(menu_key(case.routes), menu_key(w.routes))
        for route in (case.routes, w.routes):
            for pair in combinations(route, 2):
                scores, _ = responses(predict(pair), PAIR_VALUES[case.state])
                certain = scores["planner"] > 1 - 1e-12
                self.assertTrue((scores["simple_ratio"][certain] == 384).all())
        changes = load("results.json")["transfer"]["changed_choice_distributions"]
        self.assertTrue(all(not any(d.values()) for d in changes.values()))

    def test_global_sign_witness(self):
        w = draw(Random(73), set())
        m = GROUP[w.secret]
        neg = tuple(-v for v in m)
        observed = panel(Audit(), w)
        for a, b in zip(w.routes, observed):
            self.assertTrue(matches(a, b, neg))
        x = STATES[w.state]
        a, b = scalar_answers(m, x), scalar_answers(neg, x)
        self.assertEqual(a[:6], b[:6])
        self.assertEqual(a[6:], tuple(-v for v in b[6:]))

    def test_scalar_replay_every_test_menu(self):
        report = load("results.json")
        data = (HERE / "records.jsonl").read_bytes()
        self.assertEqual(sha256(data).hexdigest(), report["records_sha256"])
        self.assertEqual(len(data.splitlines()), 256)
        credit = {1: Fraction(), 2: Fraction()}
        for row in map(json.loads, data.splitlines()):
            x = STATES[row["state"]]
            values = [scalar_answers(m, x) for m in GROUP]
            compatible = [{i for i, m in enumerate(GROUP) if matches(a, b, m)}
                          for a, b in zip(row["routes"], row["measured"], strict=True)]
            surviving = set.intersection(*compatible)
            self.assertIn(row["secret_for_verification"], surviving)
            disputed = {q for q in range(10) if len({values[i][q] for i in surviving}) > 1}
            self.assertEqual(disputed, set(map(int, row["conflicting_maps"])))
            for q, (a, b) in row["conflicting_maps"].items():
                self.assertTrue({a, b} <= surviving)
                self.assertNotEqual(values[a][int(q)], values[b][int(q)])
            for h in (1, 2):
                answers = []
                for choice in combinations(compatible, h):
                    ids = set.intersection(*choice)
                    cols = [{values[i][q] for i in ids} for q in range(6)]
                    answers.append([s.pop() if len(s) == 1 else 0 for s in cols])
                self.assertEqual(answers, row["licensed_answers"][str(h)])
                for q, ids in enumerate(row["learned_choices"][str(h)]):
                    credit[h] += Fraction(sum(abs(answers[j][q]) for j in ids), len(ids))
        for h in (1, 2):
            self.assertAlmostEqual(float(credit[h]/1536),
                                   report["test"][str(h)]["rates"]["learned"], places=8)

    def test_zero_information_subset(self):
        rows = (HERE / "records.jsonl").read_bytes().splitlines()
        count = 0
        for row in map(json.loads, rows):
            for q in row["zero_information_synergy"]:
                count += 1
                for a in row["routes"]:
                    # Every response class must have equal + and - counts.
                    for outcome in np.unique(predict((a,))):
                        mask = predict((a,)) == outcome
                        self.assertEqual(int(PAIR_VALUES[row["state"], mask, q].sum()), 0)
                self.assertTrue(any(v[q] for v in row["licensed_answers"]["2"]))
        self.assertEqual(count, 181)

    def test_target_and_opposite_are_excluded(self):
        for i, x in enumerate(STATES):
            self.assertEqual(len(references(i)), 7)
            for j in references(i):
                self.assertNotIn(STATES[j], (x, tuple(-v for v in x)))
        policies, _ = choices([1, 2, 3, 4], PAIR_VALUES[0, IDS, :4],
                              PAIR_VALUES[1, IDS, :4], Table())
        for weights in policies.values():
            self.assertFalse(weights.diagonal().any())
            np.testing.assert_allclose(weights.sum(axis=0), 1)

    def test_followup_witnesses(self):
        data = (HERE / "access_records.jsonl").read_bytes()
        report = load("access_results.json")
        self.assertEqual(sha256(data).hexdigest(), report["trace_sha256"])
        self.assertEqual(len(data.splitlines()), 512)
        count = 0
        for _, routes, x, ref, secret, proofs in map(json.loads, data.splitlines()):
            self.assertIn(ref, references(x))
            for q, (a, b) in proofs.items():
                count += 1
                i = int(q)
                for candidate in (a, b):
                    for r in routes:
                        # Compose directly on all 16 input signs.
                        for state in STATES:
                            z = act(GROUP[secret], state)
                            moved = act(GROUP[r], z)
                            inv = [0]*4
                            for j, v in enumerate(GROUP[secret]):
                                inv[abs(v)-1] = moved[j] if v > 0 else -moved[j]
                            self.assertEqual(act(GROUP[candidate], inv),
                                             act(GROUP[r], act(GROUP[candidate], state)))
                    for j in range(4):
                        if j != i:
                            self.assertEqual(act(GROUP[candidate], STATES[ref])[j],
                                             act(GROUP[secret], STATES[ref])[j])
                self.assertNotEqual(act(GROUP[a], STATES[x])[i], act(GROUP[b], STATES[x])[i])
        self.assertEqual(count, 2048 - 930 - 761)


if __name__ == "__main__":
    unittest.main()
