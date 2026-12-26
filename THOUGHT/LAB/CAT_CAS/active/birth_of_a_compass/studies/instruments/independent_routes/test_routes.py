"""Test response geometry, hidden layouts, paired transfer and all budget boundaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_routes
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 discovering shared controls and independent routes to the task
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from itertools import combinations, product
import json
import unittest

from routes import RECORDS, RESULT, digest, sources
from routing import (ALL_FACES, LAYOUTS, LOCAL, TASK, admissible, attachments, cost, family,
                     forecast, incident, live, permitting_redirect, route_decision, search, word)
from apparatus_routes import Trial, read_check, state, wires
from redundancy import analyze, retry


class RouteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cmd, cls.census = search()
        cls.data = json.loads(RESULT.read_bytes())
        cls.rows = [json.loads(line) for line in RECORDS.read_bytes().splitlines()]

    def test_schedule_and_budget(self):
        self.assertEqual(self.cmd, tuple(range(7)))
        self.assertEqual(sum(n for _, n, _ in self.census), 12869)
        self.assertEqual([v for _, _, v in self.census], [0]*6+[8, 57])
        self.assertEqual([cost(self.cmd, r) for r in (TASK, LOCAL, ALL_FACES)], [16, 30, 37])

    def test_all_corruptions(self):
        seen = {}
        for x, sign in product(range(8), (0, 127)):
            ideal = word(self.cmd, x) ^ sign
            for error in (0, 1, 2, 4, 8, 16, 32, 64):
                reading = ideal ^ error
                self.assertNotIn(reading, seen)
                self.assertEqual(admissible(self.cmd, reading), {x})
                seen[reading] = x
            for i, j in combinations(range(7), 2):
                raw = ideal ^ (1 << i) ^ (1 << j)
                self.assertNotIn(x, admissible(self.cmd, raw))
                self.assertIsNone(retry(self.cmd, raw, lambda c: (ideal >> c) & 1))
        self.assertEqual(len(seen), 128)

    def test_every_physical_layout(self):
        t = Trial(0, self.cmd)
        for p in LAYOUTS:
            saved = state(t.banks)
            readings, _ = t.probe(wires(p), 0)
            self.assertEqual(saved, state(t.banks))
            all_maps = family(self.cmd, dict(enumerate(readings)))
            self.assertEqual(all_maps, (p,))
            local = family(self.cmd, dict(enumerate(readings[:3])))
            self.assertEqual({q[:3] for q in local}, {p[:3]})
            self.assertEqual(len(attachments(local)), len(set(p[:3]))+1)
            self.assertIn(0, attachments(local))
            self.assertIsNone(live(local))
            goal = family(self.cmd, {3: readings[3]})
            self.assertEqual(live(goal), incident(p, 3))

    def test_common_fault_is_observationally_ambiguous(self):
        t = Trial(0, self.cmd)
        self.assertTrue(t.mixed)
        readings, check = t.twin()
        trusted = family(self.cmd, dict(enumerate(readings)))
        self.assertEqual(live(trusted), 7)
        self.assertEqual(check[0], "no_link")
        retained = permitting_redirect(self.cmd, readings)
        self.assertEqual(attachments(retained), {0, 7})
        self.assertEqual(route_decision(retained, retained), (None, "unresolved"))
        disconnected = ((0, 0, 0, 1),)
        self.assertEqual(route_decision(disconnected, disconnected), (None, "no_access"))
        self.assertEqual(route_decision((), retained), (None, "invalid"))

    def test_decoys_may_agree_without_sharing_a_bank(self):
        t = Trial(0, self.cmd)
        pa, pb = (0, 0, 1, 1), (0, 1, 2, 2)
        self.assertNotEqual(t.probe(wires(pa), 0)[0], t.probe(wires(pb), 0)[0])
        for p in (pa, pb):
            a = t.check(wires(p), wires(p), (0, 0))
            b = t.check(wires(p), wires(p), (1, 1))
            self.assertEqual(a, b)
            self.assertEqual(a[1][0], "no_link")

    def test_all_225_pairs(self):
        t = Trial(812, self.cmd)
        counts = Counter()
        for a, b in product(LAYOUTS, repeat=2):
            left = {i for i in LOCAL if a[i] == a[3]}
            right = {i for i in LOCAL if b[i] == b[3]}
            choice, status = route_decision((a,), (b,))
            if not left or not right:
                self.assertEqual(status, "no_access")
                counts["absent"] += 1
                continue
            x, y = choice
            self.assertIn(x, left)
            self.assertIn(y, right)
            self.assertEqual(x == y, bool(left & right))
            counts["common" if x == y else "composed"] += 1
            observed = t.check(wires(a), wires(b), choice)[0]
            true = read_check(t.banks[0], t.banks[0], t.picks, t.event, t.mask, t.check_errors)
            self.assertEqual(observed, true)
        self.assertEqual(counts, dict(absent=125, common=64, composed=36))

    def test_journal_and_splits(self):
        self.assertEqual(self.data["sha256"], sources())
        self.assertEqual(self.data["records_sha256"], digest(RECORDS))
        self.assertEqual(len(self.rows), 1015)
        for index, r in enumerate(self.rows):
            self.assertEqual(r["seed"], 2110000+index*100)
            self.assertEqual(r["roles"], r["learned"])
            self.assertEqual(sorted(sum(r["handles"], [])+r["test"]), list(range(16)))
            self.assertEqual(len(r["test"]), 4)
            self.assertEqual("stable" in r, index < 812)
            self.assertEqual("ports" in r, index >= 812)

    def test_repeated_layouts_are_paired(self):
        counts = Counter()
        for r in self.rows[:812]:
            mixed = r["mixed"]
            events = set()
            stress = 0
            for p, (_, fault, decisions) in zip(LAYOUTS, r["stable"], strict=True):
                for picked, (_, paid, why, _) in decisions:
                    self.assertLessEqual(paid, 128)
                stress += int(live(family(self.cmd, {3: fault[3]})) != incident(p, 3))
                if incident(p, 3):
                    events.add(decisions[2][1][2])
                else:
                    self.assertEqual(decisions[2][1][2], "no_access")
            self.assertEqual(len(events), 1)
            counts[events.pop()] += 1
            counts["stress_worlds"] += int(stress > 0)
            self.assertEqual(r["twin"][1], [0, 7])
            self.assertEqual(mixed, r["groups"] != r["divided"])
        self.assertEqual(counts, dict(answer=691, cap=1, no_link=120, stress_worlds=7))

    def test_distinct_transfer_worlds(self):
        counts = Counter()
        for r in self.rows[812:]:
            votes = [[(int(x, 16) >> t) & 1 for t in range(128)] for x in r["votes"]]
            decision = next(c[3] for c in r["checks"] if c[:2] == [0, 0])
            answer, paid, reason, _ = forecast(decision, 2*cost(self.cmd, TASK), votes)
            self.assertLessEqual(paid, 128)
            counts[reason] += 1
            if answer is not None:
                self.assertEqual(r["scores"][answer][:2], [1, 1])
        self.assertEqual(counts, dict(answer=165, cap=8, no_link=30))

    def test_registered_targets(self):
        s = self.data["stable"]["scores"]
        t = self.data["transfer"]["scores"]
        self.assertLess(s["task"]["false_refusals"], s["largest"]["false_refusals"])
        for group, target in ((s["task_reachable_mixed"], .95), (t["composed_mixed"], .85)):
            self.assertGreaterEqual(group["right"]/group["n"], target)
            self.assertLessEqual(group["wrong"]/group["n"], .01)
        self.assertEqual(s["redirected"]["false_refusals"], 692)

    def test_extra_read(self):
        summary = analyze()
        self.assertEqual(summary["robust_eight"], [tuple(range(8))])
        self.assertEqual(summary["methods"]["repeat"]["by_actual_errors"]["2"], {"invalid": 448})


if __name__ == "__main__":
    unittest.main()
