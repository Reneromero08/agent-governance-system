"""Check the response law, world pairs, decision boundaries and cost accounting.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_audit
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 testing the assumptions behind a refusal
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
from collections import Counter
from itertools import combinations
import json
import unittest

import numpy as np

from audit_policy import (ALL, COST, N, SCHEDULE, WORDS, actuators, compare, fits, policy,
                          select, surviving, verdict)
from bench import Channels, encode_trace
from prefix import HOLDOUT, REPORT, allowed, sample
from run import RECORDS, RESULT, digest, sound


ROLES = (0, 0, 0, 0, 1, 1)


def journal(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


class Checking(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.first = journal(RECORDS)
        cls.second = journal(HOLDOUT)
        cls.primary = json.loads(RESULT.read_bytes())
        cls.follow = json.loads(REPORT.read_bytes())

    def test_code_balls_and_prefixes(self):
        self.assertEqual(WORDS, (0, 170, 204, 102))
        masks = WORDS + tuple(255 ^ x for x in WORDS)
        self.assertEqual(min((x ^ y).bit_count() for x, y in combinations(masks, 2)), 4)
        for n in range(9):
            for raw in range(1 << n):
                possible = {k % 4 for k, word in enumerate(masks)
                            if sum(((raw ^ word) >> t) & 1 for t in range(n)) <= 1}
                self.assertEqual(allowed(raw, n), possible)
                if n == 8:
                    self.assertLessEqual(len(possible), 1)
                    self.assertEqual(possible, {k for k in range(4) if fits(raw, k)})

    def test_every_task_partition(self):
        for p in ALL:
            flips = np.array([g % 2 for g in p], dtype=np.uint8)
            device = Channels(39, p, flips)
            saved = device.phase.copy()
            event = np.array(ROLES, dtype=np.uint8)
            traces, log = device.challenge((4, 5), event, 1-event)
            self.assertEqual(log["pre"], log["post"])
            self.assertEqual(log["toggles"], 8)
            np.testing.assert_array_equal(device.phase, saved)
            # Independent membership test, including the case of both actions
            # hitting one group and cancelling on the fourth tick.
            for i, row in enumerate(traces):
                for t, (a, b) in enumerate(SCHEDULE):
                    response = (a and p[i] == p[4]) ^ (b and p[i] == p[5])
                    self.assertEqual(int(row[t]), int(flips[i]) ^ 1 ^ response)
                row[i] ^= 1
            family = surviving(ROLES, encode_trace(traces))
            self.assertIn(p, family)
            self.assertEqual(verdict(family, ROLES)[1], select(p, ROLES))

    def test_three_errors_can_forge_impossibility(self):
        # The first reference shares the first actuator. Three corruptions
        # move its row to within one bit of the constant word.
        clean = [170, 0, 0, 0, 170, 204]
        self.assertEqual(verdict(surviving(ROLES, clean), ROLES), ("link", (0, 4)))
        clean[0] ^= 2 | 8 | 32
        self.assertEqual(verdict(surviving(ROLES, clean), ROLES), ("no_link", None))

    def test_empty_and_mixed_families(self):
        self.assertEqual(verdict((), ROLES), ("invalid", None))
        self.assertEqual(verdict(ALL, ROLES), ("unresolved", None))
        self.assertEqual(compare(None, ALL, ROLES), "unresolved")
        self.assertEqual(compare((0, 4), ALL, ROLES), "unresolved")
        self.assertEqual(compare(None, (), ROLES), "invalid")
        self.assertRaises(ValueError, actuators, [0]*6)

    def test_adaptive_read_budget(self):
        sizes = Counter()
        for row in self.second:
            raw = row["traces"]["working"]
            consumed = set()

            def read(i, t):
                self.assertNotIn((i, t), consumed)
                consumed.add((i, t))
                return (raw[i] >> t) & 1

            kind, pair, paid, ticks, family = sample(row["learned"], read)
            sizes[len(family)] += 1
            self.assertIn(tuple(row["groups"]), family)
            self.assertEqual(kind, "link" if row["mixed"] else "no_link")
            self.assertTrue(sound(row, pair))
            self.assertEqual(paid, len(consumed)+sum(sum(cmd) for cmd in SCHEDULE[:ticks]))
            self.assertLessEqual(paid, COST)
            self.assertTrue(all(t < ticks for i, t in consumed))
            for j in actuators(row["learned"]):
                counter = Counter((raw[j] >> t) & 1 for i, t in consumed if i == j)
                self.assertGreaterEqual(min(counter[1], counter[0]), 2)
        self.assertEqual((sizes[1], sum(sizes.values())-sizes[1], max(sizes)), (86, 726, 37))

    def test_trigger_buys_no_suffix(self):
        class LimitedPanel:
            def __getitem__(self, key):
                end = key[1].stop
                if end > 2:
                    raise AssertionError("Consumed an unused pulse")
                return np.array([[0, b] for b in ROLES])[:, :end]

        history = [0, 0, 0, 0, 170, 204]
        self.assertEqual(policy(ROLES, LimitedPanel(), lambda: history, None, "trigger"),
                         (None, 12+COST, "no_link", None))
        votes = [[1]*14 for _ in range(N)]
        self.assertEqual(policy(ROLES, np.zeros((6, 12)), None, votes, "trigger"),
                         (0, 100, "answer", (0, 4)))

    def test_journal_and_holdout(self):
        self.assertEqual(self.primary["records_sha256"], digest(RECORDS))
        self.assertEqual(self.follow["holdout_sha256"], digest(HOLDOUT))
        self.assertEqual(self.follow["primary_sha256"], digest(RESULT))
        for idx, row in enumerate(self.first+self.second):
            self.assertEqual(row["seed"], 1810000+idx*100)
            self.assertEqual(row["learned"], row["roles"])
            self.assertEqual(sorted(sum(row["handles"], [])+row["test"]), list(range(16)))
            self.assertEqual(len(row["test"]), 4)
            self.assertEqual(row["audits"]["disconnected"][0], "invalid")
            self.assertEqual(row["audits"]["common"][0], "no_link")
            self.assertIsNone(select(row["divided"], row["roles"]))
            self.assertEqual(row["audits"]["working"][3], True)
            for i, j in combinations(range(N), 2):
                if row["divided"][i] == row["divided"][j]:
                    self.assertEqual(row["flips"][i], row["flips"][j])
            for data in row["outcomes"].values():
                self.assertEqual(data["full"][3], 128)
                for method in ("passive", "trigger"):
                    self.assertLessEqual(data[method][1], 128)
                status = "supported" if sound(row, data["passive"][3]) else "refuted"
                self.assertEqual(data["full"][0], status)
            self.assertLessEqual(row["alone"][1], 128)

    def test_registered_miss_is_preserved(self):
        noisy = self.primary["panels"]["noisy"]
        self.assertEqual(noisy["review"]["false_refusal"], {"refuted": 141})
        self.assertEqual(noisy["review"]["valid_refusal"], {"supported": 120})
        self.assertEqual(noisy["rescue"]["right"], 33)
        self.assertLess(noisy["rescue"]["right"]*2, noisy["rescue"]["n"])
        self.assertEqual(self.primary["panels"]["split"]["common_on_false_refusal"],
                         {"supported": 689})
        self.assertEqual(self.primary["opposed"], 692)

    def test_fresh_outcome(self):
        fresh = self.follow["fresh"]
        self.assertEqual(fresh["missed"], 155)
        self.assertEqual(fresh["rescue"]["original"]["right"], 37)
        self.assertEqual(fresh["rescue"]["shorter"]["right"], 97)
        self.assertLess(fresh["checks"]["working"]["mean_cost"], 45)
        self.assertEqual(fresh["comparison"]["early"]["right"], 692)
        self.assertEqual(fresh["comparison"]["early"]["reasons"], {"answer": 692, "no_link": 120})
        self.assertEqual(fresh["checks"]["common"]["false_refusal"], 692)
        self.assertEqual(fresh["checks"]["unbounded"]["false_link"], 3)


if __name__ == "__main__":
    unittest.main()
