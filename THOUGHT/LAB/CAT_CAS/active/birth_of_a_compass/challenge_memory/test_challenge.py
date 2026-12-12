"""Check one-shot access, rolling compatibility, fixed decisions and the measured witness.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_challenge
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 choosing a paid comparison to challenge a remembered translation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import json
import unittest

from acquire import HERE, apply_rule, records, schedule, worlds
from audit_challenge import verify_query
from challenge import RESULT
from purchase import panel
from questions import ACTIONS, ALL, PAID, WINDOW, Observer, columns, frozen_policy, propose, stripped
from tabulate import finish


class Questions(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.row = next(records())
        cls.x = cls.row["public"]
        cls.data = json.loads(RESULT.read_bytes())

    def test_all_tied_and_empty(self):
        for q in range(16):
            self.assertEqual(propose(self.x, q, 1, ()), (96, q, q))
            self.assertEqual(propose(self.x, q, 1, (ALL, 0)), (0, q, q))
            self.assertEqual(propose(self.x, q, 1, (1 << 1,)), (1, q, q))

    def test_unique_rival_and_cyclic_tie(self):
        # The complement disagrees everywhere. The first cyclic site must win.
        for q in range(16):
            self.assertEqual(propose(self.x, q, 0, (1 << 1,)), (1, q, q))
            n, j, split = propose(self.x, q, 0, (1 << 2,))
            diff = apply_rule(2, self.x) ^ apply_rule(0, self.x)
            first = next(k % 16 for k in range(q, q+16) if diff >> (k % 16) & 1)
            self.assertEqual((n, j, split), (1, first, q))

    def test_query_before_answer_and_single_use(self):
        paid = []
        x, q, buy = panel(self.row, schedule(1500), paid)
        self.assertFalse(paid)
        bits = buy([q]*16)
        self.assertEqual(len(bits), 16)
        self.assertEqual(len(set(bits)), 1)
        with self.assertRaises(ValueError):
            buy([q]*16)
        self.assertEqual(len(paid), 1)

    def test_reject_unpaid_query_and_bad_bit(self):
        for raw in (b"[12,4,[[4,1]]]", b"[12,4,[[5,2]]]"):
            _, _, pay = next(stripped(raw))
            with self.assertRaises(ValueError):
                pay([5])

    def test_history_expires_and_does_not_exclude_a_rule_forever(self):
        observer = Observer("challenge", frozen_policy())
        observer.history.append(0)
        observer.history.extend([ALL]*(WINDOW-1))
        self.assertEqual(propose(self.x, 0, 0, observer.history)[0], 0)
        observer.history.append(ALL)
        self.assertEqual(propose(self.x, 0, 0, observer.history)[0], 96)

    def test_trace(self):
        rows = PAID.read_bytes().splitlines()
        base = 3*96+91
        masks = []
        for x, _, pairs in map(json.loads, rows[base-5:base]):
            j, bit = pairs[4]
            masks.append(columns(x)[j] ^ (0 if bit else ALL))
        x, q, pairs = json.loads(rows[base])
        self.assertEqual(propose(x, q, 2, masks), (3, 8, 3))
        self.assertEqual(pairs[4], [3, 1])
        self.assertEqual([apply_rule(h, x) >> 8 & 1 for h in (2, 0, 9, 85)], [0, 1, 1, 1])
        entry = json.loads(ACTIONS.read_bytes().splitlines()[3*80+91-16])[4]
        cols = [{k for k in range(96) if mask >> k & 1} for mask in columns(x)]
        sets = [{k for k in range(96) if m >> k & 1} for m in masks]
        # Deliberately forge a uniform purchase in the challenge arm.
        with self.assertRaises(ValueError):
            verify_query(entry, cols, q, 1, sets)

    def test_no_query_conditioned_world(self):
        spec = schedule(1500)
        row = next(r for r in records() if r["i"] == spec["fork"])
        for q in range(16):
            self.assertEqual(worlds(row, spec), worlds(dict(row, q=q), spec))

    def test_criteria_can_fail(self):
        streams = json.loads(RESULT.read_bytes())["streams"]
        self.assertTrue(finish(streams)["combined"])
        for r in streams:
            r["scores"]["novel"]["challenge"]["uses"] = r["scores"]["novel"]["uniform"]["uses"]
            r["returns"]["challenge"]["prompt"] = False
            r["scores"]["shuffle"]["challenge"]["uses"] = r["scores"]["shuffle"]["challenge"]["n"]
        self.assertFalse(any(finish(streams)["criteria"].values()))

    def test_decomposition(self):
        diagnosis = json.loads((HERE / "diagnosis.json").read_bytes())
        for arm, rows in diagnosis["controls"].items():
            scores = self.data["summary"][arm]
            for p, row in rows.items():
                e = row["errors"]
                self.assertAlmostEqual(e["live_change"]+e["archive_change"],
                                       scores[p]["brier"]-scores["uniform"]["brier"])
                self.assertEqual(row["before_five"]+row["thereafter"], scores[p]["uses"])


if __name__ == "__main__":
    unittest.main()
