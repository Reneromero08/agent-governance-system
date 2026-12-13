"""Independent finite controls for measurements, side information and codebooks."""
from itertools import combinations, product
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import canon_handoff as canon
import handoff_study as trial
from _lib.handoff import Handoff


def graph_rows(points, edges):
    # A context appears at both ends of its edge and requires opposite answers.
    rows = [(x, ("single", i), 0) for i, x in enumerate(points)]
    for i, j in edges:
        rows.extend([(points[i], (i, j), 0), (points[j], (i, j), 1)])
    return rows


class HandoffTests(unittest.TestCase):
    def test_complete_information_can_still_fail(self):
        with self.assertRaisesRegex(ValueError, "rows .0, 2"):
            Handoff([((2,), 1, 1), ((2,), 0, 0), ((2,), 1, 0)])
        for rows in ([], [((1,), 1, 0), ((), 1, 0)]):
            with self.assertRaises(ValueError):
                Handoff(rows)

    def test_receiver_alone(self):
        p = Handoff([((), "a", 4), ((), "b", 5)])
        self.assertEqual(p.fixed(), (0, ()))
        self.assertEqual(p.minimum(), (0,))
        plan = p.compile([0])
        self.assertEqual((plan.depth, plan.bits), (0, 0))
        self.assertEqual(plan.receive(plan.send(self.fail), "b"), 5)
        with self.assertRaises(KeyError):
            plan.receive(0, "c")

    def test_bad_codes_and_costs(self):
        p = Handoff([((0, 1), 1, "a"), ((1, 0), 1, "b")])
        for code in ([0, 0], [0], [1, 2], [0, -1]):
            with self.assertRaises(ValueError):
                p.compile(code)
        self.assertEqual(p.fixed([9, 1]), (1, (1,)))
        self.assertIsNone(p.minimum(0))
        with self.assertRaises(ValueError):
            p.encode(0)

    def test_clique_is_only_a_lower_bound(self):
        rows = graph_rows([(i,) for i in range(5)], [(i, (i+1) % 5) for i in range(5)])
        p = Handoff(rows)
        self.assertEqual(len(p.clique()), 2)
        self.assertIsNone(p.encode(2))
        self.assertEqual(p.compile(p.minimum()).symbols, 3)

    def test_every_graph_on_two_binary_signs(self):
        points = list(product(range(2), repeat=2))
        possible = list(combinations(range(4), 2))
        for mask in range(64):
            edges = [e for i, e in enumerate(possible) if mask >> i & 1]
            rows = graph_rows(points, edges)
            p = Handoff(rows)
            # Enumerate all messages and check whether either single reading
            # determines the entire code. Two readings always recover the point.
            oracle = {}
            for color in product(range(4), repeat=4):
                if any(color[i] == color[j] for i, j in edges):
                    continue
                single = any(len(set(zip(column, color))) == 2 for column in zip(*points))
                count = len(set(color))
                depth = 0 if count == 1 else 1 if single else 2
                for d in range(depth, 3):
                    oracle[d] = min(oracle.get(d, 4), count)
            self.assertEqual(p.depth, min(oracle))
            for d, n in oracle.items():
                plan = p.compile(p.minimum(d))
                self.assertLessEqual(plan.depth, d)
                self.assertEqual(plan.symbols, n)
                for x, s, y in rows:
                    self.assertEqual(plan.receive(plan.send(x.__getitem__), s), y)

    def test_branching_reduces_reads(self):
        rows = [(x, None, x[1+x[0]]) for x in product(range(2), repeat=3)]
        p = Handoff(rows)
        self.assertEqual((p.fixed()[0], p.depth), (3, 2))
        plan = p.compile(p.minimum(2))
        self.assertEqual(plan.bits, 1)
        for x, side, y in rows:
            got = []
            def read(j):
                got.append(j)
                return x[j]
            self.assertEqual(plan.receive(plan.send(read), side), y)
            self.assertEqual(got, [0, 1+x[0]])


class TransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.saved = json.loads(trial.RECEIPT.read_text())
        cls.summary, cls.pairs = trial.paired_rows()

    def test_one_paired_row(self):
        self.assertEqual(self.summary["placements"], 128)
        self.assertEqual(self.summary["decisive_contexts"], 24)
        self.assertEqual(len(self.pairs), 384)
        # Direct two-port rule for the pre-agreed reference.
        reference = (-4, 1, 3, 2)
        restricted = [(v, k) for u, v, k in self.pairs if u == reference]
        self.assertEqual(len(restricted), 16)
        for v, k in restricted:
            # The second preparation is ++--. Among the compatible routes
            # only input +2 sends both positive signs to port four.
            self.assertEqual(k == 384, v[3] == 2)
            self.assertEqual(k == 384, trial.traces(v)[3] == trial.traces(v)[7] == 1)

    def test_all_budgets_and_tape(self):
        receipt = trial.run(self.saved)
        self.assertEqual(json.loads(json.dumps(receipt)), self.saved)
        tasks = receipt["tasks"]
        for key, counts in {"private_curve_signs": (7, 5, 13),
                            "private_curve_six_signs": (7, 6, 12),
                            "private_certain_signs": (6, 5, 8),
                            "private_certain_probes": (2, 2, 10),
                            "public_certain_signs": (2, 2, 2)}.items():
            r = tasks[key]
            self.assertEqual((r["fixed"], r["reads"], r["symbols"]), counts)
        self.assertEqual([tasks[f"clock_{j}"]["symbols"] for j in range(6)], [3, 2, 2, 2, 3, 2])

    def test_signs_and_routes_under_private_port_names(self):
        act = trial.independent.act
        for code in trial.independent.group(4):
            back = trial.independent.inverse(code)
            for v in {v for _, v, _ in self.pairs}:
                private = trial.response(v, code)
                for t in trial.ANCHORS:
                    self.assertEqual(act(code, act(private, act(back, t))), act(v, t))

    def test_historical_dictionary(self):
        self.assertEqual(len(canon.table()), 31)
        for symbol in canon.table():
            self.assertTrue(canon.resolve_original(symbol))
        with self.assertRaises(KeyError):
            canon.resolve_original("@C:unknown")
        with patch.object(canon.subprocess, "check_output", return_value=b"wrong content"):
            with self.assertRaises(ValueError):
                canon.resolve_original(next(iter(canon.table())))


if __name__ == "__main__":
    unittest.main()
