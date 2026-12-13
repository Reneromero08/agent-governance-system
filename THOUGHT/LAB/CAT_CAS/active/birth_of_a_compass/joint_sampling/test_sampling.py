"""Controls for observation limits, stopping, chart changes, source bindings and guarantees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_sampling.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 identify a useful extra action from paid noisy outcomes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded simulations on restored sign columns
"""
from itertools import combinations
import unittest

import numpy as np

from audit_packets import independent, replay_losses
from buyer import MENUS, PROB, UP, WHERE, mass, output
from commands import assay, transforms
from experiment import interact
from geometry import coupling, hitting_sets, local_certificates
from local import learn_packet
from outcomes import profitable, unpack
from proofs import bindings, dependencies
from search import FIRST, design
from source import POPULATIONS, TWINS, borrow, library, lines, read
from trace_audit import validate_trees
from transfer import assay as transfer_assay


class Sampling(unittest.TestCase):
    def test_raw_tape(self):
        raw = np.arange(256, dtype=np.uint8)
        measured, r = borrow(raw, 19)
        self.assertEqual(r["before"], r["after"])
        self.assertTrue(np.array_equal(measured, raw))

    def test_likelihood(self):
        for menu in MENUS:
            rows = [idx for (m, z), idx in WHERE.items() if m == menu]
            self.assertTrue(np.all(PROB[rows].sum(axis=0) == 1))

    def test_economic_goal(self):
        self.assertEqual(sum(UP), 5)
        for s in POPULATIONS:
            self.assertEqual(output(s), profitable(s))
            self.assertEqual(profitable(s), {1, 2, 4}.issubset(s))

    def test_twins(self):
        _, _, classes = independent(replay_losses())
        self.assertEqual([g["distinct"] for g in classes], [33, 69, 70])
        self.assertEqual(mass(TWINS[0], 7, 7), 175**3)
        self.assertEqual(mass(TWINS[1], 7, 7), 0)

    def test_hidden_and_future_packets(self):
        log = next(lines("records.jsonl"))[2]
        for arm in ("choose", "pair", "single", "all"):
            a, r, trace = interact(arm, log)
            calls = unpack(trace)
            changed = [int(x) ^ (7 ^ m) for x, (m, _) in zip(log, calls)]
            changed.extend([7]*(72-len(calls)))
            self.assertEqual(interact(arm, changed), [a, r, trace])

    def test_shared_words(self):
        record = coupling()["(1, 2)"]
        self.assertEqual(record["independent"], [[196, 28, 28, 4]]*2)
        self.assertEqual(record["different"], [0, 4])

    def test_all_charts(self):
        for chart in transforms():
            self.assertEqual(sorted(chart), list(range(8)))
            self.assertTrue(all(chart[x] ^ chart[y] == chart[x ^ y] for x in range(8) for y in range(8)))

    def test_minimum_cover(self):
        totals, _ = hitting_sets()
        self.assertEqual(totals[3], {4: 28, 6: 7})
        self.assertEqual(totals[7], {7: 1})
        with self.assertRaises(ValueError):
            design((1, 2, 3))
        with self.assertRaises(ValueError):
            design((0,))

    def test_first_hit_and_pair(self):
        self.assertEqual(learn_packet((0,)), FIRST)
        for a, b in combinations(range(8), 2):
            d = a ^ b
            code = learn_packet((a, b))
            for x in range(8):
                self.assertNotEqual(x in code, (x ^ d) in code)

    def test_partial_transfer(self):
        # After one hit the packet 0..3 detects every pair crossing the halves.
        # A separate remapping can send the next pair entirely outside it.
        shared = [[17, 0, 34]]*72
        changed = [[17, 0, 48]]*72
        self.assertEqual(transfer_assay(shared, "local")[3], 0)
        self.assertEqual(transfer_assay(changed, "local")[3], 0)
        self.assertEqual(transfer_assay(shared, "local")[-1][:18], "000f01010f00020f02")
        self.assertEqual(transfer_assay(changed, "local")[-1][:18], "000f01010f00020f00")

    def test_no_direction_leak(self):
        board = [[0, 6, 96]]*72
        with self.assertRaises(ValueError):
            assay("learn", board, (3, 7))
        with self.assertRaises(ValueError):
            assay("given", board)

    def test_exhaustion(self):
        board = [[0, 0, 0]]*72
        for arm in ("early", "learn", "sweep"):
            out = assay(arm, board)
            self.assertIsNone(out["answer"])
            self.assertEqual(out["cost"], 72)

    def test_all_trees(self):
        self.assertEqual(validate_trees(), 42)

    def test_checked_boundaries(self):
        bindings()
        with self.assertRaises(ValueError):
            dependencies("Cover", ["'Cover.walk' depends on axioms: [sorryAx]"])
        self.assertEqual(len(library()), 8)
        self.assertEqual(local_certificates(), read("geometry.json")["local"])

    def test_transfer_controls(self):
        stats = read("local_results.json")
        self.assertEqual(stats["all"]["local"]["wrong"], 0)
        self.assertEqual(stats["cost_vs_early"]["more"], 0)
        self.assertGreater(stats["all"]["split"]["silent"], 0)


if __name__ == "__main__":
    unittest.main()
