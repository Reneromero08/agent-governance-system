"""Adversarial cases for inference, accounting, minimum evidence and locks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run_checks.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 know when a successful action needs a second test
BRANCH_STATUS: OPEN
OFF_MOONSHOT: simulated observers on balanced sign panels
"""
from collections import Counter
from itertools import combinations
import unittest

from wiring import POPULATIONS, lines, read
from certificates import attainable, cheapest, cube
from check_kernel import audit_lean_certificate, dependencies
from command_space import geometry, twins
from evidence import ALL, POSITIVE, compatible, compressed, covers
from policy_dp import ROOT, UNIT, exact, options, solver
from readers import ARMS, assay


class Checks(unittest.TestCase):
    def test_witness(self):
        a, b = twins()["records"]
        self.assertNotEqual(a["truth"], b["truth"])
        self.assertEqual(a["paid"], b["paid"])
        self.assertEqual((a["follow_up"], b["follow_up"]), (0, 48))
        for r in (a, b):
            board = r["losses"]
            for arm in ("early", "flexible", "immediate", "seven"):
                self.assertEqual(assay((board, board), arm)[0], r["truth"])

    def test_six_or_seven(self):
        rows = geometry()["widths"]
        self.assertEqual([r["hidden_pairs"] for r in rows], [28, 21, 15, 10, 6, 3, 1, 0, 0])

    def test_ambiguity(self):
        clean = (((15, 0), (240, 0)), (), ())
        self.assertEqual(compatible(clean, True), 255)
        self.assertEqual(compatible(clean, False), 170)
        self.assertEqual(compatible((((127, 0),), (), ()), True), 170)

    def test_forced_faces(self):
        first = (((23, 7),), (), ())
        second = ((), ((23, 7),), ())
        self.assertEqual(compressed(first), (64, 6))
        self.assertEqual(compatible(first, True), 64)
        self.assertTrue(covers(64) & POSITIVE)
        both = covers(64) & covers(compatible(second, True))
        self.assertTrue(both)
        self.assertFalse(both & POSITIVE)

    def test_all_compact_histories(self):
        # Repetition and order cannot change feasibility. All subsets
        # of the eleven attainable signatures suffice.
        faces = attainable(4)
        self.assertEqual(len(faces), 11)
        for k in range(12):
            for fs in combinations(faces, k):
                worlds = ALL
                for f in fs:
                    worlds &= covers(f)
                if worlds:
                    self.assertTrue(worlds & (ALL ^ POSITIVE))
                    self.assertEqual(bool(worlds & POSITIVE), sum(f in (1, 8, 32, 64) for f in fs) < 2)

    def test_changing_menu(self):
        state = next(branches[0] for i, p, branches in options(ROOT, False) if i == 0 and p == 23)
        self.assertEqual([(i, p) for i, p, _ in options(state, True)], [(0, 232)])
        self.assertEqual(len(list(options(state, False))), 5)
        self.assertEqual(solver(0, False)(ROOT)[0], 280*UNIT)

    def test_uncapped(self):
        result = exact()
        self.assertEqual(len(result["transitions"]), 42)
        self.assertEqual(result["uncapped"]["flexible"][0], "5573417/274400")

    def test_no_future_evidence(self):
        # Keep every paid bit, change every hidden bit in both boards.
        for arm in ARMS["moving"]:
            board = [[[66, 36, 0] for _ in range(72)] for _ in range(2)]
            old = assay(board, arm)
            seen = set()
            changed = [[[255 ^ v for v in row] for row in b] for b in board]
            for p, i, m, h in zip(*[iter(bytes.fromhex(old[-1]))]*4, strict=True):
                j = int((p, i) in seen)
                changed[j][p][i] = (changed[j][p][i] & ~m) | h
                seen.add((p, i))
            self.assertEqual(assay(changed, arm), old)
            self.assertLessEqual(old[1], 288)

    def test_certificates(self):
        self.assertEqual(len(cube()), 27)
        faces = attainable(7)
        self.assertEqual(faces.keys(), cube().keys())
        self.assertEqual(Counter(cheapest(j, faces)[0] for j in range(70)), {6: 53, 17: 12, 27: 5})
        for j in range(70):
            if POSITIVE >> j & 1:
                self.assertIsNone(cheapest(j, attainable(6)))

    def test_face_prices(self):
        labels = cube()
        self.assertEqual({labels[k]: v[0] for k, v in attainable(8).items()},
                         {s: 3 if s in ("110", "101", "011") else 7*s.count("1")+s.count("0")
                          for s in labels.values()})

    def test_drift_silent(self):
        i = read("results.json")["examples"]["moving_silent"]
        row = next(r for r in lines("purchases.jsonl") if r[0] == i)
        answer, _, warnings, _ = row[-1][0]
        self.assertIsNotNone(answer)
        self.assertNotEqual(answer, {1, 2, 4} <= set(POPULATIONS[i % 70]))
        self.assertEqual(warnings, 0)

    def test_locks(self):
        self.assertTrue(audit_lean_certificate("set_option autoImplicit false\naxiom bad : False"))
        with self.assertRaises(ValueError):
            dependencies("Faces", "'Faces.oneExtra' depends on axioms: [sorryAx]")
        with self.assertRaises(ValueError):
            dependencies("Replay", "")
