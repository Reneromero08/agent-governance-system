"""Adversarial tests of the separation between stock and a policy that works.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 separate quoting, placing and using a minimum observer bank
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from functools import cache
from itertools import combinations, product
import unittest

from calibrate import Calibration
from execution import Instruments, calibration_leaves, compile_policy
from experiment import Bench
from groups import Panel, bits
from limits import exclude_calibration, exclude_deployment
from stacks import assemble, questions, training


def brute(worlds, low):
    """Zero faults, four families. Ignore every hierarchy lower bound."""
    rows = []
    for x in worlds:
        for i in range(4):
            for bit in (0, 1):
                signals = tuple(bit if i == j else 2 if i ^ j == x else 3 for j in range(4))
                rows.append((i, bit, signals))
    tests = [(i, frozenset(j for j, (_, _, row) in enumerate(rows) if (mask >> row[i]) & 1))
             for i in range(4) for mask in range(1, 15)]

    @cache
    def solve(left, bank):
        if len({rows[j][:2] for j in left}) <= 1:
            return True
        for i, yes in tests:
            if not bank[i] or not left & yes or left <= yes:
                continue
            after = bank[:i]+(bank[i]-1,)+bank[i+1:]
            if solve(left & yes, after) and solve(left-yes, after):
                return True
        return False

    return solve(frozenset(range(len(rows))), tuple(1+int(i not in low) for i in range(4)))


class Decisions(unittest.TestCase):
    def test_unrestricted_small_game(self):
        # Every 6-copy placement fails on every pair of matchings,
        # even with arbitrary adaptive questions and no inversions.
        for two in combinations((1, 2, 3), 2):
            for low in combinations(range(4), 2):
                self.assertFalse(brute(two, low))
            for i in range(4):
                self.assertTrue(brute(two, (i,)))
        self.assertTrue(brute((1,), (0, 2)))
        self.assertFalse(brute((1,), (0, 1)))

    def test_false_certificates(self):
        p = Panel(4)
        with self.assertRaisesRegex(ValueError, "attainable"):
            exclude_calibration(Calibration(p, "matching"), 2)
        low = next(p.placements(1))
        with self.assertRaisesRegex(ValueError, "shorter"):
            exclude_deployment(p, 1, low, 7)
        q = Panel(8)
        bad = Calibration(q, "matching")
        self.assertIsNone(bad.search(q.all, 8))
        root = (8, q.signature(q.all)[0])
        bad.failures[root] = 1
        with self.assertRaisesRegex(ValueError, "Damaged"):
            exclude_calibration(bad, 8)

    def test_corrupt_program(self):
        p = Panel(4)
        for code in ([], [0], [3, 0, 0], [65535], [1]):
            with self.assertRaises(ValueError):
                compile_policy(p, p.all, (4, 4, 4, 3), code, 9)

    def test_swapped_sensor(self):
        p = Panel(4)
        lab = Instruments(p, Bench(12455001), 12455002)
        plan = Calibration(p, "place").construct(1)
        calibration_leaves(p, plan, lab)
        # Tell one recipient that a different family presented its token.
        chart = list(lab.charts[0])
        i, j, _ = p.questions[plan[0]]
        other = next(q for q in range(4) if q not in (i, j)
                     and chart[2*i][j] != chart[2*q][j])
        for u in (0, 1):
            a, b = 2*i+u, 2*other+u
            chart[a], chart[b] = chart[b], chart[a]
        lab.charts[0] = chart
        with self.assertRaisesRegex(ValueError, "drift"):
            calibration_leaves(p, plan, lab)

    def test_new_labels(self):
        p = Panel(8)
        lab = Instruments(p, Bench(13360101), 13360102)
        plan = Calibration(p, "exterior").construct(8)
        leaves = calibration_leaves(p, plan, lab)
        self.assertEqual(sum(w.bit_count() for w, _ in leaves), 315)
        self.assertEqual(sum(w.bit_count() for w, _ in leaves if p.matching_count(w) > 1), 218)
        for w, _ in leaves:
            pairings = {tuple(e for e, value in enumerate(p.tables[j]) if value == 1)
                        for j in bits(w)}
            self.assertEqual(len(pairings), w.bit_count())
        # Inspect the worst ambiguity without the search engine.
        for w, _ in leaves:
            if w.bit_count() != 4:
                continue
            lows = list(p.placements(w, True))
            self.assertEqual(len(lows), 1)
            for i, j in combinations(lows[0], 2):
                def views(source):
                    return {tuple(lab.charts[k][2*source][r] for r in p.names if r not in (i, j))
                            for k in bits(w)}
                self.assertTrue(views(i).isdisjoint(views(j)))

    def test_external_letters(self):
        # A group left unresolved must be safe even if it
        # is never assigned a partner. Check every wiring on three groups.
        lab = Bench(13112199)
        for flags in product((1, 2, 3), repeat=3):
            rows = assemble(flags, 13112517, lab)
            known, _ = training(rows, 3, 6)
            for q in range(3):
                probes = questions(3, known[:q], 1)
                words = [sum((row[i] in yes) << j for j, (i, yes) in enumerate(probes))
                         for row in rows]
                self.assertEqual(min((a ^ b).bit_count() for a, b in combinations(words, 2)), 3)


if __name__ == "__main__":
    unittest.main()
