"""Challenge the stock bounds, calibration certificates and deployment replay.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 trade reliable calibration for installed copies while leaving the wiring hidden
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synthetic binary hierarchies with local frequency lists and reliable calibration
OFF-FRAME: resolves the addressed private setting
"""
from itertools import combinations
import re
import unittest

from envelopes import check_maximal, maximal
from replay_stock import observed, verify
from sixteen import (CONTROL, ODD, allowed, complete_supports, obstruction, packed)
from stock_model import HERE, Panel, bits, build, choose, independent, insist, links, supports


def execute(base, low, row, bad=None, f=0):
    """Independent named-copy simulation, using a single physical letter row."""
    n = len(row)
    actions = iter(base)

    def decode():
        q = next(actions)
        if q >= 128:
            return q-128
        return q, next(actions), decode(), decode()

    node = decode()
    seen, trace = [0]*n, []

    def ask(q, mask):
        j = seen[q]
        seen[q] += 1
        insist(seen[q] <= 2*f+1+(q not in low), "Overrun")
        bit = (mask >> row[q] & 1) ^ (bad == (q, j))
        trace.append((q, j, mask, bit))
        return bit

    if f:
        received = [ask(q, 1 << b) for q in range(n) for b in (0, 1)]
        if sum(received) == 1:
            return received.index(1), trace
    while not isinstance(node, int):
        q, mask, a, b = node
        node = b if ask(q, mask) else a
    return node, trace


def full_chart(order):
    return tuple(tuple(x % 2 if x//2 == q else 1+(order[x//2] ^ order[q]).bit_length()
                       for q in range(len(order))) for x in range(2*len(order)))


class Stock(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.p = Panel(8)
        cls.charts = [tuple(cls.p.readings(k, x//2, x%2) for x in range(16)) for k in range(315)]
        text = (HERE/"Sixteen.lean").read_text(encoding="utf-8")
        cls.witness = [tuple(int(d, 16) for d in reversed(h))
                       for h in re.findall(r"=> 0x([a-f0-9]{16})", text)]
        cls.large, cls.population = complete_supports()

    def test_extremes_and_purchases(self):
        self.assertEqual(choose(supports(self.p, self.p.all)), (0,))
        for k in range(315):
            s = supports(self.p, 1 << k)
            self.assertEqual(len(choose(s)), 4)
            self.assertEqual(s, observed([self.charts[k]]))

    def test_original_placement_fails_with_one_extra(self):
        low = (0, 1, 4, 5)
        table = supports(self.p, (1 << 51) | (1 << 264))
        self.assertEqual(len(choose(table, low, True)), 2)
        self.assertEqual(len(choose(table, low)), 3)
        for group in combinations(low, 3):
            self.assertIsNone(build(table, group, equal=False))

    def test_missing_envelope_fails(self):
        low = (0, 1)
        kept = maximal(self.p, low)
        self.assertEqual(len(kept), 36)
        check_maximal(self.charts, low, kept)
        with self.assertRaises(ValueError):
            check_maximal(self.charts, low, kept[:-1])

    def test_independent_fault_replay(self):
        # Four placements including the full prior and a previously
        # obstructed pair. Actual stock names include unused copies.
        for w in (self.p.all, 1, (1 << 51) | (1 << 264), (1 << 165) | (1 << 174)):
            table = supports(self.p, w)
            low = choose(table)
            program = build(table, low)
            for f in (0, 1):
                faults = [None]
                if f:
                    faults.extend((q, j) for q in range(8) for j in range(4-(q in low)))
                for x in range(16):
                    for bad in faults:
                        ref = None
                        for k in bits(w):
                            answer, path = execute(program, low, self.charts[k][x], bad, f)
                            self.assertEqual(answer, x)
                            if ref is None:
                                ref = path
                            self.assertEqual(path, ref)
                            self.assertLessEqual(len(path), 16*f+8)

    def test_corrupt_program_or_missing_spare_fails(self):
        table = supports(self.p, self.p.all)
        code = build(table, (0,))
        bank = (1,)+(2,)*7
        self.assertEqual(verify(table, bank, code)["assignments"], 512)
        for bad in (code+b"X", code[:-1]+bytes([255])):
            with self.assertRaises(ValueError):
                verify(table, bank, bad)
        with self.assertRaises(ValueError):
            verify(table, (1,)*8, code)

    def test_six_permutations_force_lower_bounds(self):
        self.assertEqual(len(self.witness), 6)
        for order in self.witness:
            self.assertEqual(sorted(order), list(range(16)))
            self.assertTrue(allowed(order))
        table = observed(full_chart(w) for w in self.witness)
        self.assertEqual(set(links(table)), set(links(self.large)))
        self.assertTrue(all(not actual & ~permitted for a, b in zip(table, self.large)
                            for actual, permitted in zip(a, b)))
        for triple in independent(links(table), range(16), 3):
            self.assertTrue(obstruction(table, triple))
            self.assertIsNone(build(table, triple))
            code = build(table, triple, equal=False)
            bank = tuple(1+(q not in triple) for q in range(16))
            self.assertGreater(verify(table, bank, code)["unequal"], 0)

    def test_bit_changes_triple_but_no_pair(self):
        total = 0
        for answer in (True, False):
            table, population = complete_supports(answer)
            total += population
            self.assertEqual(set(links(self.large)), set(links(table)))
            self.assertIsNotNone(build(table, (0, 1, 2)))
            q, i = CONTROL
            self.assertEqual(bool(table[q][i] & ODD), answer)
            self.assertEqual(bool(table[q][i] & ~ODD), not answer)
        self.assertEqual(total, self.population)

    def test_two_independent_blocks(self):
        table = packed(self.large, 2)
        order = self.witness[0]+tuple(16+i for i in self.witness[1])
        actual = full_chart(order)
        for equal, low in [(False, (0, 1, 2, 16, 17, 18)), (True, (0, 1, 16, 17))]:
            code = build(table, low, equal=equal, width=16)
            for x, row in enumerate(actual):
                self.assertEqual(execute(code, low, row)[0], x)
                for q in range(32):
                    for j in range(4-(q in low)):
                        self.assertEqual(execute(code, low, row, (q, j), 1)[0], x)


if __name__ == "__main__":
    unittest.main()
