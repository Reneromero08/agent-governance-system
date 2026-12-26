"""Independent checks of visibility, intervention costs and anonymous transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_instrument
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 synthesis of reversible instruments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import ast
from collections import deque
from functools import cache
from itertools import permutations
from pathlib import Path
from random import Random
import unittest

from device import Device, STATES, paired
from posthoc import compact, controls, permutation
from score import geometry, minimum
from search import classify, control, discover, shape, transfer


def truth_table_minimum(dev):
    """Retain decoys and all constants. Test the whole input-output relation."""
    ops = [op.ljust(256, b"\0") for op in dev.ops]
    start = bytes(range(16 << dev.k))
    queue = deque([(start, 0)])
    seen = {start}
    while queue:
        action, depth = queue.popleft()
        if all((z >> 4) == (y >> 4) and (y & 15) == action[z & 15]
               for z, y in enumerate(action)):
            if len({(paired(x, 4), paired(action[x], 4)) for x in STATES}) == 16:
                return depth
        for op in ops:
            nxt = action.translate(op)
            if nxt not in seen:
                seen.add(nxt)
                queue.append((nxt, depth+1))
    return None


class InstrumentTests(unittest.TestCase):
    def test_learner_imports(self):
        tree = ast.parse(Path(__file__).with_name("search.py").read_text(encoding="ascii"))
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.Import)
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, {"__self__", "__closure__"})
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module, {"collections", "itertools"})

    def test_paired_controls(self):
        for k in (1, 2, 3):
            a, b = (Device(k, 111, sealed=i) for i in (False, True))
            self.assertEqual(a.bank, b.bank)
            self.assertEqual(a.basis("old"), b.basis("old"))
            self.assertEqual(sum(x != y for x, y in zip(a.ops, b.ops, strict=True)), 1)
            self.assertEqual(a.primitives(), dict(split_pairs=0, asymmetric_buttons=1))
            self.assertEqual(b.primitives(), dict(split_pairs=0, asymmetric_buttons=0))
            for i in a.buttons:
                clean, rows = a.probe((i,), "single")
                self.assertIs(type(clean), bool)
                self.assertEqual(len(rows), 10)
                self.assertTrue(all(type(row) is frozenset for row in rows))
                self.assertEqual(rows, b.probe((i,), "single")[1])

    def test_three_presses_leave_debt(self):
        d = Device(1, 52000)
        tap = d.wires.index((1 << d.s, 4))
        terminal = d.wires.index((16, d.t))
        short = (terminal, tap, terminal)
        self.assertEqual(classify(d.basis("old"), d.probe(short, "short")), "damaged_split")
        self.assertFalse(d.validate(short)["valid"])
        for x in STATES:
            for r in d.dirts:
                _, z = d.trial(x, r, short, "debt")
                self.assertEqual(z >> 4, r ^ ((x >> d.s) & 1))
                self.assertEqual(((z >> d.s) ^ (z >> d.t)) & 1, (x >> d.t) & 1)
        for word in (short + (tap,), (tap,) + short):
            self.assertTrue(d.validate(word)["valid"])
        audit = d.audit()
        self.assertEqual(audit["pre"], audit["post"])
        self.assertGreater(audit["disturbed"], 0)

    def test_census_and_labels(self):
        d = Device(1, 52155)
        before = d.basis("old")
        choice, patterns, counts = discover(d.buttons, before, lambda w: d.probe(w, "fit"))
        self.assertTrue(d.validate(choice)["valid"])
        self.assertEqual(patterns, [shape(choice)])
        self.assertEqual([sum(c.values()) for c in counts.values()], [6, 30, 150, 750])
        self.assertEqual([c.get("winner", 0) for c in counts.values()], [0, 0, 0, 2])
        self.assertEqual(shape((17, 17, 8, 2, 8)), (0, 0, 1, 2, 1))
        self.assertIsNone(transfer(d.buttons, before, lambda w: d.probe(w, "none"), ())[0])

    def test_all_recipient_button_orders(self):
        teacher = Device(1, 700)
        pattern = shape(discover(teacher.buttons, teacher.basis("old"),
                                 lambda w: teacher.probe(w, "fit"))[0])
        for k, closed in ((2, False), (3, False), (3, True)):
            d = Device(k, 700+k, closed)
            before = d.basis("old")
            observe = cache(lambda w: d.probe(w, "repeat"))
            for order in permutations(d.buttons):
                def local(word):
                    return tuple(order[j] for j in word)
                word, schedule = transfer(d.buttons, before, lambda w: observe(local(w)), pattern)
                self.assertEqual(len(schedule), 6*(k+1))
                if closed:
                    self.assertIsNone(word)
                    continue
                action = permutation(d, local(word))
                self.assertEqual(action, permutation(d, local(compact(word))))
                self.assertEqual(action, bytes(x ^ (((x >> d.s) & 1) << d.t)
                                               for x in range(16 << k)))

    def test_full_affine_minima(self):
        for k in (1, 2, 3):
            self.assertEqual(truth_table_minimum(Device(k, 822)), minimum(k)["length"])
        self.assertIsNone(truth_table_minimum(Device(3, 822, True)))

    def test_matched_cost_and_walk(self):
        d = Device(3, 54005)
        p = (0, 1, 0, 1)
        win, schedule = transfer(d.buttons, d.basis("fit"), lambda w: d.probe(w, "fit"), p)
        control(d.buttons, d.basis("control"), lambda w: d.probe(w, "control"),
                p, schedule, Random(716))
        self.assertEqual(d.trials["fit"], d.trials["control"])
        self.assertEqual(d.presses["fit"], d.presses["control"])
        self.assertEqual(controls(d, p)[0], [(0, 6), (0, 30), (0, 120), (8, 360)])
        self.assertTrue(geometry(d, win, 5)["passed"])


if __name__ == "__main__":
    unittest.main()
