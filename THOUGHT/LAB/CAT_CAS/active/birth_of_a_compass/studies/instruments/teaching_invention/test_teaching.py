"""Cross-check the physical trials, feedback boundary, search limits and circular algebra.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_teaching
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 experiment selection and Q34 teaching instrument discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""
import ast
from collections import Counter
from itertools import permutations
from pathlib import Path
from random import Random
import unittest

from exhaustive import census
from followup import coverage, geometry, untaught
from learner import algebra, calibrate, expand, independent, program, search
from ring import DATA, Ring, rank, sample, turns
from run import run_case
from train import Session, cost, training_set


def scalar(p, f, mask):
    # Direct parity over starting positions, independent of any rank model.
    return tuple(sum((f >> ((r+i) % p)) & 1 for i in range(p) if mask >> i & 1) % 2
                 for r in range(p))


class TeachingTests(unittest.TestCase):
    def test_no_device_imports(self):
        tree = ast.parse(Path(__file__).with_name("learner.py").read_text(encoding="ascii"))
        for node in ast.walk(tree):
            self.assertNotIsInstance(node, ast.Import)
            if isinstance(node, ast.ImportFrom):
                self.assertIn(node.module, {"functools", "math"})
            if isinstance(node, ast.Attribute):
                self.assertNotIn(node.attr, {"__self__", "__closure__"})

    def test_all_button_orders(self):
        dev = Ring(16, 173, 128)
        view = Session(dev)
        for order in permutations(dev.buttons):
            chosen = calibrate(dev.buttons, lambda b: dev.probe((order[b],)))
            self.assertEqual(tuple(order[b] for b in chosen), view.roles)
        for illegal in (0, 1, 7, 1 << 16):
            with self.assertRaises(ValueError):
                program(16, view.roles, illegal)
        for op, inv in zip(dev.ops, dev.inverse, strict=True):
            self.assertEqual(op.translate(inv), bytes(range(256)))

    def test_direct_scalar_against_packed_device(self):
        p = 8
        for f in training_set():
            dev = Ring(p, f, 31415)
            view = Session(dev)
            s, t, _, _ = dev.ports
            for m in range(1, 256):
                if m.bit_count() % 2:
                    continue
                effect = scalar(p, f, m)
                (clean, _), rows = dev.run(DATA, program(p, view.roles, m), "direct")
                self.assertTrue(clean)
                for x, row in enumerate(rows):
                    self.assertEqual(row, bytes(x ^ ((v & (x >> s)) << t) for v in effect))
                expected = ("variable" if len(set(effect)) > 1 else
                            "split" if effect[0] else "unchanged")
                self.assertEqual(view.query(m), expected)
            audit = dev.audit()
            self.assertEqual(audit["pre"], audit["post"])

    def test_all_eight_bit_tables(self):
        tallies = Counter()
        for f in range(1, 255):
            h = rank(f, 8)-1
            tallies[h] += 1
            for j, m in enumerate(expand(8, 13), 1):
                expected = {0, 1} if j < h else {int(j == h)}
                self.assertEqual(set(scalar(8, f, m)), expected)
        result = census(8, 13)
        self.assertEqual([tallies[i] for i in range(1, 8)], result["rank_counts"])
        self.assertEqual(result["hits"], 254)

    def test_rank_sampler_and_tight_budget(self):
        for p in (8, 16, 32):
            masks = expand(p, 13)
            self.assertEqual(masks, algebra(p))
            self.assertEqual(untaught(p), 13)
            self.assertEqual(independent(p), (12, 76))
            lengths = Counter()
            for h in range(1, p):
                f = sample(p, h, Random(p+h))
                self.assertEqual(rank(f, p), h+1)
                seen = []

                def ask(mask):
                    seen.append(mask)
                    values = set(scalar(p, f, mask))
                    return "variable" if len(values) > 1 else "split" if 1 in values else "unchanged"

                self.assertEqual(search(p, ask, masks, True), masks[h-1])
                lengths[len(seen)] += 1
            self.assertEqual(lengths, {k+1: 1 << k for k in range(p.bit_length()-1)})

    def test_matched_cost_and_sealed(self):
        for p in (16, 32):
            i = 9
            a = run_case(p, i, 2, 13)
            b = run_case(p, i, 2, 13, True)
            for key in ("seed", "table", "ports", "bank", "roles"):
                self.assertEqual(a[key], b[key])
            self.assertEqual(a["scores"]["taught"], [1])
            self.assertFalse(any(sum(v) for v in b["scores"].values()))
            self.assertGreater(b["partial"], 0)
            budget = cost(p, p.bit_length()-1)
            for row in (a, b):
                for trial in row["trials"]:
                    self.assertEqual(len(trial["log"]), budget["masks"])
                    presses = 3+sum(len(program(p, row["roles"], m)) for m,_ in trial["log"])
                    self.assertEqual(20*p*presses, budget["presses"])

    def test_non_power_of_two_obstruction(self):
        # Post hoc counterexample. The two marks have exact cyclic period 12.
        p, f = 12, 17
        self.assertEqual(len(set(turns(f, p))), p)
        checked = 0
        for mask in range(1, 1 << p):
            if mask.bit_count() % 2:
                continue
            g = scalar(p, f, mask)
            self.assertFalse(all(g))
            self.assertTrue(all(g[i] ^ g[i+4] ^ g[i+8] == 0 for i in range(4)))
            checked += 1
        self.assertEqual(checked, 2047)
        self.assertEqual(coverage(p), dict(possible=3584, impossible=510))

    def test_inclusion_requires_seed(self):
        for d in (3, 4, 5):
            p = 1 << d
            for code in independent(p):
                g = geometry(p, code)
                self.assertEqual(g["dimensions"], [d, d])
                self.assertEqual(g["edges"], d*p//2)
                self.assertEqual(g["admissible_vertices"], p-1)
                self.assertEqual(g["admissible_edges"], d*(p//2-1))


if __name__ == "__main__":
    unittest.main()
