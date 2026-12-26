"""Try different branch orders, independent alphabets and a brute force small game.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer measurement geometry and robust decision cost from anonymous trials
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite panels of hidden observer families with reliable training
OFF-FRAME: resolves the hidden token under corrupted replies
"""
from functools import cache
from itertools import combinations_with_replacement, product
import json
from random import Random
import unittest

from partitions import compile_tree, infer
from rejections import certify, initial
from solver import synthesize
from stock import verify_code
from panels import HERE, catalog


def other_order(height):
    if not height:
        return ["."]
    return ["."]+["+"+a+b for a, b in combinations_with_replacement(other_order(height-1), 2)]


def normal(shape):
    it = iter(shape)

    def consume():
        if next(it) == ".":
            return "."
        return "+"+"".join(sorted((consume(), consume())))

    return consume()


def shuffled(pivots, seed):
    rng = Random(seed)
    settings = list(pivots)+[p+32 for p in pivots]
    rng.shuffle(settings)
    columns = rng.sample(pivots, len(pivots))
    codes = [rng.sample(range(7), 7) for _ in pivots]

    def label(x, p):
        d = (x-p) % 64
        return (d & -d).bit_length()-1 if d else 6

    return tuple(bytes(m[label(x, p)] for m, p in zip(codes, columns)) for x in settings)


def brute(matrix, extra, depth):
    """Direct enumeration with no hierarchy, sibling or pair pruning."""
    tests = []
    for col in zip(*matrix):
        letters = sorted(set(col))
        tests.append({tuple(int(z in keep) for z in col)
                      for bits in product(range(2), repeat=len(letters))
                      for keep in [{z for z, bit in zip(letters, bits) if bit}]})

    @cache
    def feasible(state, remaining, d):
        if sum(bool(x) for x in state) <= 1:
            return True
        if state.count(2)*(d+1)+state.count(1) > 1 << d:
            return False
        for i, options in enumerate(tests):
            if not remaining[i]:
                continue
            rest = remaining[:i]+(remaining[i]-1,)+remaining[i+1:]
            for answer in options:
                if all(feasible(tuple(max(0, x-(a != b)) for x, a in zip(state, answer)),
                                rest, d-1) for b in range(2)):
                    return True
        return False

    return feasible((2,)*len(matrix), tuple(3+int(i in extra) for i in range(len(tests))), depth)


class Panels(unittest.TestCase):
    def test_independent_shape_order(self):
        saved = json.loads((HERE/"census.json").read_bytes())
        alternate = [t for t in other_order(5) if t.count(".") < 32]
        plans, bounds = synthesize(alternate)
        self.assertEqual(len(alternate), 2278)
        self.assertEqual(bounds["checks"]["nonvolume"], 182)
        self.assertEqual({normal(s): v[0] for s, v in plans.items()},
                         {s: v[1] for s, v in saved["census"].items()})

    def test_relabel_every_geometry(self):
        for j, (shape, _, pivots) in enumerate(catalog()):
            matrix = shuffled(pivots, 2991000+j)
            learned = infer(matrix)
            self.assertEqual(learned.shape, shape)
            self.assertEqual(verify_code(learned, matrix, 2), 5)

    def test_direct_four_family_games(self):
        for shape, _, pivots in catalog():
            if len(pivots) == 4:
                matrix = shuffled(pivots, 2994000)
                chart = infer(matrix)
                self.assertEqual(brute(matrix, chart.extras, 6), shape == "+++....")
                self.assertTrue(brute(matrix, chart.extras, 7))

    def test_wrong_certificates(self):
        losing = "++..+.."
        winning = "+++...."
        certify([(6, initial(losing))], {losing: 7})
        with self.assertRaisesRegex(ValueError, "Missing root"):
            certify([], {losing: 7})
        with self.assertRaisesRegex(ValueError, "Unrefuted"):
            certify([(6, initial(winning))], {winning: 7})
        matrix = shuffled((1, 2, 3), 17)
        chart = infer(matrix)
        for damaged in [(0,), (2, 0), (65535,)]:
            with self.assertRaises(ValueError):
                compile_tree(chart, matrix, damaged, 5)

    def test_invalid_geometry(self):
        good = shuffled((1, 2, 3, 4), 18)
        for rows in ((), good[:-1], good[:-1]+(good[0],),
                     tuple(row[:3]+row[:1] for row in good)):
            with self.assertRaises(ValueError):
                infer(rows)
        # Every column still has two private tokens, but members of a
        # private pair now disagree on another column.
        bad = [bytearray(row) for row in good]
        col = [row[0] for row in good]
        a = col.index(next(z for z in col if col.count(z) == 4))
        b = col.index(next(z for z in col if col.count(z) == 2))
        bad[a][0], bad[b][0] = bad[b][0], bad[a][0]
        with self.assertRaises(ValueError):
            infer(bad)


if __name__ == "__main__":
    unittest.main()
