"""Challenge calibration inference, nontransitive commands and incomplete information.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B experiment.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 infer which hidden settings may safely share an action
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite command trays, reliable training and one erroneous observer
OFF-FRAME: resolves a working action from calibrated observations
"""
from itertools import combinations, product
from math import gcd
from random import Random
import unittest

import discovery
import selection


def shuffle(seed):
    rng = Random(seed)
    worlds = rng.sample([x for x in range(64) if x % 32 != 31], 62)
    pivots = rng.sample(range(31), 31)
    names = [rng.sample(range(7), 7) for _ in pivots]

    def bit(x, p, _k, code):
        j = gcd(64, worlds[x]-pivots[p]).bit_length()-1
        return code >> names[p][j] & 1

    return worlds, discovery.measure(31, 62, bit)


class Tasks(unittest.TestCase):
    def test_unlabeled(self):
        for seed in range(25):
            worlds, matrix = shuffle(seed)
            geometry = discovery.infer(matrix)
            self.assertEqual(len(geometry.blocks), 16)
            for block in geometry.blocks:
                self.assertEqual(len({worlds[x] % 16 for x in block.tokens}), 1)
                self.assertEqual(len(block.tokens), 2*len(block.families))

    def test_bad_sensors(self):
        _, matrix = shuffle(0)
        with self.assertRaises(ValueError):
            discovery.infer(matrix[:-1]+(matrix[0],))
        with self.assertRaises(ValueError):
            discovery.infer(tuple(row[:-1] for row in matrix))

    def test_sharp_partial_bounds(self):
        block = discovery.Block((0, 1), tuple(range(4)))
        yes = (1, 2, 4, 8)
        unknown = ((0, 1), (1, 2), (1, 3), (2, 4), (3, 4))
        for present in product((False, True), repeat=len(unknown)):
            choices = [item for item, selected in zip(unknown, present) if selected]
            possible = list(yes)
            for x, act in choices:
                possible[x] |= 1 << act
            low, high = discovery.bounds((block,), yes, possible)
            actual = set()
            for flags in product((False, True), repeat=len(choices)):
                table = list(yes)
                for (x, a), bit in zip(choices, flags):
                    table[x] |= int(bit) << a
                actual.add(int(not any(table[i] & table[j] for i, j in combinations(range(4), 2))))
            self.assertEqual((low, high), (min(actual), max(actual)))

    def test_nontransitive(self):
        _, matrix = shuffle(5)
        g = discovery.infer(matrix)
        target = next(block for block in g.blocks if len(block.tokens) == 4)
        a, b, c, d = target.tokens
        menus = [8]*62
        menus[a], menus[b], menus[c], menus[d] = 1, 3, 2, 4
        plan = selection.compile_plan(g, menus)
        selection.verify_distance(plan, menus, 1)
        self.assertEqual(len(plan.additions), 0)
        self.assertNotEqual(plan.answers[a], plan.answers[c])

    def test_every_edge_can_be_needed(self):
        _, matrix = shuffle(12)
        g = discovery.infer(matrix)
        target = next(block for block in g.blocks if len(block.tokens) == 4)
        for first, second in combinations(target.tokens, 2):
            menus = [1 << x for x in range(62)]
            menus[first] |= 1 << 62
            menus[second] |= 1 << 62
            plan = selection.compile_plan(g, menus)
            self.assertEqual(plan.shared, ((first, second),))
            self.assertEqual(len(plan.additions), 14)
            wrong = list(plan.answers)
            wrong[first] = first
            with self.assertRaises(ValueError):
                selection.decoder(plan._replace(answers=tuple(wrong)))

    def test_refuse_missing_success(self):
        _, matrix = shuffle(12)
        g = discovery.infer(matrix)
        with self.assertRaises(ValueError):
            discovery.learn(g, 64, lambda x, a: int(x != 0))


if __name__ == "__main__":
    unittest.main()
