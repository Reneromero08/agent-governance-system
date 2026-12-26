"""Independent tests of acquisition, composition, pairing and reachability.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_complement
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discovery from complementary observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed probes outside Wall 2
"""
from collections import Counter
from fractions import Fraction as F
from itertools import product
from random import Random
import unittest

from world import A, B, ANCHORS, INPUTS, MAPS, ORIGIN, act, response, route
from atlas import IDS, enumerate_all, tails
from census import census, generated, vertex_bits
from compare import counterexample, family, recoupled, shuffled
from learn import apply, identify, local, observe, predict, receive, send, words
from learner import infer
from tesseract import check, phi


def readout(code, actions):
    x = tuple(act(code, state) for state in ANCHORS)
    return x, tuple(tuple(act(code, act(a, s)) for s in ANCHORS) for a in actions)


class TransmissionTests(unittest.TestCase):
    def test_all_routes_identified(self):
        for a in MAPS:
            learned = identify(ANCHORS, [act(a, x) for x in ANCHORS])
            self.assertEqual(learned, a)
            self.assertEqual([apply(learned, x) for x in INPUTS], [act(a, x) for x in INPUTS])

    def test_ambiguous_input_rejected(self):
        with self.assertRaises(ValueError):
            identify(ANCHORS[:2], ANCHORS[:2])

    def test_cross_alphabet_message(self):
        original = readout(MAPS[29], MAPS)
        recipient = readout(MAPS[113], MAPS)
        encoded = send(original)
        self.assertEqual(len(encoded), 578)
        self.assertEqual(receive(encoded, recipient[0], len(MAPS)), local(recipient))
        with self.assertRaises(ValueError):
            receive(encoded[:-1], recipient[0], len(MAPS))
        with self.assertRaises(ValueError):
            receive(encoded[:-1]+bytes([255]), recipient[0], len(MAPS))

    def test_marginal_control(self):
        answers = tuple(int(m[0]*m[1] > 0) for m in MAPS)
        actions = dict(A=tuple(response(A,m) for m in MAPS), B=tuple(response(B,m) for m in MAPS))
        idx = shuffled(answers, 31710)
        self.assertEqual(sorted(idx), list(range(384)))
        recoded = recoupled(actions, answers, idx)
        self.assertNotEqual(actions["B"], recoded["B"])
        self.assertEqual(Counter(zip(recoded["B"], answers)), Counter(zip(actions["B"], answers)))
        self.assertEqual(observe(recoded["A"], answers), infer(list(zip(actions["A"], answers))))
        self.assertEqual(observe(recoded["B"], answers), infer(list(zip(actions["B"], answers))))


class GeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.atlas = enumerate_all()

    def test_composition_order_and_forecast(self):
        actions = {k: tuple(response(v, m) for m in MAPS) for k,v in (("A", A), ("B", B))}
        answers = tuple(int(m[0]*m[1] > 0) for m in MAPS)
        programs = words(actions)
        self.assertEqual(len(programs), len(MAPS))
        self.assertEqual(set(map(route, programs)), set(MAPS))
        self.assertEqual(route("BABB"), (-2,-1,-3,-4))
        forecasts = predict(actions, answers, programs)
        self.assertEqual({route(w): h for w,h in forecasts.items()},
                         {r: x.hist for r,x in self.atlas.items()})

    def test_shortest_witness(self):
        for length in range(4):
            for w in product("AB", repeat=length):
                self.assertLess(tails(self.atlas[route(w)].hist)[-1], 1)
        self.assertEqual(tails(self.atlas[route("BABB")].hist), (1,1,1))

    def test_opposite_worlds(self):
        case = counterexample("BABB")
        self.assertEqual(case["identical"], 384)
        self.assertEqual(case["original"]["counts"], dict(certain=384))
        self.assertEqual(case["alternative"]["counts"], dict(balanced=384))
        other = case["other_button"]
        self.assertEqual(self.atlas[route("BABB", A, other)].hist, ((F(1,2), F(1)),))
        for x in INPUTS:
            z = act(route("BABB"), x)
            self.assertEqual(z == tuple(-v for v in x), x[0] == x[1])
            y = act(route("BABB", A, other), x)
            self.assertNotEqual(y[0] == y[1], x[0] == x[1])

    def test_cycle_types(self):
        for h in MAPS:
            self.assertEqual(family(response(A, h)), (-3,1))
            self.assertEqual(family(response(B, h)), (-4,))

    def test_antipodal_fibers_and_projection(self):
        for x in INPUTS:
            self.assertEqual({y for y in INPUTS if phi(x) == phi(y)},
                             {x, tuple(-i for i in x)})
            self.assertEqual(phi(x)[:3], tuple(x[0]*v for v in x[1:]))
        geometry = check(self.atlas)
        self.assertEqual(geometry["matched_curves_and_matrices"], 384)
        self.assertEqual(geometry["shadow_diagonals"], 12)
        self.assertEqual(geometry["pair_actions"], 192)

    def test_closure_independent_products(self):
        table = [[IDS[act(a,b)] for b in MAPS] for a in MAPS]
        r = Random(31750)
        for _ in range(96):
            a,b = r.sample(MAPS,2)
            # Grow by right multiplication in contrast to the left-action census.
            found = {ORIGIN}
            while True:
                new = {act(x, g) for x in found for g in (a,b)} - found
                if not new:
                    break
                found.update(new)
            self.assertEqual(set(generated(table, [IDS[a], IDS[b]])), set(map(IDS.get,found)))

    def test_census(self):
        summary = census(self.atlas)
        self.assertEqual(summary["pairs"], 384*383//2)
        self.assertEqual(summary["full_hull_by_pooling"], 0)
        self.assertEqual(summary["full_hull"], 20736)
        self.assertEqual(summary["full_group"], 13824)
        self.assertEqual(summary["strongest_single_vertices"], 2)
        self.assertEqual(vertex_bits(self.atlas[route("BABB")].hist), 8)


if __name__ == "__main__":
    unittest.main()
