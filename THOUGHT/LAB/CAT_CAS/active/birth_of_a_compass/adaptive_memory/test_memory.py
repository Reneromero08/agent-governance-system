"""Check timing, coupled treatment, thresholds and the negative primary conclusion.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest -v test_memory
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 learning when to retire evidence about exception locations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible sign worlds outside Wall 2
"""

from fractions import Fraction
import json
import unittest

from retention import (AREA, Bank, EMPTY, Face, HERE, METHODS, T, UNIT, band,
                       library, observer, update, weight)
from shrinkage import Memory
from scorecard import delay, score
from panels import schedule
from public_run import MODEL, PIN, TEST, digest


class MemoryTests(unittest.TestCase):
    def test_boundaries(self):
        cuts = (-AREA//4, 0, AREA//8)
        for n, x in enumerate(cuts):
            self.assertEqual((band(x-1), band(x)), (n, n+1))

    def test_fractions(self):
        g, v = Fraction(), Fraction()
        state = EMPTY
        for k in (12, 16, 0, 3, 1, 16, 13, 12, 7, 5):
            x, y = AREA*(k-8)//32, AREA//8
            g, v = g*k/16+Fraction(x, AREA), v*k/16+Fraction(y, AREA)
            state = update(state, k, x, y)
            want = max(0, min(1, Fraction(1, 2)+g/(2*v+Fraction(1, 8))))
            self.assertEqual(weight(state), int(UNIT*want+Fraction(1, 2)))
        self.assertEqual(weight((AREA, 0, 1)), UNIT)
        self.assertEqual(weight((-AREA, 0, 1)), 0)

    def test_parent_parity(self):
        parent, memory = Memory(), EMPTY
        for n in range(80):
            g, v = (7-n%13)*AREA//32, (n%5)*AREA//16
            parent, memory = parent.next(g, v), update(memory, 12, g, v)
            self.assertEqual(parent.weight(), weight(memory))

    def test_reset_asymmetry(self):
        for state in (EMPTY, (AREA, AREA//4, 3), (-AREA, AREA, 35)):
            wiped = update(state, 0, -AREA//2, AREA//4)
            self.assertEqual(weight(wiped), 0)
            for _ in range(4):
                wiped = update(wiped, 16, AREA//8, AREA//4)
            self.assertEqual(weight(wiped), UNIT//2)
            self.assertGreater(weight(update(wiped, 16, AREA//8, AREA//4)), UNIT//2)

    def test_delayed_control(self):
        b = Bank((0, 12, 16, 16))
        first = b.issue()
        b.observe((0, 0, AREA//4, AREA//4, 3))
        frozen = b.issue()
        b.observe((0, 0, AREA//4, -AREA//2, 0))
        self.assertEqual(first[:2], [UNIT//2]*2)
        self.assertEqual(frozen[0], frozen[1])
        self.assertLess(b.issue()[0], b.issue()[1])
        self.assertEqual(b.lag, 0)
        b.observe((0, 0, AREA//4, AREA//4, 3))
        self.assertGreater(b.issue()[1], b.issue()[0])

    def test_future_answer(self):
        with TEST.open() as file:
            rows = [json.loads(next(file)) for _ in range(18)]
        a, b = observer(), observer()
        for o in (a, b):
            next(o)
            for public, ((site, bit),) in rows[:16]:
                o.send((library.Rules(public), site, bit))
        rules = library.Rules(rows[16][0])
        self.assertEqual(a.send(rules), b.send(rules))
        site, bit = rows[16][1][0]
        a.send((site, bit))
        b.send((site, 1-bit))
        rules = library.Rules(rows[17][0])
        self.assertNotEqual(a.send(rules), b.send(rules))

    def test_one_legal_answer(self):
        face = Face(0, T//2, (0,)*16, 0)
        for j, y in ((-1, 0), (16, 1), (3, None)):
            with self.assertRaises(ValueError):
                face.evidence(j, y)
        self.assertEqual(face.evidence(0, 1)[-1], 2)

    def test_fully_inverted(self):
        p = Face(0xffff, T//2, (-T//2, T//2)*8, AREA//4)
        w = Bank((0, 12, 16, 16)).issue()
        self.assertEqual(len(w), len(METHODS))
        self.assertEqual(score(p, w, 0xaaaa, 12)["full"], 0)
        self.assertEqual(score(p, w, 0x5555, 12)["full"], AREA*UNIT**2)

    def test_unseen_intervals(self):
        durations = []
        for base in (1000, 1100):
            a, b = set(), set()
            for s in range(base, base+32):
                (start, end), _ = schedule(s)
                a.add(start-16)
                b.add(end-start)
                self.assertGreaterEqual(min(start-16, end-start, 96-end), 8)
            durations.append((a, b))
        self.assertTrue(all(x.isdisjoint(y) for x, y in zip(*durations)))

    def test_censor(self):
        self.assertIsNone(delay([0, 0, UNIT//2, 0, 0], False))
        self.assertEqual(delay([UNIT, 0, 0, 0], False), 4)

    def test_negative_result(self):
        self.assertEqual(digest(MODEL), PIN)
        result = json.loads((HERE / "results.json").read_bytes())
        self.assertEqual(result["paired"]["first4"]["r12"]["wins"], 16)
        self.assertFalse(result["passed"])
        self.assertEqual(result["gates"], dict(recovery=False, stability=True, timing=True))


if __name__ == "__main__":
    unittest.main()
