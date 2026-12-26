"""Independent integer checks, counterexamples and end-to-end controls.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B test_calibration.py -v
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34 calibrate interventions on hidden primitive sums
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact synthetic measurements on primitive sums
OFF-FRAME: resolves a calibration decision
"""
from itertools import product
import json
from math import gcd
from random import Random
import unittest

import calibrate as cal
import experiment as exp
import instrument as ins
import walk
import walk_test


X, Y = (17, 63, 80), (17, 5103, 5120)
P = 11


def physical(p, row, law):
    """Compose whole-integer updates and read the changed term directly."""
    def ask(total, m, n=None):
        a, b, c = row
        for key in ((m,) if n is None else (m, n)):
            b += law[key]*a
            c += law[key]*a
        if a+b != c or gcd(a, b) != 1:
            raise ValueError("Invalid state")
        return (c if total else b) % p == 0
    return ask


class CalibrationTests(unittest.TestCase):
    def test_twist_fools_exactly_the_restricted_interface(self):
        data = [tuple(exp.world.decompose(n)[0] for n in row)
                for row in (X, Y)]
        self.assertEqual(data, [(17, 63, 20)]*2)
        t = exp.probe.directed(Y, P)
        self.assertEqual(t, 2)
        twist = tuple(0 if i == 0 else 4 if i == 7 else (i+4) % P for i in range(P))
        truthful = physical(P, Y, range(P))
        changed = physical(P, X, twist)
        for m in range(P):
            for term in (False, True):
                self.assertEqual(changed(term, m), truthful(term, m))
                self.assertEqual(changed(term, m, 0), truthful(term, m, 0))
        self.assertTrue(truthful(False, 1, 1))
        self.assertFalse(changed(False, 1, 1))
        plant = ins.setup("mixed", P, exp.known_standards(P), X, Y, twist)
        self.assertEqual(ins.purchase("Local", plant, t)[0], cal.Decision(True, 2, False))
        out = walk.recover(P, t, changed)
        self.assertTrue(out.alarm)
        self.assertEqual(out.inverse[t], 9)
        self.assertEqual(tuple(twist[i] for i in out.inverse), tuple(range(P)))

    def test_missing_channels(self):
        direct = physical(P, Y, range(P))
        scale = physical(P, X, ins.affine(P, 3))
        offset = physical(P, X, ins.affine(P, 1, 4))
        for m, n in product(range(P), repeat=2):
            self.assertEqual(direct(False, m, n), scale(False, m, n))
            for total in (True, False):
                self.assertEqual(direct(total, m), offset(total, m))
        self.assertNotEqual(direct(True, 1), scale(True, 1))
        self.assertNotEqual(direct(False, 2, 0), offset(False, 2, 0))

    def test_other_equations_and_composite_moduli(self):
        rng = Random(10017)
        for p in (2, 3, 4, 5, 8, 9, 11, 13, 19, 53):
            for _ in range(25):
                a = rng.choice([v for v in range(1, 30) if gcd(v, p) == 1])
                b = rng.choice([v for v in range(a, a+50) if gcd(v, a) == 1])
                x = a, b, a+b
                law = tuple(rng.sample(range(p), p))
                r = next(i for i in range(p) if (b+i*a) % p == 0)
                for target in (r, (r+1) % p):
                    out = walk.recover(p, target, physical(p, x, law))
                    self.assertEqual(out.alarm, target != r)
                    self.assertEqual(out.inverse, tuple(law.index(i) for i in range(p)))
                    replay, pulses, bits = walk_test.simulate(p, target, x, law, False)
                    self.assertEqual(replay, out)
                    self.assertLessEqual(bits, pulses)
                    self.assertLessEqual(pulses, 2*bits)

    def test_nonunit_first_term(self):
        # All coefficients coincide as observations, violating cancellation.
        out = walk.recover(3, 1, physical(3, (3, 5, 8), range(3)))
        self.assertEqual(out, walk.Recovery((), None))

    def test_zero_gate_and_cost(self):
        refs = (3, 11, 14), (3, 8, 11)
        plant = ins.setup("double", P, refs, Y, Y, ins.affine(P, 2))
        self.assertEqual(ins.purchase("Zero", plant, 2), (cal.Decision(True, 2, True), 2, 2))
        self.assertEqual(ins.purchase("Both", plant, 2), (cal.Decision(False, None, None), 2, 2))
        for name in ("Reference", "Local"):
            self.assertEqual(ins.purchase(name, plant, 2)[0], cal.Decision(False, 1, False))
        plant = ins.setup("identity", P, refs, Y, Y, ins.affine(P))
        self.assertEqual(ins.purchase("Local", plant, 2), (cal.Decision(True, 2, False), 5, 4))

    def test_outcome_is_not_delivery(self):
        core = json.loads((exp.HERE/"results.json").read_bytes())
        follow = json.loads((exp.HERE/"walk.json").read_bytes())
        self.assertEqual(core["tape"], follow["tape"])
        self.assertEqual(core["tape"]["loans"], 320)
        self.assertEqual(core["sources"], exp.pinned())
        self.assertTrue(all(core["checks"].values()))
        self.assertEqual(core["rows"]["target_slip"]["Reference"]["clean_flag"], 28800)
        self.assertEqual(core["rows"]["cycle"]["Local"]["delivered"], 88)
        for s, r in follow["rows"].items():
            self.assertEqual(r["delivered"], 0 if s in ("merge", "spoof") else 96000)
            self.assertEqual(r["exact_table"], r["delivered"])
            self.assertEqual(r["bad_flag"], 0 if s in ("merge", "substitute") else 3200)
            self.assertEqual(r["clean_flag"], 0)
            self.assertEqual(r["clean_accept"], 0 if s == "merge" else 28800)
            self.assertEqual(r["no_command"], 96000 if s == "merge" else 0)
            self.assertEqual(r["false_trust"], 96000 if s == "spoof" else 0)


if __name__ == "__main__":
    unittest.main()
