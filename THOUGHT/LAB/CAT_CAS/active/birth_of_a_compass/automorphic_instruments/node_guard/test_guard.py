"""Adversarial checks for hidden pairs, tangency, margins and shared bias.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B -m unittest test_guard
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 detect underresolved zero counts before comparison
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction as Q
import unittest

from enclose import Sine, T, isolate, safe, scan, sign
from check_guard import Enclosure, validate
from grade186 import decisions
from predict186 import warnings
from visibility import envelope


def packet(a, b):
    # sin(x) (cos(x)-a) (cos(x)-b), x=15t/16. All inputs are dyadic.
    coefficients = [0]*1025
    for j, c in enumerate((Q(1, 4)+a*b, -(a+b)/2, Q(1, 4)), 1):
        scaled = c*2**52
        if scaled.denominator != 1:
            raise ValueError("Quantization")
        coefficients[256*j] = int(scaled)
    return coefficients


class Guard(unittest.TestCase):
    def test_hidden_pair(self):
        b = packet(Q(1, 4), Q(3, 16))
        f = Sine(b)
        self.assertEqual(sign(f(T)), sign(f(3*T//2)))
        checker = Enclosure(b)
        for local in (True, False):
            report = scan(f, local)
            roots = isolate(f, report, 4)
            marks = validate(checker, report, roots, local)
            self.assertEqual(sum(T <= l < r <= 3*T//2 for l, r in marks), 2)
            self.assertGreater(report["count"], report["coarse"])
            self.assertTrue(1 < roots["roots"][0] < roots["roots"][1] < 1.5)
            for col, value, message in [(2, 1, "verdict"), (4, 10**45, "margin"),
                                        (5, 0, "curvature")]:
                forged = deepcopy(report)
                forged["leaves"][0][col] = value
                with self.assertRaisesRegex(ValueError, message):
                    validate(checker, forged, roots, local)

    def test_refuse_unresolved(self):
        for b in (packet(Q(1, 4), Q(1, 4)), [0]*1025):
            f = Sine(b)
            report = scan(f, True)
            self.assertGreater(report["unresolved"], 0)
            self.assertIsNone(report["count"])
            self.assertFalse(isolate(f, report, 4)["roots"])
        with self.assertRaisesRegex(ValueError, "outside"):
            f(12*T+1)

    def test_threshold(self):
        self.assertFalse(safe(1, 4, 18, T))
        self.assertTrue(safe(1, 4, 17, T))
        self.assertFalse(safe(0, 9, 18, T))
        self.assertTrue(safe(0, 9, 17, T))

    def test_warnings(self):
        for d, label, flag in ((".007", "safe", False), (".010", "uncertain", False),
                               (".013", "uncertain", True), (".01300001", "miss", True)):
            w = warnings(0, Decimal(d))
            self.assertEqual((w["call"], w["warn"]), (label, flag))
        # Agreement alone cannot detect an error shared by both estimates.
        same = dict(raw=[0, 0, .05])
        report = decisions([dict(narrow=same, wide=same, warning=warnings(.05, .05))],
                           [dict(index=1, values=[0, 0, 0])])
        self.assertEqual((report["premise"], report["caught"], report["wrong"]), (0, 0, [1]))

    def test_envelope(self):
        self.assertLess(envelope()["arithmetic_upper"], 3e-28)


if __name__ == "__main__":
    unittest.main()
