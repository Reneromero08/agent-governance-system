"""Check the separate observers, arithmetic law and exact tape round trip.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B run.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 state identification across automorphic representations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical comparison on a finite set of published odd Maass forms
"""
import ast
import unittest

import numpy as np

from apparatus import U, borrow
from inputs import HERE
from prime_observer import dirichlet_coefficients, gamma_log
from roots import first_three
from run import compare
from wave_observer import predict


class AutomorphicTests(unittest.TestCase):
    def test_view_isolation(self):
        for name, allowed in (("wave_observer", {"numpy", "roots"}),
                              ("prime_observer", {"numpy", "scipy.optimize", "scipy.special", "roots"})):
            tree = ast.parse((HERE / (name+".py")).read_text(encoding="ascii"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    self.assertTrue(all(n.name in allowed for n in node.names))
                elif isinstance(node, ast.ImportFrom):
                    self.assertIn(node.module, allowed)

    def test_hecke_coefficients(self):
        a, b = -1.2, .8
        c = np.r_[0, dirichlet_coefficients((2,3), (a,b), limit=36)]
        expected = {1: 1, 2: a, 3: b, 4: a*a-1, 5: 0, 6: a*b,
                    8: a**3-2*a, 9: b*b-1, 12: (a*a-1)*b,
                    24: (a**3-2*a)*b, 36: (a*a-1)*(b*b-1)}
        for n, val in expected.items():
            self.assertAlmostEqual(c[n], val)

    def test_gamma_has_conjugate_reflection(self):
        s = np.array([.5+1j, 2+3j, 3.4-10j])
        np.testing.assert_allclose(gamma_log(s.conj(), 12), gamma_log(s, 12).conj())

    def test_controls_separate_matches_from_retrieval(self):
        rows = [[1.,2.,3.],[2.,3.,4.]]
        self.assertEqual(compare(rows, rows)["true"], 2)
        self.assertEqual(compare(rows, rows[::-1])["false"], 2)
        self.assertEqual(compare(rows, [[], []])["nearest"], 0)
        self.assertEqual(first_three(lambda t: np.sin(np.pi*np.asarray(t))), [1.,2.,3.])

    def test_dirty_buffer_restores(self):
        initial = np.array([[13., -.39], [17., 1.56]])
        for seed in (1, 3):
            copy, receipt = borrow(initial, np.random.default_rng(seed))
            np.testing.assert_array_equal(copy, initial)
            self.assertEqual(receipt["before"], receipt["after"])
            self.assertGreater(receipt["changed"], 0)

    def test_wave_rescaling_leaves_nodes(self):
        # A synthetic, smooth signal. Its own roots are the comparison.
        samples = np.exp(-50*(U-.7)**2)
        base = predict(U, samples)
        self.assertEqual(len(base), 3)
        self.assertEqual(base, predict(U, -20*samples))


if __name__ == "__main__":
    unittest.main()
