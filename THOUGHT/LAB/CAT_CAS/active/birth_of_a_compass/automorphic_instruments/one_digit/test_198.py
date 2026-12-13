"""Test packet isolation, missing-prime projection, small budgets and score boundaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score198.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from band198 import COUNT, P, WIDTH, path
from digitbase import HERE
from forecast198 import signal
from search198 import Sweep, band, column, eliminate
from score198 import align, stats
from verify198 import geometry
from window import Dirichlet, ReflectionModel, grid
from profiles import BoundedContour, reconstruct
from prime_observer import dirichlet_coefficients
from nodes41 import decide
import forecast198
import search198


class Transfer(unittest.TestCase):
    def test_access(self):
        # Run the short-stage loader, excluding numerical work. The callback receives
        # no identifiers, seeds, twelve-input packets, references or answer files.
        class Args:
            stage = "short"
            write = False

        touched = []
        read = Path.read_bytes

        def observed(p):
            if p.suffix == ".json":
                touched.append(p)
                self.assertEqual(p, HERE/path("eleven.json"))
            return read(p)

        def inspect(fn, packets, args):
            self.assertTrue(all(len(x) == 11 and all(type(t) is int for t in x) for x in packets))
            return [({s: None for s in forecast198.SHORT}, None) for x in packets]

        with patch.object(Path, "read_bytes", observed), patch.object(forecast198, "blind_map", inspect), \
                patch.object(forecast198, "finish"), patch.object(forecast198.BoundedContour, "build"):
            forecast198.run(Args)
        self.assertEqual(set(touched), {HERE/path("eleven.json")})

    def test_column(self):
        line = grid(WIDTH, 8)[0]
        x = np.linspace(-1., .8, 11)
        spectrum = Dirichlet(P[:11], x).evaluate(line)
        c = column(x, spectrum)
        baseline = dirichlet_coefficients(P[:11], x)
        delta = dirichlet_coefficients(P, np.r_[x, 1.])-baseline
        # c_(37m) = c_37 c_m, including m=4,12 where c_m vanishes in this fixture.
        exact = np.zeros_like(baseline)
        exact[36::37] = baseline[:512//37]
        np.testing.assert_array_equal(delta, exact)
        for v in (-2.25, -.06, 0., 1.7):
            # Only one factor of 37 can occur. Check all 512 coefficients exactly.
            np.testing.assert_array_equal(baseline+v*delta, dirichlet_coefficients(P, np.r_[x, v]))
            # Dirichlet.evaluate compacts nonzeros, changing the floating summation order.
            direct = Dirichlet(P, np.r_[x, v]).evaluate(line)
            np.testing.assert_allclose(spectrum+v*c, direct, rtol=0, atol=64*np.finfo(float).eps)
        with self.assertRaises(ValueError):
            column(np.r_[x, .5], spectrum)

    def test_residual(self):
        a = np.array([1., 2., -1.])
        u = np.array([0., 2., 0.])
        for b in (u, a, a+u, 0*u):
            residual, t = eliminate(a, b)
            self.assertAlmostEqual(residual@b, 0.)
            for s in (-1, 0, 1):
                self.assertLessEqual(residual@residual, (a+(t+s)*b)@(a+(t+s)*b)+1e-14)
        self.assertEqual(eliminate(a, 0*u)[1], 0.)

    def test_moving(self):
        x = np.linspace(-.6, .5, 11)
        spec = Dirichlet(P[:11], x).evaluate(grid(WIDTH, 8)[0])
        with band():
            for h in (.01, .02):
                trial = Sweep(spec, h)
                trial.calls = COUNT
                for r in (8., 92.712, 199.75, 200.):
                    width = 30+np.ceil(8*r)/8
                    line = grid(width, 8)[0]
                    kernel = np.exp(-(line[:, None]-.5)*(h*np.arange(-4, 5)))
                    v = Dirichlet(P[:11], x).evaluate(line)
                    v[[0, -1]] *= .5
                    self.assertAlmostEqual(trial.defect(r), ReflectionModel(kernel, line, v).defect(r),
                                           places=12)
        self.assertEqual(search198.original.CEILING, 196)

    def test_no_insertion(self):
        x = np.linspace(-.7, .4, 11)
        r, contour = 198.7, BoundedContour.build(1.50, 1216)
        expected = reconstruct(np.r_[x, 0.], r, [0., 0., 0.], contour)
        self.assertEqual(expected, signal(x, r, contour))
        self.assertNotEqual(expected, signal(np.r_[x, 1.], r, contour))

    def test_tangent(self):
        j, b = [1, 0]+[0]*7, [1, 1]+[0]*7
        self.assertFalse(geometry(dict(direction=j, mode=j))["independent"])
        self.assertFalse(geometry(dict(direction=j, mode=[0]*9))["independent"])
        self.assertEqual(geometry(dict(direction=j, mode=b))["remaining"], .5)

    def test_guard(self):
        self.assertEqual(stats([.00001], .00001, True)["passed"], 0)
        self.assertEqual(stats([.0001], .0001)["passed"], 1)
        with self.assertRaises(ValueError):
            decide([[1, 2, 3]], [[1, 2, 3, 4]])
        with self.assertRaises(ValueError):
            align([dict(first=[0.]*47)]*2, [[0]*11]*2, 11)


if __name__ == "__main__":
    unittest.main()
