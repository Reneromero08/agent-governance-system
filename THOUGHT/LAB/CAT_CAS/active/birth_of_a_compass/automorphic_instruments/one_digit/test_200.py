"""Exercise correlated, independent, singular, tied and missing measurements.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B score200.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from band200 import COUNT, P, WIDTH, check, path
from digitbase import HERE
from forecast200 import band, observations, response
import forecast194
from guard200 import hecke
from hull200 import least
from mixture200 import dot, hidden, optimal, value, variance
from search198 import Sweep
from sites198 import SPACINGS
from window import Dirichlet, ReflectionModel, grid


class Directions(unittest.TestCase):
    def test_loader(self):
        read = Path.read_bytes
        touched = []

        def observe(p):
            if p.suffix == ".json":
                touched.append(p)
            return read(p)

        with patch.object(Path, "read_bytes", observe):
            packets = observations()
        self.assertEqual(touched, [HERE/path("eleven.json")])
        self.assertTrue(all(len(v) == 11 and all(type(x) is int for x in v) for v in packets))

    def test_grid(self):
        x = np.linspace(-.7, .71, 11)
        y = Dirichlet(P[:11], x).evaluate(grid(WIDTH, 8)[0])
        with band():
            self.assertEqual(forecast194.COUNT, 777)
            for h in (.01, .02):
                q = Sweep(y, h)
                for r in (8., 75.38, 201.9, 202.):
                    q.calls = COUNT
                    line, _ = grid(30+np.ceil(8*r)/8, 8)
                    k = np.exp(-(line[:, None]-.5)*(h*np.arange(-4, 5)))
                    z = Dirichlet(P[:11], x).evaluate(line)
                    z[[0, -1]] *= .5
                    self.assertAlmostEqual(q.defect(r), ReflectionModel(k, line, z).defect(r), places=11)
        self.assertEqual(forecast194.CEILING, 196)

    def test_opposite(self):
        a = [Q(1), Q(0)]
        b = [Q(-2), Q(0)]
        support, t, naive = optimal({10: a, 20: b})
        self.assertEqual((support, t, naive), ((10,20), Q(1,3), Q(1,5)))
        self.assertEqual(variance(Q(1), Q(4), Q(-2), t), 0)
        self.assertGreater(variance(Q(1), Q(4), Q(-2), naive), 0)
        self.assertEqual(value(dict(steps=[10,20], t=str(t)), {10: 1., 20: -2.}), 0.)

    def test_right_angle_and_endpoint(self):
        a, b = [Q(2), Q(0)], [Q(0), Q(1)]
        self.assertEqual(optimal({10:a, 20:b}), ((10,20), Q(4,5), Q(4,5)))
        self.assertEqual(optimal({15:a, 20:a, 10:[Q(3),Q(0)]})[0], (15,))

    def test_three_required(self):
        v = [[Q(1),Q(0)], [Q(0),Q(1)], [Q(-1),Q(-1)], [Q(0),Q(1)]]
        gram = {i: {j: dot(x,y) for j,y in enumerate(v)} for i,x in enumerate(v)}
        weights, score, gap = least(gram)
        self.assertEqual(weights, {0:Q(1,3), 1:Q(1,3), 2:Q(1,3)})
        self.assertEqual((score, max(gap.values())), (0, 0))
        a, b = optimal(dict(enumerate(v)))[0]
        self.assertGreater(gram[a][a]*gram[b][b]-gram[a][b]**2, 0)

    def test_recover(self):
        def case(rows):
            return [dict(step=h, directions=dict(w=[0]*11+[u,v,0])) for h,u,v in rows]

        directions = case([(25,0,0), (35,2,1), (40,1,0)])
        vals = {25: 1., 35: 1.25, 40: 1.25}
        d = hidden(directions, vals)
        self.assertEqual(d["single"], .25)
        self.assertEqual(d["both"], [.25, -.25])
        z = hidden(case([(25,0,0), (35,0,0), (40,0,0)]), vals)
        self.assertIsNone(z["single"])
        self.assertIsNone(z["both"])

    def test_rank_and_bound(self):
        with self.assertRaises(ValueError):
            response(np.zeros((16,9)), 5)
        self.assertTrue(hecke(-6.))
        self.assertFalse(hecke(7.))
        self.assertFalse(hecke(-1e12))

    def test_frozen_reader(self):
        data = check("choices.json")
        retry = [i for i,t in enumerate(data["rows"]) if not (t["valid"] and t["admissible"])]
        self.assertEqual(data["triggered"], retry)
        for i, t in enumerate(data["rows"]):
            if t["valid"]:
                self.assertEqual(tuple(q["step"] for q in t["records"]), SPACINGS)
            else:
                self.assertNotIn("adaptive", t["choices"])
            if i in retry:
                self.assertEqual(t["retry"]["fit"]["receipt"], t["fit"]["receipt"])
                self.assertEqual(t["retry"]["fit"]["spacing"], .01)


if __name__ == "__main__":
    unittest.main()
