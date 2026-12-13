"""Independent controls for the ordered cut theorem, joint weights and paid queries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_cut212
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations,product
from random import Random
from unittest import TestCase,main

import numpy as np

from decision212 import common_fit,grade,possible
from enclose212 import assess
from choose212 import CUTOFF, SITES, design, partition
from lengths212 import analysis,segments
from reflect212 import LAST, P, hecke, sites


def brute(data,levels):
    def ok(d,cut):
        classes = {}
        for k,x in enumerate(levels):
            classes.setdefault(tuple(x>c for c in cut),[]).append(k)
        return all(any(all(row[k]>=1 for k in part) for row in d) for part in classes.values())
    for n in range(len(levels)):
        sols = [c for c in combinations(levels[:-1],n) if all(ok(d,c) for d in data)]
        if sols:
            return sols
    return []


class Order(TestCase):
    def compare(self,tables,levels):
        r = analysis(tables,levels)
        sols = brute(tables,levels)
        f = r["full"]
        if not sols:
            self.assertTrue(f["singletons"])
            self.assertIsNone(f["cuts"])
            return
        self.assertIn(tuple(f["cuts"]),sols)
        self.assertEqual(len(f["cuts"]),len(f["packing"]))
        for a,b,i in f["packing"]:
            xs = [k for k,v in enumerate(levels) if a<=v<=b]
            self.assertTrue(all(any(line[k]<1 for k in xs) for line in tables[i]))

    def test_all_small(self):
        for mask in product((0,1),repeat=8):
            self.compare([[mask[:4],mask[4:]]+[(0,)*4]*5],(11,25,27,28))

    def test_mixed(self):
        rng = Random(214)
        for _ in range(100):
            r = [[[rng.randint(0,2) for _ in range(6)] for j in SITES] for _ in range(3)]
            self.compare(r,tuple(range(2,8)))

    def test_touching_is_disjoint(self):
        a = [[1,0,1],[0,1,1]]+[[0]*3]*5
        b = [[1,1,0],[1,0,1]]+[[0]*3]*5
        r = analysis([a,b],(1,2,3))
        self.assertEqual(r["full"]["cuts"],[1,2])
        self.assertEqual(r["full"]["packing"],[[1,2,0],[2,3,1]])

    def test_input(self):
        for cuts in ((25,25),(26,),(28,),(25,11)):
            with self.assertRaises(ValueError):
                segments((11,25,27,28),cuts)

    def test_scoring(self):
        d = [[Q(x) for x in line] for line in [[1,0,1,1],[1,1,0,0]]+[[1,0,0,1]]*5]
        plan = design([[x*CUTOFF for x in line] for line in d])
        z = grade(d,d,plan,plan["code"])
        for c in range(8):
            valid = all(any(all(row[k] for k in g) for row in d) for g in partition(c))
            self.assertEqual(possible(d,c),valid)
            self.assertEqual(Q(z["scores"]["code"+str(c)])>=1,valid)
        self.assertTrue(z["exact_blockers"])
        self.assertLess(Q(z["scores"]["bit"]),1)

    def test_common_vector(self):
        def attempt(a,b):
            return dict(direct=[str(a),str(b)],padded=[str(a),str(b)])
        obj = dict(attempts=[dict(x=attempt(0,1),y=attempt(1,0))])
        for mode in ("padded","raw"):
            self.assertIsNone(common_fit(obj,(0,1),0,mode))
        obj["attempts"][0]["z"] = attempt("1/2","1/3")
        self.assertEqual(common_fit(obj,(0,1),0,"padded")["tag"],"z")

    def test_open_is_not_success(self):
        trials = dict(a=dict(direct=[Q(1)],padded=[Q(1,2)]))
        self.assertEqual(assess(0,trials,0,True)["status"],"fits")
        self.assertEqual(assess(0,trials,0,False)["status"],"open")
        self.assertEqual(assess(1,trials,0,False)["status"],"out")
        with self.assertRaises(ValueError):
            assess(1,trials,0,True)

    def test_derivatives(self):
        x = np.linspace(-1.6,1.9,len(P))
        a,g = hecke(x)
        np.testing.assert_allclose(a[np.array(P)-1],x)
        self.assertAlmostEqual(a[71],(x[0]**3-2*x[0])*(x[1]**2-1))
        self.assertEqual(len(a),LAST)
        self.assertEqual(len(sites(213)),61)
        for j,d in enumerate(np.eye(len(x))):
            actual = (hecke(x+1e-5*d)[0]-hecke(x-1e-5*d)[0])/2e-5
            np.testing.assert_allclose(actual,g[:,j],rtol=1e-7,atol=1e-7)


if __name__ == "__main__":
    main()
