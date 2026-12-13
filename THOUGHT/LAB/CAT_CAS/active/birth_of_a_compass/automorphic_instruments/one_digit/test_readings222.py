"""Regrade sealed wave subsets and the free coordinate from the underlying readings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_readings222
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import gcd
import unittest

from digitbase import check


def load(name):
    return check("t222_"+name+".json")


class Readings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load("subsets")
        cls.arms = cls.data["arms"]
        cls.primary = load("primary")["rows"]
        cls.targets = {v["index"]:v for v in load("direct")["forms"]}

    def test_coverage(self):
        self.assertEqual(set(self.arms),set(map(str,range(16))))
        self.assertEqual(len(self.targets),36)
        ref = load("rebuild")["arms"]
        self.assertEqual(self.arms["0"],ref["late_fit11"])
        self.assertEqual(self.arms["15"],ref["late_fit15"])
        for m,arm in self.arms.items():
            self.assertEqual(self.data["active"][m],
                             [p for i,p in enumerate((37,41,43,47)) if int(m)&(1<<i)])
            self.assertEqual(len(arm["rows"]),36)
            self.assertEqual({r["index"] for r in arm["rows"]},set(self.targets))

    def test_unique_triples(self):
        # Integer units of 1e-9. No assignment code from the experiment.
        def units(x):
            return tuple(round(Q(str(v))*10**9) for v in x)
        catalog = {r["index"]:units(r["first_three"]) for r in load("waves")["forms"]}
        self.assertEqual(set(catalog),set(self.targets))
        for arm in self.arms.values():
            hits = []
            for row in arm["rows"]:
                a = units(row["roots"][:3])
                other = [i for i,t in catalog.items()
                         if max(abs(x-y) for x,y in zip(a,t,strict=True))<=30_000_000]
                self.assertEqual(other,[row["index"]])
                hits.extend(other)
            self.assertCountEqual(hits,list(catalog))

    def test_independent_thresholds(self):
        for arm in self.arms.values():
            for i,(r,primary) in enumerate(zip(arm["rows"],self.primary,strict=True)):
                self.assertEqual((r["packet"],r["index"]),(i,primary["index"]))
                answer = self.targets[r["index"]]
                self.assertEqual((len(answer["searches"]),len(answer["ratios"])),(2,2))
                self.assertEqual((len(r["roots"]),len(r["readings"])),(4,7))
                self.assertTrue(r["settled"] and r["match"])
                err = max(abs(Q(str(r["roots"][3]))-Q(pair["zeros"][3])) for pair in answer["searches"])
                self.assertEqual(err,Q(r["fourth"]))
                gas = True
                for mesh in answer["ratios"]:
                    for measured,reference in zip(r["readings"],mesh,strict=True):
                        x,y = map(Q,measured)
                        a,b = map(Q,reference)
                        if 10**10*((x-a)**2+(y-b)**2) >= a*a+b*b:
                            gas = False
                fourth = 1000*err<=1
                self.assertEqual((fourth,gas,fourth and gas),(r["nodes"],r["dense"],r["joint"]))
                self.assertEqual(r["full"],fourth and gas and primary["clean"] and
                                 primary["valid"] and primary["weight"]["through157"])

    def test_subset_effects(self):
        passed = []
        for m,arm in self.arms.items():
            for key,failed in arm["failed"].items():
                actual = [r["packet"] for r in arm["rows"] if not r[key]]
                self.assertEqual(actual,failed)
                self.assertEqual(arm["counts"][key],36-len(actual))
            self.assertEqual(arm["failed"]["joint"],[] if int(m)&1 else [1,4,17,24])
            if not arm["failed"]["joint"]:
                passed.append(int(m))
        self.assertEqual(sorted(passed),self.data["summary"]["complete"])
        self.assertEqual(self.data["summary"]["smallest"],[[37]])

    def test_disputed_digit(self):
        # Audit the two existing solves. No GP process or spectrum search.
        data = load("digits")
        record, = data["rows"]
        self.assertEqual((record["packet"],record["index"],record["prime"]),(21,27,2))
        self.assertEqual([r[:2] for r in data["rules"]],[[160,50],[192,54]])
        f, = [r for r in load("catalogue")["forms"] if r["index"]==27]
        q, = [r for r in load("queue")["additions"] if r["packet"]==21]
        self.assertNotIn(21, [r["packet"] for r in load("profile")["rows"]])
        fit = Q(q["sparse"]["fit"]["weights"][0])
        values = [Q(f[k][1]) for k in ("first","second")]
        grids = record["grids"]
        checks = 0
        for j,g in enumerate(grids):
            self.assertEqual((g["index"],g["rule"]),(27,j))
            a = [Q(0)]+[Q(v.replace(" ","")) for v in g["modes"]]
            size = len(a)-1
            self.assertEqual((a[1],size),(1,data["rules"][j][1]))
            values.append(a[2])
            # All nontrivial unordered factor pairs in the saved mode vector.
            for m in range(2,size+1):
                for n in range(m,size//m+1):
                    rhs = sum(a[m*n//(d*d)] for d in range(1,m+1) if gcd(m,n)%d==0)
                    self.assertLess(abs(a[m]*a[n]-rhs),Q(2,10**16))
                    checks += 1
            self.assertEqual(g["through47"],float(max(abs(x-Q(y)) for x,y in
                             zip(a[1:48],f["second"],strict=True))))
            self.assertLess(g["residual"],1e-25)
        self.assertEqual(checks,120)
        gap = abs(values[2]-values[3])
        self.assertEqual(gap,Q(record["gap"]))
        self.assertLess(gap,Q(61,10**18))
        move = abs(Q(grids[0]["r"])-Q(grids[1]["r"]))
        self.assertEqual(move,Q(record["shift"]))
        self.assertLess(move,Q(1,10**15))
        cells = [(2*x*10**6+1)//2 for x in (*values,fit)]
        self.assertEqual(cells,[899496,899495,899495,899495,899495])
        self.assertEqual(cells,record["cells"])
        self.assertEqual(cells[0],load("eleven")["packets"][21][0])
        self.assertFalse(self.primary[21]["full"])

    def test_free_endpoints(self):
        data = load("gauge")
        lib = load("liberty")["rows"]
        self.assertEqual(len(lib),36)
        for g,r in zip(data["rows"],lib,strict=True):
            self.assertEqual((g["packet"],g["index"]),(r["packet"],r["index"]))
            rows = [tuple(map(Q,v)) for v in g["probes"][0]["controls"]]
            self.assertEqual(len(rows),5)
            for bound,record in zip((-2,2),r["ends"],strict=True):
                x,y,z = map(Q,record["point"])
                self.assertEqual(z,bound)
                self.assertLessEqual(max(abs(x),abs(y)),2)
                residual = max(abs(a+b*x+c*y+d*z) for a,b,c,d in rows)
                self.assertEqual(residual,Q(record["error"]))
                self.assertLess(residual,Q(5,10**6))


if __name__=="__main__":
    unittest.main()
