"""Recompute the two intervention studies directly at high precision and check the retained boundaries.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_replace214
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
import unittest

import mpmath as mp

from band214 import check
from gas196 import POINTS
from prefix214 import LABELS
from replace214 import inputs
from score198 import align
from shift212 import PROBES


def value(x):
    q = Q(x)
    return mp.mpf(q.numerator)/q.denominator


def polar(pair):
    return mp.mpc(*map(value,pair))


def readings():
    return [[mp.power(p,-mp.mpc(z)) for z in POINTS] for p in LABELS]


def multiply(row,powers,x):
    d = [1-value(x)*z+z*z for z in powers]
    return [v*d[0]/w for v,w in zip(row,d[1:],strict=True)]


def error(row,targets):
    return max(abs(p/polar(y)-1) for mesh in targets for p,y in zip(row,mesh,strict=True))


class Intervention(unittest.TestCase):
    def assert_enclosed(self,v,x):
        lo,hi = map(value,v["worst2"])
        self.assertLessEqual(lo,x*x)
        self.assertLessEqual(x*x,hi)
        if v["status"]!="open":
            self.assertEqual(x<mp.mpf(".00001"),v["status"]=="pass")

    def test_last(self):
        with mp.workdps(60):
            z = readings()
            last = check("last.json")
            flips = []
            for (band,i,idx,fit,refs,targets,_,_),record in zip(inputs(),last["rows"],strict=True):
                self.assertEqual((band,i,idx),(record["band"],record["packet"],record["index"]))
                u = [mp.mpc(1)]*7
                for row,x in zip(z[:-1],fit[:len(z)-1],strict=True):
                    u = multiply(u,row,x)
                def final(x):
                    return error(multiply(u,z[-1],x),targets)
                self.assert_enclosed(record["original"],final(fit[len(z)-1]))
                for x,m in zip(refs,record["replacements"],strict=True):
                    self.assert_enclosed(m,final(x))
                for v in record["parts"]:
                    for endpoint in ("low","high"):
                        self.assert_enclosed(v,final(v[endpoint]))
                if record["original"]["status"]!=record["corrected"]:
                    flips.append((band,i))
                    self.assertEqual(record["interval"],"fail")
            self.assertEqual(flips,[(212,32),(214,33)])

    def test_all(self):
        with mp.workdps(60):
            z = readings()
            old = check("prefix.json")
            forms = align(check("catalogue.json")["forms"],check("eleven.json")["packets"],11)
            direct = {v["index"]:v["ratios"] for v in check("direct.json")["forms"]}
            for f,weights,r in zip(forms,check("weights.json")["rows"],old["rows"],strict=True):
                self.assertEqual(f["index"],r["index"])
                for j,k in enumerate(("first","second")):
                    v = [mp.mpc(1)]*7
                    for p,row in zip(LABELS,z,strict=True):
                        a = f[k][p-1] if p<=47 else weights["values"][str(p)][j+1]
                        v = multiply(v,row,a)
                        if p in PROBES:
                            e = error(v,direct[f["index"]])
                            for arm in r["arms"].values():
                                self.assert_enclosed(arm["menu"][str(p)],e)

    def test_abstention(self):
        doc = check("prefix.json")
        self.assertEqual(doc["summary"]["registered"]["reference"]["losses"],[33])
        for name,n in (("registered",33),("supplemented",34)):
            for s in doc["summary"][name].values():
                self.assertEqual(sum(s["states"].values()),n)
                self.assertEqual(sum(s["products"].values()),10*n)
        self.assertEqual(doc["summary"]["registered"]["padded"]["open"],[8,21])


if __name__=="__main__":
    unittest.main()
