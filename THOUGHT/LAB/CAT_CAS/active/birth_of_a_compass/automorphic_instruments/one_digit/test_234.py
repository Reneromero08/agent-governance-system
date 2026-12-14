"""Test the anonymous protocols, lattice reports and transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest test_234
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 align two anonymous Gaussian catalogues and transfer other split-prime signs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one-way communication in the Gaussian prime model
OFF-FRAME: calibrates orientation and resolves signs from supplied branch magnitudes
"""

import json
import math
import unittest
from itertools import permutations,product
from fractions import Fraction as Q
from collections import Counter
import numpy as np

from blind234 import both,send,receive,request,differences,sign
from budget229 import representatives
from grade234 import order,h
from grade233 import grade_sign
from peel227 import HERE


def data(name):
    return json.loads((HERE/(name+"234.json")).read_bytes())


class TestAnonymous(unittest.TestCase):
    def test_boundaries(self):
        self.assertEqual(send([5,-5,2],2),0)
        self.assertEqual(receive([4],2,0),0)
        self.assertEqual(receive([-5],2,0),1)
        self.assertEqual(request([7,3],2),[])
        self.assertEqual(request([7,2],2),[0])
        # No individual can be identified, yet the population orients.
        self.assertEqual([r["collective"] for r in both([-6,-6],[-5,-5],1)],[1,-1])
        self.assertEqual(request([-5,-5],1),[])

    def test_exhaustive(self):
        # Every possible independent +/-1 perturbation including ties.
        # Integer coordinates are in arbitrary small units.
        for n in (1,2,3):
            noise = list(product((-1,1),repeat=n))
            for z in product((-8,-3,0,2,7),repeat=n):
                u = sorted(z)
                promised = any(abs(a+b)>10 for a,b in zip(u,u[::-1]))
                for da,db in product(noise,repeat=2):
                    x = [i+j for i,j in zip(z,da)]
                    y = [i+j for i,j in zip(z,db)][::-1]
                    for s,row in zip((1,-1),both(x,y,2)):
                        self.assertIn(row["collective"],[s] if promised else [0,s])
                        self.assertIn(row["requested"],[0,s])
                        if row["requested"]:
                            self.assertEqual(sum(row["ids"]),n-1)
                        signs = [j for j in (1,-1) if any(
                            all(abs(a-j*s*b)<=2 for a,b in zip(x,p)) for p in permutations(y))]
                        self.assertEqual(row["feasible"],signs)

    def test_factors(self):
        # Independently reconstruct every new character from Euler factors.
        # Compare log ratios to cancel each unknown common gain.
        p,d = data("panel"),data("bound")
        z = np.array([complex(a,b) for a,b in representatives(64)])
        angle,scale = np.angle(z),np.log(abs(z))
        def matrix(sites):
            n,t = np.array(sites).T
            return np.exp(-1j*np.outer(n,angle)-np.outer(6+1j*t,scale))
        def compare(mat,i,logs):
            freq = (int(h("frequency",i)[:4],16)%4096+1)/32
            x = 2*np.cos((772+4*i)*angle+freq*scale)
            expected = -np.log(abs(1-x*mat+mat*mat)).sum(axis=1)
            delta = expected-np.array(logs)/p["ticks"]
            self.assertLess(np.ptp(delta),2*(3e-7+1/(64**4*(1-65.**-6))))
        offset = 0
        for r,letter in enumerate(("a","b")):
            mat = matrix([(s*4*v["m"],v["t"]/1000) for k in ("low","high")
                          for v in [d["designs"][k]["readers"][r]] for s in (-1,1)])
            offset = 0
            for j,rows in enumerate(p["panels"][:84]):
                ids = order(f"group.{j}.{letter}",len(rows[r]))
                for row,i in zip(rows[r],ids,strict=True):
                    compare(mat,i+offset,row)
                offset += len(ids)
            self.assertEqual(offset,1932)
        mat = matrix([(4*m,1) for m in p["transfer_indices"]])
        for row,i in zip(p["fresh"],order("fresh",48),strict=True):
            compare(mat,i+offset,row)

    def test_costs(self):
        # Check raw estimates, including the deterministic stress direction,
        # against the reference intervals in the two private permutations.
        d,p,g,b = [data(k) for k in ("bound","panel","grade","blind")]
        for i,(rows,truth) in enumerate(zip(p["panels"],g["references"],strict=True)):
            for j,key in enumerate(("low","high")):
                vals = []
                a,z = d["designs"][key]["readers"]
                for letter,logs,v in zip(("a","b"),rows,(a,z),strict=True):
                    u,w = differences(v,logs,2*j)
                    ids = order(f"group.{i}.{letter}",len(logs))
                    for l,k in enumerate(ids):
                        expected = Q(v["q"]*(logs[l][2*j]-logs[l][2*j+1]),2*p["ticks"])
                        self.assertEqual(u[l],round(expected))
                        self.assertEqual(w[l],u[l]-sign(u[l])*round(abs(v["q"])*math.atanh(9.5e-6)))
                        lo,hi = truth[k]
                        for x in (u[l],w[l]):
                            self.assertLessEqual(max(hi-x,x-lo),v["ceiling"]*10**6)
                    vals.append((u,w))
                for k,trial in enumerate(("clean","stress")):
                    actual = both(vals[0][k],vals[1][k],(a["ceiling"]+z["ceiling"])*10**6)
                    self.assertEqual(actual,b["groups"][i][key][trial])

    def test_transfer(self):
        g,b = data("grade"),data("blind")
        for j,group in enumerate(b["groups"]):
            name = "fresh" if j<84 else "picard"
            q = g["transfer_refs"][name]
            ids = order(name,len(q))
            for arm in group.values():
                for trials in arm.values():
                    for choice,raw in zip(trials,b["transfer"][name],strict=True):
                        for method in ("top","requested","collective","oracle"):
                            s = choice[method]
                            for ix,key in enumerate(("clean","robust"),1):
                                for c,filter_result in enumerate(g["transfer"][name]):
                                    table = Counter(grade_sign(s*row[c][ix],*q[i][c+1])
                                                    for row,i in zip(raw,ids,strict=True))
                                    want = filter_result["scores"][key] if s else {"silent":len(q)}
                                    self.assertEqual(table,want)

    def test_original_identity(self):
        t = data("blind")["old"]
        i,j = t[0]["arms"][1]["ids"]
        self.assertEqual((order("old.a",48)[i],order("old.b",48)[j]),(47,47))
        self.assertEqual([i+1 for i in request(t[0]["y"],t[0]["t"])],[7,13,14,15,16,17])
        for k in ("x","y"):
            self.assertEqual(sorted(t[1][k]),sorted(-v for v in t[1][k]))


if __name__=="__main__":
    unittest.main()
