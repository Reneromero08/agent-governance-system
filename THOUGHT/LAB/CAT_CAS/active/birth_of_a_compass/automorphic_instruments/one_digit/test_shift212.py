"""Test scaled errors, transfer margins and the full gas menu at 60 decimal places.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_shift212
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import product
from unittest import TestCase,main

from mpmath import mp
import numpy as np

from backtest212 import inputs
from band212 import check
from residual212 import enclosure
from shift212 import ENDPOINTS, offsets
from verify_shift212 import T, decide


class Local(TestCase):
    def test_endpoint_count(self):
        for d in ENDPOINTS:
            a = offsets(str(d))
            self.assertEqual((len(a),len(set(a)),min(a),max(a)),(26,26,21,d))

    def test_rescale(self):
        # A large off-diagonal inverse error may be harmless on a small coordinate.
        m = np.array([[1.,1024.],[0.,1.]])
        j = np.eye(2)
        d,r,raw = enclosure(j,np.zeros(2),m,np.array([1.,2.**-24]))
        self.assertEqual(raw,1024)
        self.assertEqual(d,[Q(16385,16384),Q(1,2**24)])
        self.assertEqual(r,Q(1,16385))
        for y,z in product((-1,1),repeat=2):
            self.assertLessEqual(abs(y),d[0]/(1-r))
            self.assertLessEqual(abs(Q(z,2**24)),d[1]/(1-r))

    def test_degenerate(self):
        j = np.array([[1.,1.],[1.,1.]])
        _,r,_ = enclosure(j,np.zeros(2),np.eye(2),np.ones(2))
        self.assertEqual(r,1)
        with self.assertRaises(ValueError):
            enclosure(j,np.zeros(2),np.zeros((2,2)),np.ones(2))

    def test_strict(self):
        e = Q(1,10**6)
        a,b = ((T-e)/(1+e))**2,((T+e)/(1-e))**2
        self.assertEqual(decide(a,a,e)[0],"open")
        self.assertEqual(decide(a/2,a/2,e)[0],"pass")
        self.assertEqual(decide(b,b,e)[0],"fail")
        self.assertEqual(decide(a/2,b,e)[0],"open")


class Recompute(TestCase):
    @mp.workdps(60)
    def test_all_products(self):
        # Independent enumeration, arithmetic, ordering, ratios, meshes and cutoffs.
        primes = [n for n in range(2,164) if all(n%k for k in range(2,n))]
        sites = [mp.mpf("2.5")+z for z in (0,1,2,1j,5j,20j,50j,100j)]
        power = {p:[mp.power(p,-s) for s in sites] for p in primes}
        older = check("backtest.json")["rows"]
        results = check("back_grade.json")["rows"]
        latest = check("shift.json")["rows"]
        scored = check("bracket.json")["rows"]
        total = flips = 0
        peak = mp.mpf(0)
        for b in (208,210,212):
            reader = inputs(b) if b!=212 else check
            direct = {f["index"]:f["ratios"] for f in reader("direct.json")["forms"]}
            waves = reader("predictions.json")["rows"]["fixed"]
            weights = ([v["fit"]["weights"] for v in older if v["band"]==b] if b!=212 else
                       [v["answers"]["108"]["weights"] for v in latest])
            rows = [v for v in results if v["band"]==b] if b!=212 else scored
            for i,(wave,w,row) in enumerate(zip(waves,weights,rows,strict=True)):
                self.assertEqual(i,row["packet"])
                targets = [wave["ratios"],*direct[row["index"]]]
                self.assertEqual(len(targets),3)
                # Accumulate the normalized factors one at a time.
                v = [mp.mpc(1)]*7
                prediction = {}
                for j,p in enumerate(primes):
                    a = mp.mpf(w[j])
                    fs = [1-q*(a-q) for q in power[p]]
                    v = [x*fs[0]/den for x,den in zip(v,fs[1:],strict=True)]
                    if p<109:
                        continue
                    errors = [max(abs(x/mp.mpc(u,t)-1) for x,(u,t) in zip(v,obj,strict=True)) for obj in targets]
                    prediction[p] = errors[0]
                    actual = max(errors[1:])
                    recorded = row["scores"][str(p)]["maximum"]
                    peak = max(peak,abs(actual-recorded))
                    flips += int((recorded<1e-5)!=(actual<mp.mpf("1e-5")))
                    total += 1
                self.assertEqual(row["choice"],min(prediction,key=prediction.__getitem__))
        print("60-digit gas replay",total,"products, maximum absolute discrepancy",float(peak),"flips",flips)
        self.assertEqual((total,flips),(1000,0))
        self.assertLess(peak,mp.mpf("1e-13"))


if __name__=="__main__":
    main()
