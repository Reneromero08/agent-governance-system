"""Blind access, boundaries and whole-interval sensitivity on the same saved rows.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_band_audit242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on the saved candidates from 239 to 242
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
from itertools import chain, combinations
from unittest import TestCase

from band_audit242 import (B, C, H, L, T, WARM, WIDTH, UNIT_BINS, ORIGINAL,
                           READER, acquire, blocks, box, first, from_rows, load, trial)


class BandTests(TestCase):
    def setUp(self):
        self.data = load("band_audit242.json")
        self.r = [float(seed) for seed in self.data["seeds"] for _ in (1,-1)]
        self.x = [s*v for v in self.data["x_ticks"] for s in (1,-1)]
        self.bounds = [box(v,WIDTH) for v in self.x]
        self.raw = from_rows(list(chain.from_iterable(blocks())))
        self.hidden = {i for i,r in enumerate(self.r) if 43<=r<44}
        self.assertEqual(len(self.hidden),8)

    def test_unavailable_records(self):
        def masked(i,kind):
            self.assertNotIn(i,self.hidden)
            return self.raw(i,kind)
        for stress in (False,True):
            got,steps,alarms = trial(self.r,self.bounds,masked,UNIT_BINS,stress)
            self.assertEqual(got,self.data["cases"]["fit_stress" if stress else "fit"])
            self.assertEqual(set(alarms),set(map(tuple,self.data["nominal"])))
            self.assertEqual([len(steps[k]) for k in ("window","full")],[84,46])
            self.assertEqual(got["untouched"],[43])
            self.assertEqual(got["deferred"],[39,40,43])

    def test_exhaustive_untouched_margin(self):
        # Independent direct enumeration. Use no gas values from the unqueried rows.
        for name,stress,margin in (("fit",False,3468957917201644201005),
                                   ("fit_stress",True,29825000918082745628855)):
            paid = set(range(WARM)) | set(self.data["cases"][name]["paid"]["x"])
            self.assertFalse(paid & self.hidden)
            lo,hi = [],[]
            for i,x in enumerate(self.x):
                if i in paid:
                    center,radius = first(self.raw(i,"x"),READER,stress)
                    left,right = box(center,radius)
                    lo.append(left*C-B)
                    hi.append(right*C+B)
                else:
                    spread = (WIDTH+2*H)*C+B
                    lo.append(x*C-spread)
                    hi.append(x*C+spread)
            gaps = [max(lo[a],lo[b],lo[c])-min(hi[a],hi[b],hi[c])
                    for a,b,c in combinations(range(len(lo)),3)
                    if a in self.hidden or b in self.hidden or c in self.hidden]
            self.assertEqual(len(gaps),86456)
            self.assertEqual(min(gaps),margin)
            self.assertGreater(min(gaps)/(C*T),0)

    def test_arrival_boundaries(self):
        for edges,count,hidden_bought in ((UNIT_BINS,84,0),
                    ((37,*(i+.5 for i in range(37,51)),51),84,0),
                    (tuple(range(37,52,2)),84,0),(ORIGINAL,88,0),((37,51),92,2)):
            ids,_,candidates = acquire(self.r,self.bounds,lambda i:self.raw(i,"x"),edges,False)
            self.assertEqual((len(ids)-WARM,len(self.hidden.intersection(ids))),(count,hidden_bought))
            self.assertEqual(len(candidates),84)
            self.assertTrue(set(map(tuple,self.data["nominal"]))<=candidates)

    def test_closed_boundary(self):
        # An unmeasured interval that just touches two warm rows must trigger a purchase.
        from unittest.mock import patch
        endpoint = -(L+H*C)
        def check(extra):
            centers = [0]*WARM+[0]
            seen = []
            def read(i):
                seen.append(i)
                return centers[i]
            candidate = [(0,0)]*WARM+[(extra,extra)]
            with patch("band_audit242.measured",return_value=(endpoint,endpoint)):
                acquire([30]*WARM+[37],candidate,read,(37,38),False)
            return len(seen)
        self.assertEqual(check(0),WARM+1)
        self.assertEqual(check(1),WARM)
