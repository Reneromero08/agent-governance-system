"""Cross-check local MERA measurements and every retained branch exactly.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_mera242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 multiscale representation of possible probe 7 conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard candidates and a constructed finite tensor state
OFF-FRAME: classify possible warnings on saved data under a chosen instrument model
"""
from collections import Counter
from itertools import combinations, product
from random import Random
from unittest import TestCase
from unittest.mock import patch

from conflict_tensor242 import change, build, descend, measure
from mera242 import load, fold, new_levels, forecasts, C, T, L, H, ERR


class TestConflictTensor(TestCase):
    def test_disentanglers(self):
        for m,n in product(range(2,6),repeat=2):
            inputs = set(product(range(m),range(n)))
            for op in [0,1,2,-1,-2]+([3] if m==n else []):
                gate = m,n,op
                self.assertEqual({change(a,b,gate) for a,b in inputs},inputs)
                for a,b in inputs:
                    self.assertEqual(change(*change(a,b,gate),gate,True),(a,b))

    def test_odd_sizes_weights_and_partial_reads(self):
        rng = Random(242)
        for n in (3,6,7,8,13):
            state = Counter(bytes(rng.randrange(2) for _ in range(n)) for _ in range(35))
            for on in (False,True):
                network = build(state,on)
                for pos in [[i] for i in range(n)]+list(combinations(range(n),2))+[range(n)]:
                    want = Counter()
                    for key,count in state.items():
                        want[bytes(key[i] for i in pos)]+=count
                    got,width = descend(network,pos,35)
                    self.assertEqual(want,got)
                    if len(pos)==1:
                        self.assertLessEqual(width,3 if on else 1)

    def test_two_signs_required(self):
        with self.assertRaises(ValueError):
            fold({(0,2,4)})
        with self.assertRaises(ValueError):
            fold({(0,2,5),(1,3,4)})

    def test_blind_and_exhaustive(self):
        def samples_only(path):
            self.assertEqual(path,"sample242.json")
            return load(path)
        with patch("mera242.load",side_effect=samples_only):
            seeds,x,cap,narrow,guard = forecasts()
        self.assertLess(cap,ERR/T)
        for groups,radius,size in ((narrow,L+C*ERR,20),(guard,L+C*(ERR+H),27)):
            # Direct enumeration on the positive branch. No other orientations
            # are close enough, since every positive contrast exceeds the radius.
            self.assertGreater(min(x)*C,radius)
            direct = {t for t in combinations(range(76),3) if t[-1]>=43 and
                      C*(max(x[i] for i in t)-min(x[i] for i in t))<=2*radius}
            self.assertEqual(fold(groups),direct)
            self.assertEqual(len(new_levels(groups)),size)
        self.assertEqual((len(narrow),len(guard)),(122,312))

    def test_all_saved_queries(self):
        v = load("mera242.json")
        family = fold(set(map(tuple,v["guard"])))
        for label,order in (("r",list(range(76))),("x",sorted(range(76),key=v["x_ticks"].__getitem__))):
            for arm,on in (("plain",False),("gated",True)):
                self.assertEqual(measure(family,order,on,True),v["reports"][label][arm])
        self.assertEqual(v["audit"]["omitted_levels"],[47,55])
        self.assertEqual(len(v["audit"]["counterexamples"]),28)
        self.assertIn([10,70,94],[d["triple"] for d in v["audit"]["counterexamples"]])
