"""Cross-check optimized votes against direct counts and verify diagnostic semantics.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to seek a counterexample to an inherited decision procedure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite catalogue rewiring and inherited phase programs in software
"""
import unittest
import numpy as np

from challenge import (Table,WORDS,Builder,decisions,describe,evidence,language,
                       menu,propose,rewire,select)
from routing import dispatch
from use_route import independent_choice,profiles


class Tests(unittest.TestCase):
    def test_compiled_votes(self):
        patterns = ((1,1,1,1),)
        worlds,actions = propose(737394,(2,0))
        table = [Table(menu(w),patterns) for w in worlds]
        candidates = np.asarray([[j,k,r] for j in range(len(WORDS))
                                 for k in (0,12,16,64) for r in (0,1)])
        seen = False
        for act in actions[:5]:
            side,idx = act
            d = menu(rewire(worlds,act))
            seen |= len(set(idx))<len(idx)
            guard = (18,12,1)
            f,v,analytic = describe(table[side],idx,guard,candidates)
            self.assertEqual(f[4],dispatch(Builder(d,patterns),guard)[0])
            counts = profiles(d.roles,d.questions)
            self.assertEqual(v.tolist(),[independent_choice(r,counts) for r in candidates])
            total = sum(g==h and y!=z for i,(g,y) in enumerate(d.roles)
                        for h,z in d.roles[:i])
            self.assertEqual(analytic,int(any(n==2 and b-c==total for n,a,b,c,p in counts)))
        self.assertTrue(seen)

    def test_inconclusive(self):
        v = np.asarray([1,1,0,0])
        prop = ((1,1,1,1,0),v,0)
        for outcome in ((0,0),(1,1)):
            fail,allowed = evidence(prop,outcome)
            self.assertTrue(allowed.all())
            self.assertEqual(fail,0)
        fail,allowed = evidence(prop,(0,1))
        self.assertEqual(fail,1)
        self.assertEqual(allowed.tolist(),[True,True,False,False])

    def test_syntax(self):
        self.assertEqual(len(set(language())),380)
        self.assertEqual(select([(1,3),(1,2),(1,2)],[(0,1),(1,-1)]),1)
        rows = [((0,)*10,None,0)]*48
        self.assertEqual(set(decisions(rows,[(0,-1)]).values()),{0})


if __name__=="__main__":
    unittest.main(verbosity=2)
