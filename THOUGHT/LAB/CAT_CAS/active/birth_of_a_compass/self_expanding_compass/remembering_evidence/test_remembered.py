"""Check product orientation, invariance to rotation and sound formula normalization.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, retain a learned family and seek a decisive earlier or constructed trial
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import unittest
from itertools import combinations

from prior_menus import compose,confirm,fastmenu,installation,rotation
from remember_policy import canonical
from bound_value import counts,decisions


class Tests(unittest.TestCase):
    def test_canonical(self):
        def term(z,op,neg):
            return (("unsplit",[0,1,-1]),op,("pair",[0,1,z]),neg)
        self.assertEqual(canonical(term(-1,"=",0)),canonical(term(-1,">",1)))
        self.assertNotEqual(canonical(term(1,"=",0)),canonical(term(1,">",1)))
        for k in range(10):
            w = installation(837010000+k,6)
            _,votes = decisions(counts(w),{},[term(-1,"=",0),term(-1,">",1)])
            self.assertEqual(votes[0],votes[1])

    def test_same_rows(self):
        for style in ("context","mixed","paired"):
            w = installation(837020000,4,style)
            q = fastmenu(w).questions
            for i,j in combinations(range(len(q)),2):
                new = compose(w,i,j)
                if new is None:
                    continue
                signs = fastmenu(new).questions[-1][3]
                self.assertTrue(all(a*b==128*c for a,b,c in zip(
                                q[i][3],q[j][3],signs,strict=True)))
                self.assertEqual(confirm(w,i,j)["inputs"],2*len(w.roles))
                before = counts(new)
                for r in range(len(new.decks)):
                    after = counts(rotation(new,r))
                    self.assertEqual(list(map(sorted,before)),list(map(sorted,after)))


if __name__=="__main__":
    unittest.main(verbosity=2)
