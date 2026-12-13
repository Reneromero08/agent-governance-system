"""Test the function space and compare the bulk votes to direct ordered scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, construct a diagnostic operation from the signs of three existing questions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible software calibration using public binary partitions and two planners
"""
import unittest

from sign_functions import baseline,canonical,compile_table,essential,groups,variants
from sign_worlds import scaled
from write_signs import certificate,read_groups
from rank_signs import Candidates
from learn_order import Scores
from offer_order import SIMPLE
from prior_menus import draw


class Tests(unittest.TestCase):
    def test_orbits(self):
        items = [f for group in groups() for f in group]
        self.assertEqual(len(groups()),10)
        self.assertEqual(len(items),len(set(items)))
        self.assertEqual(set(items),{canonical(f) for f in range(256) if essential(f)})
        self.assertEqual(len(items),109)
        for g in groups():
            for t in g:
                self.assertEqual(variants(t),g)
                self.assertEqual(variants(255-t),g)
        self.assertEqual(variants(150),(105,))

    def test_votes(self):
        for seed,w in [(850308888,draw(2,850308888)),(850309000,scaled(850309000,16,False)),
                       (850309123,scaled(850309123,8,True))]:
            pool = Candidates(w,seed)
            for k in range(len(groups())):
                ix = pool.family([k])
                for i in (ix[0],ix[-1],ix[pool.score[ix].argmax()]):
                    z,receipt = compile_table(w,pool.ids[i].tolist(),True)
                    expected = Scores(z).predictions(0)
                    self.assertEqual(receipt["checks"],len(w.roles))
                    self.assertEqual(pool.score[i],expected[pool.active].sum())
                    self.assertEqual(pool.gap[i],expected[SIMPLE])

    def test_parent(self):
        self.assertEqual(read_groups(baseline()[0]["weights"]),[])

    def test_proof(self):
        self.assertEqual(certificate()["status"],"lean_kernel_verified")


if __name__=="__main__":
    unittest.main(verbosity=2)
