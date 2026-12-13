"""Exercise feedback, linear witnesses, false refusals, membership and restoration.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when another measurement enables a smaller message
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact binary side information in synthetic sender tasks
"""
import unittest
from random import Random

from fit_share import exhaustive,induce,predict,transmit
from fibers import draw,values,parity,outcomes
from affine import reduce_system
from check_share import legal,measure,verify_certificate


class SharedTests(unittest.TestCase):
    def test_linear_elimination(self):
        rng=Random(74008)
        for n in (1,2,4,7):
            for _ in range(80):
                rows=[rng.randrange(1<<(n+1)) for _ in range(rng.randrange(1,14))]
                m,cert,_=reduce_system(rows)
                ok=any(legal(i,rows) for i in range(1<<n))
                self.assertEqual(m is not None,ok)
                if ok:
                    self.assertTrue(legal(m,rows))
                else:
                    value=0
                    for j,v in enumerate(rows):
                        if cert>>j&1:
                            value^=v
                    self.assertEqual(value,1)

    def test_damaged_proof(self):
        fam=dict(systems=[[2,3]],width=1,stop=None)
        sample=dict(proofs=[3],mask=None,code=None)
        verify_certificate(fam,sample,[])
        with self.assertRaisesRegex(ValueError,"contradiction"):
            verify_certificate(fam,dict(sample,proofs=[2]),[])
        with self.assertRaisesRegex(ValueError,"negative"):
            verify_certificate(fam,dict(sample,proofs=[]),[])

    def test_feedback_sensitive(self):
        s=(0,1,2)
        self.assertTrue(predict(induce([(s,True)]),s))
        self.assertFalse(predict(induce([(s,False)]),s))

    def test_spans_and_loans(self):
        for space in draw(7,754204)["fibers"]:
            for m in range(128):
                self.assertEqual(set(outcomes(m,space)),{parity(m,x) for x in values(space)})
                for x in values(space):
                    for b in (0,1):
                        self.assertEqual(measure(x,m,b),parity(m,x))

    def test_stopping(self):
        for s in ((0,0,0),(1,2,0),(1,2,2)):
            self.assertEqual(transmit(s)[0] is not None,exhaustive(s))


if __name__=="__main__":
    unittest.main()
