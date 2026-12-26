"""Artificial regressions, separate from the registered sizes and damage labels."""
import unittest
import numpy as np
from .circuits import active_gates, draw, masks, schedule, TOL
from .forecast import cone, dense, dense_answer, evaluate, from_gram
from .decoder import encoded,decode
from .worker import report,validate


class RecoveryChecks(unittest.TestCase):
    def check(self, gates,n,mask):
        full = encoded(gates,n)
        y,_ = decode(full,mask)
        validate(y)
        z,_ = decode(encoded(gates,n,mask),mask)
        ref,_ = dense_answer(dense(gates,n),mask)
        for x in (z,ref,*[evaluate(gates,n,mask,m)[0] for m in ("marginal","vector")]):
            validate(x)
            self.assertLess(np.linalg.norm(y-x),TOL)
        return report(y,{})["f"]

    def test_asymmetric_complex(self):
        rng = np.random.default_rng(72)
        gates = draw(rng,8)
        for mask in [(0,1),(0,7),(1,5),(3,), (0,1,2,3)]:
            self.check(gates,8,mask)

    def test_known_cases(self):
        # Encode |x> as |x,0>. Erasing the first site completely loses the qubit.
        gates = {(2,"W",0): np.eye(4,dtype=complex)[:,(0,2)]}
        self.assertAlmostEqual(self.check(gates,2,(0,)),.25)
        self.assertAlmostEqual(self.check(gates,2,(1,)),1.)
        # A classical repetition survives as a dephased state.
        gates = {(2,"W",0): np.eye(4,dtype=complex)[:,(0,3)]}
        self.assertAlmostEqual(self.check(gates,2,(1,)),.5)

    def test_reject_invalid(self):
        with self.assertRaises(ValueError):
            from_gram(np.diag([2.,-1.]))
        with self.assertRaises(ValueError):
            validate(np.diag([1.,0.,0.,0.]))
        with self.assertRaises(ValueError):
            dense({},64)

    def test_wiring_only(self):
        # Check geometry on every potential position. No channel labels are used.
        for n,size in ((16,4),(16,2),(64,4)):
            for i in range(n):
                a,b = masks(n,size,i)
                self.assertEqual({(s+n//2)%n for s in a},set(b))
                for mask in (a,b):
                    layers = cone(n,mask)
                    used = {(w,"W",p) for w,ps,us,_ in layers for p in ps}
                    used |= {(w,"U",j) for w,ps,us,_ in layers for j in us}
                    self.assertEqual(used,active_gates(n,mask))
                    self.assertLess(len(used),len(list(schedule(n))))
                    self.assertLessEqual(max(len(s) for _,s,_,_ in layers),4)
                    self.assertLessEqual(2+sum(len(s) for _,s,_,_ in layers),21)
                self.assertEqual([(w,len(p),len(u),len(k)) for w,p,u,k in cone(n,a)],
                                 [(w,len(p),len(u),len(k)) for w,p,u,k in cone(n,b)])


if __name__=="__main__":
    unittest.main()
