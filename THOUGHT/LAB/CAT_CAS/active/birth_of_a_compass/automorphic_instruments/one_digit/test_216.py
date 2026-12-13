"""Check guardrails for the three-sample window, replay namespaces, thresholds and compensation.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_216
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from copy import deepcopy
from fractions import Fraction as Q
from itertools import product
import unittest

from band216 import check, path
from center216 import uncapped
from curve216 import identify, interval
from disc214 import classify, geometry
from jump216 import vertex
from judge216 import joint
from observe216 import apply_queue
from queue216 import merge, verify
from verify216 import cell
from verify214 import threshold
from verify_shift212 import T, relative


def triple(h,dx=Q(1,100)):
    return [dict(fit=dict(global_r=100+(j-1)*dx,wide=dict(r=100+j*dx,defect=(j-h)**2)))
            for j in (-2,-1,0)]


class LocalWindow(unittest.TestCase):
    def test_edge(self):
        for dx in (-Q(1,100),Q(1,100)):
            for h in (Q(1,16),Q(1,2),Q(8)):
                p = vertex(triple(h,dx))
                self.assertEqual(Q(p["step"]),h)
                self.assertEqual(p["center"],float(100+h*dx))
        self.assertIsNone(vertex(triple(0)))
        self.assertIsNone(vertex(triple(Q(801,100))))
        self.assertIsNotNone(uncapped(triple(Q(801,100)),218))

    def test_ill_posed(self):
        seq = triple(2)
        seq[-1]["fit"]["global_r"] += Q(2,100)
        self.assertIsNone(vertex(seq))
        for r,e in zip(seq,[3,2,1]):
            r["fit"]["wide"]["defect"] = e
        self.assertIsNone(vertex(seq))
        with self.assertRaises(ValueError):
            interval(1,Q(1,4))

    def test_sharp_extrema(self):
        for h,e in product(map(Q,["1/100","1/2","3","8"]),map(Q,["0","1/40","1/6","249/1000"])):
            l,r = interval(h,e)
            self.assertGreaterEqual(l,0)
            self.assertEqual(identify(h,r),e)
            self.assertLessEqual(identify(h,l),e)
            if l:
                self.assertEqual(identify(h,l),e)
                self.assertGreater(identify(h,l/2),e)
            self.assertGreater(identify(h,r+Q(1,10**10)),e)
        self.assertIsNone(identify(2,-1))

    def test_width(self):
        # h=8.9 with e/D=1/40 gives width exactly two. Open radius one fails.
        l,r = interval(Q(89,10),Q(1,40))
        self.assertEqual(r-l,2)
        self.assertLess(interval(8,Q(1,40))[1]-interval(8,Q(1,40))[0],2)


class FrozenData(unittest.TestCase):
    def test_foreign_namespace(self):
        self.assertEqual(path("policy.json"),"t216_policy.json")
        with self.assertRaises(ValueError):
            path("t214_policy.json")

    def test_cannot_replace(self):
        q = check("queue.json")
        s,c = check("sparse.json")["rows"],check("selection.json")["rows"]
        x,y = merge(q,s,c)
        self.assertEqual([i for i,v in enumerate(x) if v["abstained"]],[12,26])
        with self.assertRaises(ValueError):
            merge(q,x,y)
        d = apply_queue(check("predictions.json"),q)
        with self.assertRaises(ValueError):
            apply_queue(d,q)

    def test_queue_omission(self):
        logs = check("search.json")["logs"]
        q = check("queue.json")
        for t in q["trials"]:
            verify(t,logs[t["packet"]])
            broken = deepcopy(t)
            broken["tries"].pop()
            with self.assertRaises(ValueError):
                verify(broken,logs[t["packet"]])

    def test_numerical_certificates(self):
        for u,v,z in product(range(7),repeat=3):
            args = tuple(map(Q,(u,v,z)))
            cell(classify(*args),*args,lambda k,x,y,strict=False:threshold(x,y,strict)[1])
        err = relative([1+T,0],[1,0])
        self.assertEqual(err,T*T)
        self.assertFalse(threshold(err,T*T,True)[1])
        self.assertTrue(threshold(err,T*T)[1])

    def test_gain_boundary(self):
        for new,old,bad in product((109,139,157,163),repeat=3):
            if new>old:
                continue
            good = {old,new}
            gain = joint(new,good,[bad]) and not joint(old,good,[bad])
            self.assertEqual(gain,new<bad<=old)


class Regressions(unittest.TestCase):
    def test_same_packet(self):
        diag = check("pencil.json")
        grade = check("results.json")
        catalogue = check("catalogue.json")["forms"]
        packet = next(x for x in grade["jump"]["rows"] if x["packet"]==12)
        state = next(x for x in catalogue if x["index"]==packet["index"])
        self.assertEqual(state["origin"],"scalar")
        found, = diag["evidence"].values()
        self.assertLess(abs(found["r"]-state["r"]),1e-9)
        self.assertFalse(found["original"]["within"])
        self.assertFalse(grade["health"]["catalogue"])
        self.assertTrue(all(diag["results"][k]["covered"] for k in ("transfer","seed","fine")))

    def test_preservation_and_abstentions(self):
        decision = check("judgment.json")
        self.assertFalse(decision["passed"])
        for k,n in [("initial",30),("primary",32),("augmented",34)]:
            r = decision["report"][k]["summary"]
            self.assertEqual((r["admissions"],r["eligible"]),(34,n))
            self.assertEqual(len(r["miss163"]),n)
            for name in ("site","uniform"):
                d = r["methods"][name]
                self.assertEqual(d["gas_losses"],[])
                self.assertEqual(d["joint_gains"],[10])
                self.assertEqual(d["switches"],d["increases"])
                self.assertEqual(d["joint_regret"],[])
            self.assertEqual(r["methods"]["uniform"]["menu_open"],[32])
            self.assertEqual(r["methods"]["site"]["menu_open"],[])

    def test_gap(self):
        z = check("gap.json")
        row = z["rows"][32]
        a,b = map(Q,row["gap"]["bound"])
        self.assertLess(Q(3,100),a)
        self.assertLess(b-a,Q(1,10**6))
        self.assertEqual(row["gap"]["check"]["status"],"pass")
        self.assertEqual(z["prefix"]["arms"]["both"]["verdict"],"fail")
        self.assertEqual(z["prefix"]["arms"]["padded"]["verdict"],"open")
        for t in z["rows"]:
            if t["packet"]!=32 and "gap" in t:
                self.assertEqual(t["gap"]["bound"],["0","0"])


if __name__=="__main__":
    unittest.main()
