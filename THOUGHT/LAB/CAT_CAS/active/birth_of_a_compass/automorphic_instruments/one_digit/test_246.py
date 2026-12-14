"""Independent controls for hidden channels, response certificates and width transfer.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_246
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover influential assumptions from anonymous intervention results
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
import ast
from itertools import combinations,product
from math import comb,perm
import unittest

from audit246 import AUDIT
from blind246 import discover
from bound235 import load
from grade246 import OUT
from law246 import RESULT,limits,ask
from learn246 import FILE,BLIND
from peel227 import HERE
from policy246 import POLICY
from train245 import oracle,BUDGET


def monotone_tables(n):
    if not n:
        return [(False,),(True,)]
    small = monotone_tables(n-1)
    return [a+b for a,b in product(small,repeat=2) if all(i<=j for i,j in zip(a,b))]


def boundary_for(row):
    n = len(row)
    return [[i for i in range(n) if row[i] and all(i==j or j&i!=j or not row[j] for j in range(n))],
            [i for i in range(n) if not row[i] and all(i==j or j&i!=i or row[j] for j in range(n))]]


class Study246(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = load(FILE)
        cls.audit = load(AUDIT)
        cls.grade = load(OUT)
        cls.law = load(RESULT)
        cls.policy = load(POLICY)["models"]

    def test_no_knob_metadata(self):
        tree = ast.parse((HERE/BLIND).read_text())
        self.assertEqual({a.name for node in ast.walk(tree) if isinstance(node,ast.Import)
                          for a in node.names},{"json","sys"})
        self.assertFalse(any(isinstance(t,ast.ImportFrom) for t in ast.walk(tree)))
        for d in self.data["sessions"].values():
            n = len(d["layout"])
            from peel227 import digest,encoded
            self.assertEqual(digest(encoded([n,d["baseline"]])),d["request"])
            self.assertEqual(sorted(d["layout"][j] for j in d["actions"]),[4,5,6])
            self.assertEqual(d["presses"],sum(s.bit_count() for _,s,_ in d["trace"]))

    def test_every_monotone_function_on_four_buttons(self):
        tables = monotone_tables(4)
        self.assertEqual(len(tables),168)
        for row in tables:
            result = discover(4,[row[0]],lambda i,q:row[q])
            self.assertEqual(result["frontier"],[boundary_for(row)])
            self.assertEqual(result["actions"],[k for k in range(4)
                if any(row[j]!=row[j|1<<k] for j in range(16))])
        together = discover(4,[row[0] for row in tables],lambda i,q:tables[i][q])
        self.assertEqual(together["frontier"],list(map(boundary_for,tables)))

    def test_necessity_of_each_boundary_reply(self):
        # Exactly the boundary points can flip while all other replies
        # remain unchanged and the table stays monotone.
        full = self.data["sessions"]["full7"]
        edges = [(s,s|1<<i) for s in range(128) for i in range(7) if not s>>i&1]
        cost = 0
        for low,high in full["frontier"]:
            if 0 in low:
                continue
            table = [any(i&k==k for k in low) for i in range(128)]
            for s in range(1,128):
                table[s] = not table[s]
                legal = all(table[i]<=table[j] for i,j in edges)
                self.assertEqual(legal,s in low+high)
                table[s] = not table[s]
                cost += int(legal)
        self.assertEqual(cost,full["certificate"])
        self.assertEqual(cost,192)

    def test_controls_and_locks(self):
        for name,d in self.audit["sessions"].items():
            n = 14 if name.endswith("14") else 7
            for m in range(4):
                group = d["sweep"][str(m)]
                self.assertEqual(group["cases"],perm(n,m)*comb(3,m))
                if m==3 or name.startswith("full"):
                    self.assertEqual(group["visible"],{str(m):group["cases"]})
                elif m==1:
                    self.assertEqual(group["visible"],{"0":group["cases"]})
            if name.startswith("full"):
                self.assertEqual(len(d["singletons"]),3)
            else:
                self.assertEqual(d["singletons"],[])
        self.assertTrue(self.audit["limit"]["identical_trace"])

    def test_no_observation_ever_reveals_a_null_write(self):
        def observe(hidden):
            register = []
            def game(i,s):
                register.append(s&hidden)
                return bool(s&1 and s&4)
            return discover(7,[False],game),register
        locked,a = observe(0)
        mutable,b = observe(2)
        self.assertNotEqual(a,b)
        self.assertEqual(locked,mutable)
        self.assertEqual(mutable["actions"],[0,2])

    def test_single_case_without_singleton_signal(self):
        r = self.law["witness"]
        self.assertEqual(len(set(r["levels"])),4)
        self.assertEqual(r["edges"],[12,12,12,0,12,0,12,0])
        self.assertEqual(r["critical"],19163498578)
        for n in (7,14):
            d = self.data["sessions"]["silent"+str(n)]
            self.assertEqual({q["row"] for q in d["witnesses"]},{0})
            self.assertTrue(all(q["direct"] for q in d["witnesses"]))
            self.assertEqual(max(q["at"] for q in d["witnesses"]),11 if n==7 else 16)

    def test_critical_equalities(self):
        # Deleting the allowance exactly at equality leaves the warning.
        # Work in common integer ticks and exercise every chamber boundary.
        for i,r in enumerate(limits()):
            for shift in (-1,0,1):
                if r+shift<=0:
                    continue
                width = r+shift
                x = [0,width,10*width,11*width]
                row = x+[v if not i>>j&1 else 0 for j,v in enumerate(BUDGET)]
                self.assertEqual(not oracle(row,self.data["edges"]),shift>0)

    def test_zero_one_two_three_law(self):
        # Every possible ordered cutoff, including initially safe quartets.
        for s,q in self.policy.items():
            self.assertTrue(q["nested"])
            self.assertEqual((q["cheapest"]["worst"],q["complete"]["worst"]),(2,3))
            layout = self.data["sessions"]["full"+s]["layout"]
            for cut in range(1,8):
                yes = set(self.law["order"][cut:])
                table = [i in yes for i in range(8)]
                target = tuple(sorted(i for i in yes if not any(i!=k and i&k==k for k in yes)))
                choice,seq = ask(q["cheapest"]["tree"],layout,table)
                self.assertIn(choice,target)
                self.assertEqual(choice.bit_count(),min(a.bit_count() for a in yes))
                self.assertLessEqual(len(seq),2)
                self.assertEqual(ask(q["complete"]["tree"],layout,table)[0],target)

    def test_public_and_measured(self):
        self.assertEqual(self.grade["proof"],dict(ok=True,verified=132))
        for tag,r in self.grade["tags"].items():
            a = r["cost"]["all"]
            self.assertEqual(a["total"],comb(152,4))
            self.assertEqual(a["extra"],39849)
            self.assertEqual(a["after"]["possible"]["total"],0)
            p = r["interventions"]["results"]
            self.assertEqual(p["all"]["minimum"],{"1":24058,"2":2923,"3":120})
            self.assertEqual(p["late"]["minimum"],{"1":584,"2":25,"3":1})
            self.assertEqual(r["interventions"]["covered"],8*comb(152,4))
            law = self.law["cases"][tag]["panels"]
            for k,c in law.items():
                self.assertEqual(c["choose"],p[k]["warnings"]+p[k]["joint"])
                self.assertEqual(c["max_choose"],2)
                self.assertEqual(c["max_complete"],3)
            self.assertEqual(law["all"]["four_levels"]["3"],112)
            self.assertNotIn("3",law["late"]["four_levels"])


if __name__=="__main__":
    unittest.main()
