"""Test packet isolation, one-coordinate corrections, and the cost of a disclosure.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_220
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from copy import deepcopy
from fractions import Fraction as Q
import unittest

import ask220
import band220
import box220
import budget214
from cell220 import fixes
from decide220 import decide, payload
from deliver220 import extract
from digitbase import check, micro
import failures220
from geometry220 import conflict, overlap
import normal220
from rank220 import invert, fit
import reach218
from score198 import align
from stress_score220 import minimum
from test_reach218 import curve


class Boundaries(unittest.TestCase):
    def test_route(self):
        self.assertEqual(band220.path("rules.json"), "t218_rules.json")
        self.assertEqual(band220.path("t208_integrals.jsonl"), "t220_integrals.jsonl")
        self.assertEqual(band220.path("sparse.json"), "t220_sparse.json")
        with self.assertRaisesRegex(ValueError,"Wrong band"):
            band220.path("t216_survey.json")
        with self.assertRaisesRegex(ValueError,"Foreign output"):
            band220.finish("../x.json",{},False)
        with self.assertRaisesRegex(ValueError,"Use --check"):
            band220.finish("sparse.json",{},True)
        with self.assertRaisesRegex(ValueError,"Comparisons have begun"):
            band220.preflight(True)

    def test_rounding(self):
        # Zero has a closed lower end and an open upper end.
        self.assertEqual(micro(Q(-1,2000000)),0)
        self.assertEqual(micro(Q(1,2000000)),1)
        packet = [-50000,0,8000,1,0]
        deviations = [-1,1,-1,0,0]
        x = [(m+d)/10**6 for m,d in zip(packet,deviations,strict=True)]
        y = fixes(packet,x)
        self.assertEqual(sorted(y),[0,1,2])
        for i,v in y.items():
            self.assertEqual(micro(v),packet[i])
            self.assertLess(abs(Q(v)-Q(packet[i],10**6)),Q(1,2000000))

    def test_envelope(self):
        with band220.translated(reach218):
            bank = reach218.read()
        table = budget214.charges()
        self.assertEqual([i for i,(s,_) in enumerate(bank) if failures220.violations(s)],[24,25])
        for i in (24,25):
            s = bank[i][0]
            with self.assertRaisesRegex(ValueError,"outside envelope"):
                budget214.budget(s,table)
            result = failures220.budget(s,table)
            self.assertTrue(result["diagnostic_only"])
            self.assertIsNone(result["chosen"])
            changed = deepcopy(s)
            changed["fit"]["faults"] = []
            with self.assertRaisesRegex(ValueError,"unflagged"):
                failures220.budget(changed,table)


class Replies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.orders = [o for v in check("t218_reach.json")["rows"] for o in ask220.requests(v)]
        cls.bank = reach218.read()
        forms = align(check("t218_catalogue.json")["forms"],check("t218_eleven.json")["packets"],11)
        cls.ids = {i:f["index"] for i,f in enumerate(forms)}
        cls.refs = {v["index"]:v["ratios"] for v in check("t218_direct.json")["forms"]}

    def test_old_panel(self):
        self.assertEqual([o["packet"] for o in self.orders],[2,7,12])
        records = check("t218_questions.json")["rows"]
        for o,r in zip(self.orders,records,strict=True):
            i = o["packet"]
            self.assertEqual(o["proposal"],r["necessary"])
            self.assertEqual(o["high"],[6,5][:len(o["proposal"])])
            self.assertEqual(minimum(r["answers"])["best"], [sum(1<<j for j in o["proposal"])])
            for a in ask220.ARMS:
                reply = extract(o,a,self.ids,self.refs)
                result = decide(payload(o,a,reply,self.bank[i]))
                known = r["answers"][sum(1<<j for j in o[a])]=="decided"
                self.assertEqual(result["status"] in ("pass","fail"),known)
                if known:
                    self.assertEqual(result["status"],r["actual"]["status"])

    def test_hidden(self):
        for o in self.orders:
            i = o["packet"]
            for a in ask220.ARMS:
                kept = extract(o,a,self.ids,self.refs)
                j = self.ids[i]
                changed = {j:[[v if t in o[a] else None for t,v in enumerate(row)]
                              for row in self.refs[j]]}
                self.assertEqual(kept,extract(o,a,self.ids,changed))
                self.assertEqual(set(kept),{"packet","p","matched","values"})
                missing = extract(o,a,{},{})
                self.assertEqual(decide(payload(o,a,missing,self.bank[i]))["status"],"missing")

    def test_excess(self):
        o = self.orders[-1]
        case = self.bank[o["packet"]]
        high = extract(o,"high",self.ids,self.refs)
        with self.assertRaisesRegex(ValueError,"Unexpected disclosure"):
            payload(o,"proposal",high,case)
        with self.assertRaisesRegex(ValueError,"Wrong reply"):
            payload(o,"high",dict(high,state=99),case)
        for sites in ([6,6],[1,3,5],[-1],[7]):
            with self.assertRaisesRegex(ValueError,"Invalid request"):
                extract(dict(o,high=sites),"high",self.ids,self.refs)

    def test_reuse(self):
        same = [dict(packet=1,proposal=[5,6]),dict(packet=1,proposal=[6]),dict(packet=2,proposal=[6])]
        result = ask220.cost(same,"proposal")
        self.assertEqual((result["total"],result["unique"]),(4,3))


class Certificates(unittest.TestCase):
    def test_unknown(self):
        answers = ["ambiguous","open","ambiguous","decided"]
        self.assertEqual(minimum(answers),dict(lower=1,upper=2,exact=False,best=[3]))
        answers[1] = "ambiguous"
        self.assertTrue(minimum(answers)["exact"])

    def test_yes_cost(self):
        direct = [curve(0,2)]*14
        small = [curve(-1,1),curve(1,1),curve(-1,1)]+[curve(0,2)]*4
        result = overlap(direct,small)
        self.assertEqual((result["cost"],result["mask"]),(1,2))
        self.assertLess(Q(result["value"]),0)
        self.assertIsNone(overlap([curve(1,1),curve(-1,1)],small))

    def test_no_cost(self):
        big = [curve(0,3)]*7
        direct = big+big
        direct[0],direct[8] = curve(-1,1),curve(1,1)
        # Outward enclosures leave touching endpoints undecided.
        self.assertEqual(reach218.predict(direct,direct,Q(0))["status"],"open")
        direct[0],direct[8] = curve(-2,1),curve(2,1)
        self.assertEqual(conflict(direct,big,Q(0))["cost"],2)
        direct[7] = curve(2,1)
        self.assertEqual(conflict(direct,big,Q(0))["cost"],1)

    def test_rank(self):
        self.assertIsNone(invert([[Q(1),Q(2)],[Q(2),Q(4)]]))
        rows = [list(map(Q,r)) for r in ((-4,1,0),(1,0,1),(1,1,1))]
        r = fit(rows,2)
        self.assertEqual(r["weights"],["4","-1"])
        self.assertEqual(Q(r["held"]),1)
        self.assertEqual(Q(r["min_error"]),Q(1,2))
        self.assertEqual(Q(r["box_perturbation"]),Q(1,10))
        self.assertFalse(r["in_box"])

    def test_common_coefficient(self):
        # Every row can be fit separately, but the first two rows
        # would require opposite values for one shared coefficient.
        controls = [[1,1],[1,-1],[0,0],[0,0],[0,0]]
        c = box220.solve(controls,1)
        self.assertEqual(c["single"],"0")
        self.assertEqual(c["weights"],["0"])
        self.assertEqual(normal220.read(controls,c,1),1)
        with self.assertRaisesRegex(ValueError,"Missing equality"):
            normal220.read(controls,dict(c,normal=[1,0,0,0,0]),1)
        with self.assertRaisesRegex(ValueError,"Missing equality"):
            normal220.read(controls,dict(c,weights=["1"]),1)

    def test_box_boundary(self):
        controls = [[3,1],[0,0],[0,0],[0,0],[0,0]]
        c = box220.solve(controls,1)
        self.assertEqual(c["weights"],["-2"])
        self.assertEqual(box220.verify(controls,1,c),Q(1,3))
        self.assertEqual(normal220.read(controls,c,1),1)


if __name__=="__main__":
    unittest.main()
