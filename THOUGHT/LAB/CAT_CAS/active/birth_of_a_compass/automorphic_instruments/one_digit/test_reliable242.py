"""Require fresh prices, causal queries, exact membership and adversarial lower bounds.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_reliable242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test the cost of island recovery without selecting a winning start
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from collections import Counter
from copy import deepcopy
from itertools import permutations
from pathlib import Path
from statistics import median
from unittest import TestCase
from unittest.mock import patch

from arrival242 import fixed,price
from bound235 import load
from check_gap242 import exact,read_rows
from check_reliable242 import PrefixAudit,disconnected,edges,prove,witness
from compass_reliable import calibrate,Planner,run_live
from partial242 import Archive
from peel227 import digest,encoded
from reliable242 import choose_second,ring
from stream242 import oracle
from trace_order242 import Grade,pack,unpack


class TestReliable(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.report = load("reliable242.json")
        cls.rules = load("relations242.json")
        with Archive() as a:
            cls.rows = read_rows(a)

    def test_calibration_interface(self):
        paid = []
        def read(i,k):
            self.assertEqual(k,0)
            paid.append(i)
            return a.read(i,k)
        with Archive() as a,patch.object(Path,"read_bytes",side_effect=AssertionError("Peek")):
            rules,counts = calibrate(a.n,read)
        self.assertEqual(paid,list(range(76)))
        self.assertEqual(counts,dict(samples=76,uncertain=47,internal=39,certain=129))
        self.assertEqual(encoded(rules),encoded(self.rules))
        self.assertEqual(digest(encoded(rules)),self.report["prior_sha256"])

    def test_one_shot_without_panel_or_reference(self):
        planner = Planner(self.rules)
        with Archive() as a,patch.object(Path,"read_bytes",side_effect=AssertionError("Peek")):
            for start,second in ((3,15),(15,3),(0,1),(0,75),(41,54),(61,59)):
                request = [start]+[v for v in ring(a.n,second,1) if v!=start]
                order,skips = choose_second(request,planner)
                self.assertEqual(order[0],start)
                self.assertEqual(order[1],request[1+skips])
                active,paid = set(),set()
                def choice(size):
                    i = order[len(active)]
                    active.add(i)
                    return i
                def read(i,k):
                    self.assertIn(i,active)
                    self.assertNotIn((i,k),paid)
                    paid.add((i,k))
                    return a.read(i,k)
                log = run_live(a.n,read,choice,True)
                self.assertEqual(len(paid),94)
                self.assertEqual(price(log),94)
                self.assertEqual(list(unpack(pack(log))),log)
                self.assertEqual(PrefixAudit(self.rows).check(log),94)

    def test_different_presentation(self):
        # No warm reader is allowed to depend on the order in which other
        # starts were tested. Independent planner, physically reversed deck.
        judge = Grade()
        for direction in (-1,1):
            planner = Planner(self.rules)
            with Archive() as a:
                for start in reversed(range(a.n)):
                    incoming = ring(a.n,start,direction)
                    order,failed = planner.arrange(incoming)
                    self.assertEqual(order[:2],incoming[:2])
                    self.assertFalse(failed)
                    self.assertEqual(judge.cost(run_live(a.n,a.read,fixed(order),True)),94)

    def test_all_openings(self):
        arms = self.report["arms"]
        self.assertEqual(arms["cold"]["hits"],1)
        self.assertEqual(arms["planned"]["hits"],111)
        self.assertEqual(arms["planned_close"]["hits"],152)
        self.assertEqual(arms["stale"]["hits"],0)
        self.assertEqual(arms["matched"]["hits"],149)
        self.assertEqual(arms["pairs"]["hits"],5676)
        pair_data = bytes.fromhex(arms["pairs"]["costs"])
        missed = {p for p,c in zip(permutations(range(76),2),pair_data,strict=True) if c>94}
        locked = self.report["proof"]["fixed"]
        self.assertEqual(missed,{q for b in locked for p in b["stuck"] for q in permutations(p)})
        flexible = self.report["flexible"]["pairs"]
        self.assertEqual(flexible["hits"],76*75)
        self.assertEqual(missed,{tuple(e["proposal"]) for e in flexible["changes"]})
        self.assertEqual(Counter(e["skipped"] for e in flexible["changes"]),{1:23,2:1})

    def test_signals_and_rejections(self):
        audit = PrefixAudit(self.rows)
        log = deepcopy(self.report["first_planned_trace"])
        self.assertEqual(audit.check(list(unpack(pack(log)))),94)
        log[0][2].append((log[1][0],1))
        with self.assertRaisesRegex(ValueError,"Future"):
            audit.check(list(unpack(pack(log))))
        log = deepcopy(self.report["first_planned_trace"])
        e = next(t for t in log if len(t[1])>1)
        e[1] = [e[0]]
        with self.assertRaisesRegex(ValueError,"Uncertified"):
            audit.check(list(unpack(pack(log))))
        with self.assertRaisesRegex(ValueError,"Invalid request"):
            Planner(self.rules).arrange([0,0,1])

    def test_coverage_and_witnesses(self):
        prior = load("gap_witness242.json")
        check = prove(self.rows,prior,self.rules)
        self.assertEqual(encoded(self.report["proof"]),encoded(check))
        self.assertEqual(check["exchangeable"]["forced"],[192,2880])
        self.assertEqual(sum(len(b["stuck"]) for b in check["free"]),10)
        xs = [r.x for r in self.rows]
        parts = oracle(range(len(xs)),edges(xs))
        self.assertEqual(list(parts.values()),exact(xs))
        shared,apart,_ = witness(self.rows,45,61,5)
        self.assertIn((45,61,63),shared)
        self.assertTrue(disconnected(45,61,set(range(76))-{11,28},apart))
        self.assertFalse(disconnected(45,61,set(range(76)),apart))
        self.assertIsNone(witness(self.rows,6,50,3))
        self.assertIsNotNone(witness(self.rows,6,50,3,(1,1)))

    def test_neon_control(self):
        u = load("uniform242.json")
        costs = []
        for key,hits,m in (("original",16,105),("closest",34,104)):
            v = bytes.fromhex(u["panels"][key]["costs"])
            self.assertEqual((len(v),v.count(94),median(v)),(10000,hits,m))
            costs.append(v)
        self.assertEqual(Counter(b-a for a,b in zip(*costs,strict=True)),
                         {int(k):v for k,v in u["paired_difference"].items()})
        self.assertEqual(self.report["gas"],load("gap242.json")["gas"])
