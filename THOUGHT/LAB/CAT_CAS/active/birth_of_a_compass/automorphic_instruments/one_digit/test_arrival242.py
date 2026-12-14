"""Exercise blind selection, prefix falsifiers and the order cost certificate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_arrival242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 schedule arrivals and certify all probe 7 islands
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from copy import deepcopy
from itertools import combinations, permutations
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch

from arrival242 import observe, feedback, repair, fixed, price, final_groups
from bound235 import load
from check_arrival242 import check_prefixes, frontier, forces, moves, events, penalty
from check_gap242 import read_rows
from partial242 import Archive
from peel227 import encoded


class TestArrival(TestCase):
    @classmethod
    def setUpClass(cls):
        with Archive() as a:
            cls.rows = read_rows(a)
        cls.proof = load("gap_witness242.json")
        cls.report = load("arrival242.json")

    def test_feedback_really_uses_the_last_answer(self):
        a = feedback(8,6,1)
        b = feedback(8,6,1)
        self.assertEqual(a(1),b(1))
        self.assertEqual(a(1),7)
        self.assertEqual(b(3),1)
        self.assertEqual(b(10),5)
        with self.assertRaises(ValueError):
            feedback(8,3,0)

    def test_cold_feedback_and_no_unseen_queries(self):
        started = []
        paid = []
        pick = feedback(76,19,1)
        def choose(size):
            started.append(pick(size))
            return started[-1]
        def read(i,k):
            self.assertIn(i,started)
            self.assertNotIn((i,k),paid)
            paid.append((i,k))
            return a.read(i,k)
        with Archive() as a,patch.object(Path,"read_bytes",side_effect=AssertionError("File")):
            log = observe(a.n,read,choose)
        self.assertEqual(len(set(started)),76)
        self.assertEqual(len(paid),94)
        self.assertEqual(paid,[(j,k-1) for _,_,calls in log for j,k in calls])
        self.assertEqual(encoded(log),encoded(self.report["runs"]["feedback_19_1"]["log"]))
        self.assertEqual(encoded(final_groups(log)),encoded(self.report["groups"]))
        with Archive() as a,self.assertRaisesRegex(ValueError,"Bad arrival"):
            observe(a.n,a.read,lambda _:19)

    def test_distance_by_deletion(self):
        for order in permutations(range(6)):
            longest = max(k for k in range(7) if any(tuple(sorted(s))==s
                          for s in combinations(order,k)))
            self.assertEqual(moves(order),6-longest)

    def test_all_costs_and_deadlines(self):
        self.assertEqual(frontier(self.rows,self.proof)["lower"],[109,104,99,95,94])
        self.assertEqual(self.report["certificate"]["fixed_old"],98)
        weights,_ = events(self.rows,self.proof)
        with Archive() as a:
            for k,expected in enumerate((109,104,99,95,94)):
                order = list(repair(a.n,k))
                log = observe(a.n,a.read,fixed(order))
                self.assertEqual(moves(order),k)
                self.assertEqual(94+penalty(order,weights),expected)
                self.assertEqual(sum(check_prefixes(self.rows,log)),expected)
                self.assertEqual(price(log),expected)

    def test_partial_deadline_or_future_read_rejected(self):
        log = deepcopy(self.report["runs"]["delay_4_0"]["log"])
        log[0][2].append([log[1][0],1])
        with self.assertRaisesRegex(ValueError,"outside"):
            check_prefixes(self.rows,log)
        log = deepcopy(self.report["runs"]["feedback_19_1"]["log"])
        event = next(t for t in log if len(t[1])>1)
        event[1] = [event[0]]
        with self.assertRaisesRegex(ValueError,"Uncertified"):
            check_prefixes(self.rows,log)

    def test_missing_bridge_is_essential(self):
        # With 50 still available, failure of the triple does not prove
        # separation of 3 and 15. The maximal-world test must catch that.
        xs = [r.x for r in self.rows]
        self.assertFalse(forces(xs,(3,15,49),(50,)))
        with self.assertRaisesRegex(ValueError,"reconnect"):
            forces(xs,(3,15,49),(51,))
        bad = deepcopy(self.proof)
        bad["extra"][0]["left"][0][1][0] += 1
        with self.assertRaisesRegex(ValueError,"read value"):
            frontier(self.rows,bad)

    def test_control_counts_and_gas(self):
        feedback_data = self.report["controls"]["feedback"]
        self.assertEqual(feedback_data["hits"],[[19,1]])
        self.assertEqual(feedback_data["trials"],152)
        self.assertEqual(self.report["prefixes"],2894*76)
        self.assertEqual(self.report["integer_prefixes"],14*76)
        self.assertEqual(self.report["gas"],load("gap242.json")["gas"])
