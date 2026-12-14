"""Try to falsify the discovery result with altered roles, pilots and scales.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_discover242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer the geometry of packet collisions from a failure
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from itertools import combinations, product
import unittest

from bound235 import load
from compass_lazy import borrow
from contrast_cases242 import WIDTHS, cover, swapped
from discover242 import classify
from forecast241 import C
from proof_rivals242 import symbol
from rivals242 import LINKS, P, diameter, orbit, partition, price, rename
from teach242 import infer


class Discovery(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = infer()
        cls.classes = {a:i for i,g in enumerate(cls.model["groups"]) for a in g}
        cls.pairs = orbit(cls.model["example"])
        cls.run_data = load("discover242.json")

    def test_relearn_from_each_adversary_without_its_mirror(self):
        held = load("mera242.json")["audit"]["counterexamples"]
        for row in held:
            pair = tuple((i,0) for i in row["perms"])
            self.assertEqual(orbit(pair),self.pairs)
        self.assertTrue(all(max(row["triple"])>=86 for row in held))
        self.assertEqual(len(held),28)

    def test_sender_information_is_necessary_on_this_support(self):
        example = self.run_data["grades"]["nominal"]["example"]
        support = set(map(tuple,example["support"]))
        for rename_lists in product(P,repeat=3):
            view = {rename(a,rename_lists) for a in support}
            pairs,vulnerable = classify(view,self.classes)
            expected = {pair for pair in combinations(sorted(view),2)
                        if symbol(pair[0])==symbol(pair[1])}
            self.assertEqual(set(pairs),expected)
            self.assertEqual(vulnerable,set().union(*expected))
            self.assertTrue(vulnerable<view)
            self.assertTrue(vulnerable)

    def test_equality_with_the_word_does_not_require_the_origin_in_the_pair(self):
        for sender in LINKS:
            same = [b for b in LINKS if symbol(b)==symbol(sender)]
            rivals = tuple(b for b in same if b!=sender)
            self.assertIn(rivals,self.pairs)
            self.assertEqual(price(diameter(rivals,sender),WIDTHS),
                             self.run_data["predictions"]["thresholds"]["sent"])

    def test_controls(self):
        missing = min(self.pairs)
        with self.assertRaises(ValueError):
            partition(self.pairs-{missing})
        with self.assertRaises(ValueError):
            orbit((LINKS[0],LINKS[0]))
        with self.assertRaises(ValueError):
            classify(set(),self.classes)
        self.assertTrue(all(symbol(a)==symbol(b) for a,b in self.pairs))
        self.assertTrue(any(symbol(a,"first")==symbol(b,"first") and
                            symbol(a)!=symbol(b) for a,b in combinations(LINKS,2)))
        blind = {price(diameter(pair,None),WIDTHS) for pair in self.pairs}
        self.assertEqual(blind,{self.run_data["predictions"]["thresholds"]["changed_order"]})

    def test_restoration_including_failure(self):
        states = bytearray(link[0]%2 for link in LINKS)
        before = bytes(states)
        with self.assertRaisesRegex(ValueError,"interrupt"):
            with borrow(states) as tape:
                for i in range(len(tape)):
                    tape[i] |= 2
                raise ValueError("interrupt")
        self.assertEqual(states,before)

    def test_full_gaps_and_nontransfer(self):
        signed,retained,info = cover(self.run_data)
        self.assertEqual(info["counts"],dict(sent=122,same_order=198,changed_order=312))
        self.assertEqual(len(info["fixed_order_extra_exclusions"]),32)
        for k in ("nominal","stress"):
            row = self.run_data["grades"][k]
            self.assertEqual((row["warning_count"],row["tie_count"]),(30,14))
            self.assertEqual(row["point_misses"],[[30,98,100],[31,99,101]])
            self.assertTrue(set(map(tuple,row["warnings"]))<=retained["sent"])
        witnesses = load("contrast_cases242.json")["synthetic_only"]
        self.assertEqual(len(witnesses),4)
        for row in witnesses:
            t = tuple(sorted(row["order"]))
            v = swapped(signed,t)
            self.assertGreater(C*v["span"],self.run_data["predictions"]["thresholds"]["same_order"])
            self.assertIn(t,retained["changed_order"]-retained["same_order"])
            self.assertLessEqual(v["max_error"]*C,WIDTHS[0])


if __name__=="__main__":
    unittest.main()
