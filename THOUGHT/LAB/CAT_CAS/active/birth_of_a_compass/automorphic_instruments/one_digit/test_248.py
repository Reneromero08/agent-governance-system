"""Independent comparisons of raw observations, finite bounds and case counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_248
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose complementary observations before receiving replies
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer design over simulated interventions
OFF-FRAME: detect violations in anonymous one-bit observations
"""
from collections import Counter
from itertools import combinations, permutations, product
from math import comb
import unittest

from bound235 import load, pins
from grade246 import saved
from inspect240 import columns
from join248 import merge
from screen241 import rows
from select248 import FAMILIES, PLAN
from swarm248 import RESULT, scripts
from train245 import C, lesson_rows, public


class Swarm(unittest.TestCase):
    def test_inputs(self):
        for file in (PLAN, RESULT, "repair248.json", "complement248.json", "delegate248.json"):
            d = load(file)
            self.assertEqual(pins(*d["inputs"]), d["inputs"])
        r = load("delegate248.json")
        sessions = [s for v in r["phases"].values() for s in v]
        self.assertEqual(len({x["session_sha256"] for x in sessions}), 6)

    def test_each_question_is_necessary_in_the_frozen_design(self):
        # A singleton loss needs a comparable lower probe. A gain that
        # vanishes at saturation needs a comparable upper probe.
        # Exhaustively remove one mask and check for a missed truth table.
        plan = load(PLAN)
        self.assertEqual(plan["tested"], 8192)
        spare = [1 << i for i in range(3, 14)]
        conditions = {
            "single": [(a, 0) for a in spare],
            "xor": list(combinations(spare, 2)),
            "ordered": list(permutations(spare, 2)),
        }
        teams = scripts(plan, (0, 1, 2))
        for family in FAMILIES:
            masks = sum(teams[family], ())
            essential = set()
            for anchor in (1, 2, 4):
                for mode in conditions if family == "union" else (family,):
                    for i, j in conditions[mode]:
                        def fires(m):
                            if mode == "xor":
                                return (m & (i|j)) in (i, j)
                            return bool(m & i) and not m & j
                        # Projection on one bit tests losses and failed
                        # pairs. OR of both other bits forces a reversal
                        # at the same anchor when the spare gate goes off.
                        functions = [1, 2, 4]
                        if mode != "single":
                            functions.append(7 ^ anchor)
                        for a in functions:
                            def bit(m):
                                if m & 7 == anchor and fires(m):
                                    return anchor != a
                                return bool(m & a)
                            pairs = [{x, y} for x in masks if bit(x) for y in masks
                                     if x & y == x and not bit(y)]
                            self.assertTrue(pairs)
                            essential |= set.intersection(*pairs)
            self.assertEqual(essential, set(masks))

    def test_spare_code_and_packing(self):
        teams = load(RESULT)["families"]
        active = load(RESULT)["known_addresses"]
        for kind, k, budget in (("single", 1, 9), ("xor", 4, 18),
                                ("ordered", 6, 24), ("union", 6, 27)):
            d = teams[kind]
            self.assertEqual(d["calls"], budget)
            self.assertTrue(all(len(t) == 3 for t in d["teams"]))
            if kind == "single":
                continue
            for a in active:
                cols = [m for t in d["teams"] for m in t
                        if [j for j in active if (m >> j) & 1] == [a]]
                self.assertEqual(len(cols), k+2)
                words = [{m for m in cols if m & (1 << s)}
                         for s in range(14) if s not in active]
                for u, v in permutations(words, 2):
                    self.assertNotEqual(u, v)
                    if kind != "xor":
                        self.assertTrue(u - v)
        self.assertLess(2**3, 11-1)
        self.assertLess(comb(5, 2), 11)

    def test_direct_join_matches_small_exhaustion(self):
        for ys in product((0, 1), repeat=7):
            masks = range(1, 8)
            expected = sorted((a, b, a % 2, b % 2) for a in masks for b in masks
                              if a & b == a and ys[a-1] and not ys[b-1])
            obs = [("same", 4, k, [(a, ys[a-1]) for a in masks if a % 2 == k])
                   for k in (1, 0)]
            d = merge(3, obs)
            self.assertEqual(d["witness"], expected[0] if expected else None)
            self.assertEqual(set(d["local"]), {i for _, _, i, j in expected if i == j})

    def test_missing_rows_and_query_floors(self):
        d = load("repair248.json")
        cases = d["cases"]
        self.assertEqual(len(cases), 89)
        self.assertEqual(Counter(i for c in cases for i in c["missed"]), {26: 44, 52: 33})
        self.assertEqual(sum(c["required"] for c in cases), d["common_hits"])
        self.assertEqual(d["common_distinct"], {"2": 89})
        self.assertTrue(all(c["both"]["compatible"] == 1 for c in cases))
        for c in cases:
            self.assertEqual(c["both"]["count"], len(c["missed"]))
            self.assertGreaterEqual(c["adaptive"]["count"], c["required"])
        self.assertEqual(max(c["required"] for c in cases), 27)
        self.assertEqual(max(c["adaptive"]["count"] for c in cases), 27)
        self.assertEqual(max(c["both"]["count"] for c in cases), 2)
        p = load("complement248.json")
        actions = sum(1 << i for i in load(RESULT)["known_addresses"])
        necessary = {(i, a) for i, a, ids in p["necessary"] if ids}
        self.assertEqual(len(necessary), 36)
        self.assertEqual({(i, m & actions) for i, m in p["plan"]}, necessary)

    def test_rows_with_missing_evidence(self):
        panel = saved()["cases"]
        x = public(columns(rows("mixed"), (7,), False))
        self.assertEqual(len(set(x)), len(x))
        seed, _ = lesson_rows(x)
        for i, levels in [(26, [12, 23, 32, 34]), (52, [5, 32, 34, 35])]:
            quartet = seed[panel["full"][i]]
            self.assertEqual(sorted(x.index(v//C)//2 for v in quartet[:4]), levels)
        self.assertEqual(panel["full"][52], panel["silent"][0])

    def test_panel_accounting(self):
        d = load(RESULT)
        self.assertEqual(d["warnings"]["nominal_late"], 610)
        for g, family in d["families"].items():
            self.assertEqual(family["wirings"], 1+21*sum(v["gates"] for v in family["scramble"].values()))
            for arm in ("nominal", "stress"):
                sub = family["panels"]
                for k in ("cases", "reversals", "pooled", "solo"):
                    self.assertEqual(sub[arm + "_all"][k], sum(sub[arm + "_" + tag][k]
                                     for tag in ("early", "mixed", "late")))
                for label, n in sub.items():
                    self.assertEqual(n["cases"], d["warnings"][label] * family["wirings"])
                    self.assertEqual(n["pooled"], n["reversals"])
                    self.assertEqual(n["solo"], n["pooled"])
                    self.assertEqual(n["local"] + n["false_alarms"], 0)
        self.assertEqual(d["pulse"]["witnessed"], 7)
        self.assertEqual(d["families"]["ordered"]["scramble"]["ordered"]["perfect"], 0)


if __name__ == "__main__":
    unittest.main()
