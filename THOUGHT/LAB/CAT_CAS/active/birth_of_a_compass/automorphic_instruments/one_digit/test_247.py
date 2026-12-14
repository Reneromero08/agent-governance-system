"""Independent controls for the blind interface and its finite certificate.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_247
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn when to withdraw an intervention assumption
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous challenge of a simulated uncertainty panel
OFF-FRAME: classify finite responses on archived numerical levels
"""
from collections import Counter
from itertools import product
import unittest

from bound235 import load
from blind247 import discover
from grade247 import assess, properties, remap, truth_table
from inspect240 import columns
from law246 import direct, join
from learn246 import projected, lessons
from learn247 import actual, simulate, sockets, WORLDS, WIDTH, sample
from limits247 import inspect
from grade246 import saved
from peel227 import digest, encoded
from pool247 import contradictions
from review247 import run_old
from screen241 import rows
from screen242 import source
from train245 import C, CUT, public


def monotone(row):
    return all(not a or row[i | j] for i, a in enumerate(row) for j in range(len(row)))


class Instrument(unittest.TestCase):
    def test_wires(self):
        for name, j, s in product(WORLDS, (0, 1), range(16)):
            self.assertEqual(remap(name, j)[s], actual(name, s, j))
            self.assertLess(actual(name, s, j), 8)
        for name in ("priority", "interior", "inhibitor"):
            self.assertTrue(all(actual(name, s, 0) == s % 8 for s in (0, 1, 2, 4, 8)))
        self.assertEqual(remap("interior", 0)[15], 7)
        self.assertEqual(remap("priority", 0)[15], 6)

    def test_mechanisms(self):
        row = tuple(bool(s & 1) for s in range(8))
        for w in WORLDS:
            profile = tuple(row[s] for s in remap(w, 1))
            self.assertEqual(properties(profile)["reversal"], not monotone(profile))
            self.assertEqual(monotone(profile), w in ("clean", "swap", "crossover"))

    def test_unsupported_witnesses(self):
        layout = list(range(WIDTH))
        for forged in (dict(actions=[4]), dict(reversal=[0, 0, 1]),
                       dict(crossing=[0, 0, 1, 2]), dict(trace=[[0, 1, 1]])):
            def bad_reader(_, initial, ask):
                result = dict(actions=[], reversal=None, crossing=None, trace=[], tree={})
                result.update(forged)
                return result
            with self.assertRaises((ValueError, KeyError)):
                simulate("clean", [(False,)*8], layout, bad_reader)

    def test_remedy_cost(self):
        pos = sockets(list(range(WIDTH)))
        row = tuple(bool(s & 1) for s in range(16))
        for q, status in [(None, "missed"), (1, "failed"), (16, "optimal"), (17, "wasteful")]:
            self.assertEqual(assess({"recommend": q}, pos, row)[0], status)
        self.assertEqual(assess({"recommend": None}, pos, (False,)*16)[0], "unavailable")

    def test_teaching_dual_small(self):
        # Enumerate every table on two inputs, one spare. Among completions
        # agreeing on all non-boundary replies and baseline, none can reverse.
        for tiny in ((0, 0), (0, 1), (1, 1)):
            clean = tiny * 2
            essential = set()
            for s in (1, 2, 3):
                twin = list(clean)
                twin[s] ^= 1
                if not monotone(twin):
                    essential.add(s)
            for candidate in product((0, 1), repeat=4):
                if all(candidate[s] == clean[s] for s in essential | {0}):
                    self.assertTrue(monotone(candidate))

    def test_invisible_twins(self):
        truth, layout, _, _ = sample()
        d = inspect(truth, layout, saved()["sessions"]["full14"])
        self.assertEqual(d["unchecked"], 5422366)
        self.assertEqual(d["teaching"] + d["monotonicity_from_scratch"], d["possible_nonempty"])
        self.assertEqual(d["unchecked_warnings"], 1015339)
        self.assertTrue(all(w["identical_trace"] for w in d["witnesses"].values()))

    def test_late_counts_without_repeated_levels(self):
        data = columns(source("mixed")[0], (7,), False)
        x = public(data)
        cases = Counter()
        for i, t in enumerate(join(data)):
            if t[0] < CUT:
                continue
            r = truth_table("priority", i, direct([x[j] for j in t]))
            distinct = len({j//2 for j in t}) == 4
            outcome = "all" if r[-1] else "rescued" if any(r) else "none"
            cases[outcome, distinct] += 1
        self.assertEqual(cases, {("all", True): 356, ("all", False): 14,
                                 ("rescued", True): 200, ("rescued", False): 14,
                                 ("none", True): 20, ("none", False): 6})

    def test_novel_appeal(self):
        results = load("novel247.json")["worlds"]
        full = load("learned247.json")["worlds"]
        folds = []
        for w, record in results.items():
            self.assertEqual(record["summary"]["unrepresented"], 0)
            for f in record["folds"]:
                self.assertEqual(f["actions"], full[w]["actions"])
                self.assertGreater(f["hidden_count"], 0)
                self.assertGreaterEqual(f["verified_queries"], f["tree_queries"])
                folds.append(f)
        self.assertEqual(Counter(f["before"] for f in folds),
                         {"right": 28, "failed": 6, "wasteful": 8, "missed": 1})
        self.assertEqual(Counter(f["after"] for f in folds), {"right": 43})
        self.assertEqual(sum(f["tree_queries"] for f in folds), 64)
        self.assertEqual(sum(f["verified_queries"] for f in folds), 153)

    def test_eighty_nine_survivors(self):
        data, layout, _, _ = sample()
        keys = sockets(layout)[:3]
        r = discover(WIDTH, [v[0] for v in data], lambda i, m: data[i][projected(m, keys)])
        # Enumerate in physical order. Compare each proposed rerouting to
        # every observed reply, including probes on baseline-clear rows.
        admitted = {None}
        for j in set(range(WIDTH)) - set(keys):
            possible = {a: set(range(8)) - {a} for a in (1, 2, 4)}
            for i, m, b in r["trace"]:
                a = projected(m, keys)
                if m >> j & 1 and a in possible:
                    possible[a] = {q for q in possible[a] if data[i][q] == b}
            admitted.update((a, j, q) for a, modes in possible.items() for q in modes)
        self.assertEqual(len(admitted), 89)
        self.assertEqual(admitted, {tuple(c) if c else None for c in load("rewire247.json")["wiring"]})

    def test_shortcut_example(self):
        paid = load("tasks247.json")
        self.assertEqual(paid["depths"], [2, 5, 7])
        self.assertEqual(paid["classes"], 23)
        self.assertEqual(paid["row"], 172)
        x = public(columns(rows("mixed"), (7,), False))
        seed = lessons()[0]
        for r in (172, 185):
            quartet = saved()["cases"]["full"][r]
            vals = [v // C for v in seed[quartet][:4]]
            self.assertEqual(sorted(x.index(v)//2 for v in vals), [1, 19, 25, 42])
            self.assertEqual(direct(vals), (False,)*7 + (True,))

    def test_shortcut_prices(self):
        variants = load("replay_wiring247.json")["variants"]
        self.assertEqual(len(variants), 8)
        self.assertEqual({k for k, v in variants.items() if not v["all"]["with_reversal"]},
                         {"1->3", "4->6"})
        self.assertEqual({k for k, v in variants.items() if v["all"]["decreased_cost"]},
                         {"1->7", "4->7"})
        for k in ("1->7", "4->7"):
            self.assertEqual(variants[k]["all"]["decreased_cost"], 120)
            self.assertEqual(variants[k]["late"]["decreased_cost"], 1)
            self.assertEqual(variants[k]["late_distinct"]["decreased_cost"], 0)

    def test_no_cross_row_or_conflicting_binding(self):
        self.assertEqual(contradictions([(0, 1, 1), (1, 3, 0)]), (2, {}))
        self.assertEqual(contradictions([(0, 1, 1), (0, 2, 0)]), (2, {}))
        self.assertEqual(contradictions([(0, 1, 1), (0, 3, 0), (0, 1, 1)]),
                         (2, {0: [(1, 3)]}))
        with self.assertRaises(ValueError):
            contradictions([(0, 1, 1), (0, 1, 0)])

    def test_review_shares_all_four_controls(self):
        data, layout, _, _ = sample()
        review = load("review247.json")
        old = run_old("catalyst", data, layout)
        r = review["old_reader"]
        self.assertEqual(len(old["trace"]), r["questions"])
        self.assertEqual(r["questions"], 621)
        self.assertEqual(set(old["actions"]), set(sockets(layout)))
        self.assertFalse(r["trace_equal"])
        self.assertFalse(r["frontier_equal"])
        self.assertEqual(digest(encoded(old["trace"])), load("pool247.json")["example"]["old_sha256"])
        audit = review["pair_audit"]
        self.assertEqual(audit["extra_replies"] + audit["profile_extra_replies"], 897)
        self.assertEqual(audit["improved_statuses"], {"optimal": 62})
        self.assertEqual(audit["actions_after"], r["actions"])
        self.assertEqual(review["shuffles"], dict(trials=16, missing_spare=16, two_wasteful=16,
                                                 identical_trace=15, no_reversal_reported=16,
                                                 full_recovery=16))

    def test_pooled_witnesses(self):
        d = load("pool247.json")
        e = d["example"]
        self.assertEqual(e["old"] + e["new"] - e["overlap"], e["distinct"])
        self.assertEqual(e["before"], [0, 0])
        self.assertEqual(sorted(map(int, e["observations"])), e["affected"])
        self.assertEqual(e["old_wrong_rows"], e["affected"])
        self.assertEqual(e["after"], 9)
        self.assertEqual(e["directly_witnessed_pairs"], 14)
        for pairs in e["observations"].values():
            for a, b in pairs:
                self.assertNotEqual(a, b)
                self.assertEqual(a & b, a)
        totals = sum((Counter(r) for r in d["families"].values()), Counter())
        self.assertEqual(totals, {"wirings": 88, "actually_reversing": 66, "found_by_pool": 66,
                                  "reversing_rows": 1067, "rows_found_by_pool": 990})


if __name__ == "__main__":
    unittest.main()
