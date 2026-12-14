"""Independent checks of query costs, chronology, and the broken exchange rule.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_244
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn a rank message from ambiguous pairs and certify its cost
BRANCH_STATUS: OPEN
OFF_MOONSHOT: fixed four-packet recorder on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from itertools import combinations, permutations, product
import json
import unittest

from audit244 import signatures, stabilizer
from bound235 import load
from fit244 import P, CUT, FIT, learn, wave, word
from gas243 import packed, reference, ranked
from grade244 import OUTPUT
from inspect240 import columns
from reader244 import fit, obstruction, color
from screen242 import source
from train243 import LINKS, message


def decode(model,v):
    view = sum(1<<i for i,(a,b) in enumerate(model["reads"]) if v[a]<v[b])
    return dict(model["lookup"])[view]


def count_actions(code):
    """Independent check using triples (x, y, pilot) in all 576 worlds.
    Try all six permutations of the lists. Work out the resulting x and y
    links from the cells, then test equality on every positive pair.
    """
    def link(rows,i,j):
        return tuple(r[j] for r in sorted(rows,key=lambda a:a[i]))
    def symbol(w):
        return message(w),code[P.index(word(w))]
    cells = {w:[(i,j,P[w[1]][j]) for i,j in enumerate(P[w[0]])] for w in LINKS}
    by = {}
    for w in LINKS:
        by.setdefault(symbol(w),[]).append(w)
    positive = [p for g in by.values() for p in combinations(g,2)]
    tag = dict(zip(P,signatures(code)))
    count = 0
    for i,j,k in permutations(range(3)):
        # Changing names within a list cannot restore unequal y links.
        if any(link(cells[a],j,k)!=link(cells[b],j,k) for a,b in positive):
            continue
        edges = {(link(cells[a],i,k),link(cells[b],i,k)) for a,b in positive}
        for order,names in product(P,repeat=2):
            def mark(w):
                return tag[tuple(names[w[s]] for s in order)]
            if all(mark(a)==mark(b) for a,b in edges):
                count += len(P)
    return count


class Study244(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.learned = load(FIT)
        cls.g = load(OUTPUT)
        cls.audit = load("audit244.json")
        cls.models = {k:m["fit"] for k,m in cls.learned["models"].items()}
        cls.models["online"] = cls.g["online"]["final"]

    def test_separation(self):
        old,signature = wave(CUT//2)
        full,_ = wave(76)
        self.assertEqual(old,full[:CUT])
        self.assertEqual(signature,self.learned["wave"])
        for key in ("outside","all_swaps"):
            for item in self.learned["models"][key]["examples"]:
                self.assertLess(max(item["source"][0]),CUT)

    def test_checkable_lower_and_upper_bounds(self):
        for name,m in self.models.items():
            self.assertEqual([decode(m,v) for v in P],m["code"])
            self.assertTrue(all(m["code"][i]!=m["code"][j] for i,j in m["edges"]))
            self.assertEqual(len(m["clique"]),m["symbol_min"])
            self.assertTrue(all([i,j] in m["edges"] for i,j in combinations(m["clique"],2)))
            self.assertEqual((len(m["clique"])-1).bit_length(),m["bits"])
            if m["bits"]>1:
                ring = m["odd_cycle"]
                self.assertEqual(len(ring)%2,1)
                self.assertTrue(all(sorted((i,j)) in m["edges"]
                                    for i,j in zip(ring,ring[1:]+ring[:1])))
            # Every shorter list of queries leaves an identical signature
            # on some edge. No postprocessing of those reads can repair it.
            for subset in combinations(combinations(range(4),2),len(m["reads"])-1):
                self.assertTrue(any(all((P[a][i]<P[a][j])==(P[b][i]<P[b][j])
                                        for i,j in subset) for a,b in m["edges"]),name)

    def test_odd_cycle_does_not_require_triangle(self):
        cycle = [(0,1),(1,2),(2,3),(3,4),(0,4)]
        self.assertEqual(len(obstruction(5,cycle)),5)
        self.assertIsNone(color(range(5),cycle,2))
        self.assertIsNotNone(color(range(5),cycle,3))
        self.assertFalse(obstruction(5,cycle[:-1]))
        self.assertEqual(fit(4,[])["bits"],0)
        with self.assertRaises(ValueError):
            fit(4,[(P[0],P[0])])

    def test_all_graphs_on_five_vertices(self):
        pairs = list(combinations(range(5),2))
        possible = [{sum(1<<i for i,(a,b) in enumerate(pairs) if labels[a]!=labels[b])
                     for labels in product(range(k),repeat=5)} for k in range(1,6)]
        for graph in range(1<<len(pairs)):
            edges = [p for i,p in enumerate(pairs) if graph&(1<<i)]
            brute = next(i+1 for i,masks in enumerate(possible)
                         if any(m&graph==graph for m in masks))
            self.assertIsNotNone(color(range(5),edges,brute))
            self.assertIsNone(color(range(5),edges,brute-1))
            self.assertEqual(bool(obstruction(5,edges)),brute>2)

    def test_no_comparison_is_not_a_bit_lower_bound(self):
        families = self.audit["controls"]["families"]
        self.assertEqual(len(families),8)
        for m in families:
            n = len(m["included"])
            self.assertEqual(m["bits"],(0,1,1,2)[n])
            if n==2:
                self.assertFalse(m["survivors"])
                self.assertEqual(len(m["reads"]),4)
        # Direct binary construction for each pair of matchings. Track
        # the location of the smallest value on the alternating square.
        for m in families:
            if len(m["included"])!=2:
                continue
            cut = {p[0] for p in m["included"]}
            bit = lambda w:w.index(0) in cut
            self.assertTrue(all(bit(w)!=bit([w[i] for i in p])
                                for w in P for p in m["included"]))

    def test_all_rank_renamings(self):
        for k in ("base","outside","online","abstract"):
            code = [0]*len(P) if k=="base" else self.models[k]["code"]
            self.assertEqual(stabilizer(code)["total"],count_actions(code))
            self.assertEqual(self.audit["groups"][k],stabilizer(code))
        self.assertEqual(self.audit["groups"]["base"]["total"],27648)
        self.assertEqual(len(self.audit["controls"]["relabel"]),24)

    def test_graph_only_and_order_independence(self):
        for m in self.models.values():
            edges = [(P[i],P[j]) for i,j in m["edges"]]
            reverse = [(b,a) for a,b in reversed(edges)]
            # The sealed adapter requires canonical endpoint order. Exercise
            # the isolated reader directly for arbitrary orientations.
            self.assertEqual(json.loads(json.dumps(fit(4,reverse+edges))),m)
            self.assertEqual(learn([edges[::-1]+edges])[0],m)

    def test_detect_before_upgrading(self):
        trace = self.g["online"]["trace"]
        self.assertEqual([q["level"] for q in trace],list(range(CUT//2,76)))
        self.assertTrue(all(a["after"]==b["before"] for a,b in zip(trace,trace[1:])))
        self.assertEqual([(s["level"],s["missed"],s["actual"]) for s in trace
                          if s["missed"]],[(53,2,0)])
        self.assertEqual([(s["level"],s["before"],s["after"]) for s in trace
                          if s["before"]!=s["after"]],[(53,1,2)])
        for k in ("nominal","stress"):
            m = self.audit["checks"][k]["fit"]
            self.assertEqual((m["truth_only"]["bits"],m["all"]["bits"]),(1,2))
            self.assertEqual(m["omit_failed_levels_as_a_quartet"]["bits"],1)
            self.assertEqual(m["omit_28_32_54_106"]["minimum"],3)
            self.assertEqual(m["omit_29_33_55_107"]["minimum"],3)

    def test_actual_has_only_rotations_after_one_bit(self):
        rows,_ = source("mixed")
        for tag in ("nominal","stress"):
            data = columns(rows,(7,),tag=="stress")
            for case in self.audit["checks"][tag]["failed"]:
                t = tuple(case["rows"])
                _,orders = packed(data,t)
                v = ranked((0,0),t,orders)
                for key in ("outside","online"):
                    def label(w):
                        return message(w),decode(self.models[key],word(w))
                    hits = [ranked(a,t,orders) for a in reference(data,t) if a!=(0,0)]
                    fail = [w for w in hits if label(w)==label(v)]
                    # The second comparison may give different answers
                    # across reflections. Check the true bin in each one.
                    if key=="outside":
                        self.assertTrue(fail)
                    else:
                        self.assertEqual(len(fail),int(t[0]==28))
                    self.assertTrue(all(any(i==j for i,j in zip(word(w),word(v))) for w in fail))

    def test_held_out_rotation_control(self):
        for tag in ("nominal","stress"):
            s = self.g["evaluations"][tag]["panels"]["late"]
            self.assertEqual(s["population"],720720)
            self.assertEqual(sorted(row["actual"]["total"] for _,row in s["controls"]),
                             [0,0,64,64,64,64])
            self.assertEqual(s["grades"]["outside"]["possible"]["rotation"],114)
            self.assertEqual(s["grades"]["outside"]["possible"]["double"],0)
            self.assertEqual(s["distinct"]["base"]["actual"]["total"],56)

    def test_distinguish_archive_from_abstract(self):
        missing = self.audit["abstract_misses"]
        self.assertEqual([len(missing[k]) for k in ("base","outside","online","abstract")],
                         [36,12,4,0])
        for stats in self.g["online"]["replay"].values():
            self.assertEqual(stats["possible"]["double"],0)
            self.assertEqual(stats["actual"]["rotation"],602)


if __name__=="__main__":
    unittest.main()
