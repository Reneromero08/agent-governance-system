"""Independent checks for anonymous symmetry and equality inference.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh -m unittest -q test_symmetry242
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 discover relabelings from anonymous incidence and recorder conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: the 76 archived numerical Picard levels
OFF-FRAME: possible parity ambiguity under the saved instrument bounds
"""
from functools import lru_cache
from itertools import combinations, permutations
import unittest

from archive_rule242 import FINAL, alternatives, choose, offers
from blind_atoms242 import automorphisms, infer, pack, systems
from bound235 import load
from mask_atoms242 import MODEL, KEY, extract, names
from proof_rivals242 import symbol
from rivals242 import LINKS, PAIRS, P, rename
from symmetry242 import translate, decode


class Anonymous(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        data = load(MODEL)
        cls.packet,cls.learned = data["packet"],data["inference"]
        cls.worlds,cls.known = alternatives(cls.packet)
        cls.archive = load(FINAL)
        cls.solution = cls.archive["rule"]
        cls.rules = [frozenset(map(tuple,r)) for r in cls.solution["all_rules"]]
        cls.target = frozenset(map(tuple,cls.solution["selected"]))
        cls.code = translate(cls.worlds,names(KEY))
        cls.expected = {(a,b) for a,b in PAIRS if symbol(a)==symbol(b)}

    def test_mask_and_seed_alone(self):
        self.assertEqual(set(self.packet),{"bags","collision","comparisons"})
        tiny = dict(bags=self.packet["collision"],collision=self.packet["collision"],comparisons=[])
        self.assertEqual(infer(tiny),{"unresolved_decompositions":4})
        self.assertEqual(self.learned["seed_only_models"],7)
        self.assertEqual(len(self.known),33)

    def test_independent_coloring(self):
        # No fixed number of colors. Different tokens in one cell must differ.
        forbidden = set(pair for w in self.packet["bags"] for cell in w
                        for pair in combinations(cell,2))
        def visit(v,groups):
            if v==9:
                yield pack(groups)
                return
            for i,g in enumerate(groups):
                if all((a,v) not in forbidden for a in g):
                    changed = groups.copy()
                    changed[i] = g+[v]
                    yield from visit(v+1,changed)
            yield from visit(v+1,groups+[[v]])
        all_colorings = list(visit(0,[]))
        size = min(map(len,all_colorings))
        best = set(q for q in all_colorings if len(q)==size)
        self.assertEqual(best,{pack(self.learned["blocks"])})
        self.assertEqual(len(forbidden),25)

    def test_all_atom_permutations(self):
        # Independent finite check ignoring the learner's generator search.
        parts = {frozenset(part) for part in self.learned["blocks"]}
        preserved = {m for m in permutations(range(9))
                     if all(frozenset(m[a] for a in s) in parts for s in parts)}
        self.assertEqual(preserved,set(automorphisms(self.worlds)))
        self.assertEqual(len(preserved),1296)
        # Compare the generators with the old action only after recovery.
        from blind_atoms242 import local_actions
        _,actions = local_actions(automorphisms(self.worlds))
        derived = set(actions.values())
        from itertools import product
        old = {tuple(self.code.index(rename(link,r)) for link in self.code) for r in product(P,repeat=3)}
        self.assertEqual(len(old),216)
        self.assertEqual(derived,old)

    def test_every_shorter_certificate(self):
        # Explicitly try all 630 single comparisons and 198,135 pairs.
        qs = list(combinations(range(len(self.worlds)),2))
        smaller = {"action":1,"equality":2}
        maps = automorphisms(self.worlds)
        def symmetry(r):
            def keeps(m):
                return all(tuple(sorted((m[a],m[b]))) in r for a,b in r)
            return {g for g,m in maps.items() if keeps(m)}
        action = symmetry(self.target)
        self.assertEqual(len(action),432)
        types = [symmetry(r)==action for r in self.rules]
        pool = self.known|{p:False for p in combinations(self.archive["request"]["ids"],2)}
        for k,limit in smaller.items():
            alternatives = [r for i,r in enumerate(self.rules)
                            if r!=self.target and (k=="equality" or not types[i])]
            uncovered = {p:sum(1<<i for i,r in enumerate(alternatives)
                               if (p in r)==(p in self.target)) for p in qs}
            self.assertTrue(all(uncovered.values()))
            if limit==2:
                self.assertTrue(all(uncovered[x]&uncovered[y] for x,y in combinations(qs,2)))
            cert = self.solution["certificate"][k]["example"]
            self.assertEqual(len(cert),limit+1)
            mask = (1<<len(alternatives))-1
            for p,answer in cert:
                self.assertEqual(pool[tuple(p)],answer)
                self.assertEqual(tuple(p) in self.target,answer)
                mask &= uncovered[tuple(p)]
            self.assertEqual(mask,0)

    def test_adaptive_depth(self):
        masks = {sum(1<<j for j,r in enumerate(self.rules) if p in r)
                 for p in combinations(range(36),2)}
        @lru_cache(None)
        def possible(left,depth):
            if left.bit_count()<=1:
                return True
            if left.bit_count()>2**depth:
                return False
            return any(possible(left&m,depth-1) and possible(left&~m,depth-1)
                       for m in masks if left&m and left&~m)
        universe = (1<<len(self.rules))-1
        self.assertFalse(possible(universe,4))
        self.assertTrue(possible(universe,5))
        self.assertEqual(self.solution["minimax_depth"],5)

    def test_scrambled_names(self):
        bank = load("extend240.json")["records"]["single"]["ambiguous"]
        for i in range(16):
            key = f"independent-key-{i}"
            pkt = extract(key)
            # Reordering cells and atoms must not change the result.
            pkt["bags"] = [[cell[::-1] for cell in w[::-1]] for w in pkt["bags"][::-1]]
            w,_ = alternatives(pkt)
            out = infer(pkt)
            hypotheses = [set(map(tuple,h)) for h in out["models"]]
            request = choose(offers(w,names(key),bank),hypotheses)
            self.assertEqual(request["rank"],204)
            answer = "split" in bank[str(request["rank"])]["failures"]
            rules = [h for h,v in zip(hypotheses,request["predictions"],strict=True) if v==answer]
            self.assertEqual(len(rules),1)
            self.assertEqual(decode(rules[0],translate(w,names(key))),self.expected)

    def test_incompatible_instrument_abstains(self):
        # The actual anchor channel singles out one endpoint and breaks
        # arbitrary exchanges. Check that a failed prior stops the learner.
        pkt = extract(KEY)
        records = [self.code[self.worlds.index(pack(w))] for w in pkt["bags"]]
        pkt["comparisons"] = [(i,j,symbol(records[i],"anchor")==symbol(records[j],"anchor"))
                              for i,j,_ in pkt["comparisons"]]
        i,j = next((i,j) for i,j,b in pkt["comparisons"] if b)
        pkt["collision"] = [pkt["bags"][k] for k in (i,j)]
        self.assertTrue(infer(pkt)["contradiction"])

    def test_archive_checks(self):
        result = load("symmetry242.json")
        self.assertEqual(decode(self.target,self.code),self.expected)
        self.assertEqual(result["screens"]["pairwise"],
                         {"sent":122,"same_order":198,"changed_order":312})
        self.assertEqual(result["witnesses"]["count"],28)
        self.assertEqual(result["swaps"],4)
        for grade in result["panels"].values():
            self.assertEqual([grade[k] for k in ("selected","warning_count","tie_count")],[66,30,14])
        check = result["encoder"]["checks"]["all"]
        self.assertEqual(check["old"]["warning_errors"],162)
        self.assertEqual(check["later_warnings"]["sender_errors"],2)


if __name__=="__main__":
    unittest.main()
