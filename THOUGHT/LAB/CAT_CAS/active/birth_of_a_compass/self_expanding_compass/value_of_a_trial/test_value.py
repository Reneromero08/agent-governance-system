"""Check every representation code and compare optimized votes with physical counts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, use the surviving family to learn which challenge improves a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software phase decks with two inherited planners and public calibration data
"""
from itertools import product
import unittest

import numpy as np
from trial_worlds import installation
from evidence_value import (WIDTH,compare,fastmenu,features,menu,
                            observe,programs,release,syntax,update)
from policy_value import encode
from use_route import independent_choice,profiles


class Tests(unittest.TestCase):
    def test_counts(self):
        for rep,style in enumerate(("row","context","paired","mixed","incomplete")):
            w = installation(816060000+rep,4,style)
            d = fastmenu(w)
            self.assertEqual(d,menu(w))
            direct = profiles(d.roles,d.questions)
            guards = list(product(range(108),(0,11,42,64),(0,1)))
            ob = observe(d,(18,12,1),np.array(guards),((1,1,1,1),))
            self.assertEqual([(ob.old>>i)&1 for i in range(len(guards))],
                             [independent_choice(g,direct) for g in guards])
            self.assertEqual(features(ob,(0,(1<<len(guards))-1))[4],
                             independent_choice((18,12,1),direct))
            self.assertEqual(release(ob,(0,0),1),-1)
            self.assertEqual(update((7,15),ob,(False,False)),(7,15))
            self.assertEqual(update((7,15),ob,(True,True)),(7,15))
            for ok in ((1,0),(0,1)):
                first = update((7,15),ob,ok)
                self.assertEqual(update(first,ob,ok),first)

    def test_language(self):
        values = np.arange(81)%10
        all_votes = compare(values)
        self.assertEqual(WIDTH,19440)
        sub = np.arange(0,WIDTH,7)
        some = compare(values,sub)
        def position(term):
            label,w = term
            return 27*("unsplit","single","pair").index(label)+9*(w[0]+1)+3*(w[1]+1)+w[2]+1
        for j in range(WIDTH):
            a,c,b,r = syntax(j)
            p,q = values[position(a)],values[position(b)]
            target = int({"<":p<q,"=":p==q,">":p>q}[c])^r
            self.assertEqual((all_votes>>j)&1,target)
            if j%7==0:
                self.assertEqual((some>>(j//7))&1,target)

    def test_native(self):
        self.assertEqual(len(programs()),7568)
        self.assertEqual(len(set(programs())),7568)
        self.assertEqual([sum(v<<j for j,v in enumerate(encode(i))) for i in range(7568)],
                         list(range(1,7569)))
        for i in (-1,7568):
            with self.assertRaises(ValueError):
                encode(i)


if __name__=="__main__":
    unittest.main(verbosity=2)
