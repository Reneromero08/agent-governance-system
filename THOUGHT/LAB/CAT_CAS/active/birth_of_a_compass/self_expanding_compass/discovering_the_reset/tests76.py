"""Small controls, fault attack and a separate development pair.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B run76.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from itertools import product
from random import Random
from collections import Counter
import reader76 as r
from world76 import sample,symmetric,value
from score76 import grade,classification,section,obstruction


def attack():
    # Any clean triple has at most three labels. A substitute can be
    # one of these or a fresh label. Cover every such name and round.
    costs = Counter()
    for target,clean in enumerate(((0,0,0),(0,0,1),(0,1,0),(0,1,1),(0,1,2))):
        def walk(prefix,spent):
            position,answer = r.read(prefix,list(range(5)))
            if position is None:
                assert answer==target and len(prefix)<=7
                costs[len(prefix)] += 1
                return
            actual = clean[position]
            walk(prefix+[actual],spent)
            if not spent:
                for wrong in set(range(4))-{actual}:
                    walk(prefix+[wrong],True)
        walk([],False)
    return dict(costs)


def completeness():
    rng = Random(76038)
    table,inv = symmetric(3)
    grammar = [w for n in range(1,11) for w in product(range(2),repeat=n)]
    tests = 0
    for n in (4,9,16,25):
        for _ in range(8):
            x = [[rng.randrange(6),rng.randrange(6)] for _ in range(n)]
            def view(w):
                return r.partition(value(w,row,table) for row in x)
            labels = view(rng.choice(grammar))
            if len(labels)==len(set(labels)):
                continue
            accepted = [w for w in grammar if view(w)==labels]
            y = r.identify((table,inv),x,labels)
            assert y["fit"]==(list(accepted[0]) if len(accepted)==1 else None)
            assert y["reason"]==("unique" if len(accepted)==1 else "ambiguous")
            tests += 1
    return tests


def pilots():
    for laws in [[[0,0,1,0,1],[1,0,0,1,0]],[[1,0,0,1],[0,1,1,0]],[[1,0,1],[0,1,1]]]:
        spec = ("dev",2,laws,41)
        x,y = sample(spec)
        assert [a["fit"] for a in r.fit(symmetric(5),[(x,y)],5)[0]]==laws
        p = r.plans(symmetric(5)[0],[(x,laws)])[0]
        p["menu"] = list(map(list,p["menu"]))
        a,b,c = grade(spec,p)["arms"]
        if obstruction(laws,2):
            assert a is None
        else:
            assert a and a["miss"] is None and all(a["hooks"])
            if len(laws[0])==5:
                assert not b and c["miss"]


def bitcheck():
    truth,encode,base = r.games((2,3,5,7))
    rng = Random(93)
    full = sum(truth)
    # Include a valid discriminator, contending decoders and random programs.
    items = [((1,0,1,0),(0,1,0,1)),((1,0,1,0),(1,0,1,0))]
    for _ in range(160):
        items.append([tuple(rng.randint(-9,9) for _ in range(4)) for _ in range(2)])
    for u,v in items:
        a,b = encode(u),encode(v)
        got = r.decode(truth,full,r.matches(a,base,full),r.matches(b,base,full),
                       r.matches(a,b,full))
        truth_sets = [set() for _ in range(5)]
        for n in (2,3,5,7):
            for p,q,t in product(range(n),range(n),range(2)):
                obs = [(p,q)[t]]+[(p*e[2*t]+q*e[2*t+1])%n for e in (u,v)]
                truth_sets[classification(obs,list(range(5)))].add(2 if p==q else t)
        expected = None if any(len(s)>1 for s in truth_sets) else [next(iter(s),-1) for s in truth_sets]
        assert got==expected


if __name__=="__main__":
    bitcheck()
    pilots()
    print("direct grammars",completeness(),"adaptive costs",attack())
