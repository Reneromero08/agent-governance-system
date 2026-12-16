"""Analyst construction derived after the blind test. Not a source of any plan.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B dual76.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from itertools import product,combinations_with_replacement
from collections import Counter
from audit76 import open_all
from world76 import sources
from reader76 import responses,row


def compile_pair(width,words):
    # Signed columns are response changes produced by one extra
    # application of the common signal or its inverse at a port.
    index = {}
    for i,sign in product(range(width),(1,-1)):
        vector = tuple(sign*w.count(i) for w in words)
        index.setdefault(vector,(i,sign))
    probes = 0
    for depth in (0,1,2):
        for prefix in product(index,repeat=depth):
            probes += 1
            gap = tuple(1-sum(v[j] for v in prefix) for j in (0,1))
            if gap in index:
                route = [index[z] for z in prefix+(gap,)]
                # Substitute one prediction at a time. Free reduction
                # is an exact certificate for any target group.
                for symbol in (1,2):
                    settings = row(width,[(i,s*symbol) for i,s in route])
                    assert responses(words,settings)==((symbol,),(symbol,))
                return route,probes
    return None,probes


def run():
    _,design,scores = open_all()
    stats = Counter()
    for case,plan,result in zip(sources(761409),design["proposals"],scores["rows"],strict=True):
        _,width,words,_ = case
        assert words==plan["laws"]
        route,spent = compile_pair(width,words)
        ans = result["arms"][0]
        assert bool(route)==bool(ans)
        if route:
            assert 2*len(route)==ans["cost"]
        stats.update(cases=1,hits=int(bool(route)),lookups=spent,old=plan["options"][0]["tested"])
    print("panel choices",dict(stats))
    profiles = [(i,j) for i in range(1,10) for j in range(1,11-i)]
    counts = Counter()
    for a,b in combinations_with_replacement(profiles,2):
        route,spent = compile_pair(2,[[0]*x+[1]*y for x,y in (a,b)])
        counts[len(route or [])] += 1
    print("two-port distance including 0 for refusal",counts)


if __name__=="__main__":
    run()
