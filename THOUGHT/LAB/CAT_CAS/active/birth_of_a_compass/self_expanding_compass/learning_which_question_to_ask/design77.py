"""Private planning on the inferred products. Neither old refusals nor test outcomes.

FRAME: bridge
CONSTRUCTION INPUTS: unsigned separation masks, arbitrary fault budget, small training records and a local update language
VERIFICATION INPUTS: sealed partitions, physical populations, trial outcomes, held-out decisions and independent upper bounds
CARRIER: catalytic_tape
REPRO: python -B return77.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize useful questions before seeing the record
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite calibrated catalogues, independent settings and a reversible weight register
"""
import sys
import json
from itertools import combinations
from pathlib import Path
from functools import lru_cache
from random import Random
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
sys.path.insert(1,str(HERE.parent/"discovering_the_reset"))
from ask77 import name,canonical,answer
from reader76 import games,matches,catalogue


@lru_cache(None)
def learned(edges,program):
    # One joint reading. Only the pairwise separation relation and
    # the sealed local program are available here.
    d = np.zeros((3,3),dtype=np.int16)
    for (i,j),v in zip(combinations(range(3),2),edges,strict=True):
        d[i,j] = d[j,i] = v
    q,_ = name(d,0,program)
    return q,sum(q[i]!=q[j] for i,j in combinations(range(3),2))


def design(width,laws,program,seed):
    truth,encode,first = games((2,3,5,7))
    full = sum(truth)
    order = [0,1,2]
    Random(seed).shuffle(order)
    options = [(None,first)]
    for effect,moves in catalogue(width,laws,3).items():
        options.append((moves,encode(effect)))
    best = None
    chosen = None
    total = 0
    def consider(ids,events):
        nonlocal best,chosen,total
        total += 1
        # Each bit set in an event names one allowed calibration game.
        seen = [sum(1<<k for k,s in enumerate(events) if s&truth[i]) for i in order]
        edges = tuple(int(not (x&y)) for x,y in combinations(seen,2))
        q,won = learned(edges,program)
        moves = [options[i][0] for i in ids]
        key = (-won,len(ids),sum(len(m or ()) for m in moves))
        if best is None or key<best:
            best = key
            targets = canonical(q[order.index(i)] for i in range(3))
            decoder = [answer(targets,[i for i,b in enumerate(truth) if b&s]) for s in events]
            chosen = dict(moves=moves,question=targets,decoder=decoder,won=won,
                          edits=key[-1],scramble=order)
    consider((),(full,))
    # A single anonymous reading can have only one equality pattern.
    for i,j in combinations(range(len(options)),2):
        u = matches(options[i][1],options[j][1],full)
        consider((i,j),(u,full^u))
    for i,j in combinations(range(1,len(options)),2):
        a,b = options[i][1],options[j][1]
        u,v,w = matches(first,a,full),matches(first,b,full),matches(a,b,full)
        consider((0,i,j),(u&v,u&~v,v&~u,w&~u,full&~(u|v|w)))
    chosen.update(tested=total,options=len(options)-1)
    return chosen


if __name__=="__main__":
    program,jobs = json.load(sys.stdin)
    plans = [design(width,laws,tuple(program),771411+i) for i,(width,laws) in enumerate(jobs)]
    print(json.dumps(dict(plans=plans,distinct=learned.cache_info().misses)))
