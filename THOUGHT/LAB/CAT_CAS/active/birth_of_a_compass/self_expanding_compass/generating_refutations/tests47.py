"""Compare the certificate to explicit worlds on a small exhaustive alphabet.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run47.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turn rival continuations into experiments before committing
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import combinations_with_replacement, product
from functools import lru_cache
from rivals47 import forecast,update,query,check
from scalar47 import certify,witness


@lru_cache(None)
def worlds(p,cells):
    return tuple((p,v) for v in product((-1,1),repeat=len(cells))
                 if all(not x or x==y for x,y in zip(cells,v,strict=True)))


def expand(all_laws):
    return {w for r in all_laws for w in worlds(r["p"],tuple(r["cycle"]))}


def value(w,t):
    p,v = w
    return v[t%len(v)]*(p if t%(2*len(v))>=len(v) else 1)


def check_all():
    small = [(p,xs) for d in range(1,4) for p in (-1,1)
             for xs in product((-1,0,1),repeat=d)]
    work = Counter()
    cases = probes = updates = 0
    check(forecast([],work) is None and certify([]) is None and witness([],0) is None)
    # OpenCode Go Flash proposed merging complementary laws. They are
    # rival worlds, so their blanks cannot be filled from one another.
    rivals = [dict(p=1,cycle=[1,0]),dict(p=1,cycle=[0,-1])]
    check(certify(rivals) is None and witness(rivals,0) and witness(rivals,1))
    neg = [dict(p=-1,cycle=[1,0])]
    check([value((r["p"],r["cycle"]),-3) for r in witness(neg,-3)]==[-1,1])
    for a,b in combinations_with_replacement(small,2):
        def fresh():
            return [dict(p=p,cycle=list(x),holes=x.count(0)) for p,x in (a,b)]
        laws = fresh()
        whole = expand(laws)
        futures = {tuple(value(w,t) for t in range(3680,3808)) for w in whole}
        answer = next(iter(futures)) if len(futures)==1 else None
        out = forecast(laws,work)
        decoded = tuple(value(out,j) for j in range(1,129)) if out else None
        check(answer==certify(laws)==decoded)
        cases += 1
        for t in range(-6,6):
            pair = witness(laws,t)
            fork = len({value(w,t) for w in whole})==2
            check(query(laws,t,work)[0]==fork==bool(pair))
            if pair:
                for v,r in zip((-1,1),pair,strict=True):
                    w = r["p"],tuple(r["cycle"])
                    check(w in whole and value(w,t)==v)
            check(laws==fresh())
            probes += 1
            for x in (-1,0,1):
                remaining = update(fresh(),t,x,work)
                check(expand(remaining)=={w for w in whole if not x or value(w,t)==x})
                check(all(r["holes"]==r["cycle"].count(0) for r in remaining))
                updates += 1
    print("families",cases,"splits",probes,"updates",updates)


if __name__=="__main__":
    check_all()
