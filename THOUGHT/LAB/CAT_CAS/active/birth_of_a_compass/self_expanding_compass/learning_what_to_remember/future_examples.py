"""Exercise small receivers. The trainer receives anonymous records and one bit per play.

FRAME: bridge
CONSTRUCTION INPUTS: tiny virtual event alphabets, development-only seeds, legal receiver actions
VERIFICATION INPUTS: larger disjoint histories and independent public transfers after sealing
CARRIER: catalytic_tape
REPRO: python -B run_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when to preserve an observation for a later decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded public calibration histories with a one-way memory channel
"""
from itertools import product,combinations_with_replacement
from random import Random
from evidence import check,ident
from meter import meter


def literal(events):
    # Receiver gets only (a,c) before purchase, and (tag,x) afterwards.
    # Try complete response programs on each offered context. On a
    # single event this is intentionally more work than a table lookup.
    offers = {}
    for a,active,x,y,tag,c,_ in events:
        offers.setdefault((a,c),[]).append((active,(tag,x),y))
    tests = 0
    for rows in offers.values():
        wires = list(dict.fromkeys(z for _,z,_ in rows))
        tests += 1
        if all(not on for on,_,_ in rows):
            continue
        for word in product((0,1),repeat=len(wires)):
            tests += 1
            if all(on and word[wires.index(z)]==y for on,z,y in rows):
                break
        else:
            return False,tests
    return True,tests


def development(level):
    # Retain every previous subproblem as features vary. No benchmark
    # or control tables are available in the supervisor.
    widths = (2,2,2,2,1+int(level>=1),1+int(level>=2),2)
    examples = list(product(*(range(n) for n in widths)))
    Random(720614+level).shuffle(examples)
    pairs = list(combinations_with_replacement(examples,2))
    calls = 0
    def score(i,j):
        nonlocal calls
        check(j==0,'Unknown sensor')
        valid,n = literal(pairs[i])
        calls += n
        return int(not valid)
    ask,close = meter(len(pairs),44010+level,len(pairs),score)
    observations = [(a,b,ask(i,0)) for i,(a,b) in enumerate(pairs)]
    return observations,dict(schema=widths,trials=calls,meter=close(),data=ident(observations))


def validate_stream(level):
    rng = Random(902611+level)
    for i in range(512):
        cells = [(a,c) for a in range(4) for c in range(3 if level>=2 else 1)]
        def bank():
            out = []
            for a,c in rng.sample(cells,rng.randint(1,min(4,len(cells)))):
                allow = rng.randrange(2)
                keys = [(r,t) for r in range(4) for t in range(3 if level else 1)]
                for r,t in rng.sample(keys,rng.randint(1,3)):
                    out.append((a,allow,r,rng.randrange(2),t,c,rng.randrange(5)))
            return out
        left,right = bank(),bank()
        yield left,right,literal(left+right)[0]
