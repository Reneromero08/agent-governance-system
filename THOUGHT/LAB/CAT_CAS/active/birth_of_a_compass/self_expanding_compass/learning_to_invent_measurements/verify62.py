"""Audit survivors by columns, then check complete phase classes and alternative probes.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous calibration games, inherited weight image, public site addresses, promised sparsity and paid readings
VERIFICATION INPUTS: unseen fields, full compatible families, withheld phase shifts, absolute receipts and cost controls
CARRIER: catalytic_tape
REPRO: python -B run62.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn to synthesize a family of measurements from its own unresolved differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite fields, bounded phase changes and explicitly priced collective measurements
"""
from collections import Counter
from itertools import combinations,product
from random import Random
import sys
from source62 import require,fetch,seal
from writer62 import load
from survey62 import emit,certify,collect
from decode62 import solve
from instrument62 import sensor,read
from run62 import READER,files


def classify(rows,n,k,stop=False):
    # Independent column check adapted from the delegation. An entire
    # intervention is the product of its sites' response columns.
    columns = [sum(((r>>i)&1)<<j for j,r in enumerate(rows)) for i in range(n)]
    counts = Counter()
    for d in range(k+1):
        for subset in combinations(columns,d):
            syn = 0
            for v in subset:
                syn ^= v
            counts[syn] += 1
            if stop and counts[syn]>1:
                return False
    if stop:
        return True
    return dict(worlds=sum(counts.values()),unique=sum(v==1 for v in counts.values()),
                classes=len(counts),worst=max(counts.values()))


def school_check(code):
    remaining = set(range(256))
    for k in (1,2,3):
        for m in (3,4,5):
            valid = {i for i in range(256) if classify(emit(i,m,k),(1<<m)-1,k,True)}
            remaining &= valid
    learned = fetch("school62")[0]["study"]
    require(code in remaining and sorted(remaining)==sorted(learned["survivors"]),"survivors")
    rejected = set()
    for m,k,c,a,b,count in learned["trace"]:
        def bad(p):
            return all((r&(a^b)).bit_count()%2==0 for r in emit(p,m,k))
        require(a!=b and max(a.bit_count(),b.bit_count())<=k and c not in rejected and bad(c),"lesson")
        group = {p for p in range(256) if p not in rejected and bad(p)}
        require(len(group)==count,"batch")
        rejected |= group
    require(remaining==set(range(256))-rejected,"incomplete induction")
    return sorted(remaining)


def exhaustive(code,m,k,b):
    n = (1<<m)-1
    plan = certify(code,m,k)
    tally = Counter()
    for d in range(k+1):
        for sites in combinations(range(1,n+1),d):
            for values in product(range(1,1<<b),repeat=d):
                world = dict(zip(sites,values,strict=True))
                ask,tape = sensor(n,b,world,620008+tally["cases"],False)
                result,work = read(plan,m,k,b,ask,m*k+1,1)
                require(result==world,"sensor mismatch")
                raw = [sum(world[j] for j in sites if mask>>(j-1)&1)%(1<<b) for mask in plan[0]]
                direct = solve(plan,m,k,b,(plan[0],raw,plan[1]),Counter())
                require(direct==result and work["paid"]==len(tape),"integer comparison")
                tally.update(cases=1,paid=len(tape))
    return tally


def costs(code):
    rng = Random(62501840)
    tables = {}
    for m,k in [(4,3),(5,3),(6,3),(7,3),(8,2)]:
        n = (1<<m)-1
        rows = emit(code,m,k)
        actual = classify(rows,n,k)
        control = classify(emit(1,m,k),n,k)
        matched = [classify([rng.getrandbits(n) for r in rows],n,k) for _ in range(16)]
        require(actual["unique"]==actual["worlds"],"collision")
        tables[str(m)] = dict(learned=actual,repeat=control,random=matched)
    return tables


def refusals(code):
    # Replay the development stream including finite exhaustion of
    # the three-dimensional probe space. Check each refusal independently.
    plan = certify(code,3,1)
    rng = Random(999)
    counts = Counter()
    for i in range(75):
        z = {t:rng.randrange(1,8) for t in rng.sample(range(1,8),rng.randrange(2))}
        asked = {}
        def ask(mask):
            require(mask not in asked,"reuse")
            y = sum(v for t,v in z.items() if mask>>(t-1)&1)%8
            asked[mask] = None if rng.random()<.25 else y
            return asked[mask]
        bundle,bill = collect(plan,ask,50,i)
        pred = solve(plan,3,1,3,bundle,Counter())
        if bundle is not None:
            require(pred==z,"wrong")
        else:
            active = [q for q,v in asked.items() if v is not None]
            span = {0}
            for row in active:
                span |= {q^row for q in span}
            space = {0}
            for row in plan[0]:
                space |= {q^row for q in space}
            require(set(asked)|span==space and len(span)<len(space),"unused separating probe")
            counts["rank_exhausted"] += 1
        counts.update(tests=1,paid=bill["paid"])
    return counts


def run(mode):
    code,_,reader = load()
    require(reader==READER,"reader")
    survivors = school_check(code)
    small = [exhaustive(code,*spec) for spec in [(3,3,2),(4,2,3)]]
    other = costs(code)
    exhausted = refusals(code)
    print("complete",survivors,small,exhausted,flush=True)
    seal("verify62",dict(files=files(),reader=reader,school=survivors,classes=small,
                         control=other,erasures=exhausted),mode)


if __name__=="__main__":
    run(sys.argv[1])
