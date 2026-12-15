"""Synthesize a backward reader using the signed laws of the forward clock.

FRAME: bridge
CONSTRUCTION INPUTS: inherited instruction and selected paid readings only
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run45.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generate reusable memory procedures from the predictions they make
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from collections import Counter
from itertools import product
from random import Random
import json
import sys

LIMIT = 56
HOLD = 128
# Depth doubles the number of traversals remembered. Last setting keeps all.
SPAN = (2,4,8,16,32,64,None)


def check(ok):
    if not ok:
        raise ValueError("invalid memory operation")


def packet(xs):
    """Position zero is the oldest sign. Pack once, including unknown cells."""
    check(len(xs) and all(type(x) is int and x in (-1,0,1) for x in xs))
    a = int(''.join('1' if x>0 else '0' for x in reversed(xs)),2)
    b = int(''.join('1' if x<0 else '0' for x in reversed(xs)),2)
    return len(xs), a, b


def read(bits, d, p, depth, cut, meter):
    """Pull each block into the coordinates of the next d forecasts."""
    n, pos, neg = bits
    limit = SPAN[depth] or (n+d-1)//d
    mask = (1<<d)-1
    a = b = matches = 0
    start = n
    for step in range(1, limit+1):
        if start == 0:
            break
        t = n - step*d
        # Partial oldest block is right aligned, never filled with future data.
        x = (pos >> t if t>=0 else pos << -t) & mask
        y = (neg >> t if t>=0 else neg << -t) & mask
        meter["blocks"] += 1
        if p < 0 and step%2:
            x,y = y,x
        if (a&y) | (b&x):
            meter["conflicts"] += 1
            if not cut:
                return None
            break
        matches += ((a&x) | (b&y)).bit_count()
        a |= x
        b |= y
        start = max(0,t)
    return start, a, b, matches


def search(bits, program):
    depth, signed, cut, ranking = program
    meter = Counter()
    best = None
    for d in range(1,LIMIT+1):
        for p in ((1,-1) if signed else (1,)):
            meter["candidates"] += 1
            r = read(bits,d,p,depth,cut,meter)
            if r is None:
                continue
            start,a,b,hits = r
            used = (a|b).bit_count()
            if not hits:
                continue
            key = ((hits,-d), (hits-d+used,hits), (int(used==d),hits))[ranking]
            # Stable ties prefer the first inherited law in width order.
            if best is None or key>best[0]:
                best = (key,d,p,start,a,b,hits)
    if not best:
        return None, meter
    _,d,p,start,a,b,hits = best
    cycle = [((a>>i)&1)-((b>>i)&1) for i in range(d)]
    meter["decode"] += d
    return dict(start=start, hits=hits, cycle=cycle, p=p), meter


def project(r, j):
    q,k = divmod(j,len(r["cycle"]))
    return r["cycle"][k]*(r["p"] if q%2 else 1)


def cost(meter):
    # A block operation reads two packed slices of at most 56 bits. Report
    # it separately as well as at a premium over an ordinary scalar visit.
    return meter["candidates"]*3+meter["blocks"]*12+meter["decode"]


def decode(raw):
    check(len(raw)==6 and all(type(x) is int and 0<=x<=255 for x in raw))
    a,b,c,d,h,l = raw
    check(a<len(SPAN) and b<2 and c<2 and d<3 and h+l>0)
    return (a,b,c,d), h*256+l


def fit(streams):
    """Counterexamples create successor programs, never invoking the hidden grader."""
    check(len(streams)==51 and all(len(s)==639 for s in streams))
    rng = Random(450051)
    pairs = [(packet(s[:-HOLD]),s[-HOLD:]) for s in streams]
    history = []
    tested = {}
    work = Counter()
    def evaluate(program):
        right = wrong = blank = absent = clashes = bill = 0
        for bits,quiz in pairs:
            r,meter = search(bits,program)
            work.update(meter)
            clashes += meter["conflicts"]
            bill += cost(meter)
            absent += int(r is None)
            for j,x in enumerate(quiz):
                if x:
                    val = x*project(r,j) if r else 0
                    blank += val==0
                    right += val>0
                    wrong += val<0
                    bill += 1
        work["trial_work"] += bill
        return dict(program=program, right=right, wrong=wrong, gaps=blank,
                    absent=absent, clashes=clashes, bill=bill, utility=right-4*wrong)
    def rank(v):
        return (-v["utility"],v["wrong"],v["bill"],v["program"])
    frontier = {(0,0,0,0)}
    while frontier:
        for p in sorted(frontier):
            tested[p] = evaluate(p)
        lead = min(tested.values(), key=rank)
        history.append(dict(tested=len(tested),best=lead))
        proposed = set()
        # Generate one edit at a time, keeping several rival lineages.
        for r in sorted((tested[p] for p in frontier), key=rank)[:5]:
            a,b,c,d = r["program"]
            if r["gaps"] and a+1<len(SPAN):
                proposed.add((a+1,b,c,d))
            if r["wrong"] or r["absent"] or r["gaps"]:
                proposed.add((a,1-b,c,d))
                proposed.add((a,b,c,(d+1)%3))
            if r["clashes"]:
                proposed.add((a,b,1-c,d))
        frontier = proposed-tested.keys()
    program = lead["program"]
    null = []
    for s in streams:
        r,meter = search(packet(rng.sample(s,len(s))),program)
        work["null_work"] += cost(meter)+len(s)
        null.append(r["hits"] if r else 0)
    floor = max(null)+1
    payload = [*program,*divmod(floor,256)]
    check(decode(payload)==(program,floor))
    return dict(code=payload, lineage=history, trials=sorted(tested.values(),key=rank),
                shuffled=null, work=work)


if __name__=="__main__":
    print(json.dumps(fit(json.load(sys.stdin)),sort_keys=True))
