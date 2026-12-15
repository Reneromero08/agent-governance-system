"""Choose placement from interventions on an invented history. No real results or future observations.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous paid chronologies, reassembled words, erasures and synthetic interventions
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run54.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how to schedule measurements before committing to a law
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
from random import Random
from collections import Counter
from family54 import Buyer,check

BEGIN = 4096
TAIL = BEGIN-33
SPAN = 128


def timing(cases,ms,signs,visits,scale,work):
    """A conservative prefix erasure exercise. Forfeit before the cut, value repeated opportunities."""
    full = 1<<32
    missing = [full]
    for _ in range(BEGIN//min(d for d,p,m in cases)):
        missing.append(missing[-1]*(visits-signs)//visits)
    scores = []
    for start in range(0,BEGIN//2+1,SPAN):
        value = 0
        for d,p,m in cases:
            work["cut"] += 4
            if start<scale*m*d:
                continue
            # Grant a provisional d after one block. Price inability to obtain a
            # relevant sign under independent erasures for each possible repetition.
            for k in ms:
                if k*d>639:
                    continue
                gap = k*d
                for t in range(BEGIN,BEGIN+SPAN):
                    copies = (t-start-d)//gap-(t-TAIL)//gap
                    check(0<=copies<len(missing))
                    value += full-missing[copies]
                    work["timing"] += 8
        scores.append([value,start])
    return max(scores)[1],scores


def exercise(d,p,ms,truth,shown,delay,pressure,work):
    """Train sharing after a granted base nomination. Deployment must find its own base."""
    family = Buyer(d,p,tuple(k for k in ms if k*d<=639),work)
    cost = 0
    first = delay+d
    middle = (first+TAIL)//2
    for t in range(first,TAIL):
        if cost>=607:
            break
        if family.query(t,pressure if t<middle else 1):
            cost += 1
            if shown[t]:
                check(family.add(t,truth[t]))
        work["advance"] += 1
    for t in range(TAIL,BEGIN-1):
        if shown[t]:
            check(family.add(t,truth[t]))
    answer = family.forecast()
    check(answer is None or answer==truth[BEGIN:])
    return int(bool(answer)),cost+33


def choose(certs,ms,signs,visits,work):
    cases = [(d,p,m) for _,d,p,m,k,_ in certs if m in ms and k==1]
    check(cases)
    grid = {name:timing(cases,ms,signs,visits,scale,work)
            for name,scale in (("clean",0),("ordinary",1),("extended",2))}
    delay = grid["ordinary"][0]
    rng = Random(541238)
    rows = Counter()
    for d,p,m in cases:
        base = [rng.choice((-1,1)) for _ in range(d)]
        defect = rng.choice([None,rng.randrange(d*m)])
        xs = [a*p**(t//d%2)*(-1 if t%(m*d)==defect else 1)
              for t,a in ((t,base[t%d]) for t in range(BEGIN+SPAN))]
        seen = [rng.randrange(visits)<signs for _ in range(BEGIN)]
        work["simulate"] += 13*len(xs)
        for k in range(1,len(ms)+1):
            won,paid = exercise(d,p,ms,xs,seen,delay,k,work)
            rows[k,1] += won
            rows[k,2] += paid
    summary = [[rows[k,1],rows[k,2],k] for k in range(1,len(ms)+1)]
    return grid,[min(summary,key=lambda r:(-r[0],r[1],r[2]))[-1],summary,len(cases)]
