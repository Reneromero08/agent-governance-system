"""Learn a closure from anonymous signed observations using a sparse description length.

FRAME: bridge
CONSTRUCTION INPUTS: paid signed histories, earlier frozen programs and counterfactual erasure
VERIFICATION INPUTS: grader chronology, withheld solver rows, latent orientations and nulls
CARRIER: catalytic_tape
REPRO: python -B run56.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discover how contradictions combine and use them to challenge a confident forecast
BRANCH_STATUS: OPEN
OFF_MOONSHOT: signed recurrence grammar on finite balanced rows
"""
import sys
import json
from pathlib import Path
from collections import Counter
from random import Random
from math import comb
here = Path(__file__).resolve().parent
sys.path[:0] = [str(here),str(here.parent/"generating_challengers")]
from induct53 import costs,packed
from cost56 import replay


def bits(n,k,work):
    # A fixed-length rank among sorted subsets of size k; an Elias gamma
    # code for k+1 is charged separately. All alphabets are supplied.
    work["comb"] += 2+k*(1+n//64)
    return (comb(n,k)-1).bit_length()+2*(k+1).bit_length()-1


def basis(events,observed,work):
    # Any explanation, however many edits it permits, is exact at width
    # m*d and phase p**m. Find those first, then derive their divisors.
    up,down = observed
    mask = (1<<640)-2
    same = opposite = 0
    for t,x in events:
        a,b = (up,down) if x>0 else (down,up)
        same |= mask & (a>>t)
        opposite |= mask & (b>>t)
        work["pairs"] += 40+2*(1+(events[-1][0]-t)//64)
        if same==opposite==mask:
            break
    free = mask & ~(same & opposite)
    work["pairs"] += 30
    choices = set()
    while free:
        b = free & -free
        free -= b
        w = b.bit_length()-1
        work["extract"] += 51
        if all(c for s,c in costs(observed,w,work)[1]):
            continue
        if w<57:
            return []
        for m in range(1,w//57+1):
            if w%m==0:
                choices.add(w//m)
            work["divisors"] += 3
    work["sort"] += len(choices)*len(choices).bit_length()
    return sorted(choices)


def learn(events,level,work):
    observed = packed(events)
    work["pack"] += len(events)
    best = (len(events)-level+1,)
    proposal = None
    # A base-only description is always available when consistent.
    # Each mixed residue requires at least one distinct edited cell.
    for d in basis(events,observed,work):
        occupied,options = costs(observed,d,work)
        if occupied+1>best[0]:
            continue
        for p,bad in options:
            if not bad:
                key = (occupied+1,0,d,1,-p)
                if key<best:
                    best,proposal = key,(d,p,1,0,occupied,occupied)
                continue
            if d*2>639 or occupied+4+bits(2*d,bad,work)>best[0]:
                continue
            for m in range(2,639//d+1):
                w = m*d
                if w>639 or occupied+4+bits(w,bad,work)>best[0]:
                    break
                if dict(costs(observed,w,work)[1])[p**m]:
                    continue
                law = replay(events,d,p,m,work)
                if not law or not bad<=law.price<=w//2:
                    raise ValueError("fold")
                k = law.price
                key = (occupied+4+bits(w,k,work),k,d,m,-p)
                if key<best:
                    best,proposal = key,(d,p,m,k,occupied,law.occupied)
    if proposal:
        return [*proposal,len(events)-best[0]]


def decode(data):
    spec = tuple(divmod(x,16) for x in data)
    if (len(spec)!=len(dict(spec)) or tuple(sorted(spec))!=spec or
        not 2<=len(data)<=10 or any(m<2 or m>11 or k<1 for m,k in spec)):
        raise ValueError("bad edits")
    return spec


def fit(records,grammar):
    old,level = grammar
    rng = Random(561462)
    work = Counter()
    certs = []
    votes = [Counter(),Counter()]
    for i,events in enumerate(records):
        y = [x for t,x in events]
        rng.shuffle(y)
        work["shuffle"] += 3*len(events)
        for k,stream in enumerate((events,[(t,b) for (t,x),b in zip(events,y,strict=True)])):
            proposal = learn(stream,level,work)
            if proposal:
                d,p,m,n,*_ = proposal
                votes[k][m,n] += 1
                if k==0:
                    certs.append([i,*proposal])
    floor = max(1,max(votes[1].values(),default=0))
    supported = [(m,n) for (m,n),v in votes[0].items() if v>floor and n]
    caps = {m:1 for m in old}
    for m,n in supported:
        caps[m] = max(n,caps.get(m,0))
    spec = tuple(sorted(caps.items()))
    program = [16*m+n for m,n in spec]
    if decode(program)!=spec:
        raise ValueError("limit")
    subsets = []
    for stride in (16,8,4,2):
        samples = [Counter((m,n) for i,d,p,m,n,*_ in certs if i%stride==r and n) for r in range(stride)]
        subsets.append([stride,[sum(c[p]>floor for c in samples) for p in sorted(supported)]])
    return dict(program=program,subsets=subsets,votes=sorted(votes[0].items()),null=sorted(votes[1].items()),
                floor=floor,supported=sorted(supported),certificates=certs,work=dict(work))


if __name__=="__main__":
    print(json.dumps(fit(*json.load(sys.stdin))))
