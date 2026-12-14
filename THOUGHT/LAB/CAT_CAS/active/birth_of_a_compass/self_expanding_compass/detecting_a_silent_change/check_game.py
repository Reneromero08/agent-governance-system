"""Enumerate every two-step deterministic policy in the hidden-source game using direct lookup hits.

FRAME: readout
OFF-FRAME: independent scalar enumeration of decision trees and ordered draws
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, seek a change invisible to incumbent searches and measure the value of an informative order
BRANCH_STATUS: OPEN
OFF_MOONSHOT: a two-draw finite identity model of partial search
"""
from collections import Counter
from fractions import Fraction
from itertools import product
import json
import sys

from silent import ROOT,ARMS,KIND,check,digest,open_record,order

PIN = "80da341ddf401e5e1bdf9a81cd03945de063afe6ecd03f587e19b9363a9fb064"


def hits(shape,choice,targets):
    p,q = choice
    m = shape["m"]
    left = {sum(1<<x for x in z) for z in order(m,2,p,shape["stored"])}
    right = [sum(1<<x for x in z) for z in order(m,3,q,shape["probes"],0x7f4a7c15)]
    check(len(left)==shape["stored"] and len(set(right))==shape["probes"],"Duplicate key")
    return [any((t^v) in left for v in right) for t in targets]


def frontier(lines):
    # Exact upper envelope as persistence runs from independent to stable.
    # Lines dominated at both endpoints cannot become strictly better.
    outcomes = sorted(lines,reverse=True)
    top = []
    for stay,flip in outcomes:
        if not any(b>=stay and b+c>=stay+flip for b,c in top):
            top.append((stay,flip))
    cuts = {Fraction(1,2),Fraction(1)}
    for a,b in top:
        for c,d in top:
            if a-b!=c-d:
                w = Fraction(d-b,(a-b)-(c-d))
                if Fraction(1,2)<w<1:
                    cuts.add(w)
    cuts = sorted(cuts)
    spans = []
    for lo,hi in zip(cuts,cuts[1:]):
        p = (lo+hi)/2
        s,f = max(top,key=lambda v:v[0]*p+v[1]*(1-p))
        if spans and spans[-1][2:4]==[s,f]:
            spans[-1][1] = str(hi)
        else:
            spans.append([str(lo),str(hi),s,f,sorted(lines[s,f])])
    return spans


def verify():
    raw = (ROOT/"sources.holo").read_bytes()
    data = open_record(raw,PIN,KIND)
    check(digest((ROOT/"silent.py").read_bytes())==data["program"],"Program changed")
    counts = Counter()
    for case in data["study"]:
        counts.update(case["counts"])
    entry, = [z for z in data["study"] if z["first"]]
    shape = entry["shape"]
    w = entry["first"]
    S = w["sources"]
    check(len(S)==2 and all(len(s)==len(set(s))==8 and
          all(t.bit_count()==5 and 0<t<1<<12 for t in s) for s in S),"Placement mismatch")
    # Build the 128 possible ordered histories as bits, directly from
    # fragment lookup. The controller never observes their indices.
    reached = [[hits(shape,arm,s) for s in S] for arm in ARMS]
    check([[sum(t) for t in arm] for arm in reached]==w["response"],"Broken predictions")
    for k in shape["legacy"]:
        check(reached[k][0]==reached[k][1]==[True]*2+[False]*6 and S[0][:2]==S[1][:2],
              "Incumbent signal")
    scenarios = list(product(range(2),range(8),range(8)))
    as_bits = lambda f:sum(int(f(a,i,j))<<n for n,(a,i,j) in enumerate(scenarios))
    opening = [as_bits(lambda a,i,j:row[a][i]) for row in reached]
    steady = [as_bits(lambda a,i,j:row[a][j]) for row in reached]
    swapped = [as_bits(lambda a,i,j:row[1-a][j]) for row in reached]
    immediate = max(x.bit_count() for x in opening)
    best_by_first = []
    lines = {}
    total = 0
    hist = Counter()
    for k,x in enumerate(opening):
        first = x.bit_count()
        best = 0
        for hit,miss in product(range(len(ARMS)),repeat=2):
            total += 1
            keep = first+((x&steady[hit])|(~x&steady[miss])).bit_count()
            flip = first+((x&swapped[hit])|(~x&swapped[miss])).bit_count()
            best = max(best,keep)
            hist[keep] += 1
            lines.setdefault((keep,flip),set()).add(k)
        best_by_first.append(best)
    optimum = max(best_by_first)
    greedy = max(b for k,b in enumerate(best_by_first) if opening[k].bit_count()==immediate)
    full = 2*8*sum(max(sum(x[a]) for x in reached) for a in (0,1))
    independent = max(Fraction(s+f,2) for s,f in lines)
    check(total==65**3 and len(scenarios)==128 and optimum==w["optimal"][0] and
          greedy==w["greedy"][0] and independent==w["static"]==2*immediate and
          [r[0] for r in w["options"]]==best_by_first,"Enumeration mismatch")
    check(0<greedy<optimum and {k for k,b in enumerate(best_by_first) if b==optimum}=={29},
          "No strict information benefit")
    return dict(source=PIN,trials=dict(counts),histogram={str(k):n for k,n in hist.items()},
                policies=total,paths=len(scenarios),best=optimum,greedy=greedy,
                static=2*immediate,redraw=int(independent),known_source=full,
                first_values=best_by_first,regions=frontier(lines))


if __name__=="__main__":
    data = verify()
    raw = (json.dumps(data,sort_keys=True,indent=2)+"\n").encode()
    path = ROOT/"trees.json"
    check(sys.argv[1:] in (["record"],["check"]),"Bad action")
    if sys.argv[1]=="record" and not path.exists():
        with path.open("xb") as out:
            out.write(raw)
    check(path.read_bytes()==raw,"Changed enumeration")
    print({k:v for k,v in data.items() if k not in ("histogram","first_values")})
    print(digest(raw))
