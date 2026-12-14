"""Probe-7 Compass. Read x first, then buy the remaining observations on demand.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh compass_window.py gas242.json
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on measured Picard data
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
import argparse
from functools import lru_cache
from heapq import heappush,heappop
from itertools import combinations,permutations,product
import json
from math import comb
from pathlib import Path

from bound235 import load
from feedback241 import follow
from peel227 import need
from predict238 import ticks
from read235 import UNIT,SHELL,box,first,extend
from read236 import axes
from read239 import study

# Layout A[8], x[2], y[6], pilot[2]. Costs in scalar log readings.
COST = {"x":2,"packet":8,"paired":8}
ORDERS = tuple(permutations(range(3)))


def windows(intervals,split=0):
    """Stream exactly the triples of intersecting closed integer intervals.

    A positive split selects triples using both sides of that row boundary.
    Heap expiry and swap removal also work for clipped or unequal widths.
    """
    n = len(intervals)
    need(type(split) is int and (split==0 or 0<split<n),"Bad panel boundary")
    groups = [[],[]]
    positions = [0]*n
    heap = []
    for k in sorted(range(n),key=lambda i:intervals[i][0]):
        lo,hi = intervals[k]
        need(type(lo) is int and type(hi) is int and lo<=hi,"Invalid interval")
        while heap and heap[0][0]<lo:  # Equality still permits a collision.
            _,expired = heappop(heap)
            active = groups[expired<split]
            slot = positions[expired]
            active[slot] = active[-1]
            positions[active[slot]] = slot
            active.pop()
        side = k<split
        same = groups[side]
        other = groups[not side]
        # For a mixed panel the first two must include an opposite color.
        for i,j in combinations(other if split else same,2):
            yield tuple(sorted((i,j,k)))
        if split and same and other:
            for i,j in product(same,other):
                yield tuple(sorted((i,j,k)))
        positions[k] = len(same)
        same.append(k)
        heappush(heap,(hi,k))


def degree(graph):
    """Two same-parity perfect matchings iff each row and column has degree >= 2."""
    return all(sum(row)>=2 for row in graph) and all(sum(col)>=2 for col in zip(*graph))


def compatible(xs,ys,z,c,e):
    """Relax away Alice. Do not assume any y-to-pilot correspondence."""
    strips = [((t-e)*UNIT,(t+e)*UNIT) for t in z]
    bands = [[(c*l+UNIT*a,c*h+UNIT*b) for a,b in ys] for l,h in xs]
    for u in ORDERS:
        graph = [[left<=strips[u[j]][1] and strips[u[j]][0]<=right
                  for j,(left,right) in enumerate(row)] for row in bands]
        if degree(graph):
            return True
    return False


def signed_score(vectors,t):
    """Four signed, calibrated samples per wave. Scheduling only."""
    return sorted(sum((x-y)**2 for x,y in zip(vectors[i],vectors[j],strict=True))
                  for i,j in combinations(t,2))[1]


def from_rows(rows):
    """Replay adapter. The live reader can supply a callback instead."""
    def read(i,kind):
        row = rows[i]
        need(len(row)==18,"Expected A[8], x[2], y[6], pilot7[2]")
        if kind=="x":
            return row[8:10]
        if kind=="packet":
            return row[10:18]
        if kind=="paired":
            return row[:8]
        raise ValueError("Unknown request")
    return read


def scan(n,read,*,split=0,stress=False,samples=None,on_alarm=None,trace=None):
    """Find possible parity ties, never infer a link from absence of a warning.

    read(index,kind) returns integer log readings in 1e-14 units. The
    acquisition service can address rows. The decoder receives only
    anonymous lists and a paired observer. No reference or true ranks.
    """
    need(type(n) is int and n>=3 and type(split) is int and 0<=split<n,"Panel size")
    readers = load("bound235.json")["readers"]
    options = load("bound236.json")["options"]
    c,e = (options[7][k] for k in ("c","cap"))
    y_cap = min(d["cap"] for d in readers[1]["y"])
    radius = UNIT*(y_cap+e)
    need(c>0 and y_cap>=0 and e>=0,"Expected positive pilot slope and valid bounds")
    calls = dict.fromkeys(COST,0)

    def ask(i,kind):
        values = list(read(i,kind))
        need(len(values)==COST[kind] and all(type(a) is int for a in values),"Invalid reading")
        calls[kind] += 1
        return values

    @lru_cache(None)
    def packet(i):
        raw = ask(i,"packet")
        y = SHELL
        for k in (1,2,3):
            y = extend([0,0]+raw[:6],readers[1],stress,k,y)
        need(0<=y[1]-y[0]<=2*y_cap,"Uncalibrated y")
        return y,ticks([raw[6:]],options[7],stress)[0]

    @lru_cache(None)
    def paired(i):
        xs,ys = axes([ask(i,"paired")],readers[0],stress)
        return xs[0],ys[0]

    xs = [box(*first(ask(i,"x"),readers[1],stress)) for i in range(n)]
    need(all(a<=b for a,b in xs) and len(set(map(sum,xs)))==n,"Invalid or tied x rank")
    bounds = [(c*a-radius,c*b+radius) for a,b in xs]
    candidates = windows(bounds,split)
    if samples is not None:
        need(len(samples)==n and all(len(v)==4 and all(type(x) is int for x in v)
                                    for v in samples),"Invalid spatial vectors")
        candidates = sorted(candidates,key=lambda t:signed_score(samples,t))

    warnings = []
    close = full = 0
    for t in candidates:
        close += 1
        if trace is not None:
            trace("window",t)
        x = sorted((xs[i] for i in t),key=sum)
        y = sorted((packet(i)[0] for i in t),key=sum)
        z = sorted(packet(i)[1] for i in t)
        need(len(set(z))==len(set(map(sum,y)))==3,"Tied y or pilot rank")
        if not compatible(x,y,z,c,e):
            continue
        full += 1
        if trace is not None:
            trace("full",t)
        a = sorted(paired(i) for i in t)
        _,_,record = study((a,x,y),[(7,tuple(z))],options)
        need(record["links"],"No consistent world")
        requests = [p for p in follow(record["links"]) if p["size"]>1]
        if requests:
            row = dict(triple=t,requests=requests)
            warnings.append(row)
            if on_alarm is not None:
                on_alarm(row)
    total = comb(n,3) if not split else comb(n,3)-comb(split,3)-comb(n-split,3)
    return dict(triples=total,window=close,full=full,alarms=len(warnings),read_rows=calls,
                scalars=sum(COST[k]*v for k,v in calls.items()),available=18*n,warnings=warnings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input",type=Path,help="Probe-7 JSON with menu [7] and 18 integers per lift")
    parser.add_argument("--split",type=int,default=0,help="Require rows on both sides of this index")
    parser.add_argument("--stress",action="store_true",help="Use the lab's deterministic 9.49 ppm shift")
    args = parser.parse_args()
    data = json.loads(args.input.read_text())
    need(data["menu"]==[7],"Wrong probe")
    rows = data["lifts"]
    print(json.dumps(scan(len(rows),from_rows(rows),split=args.split,stress=args.stress,
                          samples=data.get("signed_samples")),indent=2))


if __name__=="__main__":
    main()
