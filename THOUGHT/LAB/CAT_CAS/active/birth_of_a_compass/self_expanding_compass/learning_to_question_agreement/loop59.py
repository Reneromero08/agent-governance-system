"""Unpinned four-phase clocks. The first question can make a reference.

FRAME: bridge
CONSTRUCTION INPUTS: simulated partial assignments, previous programs, current purchases
VERIFICATION INPUTS: sealed solver rows, independent question networks, future decisions
CARRIER: catalytic_tape
REPRO: python -B run59.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, invent a rule for synthesizing adaptive questions and transfer it
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded binary games, signed periods and finite balanced rows
"""
import sys
from collections import Counter
from itertools import product
from math import gcd,lcm
from source59 import HERE,PARENT,fetch,seal,require,pin
from network59 import compile_policy,static,construct
from grammar59 import expand
from phase59 import game
from run59 import READER


def calibrate(h,k,p,q,dates):
    # Fit the relative phases of ALL suffix constraints, before
    # deciding whether the first question could be useful. Each answer
    # color at t is a common normalized color plus the date phase.
    first,*rest = dates
    adj = [[] for _ in range(h+k)]
    edges = []
    for t in rest:
        a,b = t%h,h+t%k
        delta = p*(t//h)-q*(t//k)
        adj[a].append((b,delta))
        adj[b].append((a,-delta))
        edges.append((a,b))
    roots = {}
    offsets = {}
    for i in range(h+k):
        if i in roots:
            continue
        todo = [i]
        roots[i],offsets[i] = i,0
        while todo:
            a = todo.pop()
            for b,delta in adj[a]:
                x = (offsets[a]+delta)%4
                if b not in roots:
                    roots[b],offsets[b] = i,x
                    todo.append(b)
                require(offsets[b]==x,"nonflat suffix outside domain")
    a,b = first%h,h+first%k
    def phase(t):
        return (offsets[t%h]+p*(t//h))%4,(offsets[h+t%k]+q*(t//k))%4
    left,right = phase(first)
    gap = (right-left)%4 if roots[a]==roots[b] else 0
    require(all(x==y for x,y in map(phase,rest)),"bad transport")
    return gap,edges,(a,b),phase


def small(terms):
    counts = Counter()
    gains = []
    for h,k,p,q,start in product(range(1,5),range(1,5),range(4),range(4),(0,7)):
        dates = list(range(start,start+h+k-gcd(h,k)+1))
        gap,edges,ends,_ = calibrate(h,k,p,q,dates)
        cost = None
        if gap:
            cost = 1+compile_policy(h+k,edges,ends,len(edges),terms,True)[0]
            static_cost = 1+static(h+k,edges,ends)
            if cost<static_cost:
                gains.append([h,k,p,q,start,cost,static_cost])
        exact,states = game(h,k,p,q,dates,(-1,)*(h+k))
        require(exact==cost,"unanchored mismatch")
        counts.update(cases=1,accepted=int(bool(gap)),states=states,quarter=int(gap%2==1))
    return counts,len(gains),gains[:2]


def large(terms):
    # The old path has no given signs here. Close its ends with the
    # first available date, then vary only the wait before the path.
    h,k,ordered = construct(12,"balanced")
    p,q = 0,1
    period = lcm(h,k)
    first = h*pow(h,-1,k)
    records = []
    rounds = Counter()
    costs = {}
    for wait in range(1,5):
        path = [t+wait*period for t in ordered]
        dates = [first,*sorted(path)]
        require(first<dates[1] and len(set(dates))==4096,"dates")
        gap,edges,ends,phase = calibrate(h,k,p,q,dates)
        vertices = [ends[0]]
        for t in path:
            a,b = t%h,h+t%k
            require(vertices[-1] in (a,b),"disconnect")
            vertices.append(a+b-vertices[-1])
        require(vertices[-1]==ends[1] and len(set(vertices))==4096,"simple cycle")
        if wait==1:
            require(static(h+k,edges,ends)==4095,"fixed")
            d,work,cert = compile_policy(h+k,edges,ends,12,terms,True)
            require(d==12 and cert["asked"]==4095 and cert["leaves"]==[(12,4096)],"depth")
            old = edges,ends
            costs = dict(work)
        else:
            require((edges,ends)==old,"different graph")
        rounds[gap] += 1
        records.append([wait,gap,13 if gap else None,4096 if gap else None,dates[-1]])
        if gap==1:
            replay = trace(h,k,path,first,phase)
    require(set(rounds)==set(range(4)),"phase sweep")
    require(first+period not in [first,*[t+period for t in ordered]] and
            p*(period//h)%4!=q*(period//k)%4,"shortcut")
    return dict(widths=[h,k],period=period,first=first,calendar=records,full=costs,replay=replay)


def trace(h,k,path,first,phase):
    # Independent physical replay of the balanced policy. Enumerate
    # every binary branch under each possible first phase, and also
    # try both out-of-pair colors. Stop at the first actual conflict.
    checked = Counter()
    for start in range(4):
        x,y = phase(first)
        a,b = (start-x)%4,(start-y)%4
        require(a!=b,"calibration")
        for color in range(4):
            if color==a:
                continue
            for code in range(4096):
                lo,hi = 0,len(path)
                prev = first
                left = {first%h:start}
                right = {first%k:(start-first//k)%4}
                for i in range(12):
                    mid = (lo+hi)//2
                    t = path[mid]
                    require(t>prev,"time order")
                    prev = t
                    hit = code>>i&1
                    raw = ((a if hit else color)+phase(t)[0])%4
                    l,r = raw,(raw-t//k)%4
                    if left.setdefault(t%h,l)!=l or right.setdefault(t%k,r)!=r:
                        checked["forecasts"] += 1
                        checked["longest"] = max(checked["longest"],i+2)
                        if color==b:
                            require(i==11,"unexpected early conflict")
                            checked["binary"] += 1
                        break
                    if hit:
                        lo = mid+1
                    else:
                        hi = mid
                else:
                    raise ValueError("missed contradiction")
    return checked


def run(mode):
    from nineteenth59 import load
    k,*_,key = load()
    require(key==READER,"reader")
    terms = expand(k)
    mini = small(terms)
    print("unanchored",mini,flush=True)
    wide = large(terms)
    print("loop",wide,flush=True)
    seal("loop59",dict(reader=key,mini=mini,wide=wide,
         code=[pin(HERE/f) for f in ("loop59.py","phase59.py","network59.py","grammar59.py")]
              +[pin(PARENT/"depth58.py")]),mode)


if __name__=="__main__":
    run(sys.argv[1])
