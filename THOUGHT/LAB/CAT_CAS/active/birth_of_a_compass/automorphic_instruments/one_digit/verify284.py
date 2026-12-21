"""Bind anonymous coefficient boxes before comparing the protected monitor.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify284.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover coefficient addresses using Hecke identities
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: anonymous signed monitor channels on the fixed archive
"""
from collections import Counter, defaultdict
from itertools import combinations, permutations
from pathlib import Path
from random import Random
import json

from design282 import Q, check, pin, save
from verify280 import panel, S
from verify283 import TICK, ERROR, contrasts, bench_packet, read_slot, conflict

FROZEN = "f55360e1eb387eebd35fc2e1c36d8e672d862ae15a833d5a6ab193ca2b7fc2da"
ID = tuple(range(7))


def square(a,b):
    return (0 if a<=0<=b else min(a*a,b*b)), max(a*a,b*b)


def overlaps(u,v):
    return u[0]<=v[1] and v[0]<=u[1]


def clip(interval, mult, target):
    # Keep each sign of h for which h * mult can hit target.
    a,b = mult
    c,d = target
    for sign in (-1,1):
        l,r = sorted(z*sign for z in interval)
        l = max(l,0)
        m,n = sorted((sign*a,sign*b))
        # m*abs(h) <= d and -n*abs(h) <= -c
        for k,value in ((m,d),(-n,-c)):
            if k>0:
                r = min(r,value/k)
            elif k<0:
                l = max(l,value/k)
            elif value<0:
                r = -1
        if l<=r:
            yield tuple(sorted((sign*l,sign*r)))


def feasible(row,p,s,edges):
    # Fast rejection in ticks followed by simultaneous rational feasibility.
    lo,hi = square(*row[p[0]])
    y,z = row[p[1]]
    if not overlaps((lo-s*s,hi-s*s),(s*y,s*z)):
        return False
    if not edges:
        return True
    for i,j,k in edges:
        corners = [a*b for a in row[p[i]] for b in row[p[j]]]
        if not overlaps((min(corners),max(corners)),tuple(s*t for t in row[p[k]])):
            return False
    parts = [tuple(Q(t,s) for t in row[a]) for a in p]
    allowed = {}
    for i,j,k in edges:
        allowed[i] = list(clip(parts[i],parts[j],parts[k]))
    return any(overlaps(square(*u),(1+a,1+b))
               for u in allowed[0] for a,b in allowed[1])


def decode(row,s,edges):
    return {p for p in permutations(range(len(row))) if feasible(row,p,s,edges)}


def envelope(bank,edges,pad):
    answers = []
    bare = []
    for record in bank:
        row = [(x-pad,y+pad) for x,y in record]
        answers.append(decode(row,S,edges))
        bare.append(decode(row[:5],S,[]))
    def report(sets,n):
        truth = tuple(range(n))
        support = defaultdict(list)
        for i,opts in enumerate(sets):
            for p in opts-{truth}:
                support[p].append(i)
        return dict(missing=[i for i,r in enumerate(sets) if truth not in r],
                    histogram=dict(Counter(map(len,sets))),
                    first12=dict(Counter(map(len,sets[:12]))),
                    unique_pairs=sum(a&b=={truth} for a,b in combinations(sets,2)),
                    max_wrong=max(map(len,support.values()),default=0),
                    wrong=[(p,v) for p,v in sorted(support.items())])
    return dict(bare=report(bare,5),full=report(answers,7))


def mix_test(bank):
    # Equal mixtures, including all uncertainty of the two original boxes.
    rejected = []
    for i,j in combinations(range(len(bank)),2):
        row = [(a+c,b+d) for (a,b),(c,d) in zip(bank[i],bank[j],strict=True)]
        if not feasible(row,ID,2*S,[]):
            rejected.append((i,j))
    return dict(rejected=len(rejected),example=rejected[:1])


def calibrate(bank,edges,program,seq,port,shuffle):
    # Only anonymous signed monitor records enter decode. No main readings.
    votes = Counter()
    sets = []
    scale = 2*program[0]*TICK
    half = 3*program[0]*ERROR
    for i,r in enumerate(bank[:12]):
        bounds = []
        for slot in shuffle:
            y = bench_packet(100*sum(r[slot]),0,seq,port,slot,i)[1]
            a,b = read_slot(y,program)
            bounds.append((a+b-half,a+b+half))
        if i==0:
            bounds = bounds[1:]+bounds[:1]
        opts = decode(bounds,scale,edges)
        sets.append(sorted(opts))
        votes.update(opts)
    winners = [p for p in votes if votes[p]>=11]
    result = dict(survivors=sets,best=max(votes.values(),default=0),winners=winners)
    if len(winners)!=1:
        return result,None
    guess = winners[0]
    result["correct"] = tuple(shuffle[k] for k in guess)==ID
    return result,guess if result["correct"] else None


def deploy(bank,order,guess,programs,seq,port):
    # After calibration select only the five active wires. Main remains labelled.
    lookup = [order[k] for k in guess[:5]]
    hist = Counter()
    counts = Counter()
    failures = []
    for trial,(i,j) in enumerate(permutations(range(76),2)):
        main,clean,fault = [],{},{}
        for k in range(5):
            src = 100*sum(bank[i][k])
            delta = sum(bank[j][k])-sum(bank[i][k])
            a,b,c = bench_packet(src,delta,seq,port,k,trial)
            main.append(read_slot(a,programs[0]))
            wire = order.index(k)
            clean[wire] = read_slot(b,programs[1])
            fault[wire] = read_slot(c,programs[1])
        def flags(mon,route):
            return sum(conflict(x,mon[w]) for x,w in zip(main,route,strict=True))
        route = guess[:5]
        counts["cycle_false_alarm"] += flags(clean,route[1:]+route[:1])>1
        hit = next((w for x,w in zip(main,route,strict=True) if conflict(x,fault[w])),route[0])
        old = clean.copy(),fault.copy()
        clean[hit],fault[hit] = fault[hit],clean[hit]
        try:
            good,bad = flags(clean,route),flags(fault,route)
            known = tuple(order.index(k) for k in range(5))
            check((good,bad)==(flags(clean,known),flags(fault,known)),"known route")
        finally:
            clean[hit],fault[hit] = fault[hit],clean[hit]
            check(old==(clean,fault),"restore")
        hist[bad] += 1
        counts["genuine"] += good<=1
        counts["injection"] += bad>1
        group = "first12" if max(i,j)<12 else "last64" if min(i,j)>=12 else "cross"
        counts[group] += good<=1<bad
        if not good<=1<bad:
            failures.append((i,j,good,bad))
    return dict(lookup=lookup,counts=dict(counts),after_loss=dict(hist),failures=failures)


def run():
    check(pin("frozen284.json")==FROZEN,"freeze")
    design = json.loads(Path("frozen284.json").read_bytes())
    check(all(pin(k)==v for k,v in design["inputs"].items()),"inputs")
    edges = design["products"]
    check([i for i,j,k in edges]==[0,1] and
          len({v for i,j,k in edges for v in (j,k)}|{0,1})==6,"independent leaves")
    states = panel()
    bank = []
    for i in range(76):
        row = [tuple(t*S for t in states[i][1][tuple(k)]) for k in design["addresses"]]
        check(all(t.denominator==1 for pair in row for t in pair),"ticks")
        bank.append([tuple(map(int,pair)) for pair in row])
    obj = dict(inputs={k:pin(k) for k in ("verify284.py","frozen284.json")})
    for name,pad in (("archive",0),("outer",3*S//10000)):
        obj[name] = envelope(bank,edges,pad)
        for k,d in obj[name].items():
            print(name,k,{key:v for key,v in d.items() if key!="wrong"},flush=True)
    obj["mixed"] = mix_test(bank)
    plan = json.loads(Path("access283.json").read_bytes())["design"]["answer"]
    programs = [contrasts(s,z) for s,z in zip(plan["tags"],plan["contrasts"],strict=True)]
    check(programs[0][0]==programs[1][0],"scale")
    seq,port = plan["sequence"],plan["monitor"]
    order = list(ID)
    Random(284).shuffle(order)
    obj["order"] = order
    obj["calibration"],guess = calibrate(bank,edges,programs[1],seq,port,order)
    print(obj["mixed"],order,obj["calibration"],flush=True)
    if guess is not None:
        obj["deployment"] = deploy(bank,order,guess,programs,seq,port)
        print(obj["deployment"]["counts"])
    return obj


if __name__=="__main__":
    save("score284.json",run())
