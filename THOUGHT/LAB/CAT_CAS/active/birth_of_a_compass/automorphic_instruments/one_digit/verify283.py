"""Blind readout from matched main and monitor paths, one lost address.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify283.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 identify access that separates synchronized injection from source
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: synthetic signed coefficient access with public phase commands and optional monitor paths
"""
from collections import Counter
from itertools import combinations,permutations
from math import lcm
from pathlib import Path
import json

from design282 import Q,pin,dot,save,check
from design283 import bench
from verify281 import RAW,S,E,read

FROZEN = "cbcb9adc67570d461a4058ac50d27b46ef2304717326f1b29ce776d890d4246c"
TICK = 200*S
ERROR = 200*E


def contrasts(signs,zs):
    n = len(signs)
    den = lcm(*(abs(dot(signs,z)) for z in zs))
    items = []
    for z in zs:
        check(sum(z)==dot(range(n),z)==0,"offset and drift")
        k = dot(signs,z)
        mask = sum(1<<i for i,x in enumerate(z) if x)
        parts = [(i,x*(den//k)) for i,x in enumerate(z) if x]
        width = ERROR*sum(abs(v) for i,v in parts)
        items.append((mask,parts,width))
    for i,j in combinations(range(n),2):
        check(any(not mask&((1<<i)|(1<<j)) and 2*w<=3*ERROR*den
                  for mask,_,w in items),"temporal separation")
    return den,items


def read_slot(y,program):
    # Intersect all valid scalar constraints for each proposed bad time.
    # The true value must occur in the union over these six possibilities.
    den,items = program
    strips = []
    for m,z,r in items:
        val = sum(k*y[t] for t,k in z)
        strips.append((m,val-r,val+r))
    left = []
    right = []
    for i in range(len(y)):
        good = [(a,b) for m,a,b in strips if not m>>i&1]
        lo = max(a for a,b in good)
        hi = min(b for a,b in good)
        if lo<=hi:
            left.append(lo)
            right.append(hi)
    if not left:
        return None
    lo,hi = min(left),max(right)
    check(hi-lo<=3*den*ERROR,"diameter")
    return lo,hi


def conflict(x,y):
    return x is None or y is None or x[0]>y[1] or y[0]>x[1]


def bench_packet(source,leak,seq,port,slot,trial):
    # Values in units of 1/(200*S). At the monitor the negative control
    # lets the injector write exactly the missing signed contribution.
    words = [[],[],[],[]]
    for t,c in enumerate(seq):
        genuine = bench(c,source+leak,0)
        injected = bench(c,source,leak)
        check(genuine[0]==injected[0],"matched passive output")
        for r,path in enumerate((0,port,port,port)):
            j = int(r!=0)
            drift = (7*slot-13*j+(slot%7-4+5*j)*t)*TICK
            noise = ERROR*(1 if (trial+slot+t+j)%3 else -1)
            value = (genuine[path] if r<2 else injected[path])
            if r==3:
                value += (-leak if c&1 else leak)
            if t==(trial+slot+3*j)%len(seq):
                sample = (41-slot+j)*TICK
            else:
                sample = value+drift+noise
            words[r].append(sample)
    check(words[1]==words[3],"joint contamination")
    return words[:3]


def replay(a,b,seq,port,programs,slots,trial):
    den = programs[0][0]
    main,clean,leaked = [],[],[]
    for slot in slots:
        source = 100*sum(a[slot])
        leak = sum(b[slot])-sum(a[slot])
        words = bench_packet(source,leak,seq,port,slot,trial)
        for y,rows,truth,j in zip(words,(main,clean,leaked),(source+leak,source+leak,source),(0,1,1),strict=True):
            z = read_slot(y,programs[j])
            check(z is not None and z[0]<=den*truth<=z[1],"exclusion")
            rows.append(z)
    def count(mon):
        return sum(map(conflict,main,mon))
    check(count(clean)==0,"false alarm before permanent fault")
    # Remove an actual witness, giving the genuine record one false flag.
    k = next((i for i in range(len(slots)) if conflict(main[i],leaked[i])),0)
    before = tuple(clean+leaked)
    clean[k],leaked[k] = leaked[k],clean[k]
    try:
        good,bad = count(clean),count(leaked)
    finally:
        clean[k],leaked[k] = leaked[k],clean[k]
        check(before==tuple(clean+leaked),"slot restoration")
    return good,bad,count(clean[1:]+clean[:1])


def run():
    check(pin("choice283.json")==FROZEN,"frozen address set")
    choice = json.loads(Path("choice283.json").read_bytes())
    config = json.loads(Path("access283.json").read_bytes())
    for d in (choice,config):
        check(all(pin(k)==v for k,v in d["inputs"].items()),"changed inputs")
    plan = config["design"]["answer"]
    slots = choice["subset"]
    check([list(RAW[j]) for j in slots]==choice["coordinates"],"binding")
    programs = [contrasts(s,z) for s,z in zip(plan["tags"],plan["contrasts"],strict=True)]
    check(programs[0][0]==programs[1][0],"common scale")
    bank = read()
    hist = Counter()
    tallies = Counter()
    lines = []
    for n,(i,j) in enumerate(permutations(range(76),2)):
        x,y,z = replay(bank[i],bank[j],plan["sequence"],plan["monitor"],programs,slots,n)
        hist[y] += 1
        tallies["genuine_correct"] += x<=1
        tallies["injection_correct"] += y>1
        tallies["both_first12"] += max(i,j)<12 and x<=1 and y>1
        tallies["misbinding_false_positive"] += z>1
        tallies["monitor_written_identical"] += 1
        lines.append([i,j,x,y,z])
    files = ["choice283.json","verify283.py","design283.py","design282.py"]
    return dict(inputs={f:pin(f) for f in files},counts=dict(tallies),after_loss=dict(hist),rows=lines)


if __name__=="__main__":
    obj = run()
    print(obj["counts"],obj["after_loss"])
    save("score283.json",obj)
