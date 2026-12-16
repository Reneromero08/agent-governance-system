"""Deploy a continuous-gain decoder against raw substitutions at every location.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify276.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 infer a blind transformation and design its calibration
BRANCH_STATUS: OPEN
OFF_MOONSHOT: 76 archived numerical levels, no new spectral band
OFF-FRAME: unknown stable gains, controlled routing on two existing heights
"""
from itertools import combinations
from functools import lru_cache
from flint import arb
from grade276 import (T,S,E,ETA,read,load,box,add,check_wiring,ctx,need,mode,save,encoded)


def twice(logs):
    if not logs or None in logs:
        return None
    x,y,a,b = logs
    return x-y-a+b


def compatible(out,profile):
    # Fix one unknown real gain per proposed history. A fixed row with
    # no possible response uses the same fault as a faulty calibration.
    missed = 0
    intervals = []
    for y,(lo,hi,shift) in zip(out,profile,strict=True):
        if y is None:
            missed += 1
        elif shift:
            intervals.append((y-2*hi,y-2*lo))
        elif not 2*lo<=y<=2*hi:
            missed += 1
        if missed>1:
            return False
    if not intervals:
        return True
    i = max(range(len(intervals)),key=lambda k:intervals[k][0])
    j = min(range(len(intervals)),key=lambda k:intervals[k][1])
    if intervals[i][0]<=intervals[j][1]:
        return True
    # If the two extreme intervals conflict, deleting any other one
    # cannot help. Either endpoint may belong to the bad measurement.
    if not missed:
        for pos in (i,j):
            rest = intervals[:pos]+intervals[pos+1:]
            if max(a for a,b in rest)<=min(b for a,b in rest):
                return True
    return False


def decode(out,profiles):
    return tuple(k for k,ref in enumerate(profiles) if compatible(out,ref))


def measure(kind,u,v,g,t):
    if kind=="mix":
        x,y = u+v,u-v
    elif kind=="control":
        x,y = u,u
    else:
        x,y = u,v
    if not x or not y:
        return None
    def mag(w):
        z = (arb(abs(w))/S).log()*T
        k = int(z.lower().floor().unique_fmpz())
        need(z-k<2,"quantization")
        return k
    a,b = mag(x),mag(y)
    if kind in ("cross","control"):
        a += g
    bias = (13*t-77)*T
    s,r = (22-4*t)*T,(63*t+42)*T
    e = (-1)**t*(E//2-2)
    return [a+bias+s+e,b+s-e,b+bias+r-e,a+r+e]


def run():
    ctx.prec,ctx.threads = 192,1
    data,design = read("taps"),load("design")
    bank,ctrl = check_wiring(data,design)
    raw = data["single"]
    refs = [[(*box(s,p,False)[:2],p[0]=="cross") for p in bank]+
            [(-E,E,True)]*len(ctrl) for s in raw]
    settings = bank+[["control",i,None] for i in ctrl]
    counts = dict(clean=0,input=0,log=0,erasure=0,large=0,wrong=0)
    coverage = [[0]*(5 if j is None else 6) for _,i,j in settings]
    gains = (0,-71*T,215*T,10**100,-10**100)
    @lru_cache(maxsize=100)
    def verdict(obs):
        return decode(obs,refs)
    cases = [(a,None) for a in range(76)]+list(combinations(range(76),2))
    for k,(a,b) in enumerate(cases):
        wave = raw[a] if b is None else add(raw[a],raw[b])
        g = gains[k%len(gains)]
        rival = (a+1)%76 if b is None else a
        inputs,records = [],[]
        for t,(kind,i,j) in enumerate(settings):
            u = wave[i]+(-1)**(k+t)*(ETA-2)
            v = None if j is None else wave[j]+(-1)**t*(ETA-2)
            inputs.append((u,v))
            records.append(measure(kind,u,v,g,t))
        base = tuple(map(twice,records))
        need(None not in base,"clean log")
        def check(test,name):
            labels = verdict(test)
            ok = a in labels if b is None else not labels
            counts[name] += 1
            if not ok:
                counts["wrong"] += 1
                raise ValueError((name,a,b,labels))
        check(base,"clean")
        for t,(kind,i,j) in enumerate(settings):
            u,v = inputs[t]
            def poison(logs,name):
                check(base[:t]+(twice(logs),)+base[t+1:],name)
            poison(measure(kind,v if kind=="mix" else 0,v,g,t),"input")
            coverage[t][0] += 1
            if j is not None:
                poison(measure(kind,u,-u if kind=="mix" else 0,g,t),"input")
                coverage[t][1] += 1
            lo,hi,shift = refs[rival][t]
            target = lo+hi+2*shift*(g+207*T//1000)
            for f,sign in enumerate((1,-1,-1,1)):
                logs = records[t].copy()
                logs[f] += (target-base[t])*sign
                need(twice(logs)==target,"replacement")
                poison(logs,"log")
                coverage[t][f+1+(j is not None)] += 1
            if k in (0,76):
                for z,name in ((None,"erasure"),(10**200,"large")):
                    poison([z]+records[t][1:],name)
    need(all(set(row)=={len(cases)} for row in coverage),"missing fault")
    print(counts)
    return dict(counts=counts,by_position=coverage,log_gain_ticks=gains,
                note="Correlated failures across settings are outside this code.")


if __name__=="__main__":
    create = mode()
    save("attack276.json",encoded(run()),create)
