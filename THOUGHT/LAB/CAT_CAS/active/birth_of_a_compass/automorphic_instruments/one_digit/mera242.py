"""Wave 16 audit and binary MERA control. Saved positions and spatial packets only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh mera242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 multiscale representation of possible probe 7 conflicts
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical Picard candidates and a constructed finite tensor state
OFF-FRAME: classify possible warnings on saved data under a chosen instrument model
"""
from collections import Counter
from itertools import chain
from math import fsum, sqrt
from random import Random
from statistics import median
from flint import acb, arb, ctx

from bound235 import load, pins
from compass_window import windows, scan, from_rows
from conflict_tensor242 import measure
from forecast241 import C, H, T, L, lifts, cycles
from peel227 import need, encoded, save, mode
from read235 import box

ERR = 6*10**9
FIRST = 43
SITES = ((115,343),(197,421),(51,237),(267,379))


def estimate(row,idx):
    # The normalized odd (2,1) mode has coefficient 1. The signed observed
    # vector is x/2 times this template plus higher modes and rounding.
    r = arb(row["seed"])
    h,p = r/14,arb.pi()
    radial = (acb(2*p*arb(5).sqrt()*h).bessel_k(acb(0,r)).real
              *(p*r/2).exp()*h/(r**(arb(2)/3)))
    def entry(a,b):
        x,y = p*a/500,p*b/500
        return float(radial*4*((2*x).sin()*y.sin()-x.sin()*(2*y).sin()))
    b = [entry(*site) for site in SITES]
    q = [v/100000 for v in row["values"]["amp"][idx]]
    power = fsum(v*v for v in b)
    fit = 2*fsum(u*v for u,v in zip(q,b,strict=True))/power
    # Conditional on the archived empirical .16% norm bound. Include the
    # four-vector rounding radius of 1e-5 and the final 1e-9 quantization.
    eps = .0016
    cap = 2*(eps*sqrt(fsum(u*u for u in q))+(1+eps)*1e-5)/sqrt(power)+.5e-9
    return round(fit*10**9)*1000,cap


def intervals(positive,radius):
    return [(s*x*C-radius,s*x*C+radius) for x in positive for s in (1,-1)]


def keep(bounds):
    return {t for t in windows(bounds) if t[-1]>=2*FIRST}


def fold(triples):
    # Use a separate global sign. This is legal here only if re-expansion
    # exactly reproduces the input, including both orientations.
    levels = {tuple(i//2 for i in t) for t in triples}
    need(all(len(set(t))==3 for t in levels),"Repeated level")
    need({tuple(2*i+s for i in t) for t in levels for s in (0,1)}==triples,"Sign mismatch")
    return levels


def new_levels(triples):
    return {i//2 for t in triples for i in t if i>=2*FIRST}


def summary(rows):
    return dict(peak=[min(d["peak"] for d in rows),median(d["peak"] for d in rows),
                      max(d["peak"] for d in rows)],
                entries=median(d["entries"] for d in rows),
                gates=median(d["gates"] for d in rows),
                swaps=median(d["swaps"] for d in rows))


def sweep(family,orders):
    plain,mera = [],[]
    for order in orders:
        plain.append(measure(family,order,False))
        mera.append(measure(family,order,True))
    delta = Counter((b["peak"]>a["peak"])-(b["peak"]<a["peak"]) for a,b in zip(plain,mera))
    return dict(tree=summary(plain),mera=summary(mera),
                lower_same_higher=[delta[i] for i in (-1,0,1)],
                peaks=[[a["peak"],b["peak"]] for a,b in zip(plain,mera)])


def circuits(x,triples):
    family = fold(triples)
    r = list(range(len(x)))
    by_x = sorted(r,key=x.__getitem__)
    report = {}
    for tag,order in (("r",r),("x",by_x)):
        report[tag] = sweep(family,[order[i:]+order[:i] for i in r])
        for label,on in (("plain",False),("gated",True)):
            stats = measure(family,order,on,local=True)
            need({i for i in stats["active"] if i>=FIRST}==new_levels(triples),"Changed skip set")
            report[tag][label] = stats
        print(tag,report[tag]["tree"],report[tag]["mera"],report[tag]["lower_same_higher"],flush=True)
    rng = Random(242)
    report["shuffle"] = sweep(family,[rng.sample(r,len(r)) for _ in r])
    print("shuffle",report["shuffle"]["tree"],report["shuffle"]["mera"],flush=True)
    return report


def forecasts():
    obs = load("sample242.json")
    idx = obs["heights"].index(14)
    seeds = [v["seed"] for v in obs["rows"]]
    need(len(seeds)==76 and list(map(float,seeds))==sorted(set(map(float,seeds))),"Order")
    with ctx.workprec(192):
        x,caps = zip(*(estimate(row,idx) for row in obs["rows"]))
    need(max(caps)<ERR/T and min(x)>0 and max(x)<4*T,"Extrapolated proxy")
    narrow = keep(intervals(x,L+ERR*C))
    guard = keep(intervals(x,L+(ERR+H)*C))
    need(narrow<=guard,"Nesting")
    return seeds,x,max(caps),narrow,guard


def verify_witness(example):
    # Independent rational vertex check for every alternative matching.
    from forecast241 import P,E,AX,AY,Y
    from common236 import overlap
    from witness236 import vertices
    x,y,z,ax,ay = zip(*example["reports"])
    for p in example["perms"]:
        for i,j in enumerate(P[p]):
            rect = (overlap(box(x[i],H),box(ax[j],AX)),overlap(box(y[j],Y),box(ay[j],AY)))
            strip = ((C,T*(z[j]-E),T*(z[j]+E)),)
            need(vertices(rect,strip),"Missing polygon witness")


def audit(seeds,x,narrow,guard):
    from band_audit242 import REFERENCES
    from replay_window import blocks
    from adversary241 import impossible,construct,check

    refs = [row for name in REFERENCES for row in load(name+".json")["rows"]]
    need(seeds==[row["seed"] for row in refs],"Reference order")
    boxes = lifts(refs)
    error = max(abs(v-q) for v,row in zip(x,refs,strict=True) for q in row["gaps"][0])
    need(error<=ERR,"Wave allowance missed a reference")
    mid = [sum(row["gaps"][0])//2 for row in refs]
    need(keep(intervals(mid,L+ERR*C))==narrow,"Different from midpoint baseline")
    measured = {}
    for stress in (False,True):
        visited = set()
        def trace(stage,t):
            if t[-1]>=2*FIRST and stage=="window":
                visited.add(t)
        report = scan(152,from_rows(list(chain.from_iterable(blocks()))),stress=stress,trace=trace)
        warnings = {a["triple"] for a in report["warnings"] if a["triple"][-1]>=2*FIRST}
        truth,ties = set(),set()
        frozen = load("screen242.json")["results"]
        for panel,start in (("new",86),("mixed",0)):
            score = frozen[panel+("_stress" if stress else "")]
            for key,row in score["details"].items():
                t = tuple(i+start for i in row["triple"])
                truth.add(t)
                if int(key) in score["actual"]:
                    ties.add(t)
        need(ties<=warnings==truth and warnings<=visited<=narrow,"Missed archived case")
        measured["stress" if stress else "nominal"] = [len(visited),len(warnings),len(ties)]

    # Try to break the proposed shortcut BEFORE the gas is read. The allowed
    # independent scalar errors include changes to old reports as well.
    d = H*C+L
    outer = keep([(C*a-d,C*b+d) for (a,b),_ in boxes])
    need(outer<=guard,"Missing clean candidate")
    proofs,open_cases = [],[]
    for t in sorted(outer-narrow):
        rows = [boxes[i] for i in t]
        maybe = False
        for u,m,_ in cycles(rows):
            if impossible(rows,m):
                continue
            maybe = True
            witness = None if u else construct(rows,m)
            if witness:
                answer = check(rows,m,witness)
                verify_witness(answer)
                proofs.append(dict(triple=t,**answer))
                break
        else:
            if maybe:
                open_cases.append(t)
    lost = new_levels([p["triple"] for p in proofs])-new_levels(narrow)
    print("Frozen",measured,"Outside narrow",len(proofs),"missing levels",sorted(lost))
    return dict(error_ticks=error,observed=measured,outer=len(outer),counterexamples=proofs,
                omitted_levels=sorted(lost),unclassified_outside_narrow=open_cases)


def run(write):
    ctx.threads = 1
    seeds,x,cap,narrow,guard = forecasts()
    reports = circuits(x,guard)
    checks = audit(seeds,x,narrow,guard)
    from band_audit242 import REFERENCES
    from replay_window import SRC
    files = (*SRC,"mera242.py","conflict_tensor242.py","sample242.py","sample242.json",
             "forecast241.py","forecast240.py","band_audit242.py","adversary241.py",
             "witness236.py",*(n+".json" for n in REFERENCES))
    out = dict(inputs=pins(*files),seeds=seeds,unit=T,x_ticks=x,empirical_cap=format(cap,".8f"),
               narrow=sorted(narrow),guard=sorted(guard),narrow_levels=sorted(new_levels(narrow)),
               guard_levels=sorted(new_levels(guard)),reports=reports,audit=checks)
    save("mera242.json",encoded(out),write)


if __name__=="__main__":
    run(mode())
