"""Retrospective test of deferring gas access on saved Picard positions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh band_audit242.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 safe acquisition and collision detection for a limited observer
BRANCH_STATUS: OPEN
OFF_MOONSHOT: calibration of the Compass on the saved candidates from 239 to 242
OFF-FRAME: screen possible parity conflicts on probe 7 under declared scalar bounds
"""
from math import comb, sqrt
from itertools import chain
from functools import lru_cache

from bound235 import load, pins
from compass_window import COST, from_rows, scan, windows
from forecast241 import C, H, T, L, B, lifts
from peel227 import encoded, mode, need, save
from read235 import first, box
from replay_window import SRC as REPLAY, blocks
from scan239 import Odd, Scan, fit

# Locator settings from the four archived studies. No grid, optimizer or new seed.
BATCHES = (("scan239", "levels", 16, 34, 1.29, .028),
           ("levels240", "test", 20, 40, 1.32, .026),
           ("levels241", "test", 21, 42, 1.32, .026),
           ("levels242", "test", 22, 44, 1.32, .026))
REFERENCES = ("low_cosine239", "high_cosine239", "companion240", "companion241", "companion242")
SRC = (*REPLAY, "band_audit242.py", "forecast241.py", "forecast240.py", "picard230.py",
       "window242.json", *(f+".json" for f in REFERENCES),
       *(name+ext for name,*_ in BATCHES for ext in (".py", ".json")))
WARM = 32
WIDTH = T//100  # Empirical +/- .01 allowance, checked separately. No theorem of fit accuracy.
UNIT_BINS = tuple(range(37,52))
ORIGINAL = (37,42,45,51)
READER = load("bound235.json")["readers"][1]


def locator():
    """Use the two coefficients already present in each least-squares fit."""
    seeds, estimates = [], []
    for name,key,m,q,angle,step in BATCHES:
        kernel = Scan(m=m,q=q,angle=angle,h=step)
        w = Odd(m,None,None)
        indices = list(zip(w.u,w.v))
        j,k = indices.index((10,5)),indices.index((4,3))
        for row in load(name+".json")[key]:
            seed = row["seed"]
            v = fit(kernel.matrix(float(seed)))
            # g(3,4) = -g(4,3). Use the positive branch and include both lifts.
            value = 4-4*v[j]+v[k]**2
            need(0<value<=16, "Invalid contrast")
            x = round(sqrt(value)*10**6)*10**6
            seeds.append(seed)
            estimates.extend([x,-x])
        del kernel
    need(len(seeds)==len(set(seeds))==76 and sorted(seeds,key=float)==seeds,"Seed order")
    return seeds,estimates


def envelope(interval):
    # Clean contrast in [a,b], center displaced by at most H, then H+B/C
    # more to reach the common intersection. Closed integer endpoints.
    a,b = interval
    need(-4*T<=a<=b<=4*T, "Invalid clean interval")
    d = H*C+L
    return C*a-d,C*b+d


def measured(pair,stress):
    a,b = box(*first(pair,READER,stress))
    need(a<=b,"Inconsistent x report")
    return C*a-B,C*b+B


def intersects(t,bounds):
    return max(bounds[i][0] for i in t)<=min(bounds[i][1] for i in t)


def acquire(r,priors,read_x,edges,stress):
    """Stream arrivals. A deferred row stays in the index until measured."""
    seen = set()
    bounds = []
    log,retained = [],set()
    def buy(i):
        need(i not in seen and i<len(bounds),"Premature or repeated read")
        a,b = measured(read_x(i),stress)
        lo,hi = bounds[i]
        need(lo<=a<=b<=hi,"Observed x outside prior")
        bounds[i] = a,b
        seen.add(i)
    for i in range(WARM):
        bounds.append(envelope((-4*T,4*T)))
        buy(i)
    start = WARM
    for lo,hi in zip(edges,edges[1:]):
        end = start
        while end<len(r) and r[end]<hi:
            need(lo<=r[end],"Bad arrival")
            bounds.append(envelope(priors[end]))
            end += 1
        prior = seen.copy()
        active = [t for t in windows(bounds) if t[-1]>=start]
        initial = len(active)
        while True:
            request = max((i for t in active for i in t if i not in seen),default=None)
            if request is None:
                break
            buy(request)  # newest possible row first
            active = [t for t in active if intersects(t,bounds)]
        retained.update(active)
        log.append(dict(start=lo,stop=hi,initial=initial,rows=sorted(seen-prior),
                        candidates=len(active)))
        start = end
    need(start==len(r)==len(priors),"Missing arrival")
    return sorted(seen),log,retained


def decode(ids,read,stress):
    checked = {"window":set(),"full":set()}
    def lift(t):
        return tuple(ids[i] for i in t)
    def trace(step,t):
        if ids[t[-1]]>=WARM:
            checked[step].add(lift(t))
    result = scan(len(ids),lambda i,kind:read(ids[i],kind),stress=stress,trace=trace)
    alarms = {lift(v["triple"]):v["requests"] for v in result["warnings"] if ids[v["triple"][-1]]>=WARM}
    return checked,alarms


def trial(r,priors,raw,edges,stress):
    requested = {name:set() for name in COST}
    @lru_cache(None)
    def read(i,kind):
        requested[kind].add(i)
        return raw(i,kind)
    ids,log,retained = acquire(r,priors,lambda i:read(i,"x"),edges,stress)
    checked,alarms = decode(ids,read,stress)
    need(requested["x"]==set(ids) and retained==checked["window"],"Access or replay drift")
    paid = {kind:sorted(i for i in rows if i>=WARM) for kind,rows in requested.items()}
    untouched = [lo for lo,hi in zip(edges,edges[1:])
                 if not any(lo<=r[i]<hi for i in paid["x"])]
    deferred = [v["start"] for v in log if not v["rows"]]
    return dict(log=log,deferred=deferred,untouched=untouched,paid=paid,
                scalars=sum(COST[k]*len(rows) for k,rows in paid.items())),checked,alarms


def archive():
    # Every mixed panel starts at row 0. Reindex only the all-new triples.
    panels = load("window242.json")["panels"]
    warnings,actual = set(),set()
    for k,offset in enumerate((WARM,64,86),240):
        for part in ("new","mixed"):
            panel = panels[f"{k}_{part}"]
            tied = set(load(f"screen{k}.json")["results"][part]["actual"]) if k>240 else set()
            for rank,d in panel["actions"].items():
                t = tuple(i+(offset if part=="new" else 0) for i in d["triple"])
                warnings.add(t)
                if int(rank) in tied:
                    actual.add(t)
            need(len(tied)==sum(panel["actual_questions"].values()),"Archived actual tie count")
    need(len(warnings)==36 and len(actual)==16,"Unexpected archive")
    return warnings,actual


def run(write):
    seeds,x = locator()
    r = [float(seed) for seed in seeds for _ in (0,1)]
    fit_boxes = [box(v,WIDTH) for v in x]
    signs = [(0,4*T) if i%2==0 else (-4*T,0) for i in range(len(r))]
    raw = from_rows(list(chain.from_iterable(blocks())))
    runs = {}
    for stress in (False,True):
        for label,priors,edges in (("fit",fit_boxes,UNIT_BINS),("original",fit_boxes,ORIGINAL),
                                   ("sign_only",signs,UNIT_BINS)):
            runs[label+("_stress" if stress else "")] = trial(r,priors,raw,edges,stress)

    # Only grading below this line consults references and the archived answers.
    refs = [row for name in REFERENCES for row in load(name+".json")["rows"]]
    need(seeds==[v["seed"] for v in refs],"Reference order")
    clean = [b for b,y in lifts(refs)]
    error = max(max(abs(l-v),abs(h-v)) for (l,h),v in zip(clean,x,strict=True))
    need(error<=WIDTH,"Prior fails to enclose an independent x box")
    truth,actual = archive()
    scores = {}
    for stress in (False,True):
        tail = "_stress" if stress else ""
        baseline,warnings = decode(range(len(r)),raw,stress)
        need(set(warnings)==truth,"Warnings changed")
        for i,v in enumerate(clean):
            a,b = box(*first(raw(i,"x"),READER,stress))
            need(a<=v[0]<=v[1]<=b,"Uncalibrated x measurement")
        runs["cosine"+tail] = trial(r,clean,raw,UNIT_BINS,stress)
        for label in ("fit","original","sign_only","cosine"):
            result,checked,alarms = runs[label+tail]
            need(checked==baseline and warnings==alarms,"Dropped candidate or changed reply")
            scores[label+tail] = result
            print(label+tail,result["deferred"],result["untouched"],
                  {k:len(v) for k,v in result["paid"].items()},result["scalars"])
    widths = [r[t[-1]]-r[t[0]] for t in truth]
    bands = []
    for lo,hi in zip(ORIGINAL,ORIGINAL[1:]):
        arriving = [t for t in truth if lo<=r[t[-1]]<hi]
        bands.append(dict(start=lo,stop=hi,local=sum(r[t[0]]>=lo for t in arriving),
                          incoming=len(arriving),actual=sum(t in actual for t in arriving)))
    # An attractive but unsafe shortcut from clean geometry (241). No tolerance for sensor drift.
    predicted = set()
    for t in windows([(v*C-L,v*C+L) for v in x]):
        a,b,c = sorted(x[i] for i in t)
        if t[-1]>=WARM and max(b-a,c-b)*C<=L:
            predicted.add(t)
    print("max x error including reference width",error/T,"spans",min(widths),max(widths))
    print("ideal",len(predicted),len(truth-predicted),len(predicted-truth),bands)
    data = dict(inputs=pins(*SRC),seeds=seeds,x_ticks=x[::2],unit=T,allowance=WIDTH,
                max_endpoint_error=error,triples=comb(len(r),3)-comb(WARM,3),
                original=bands,nominal=sorted(truth),actual=sorted(actual),
                min_span=min(widths),max_span=max(widths),ideal_misses=sorted(truth-predicted),
                ideal_extras=sorted(predicted-truth),cases=scores)
    save("band_audit242.json",encoded(data),write)


if __name__=="__main__":
    run(mode())
