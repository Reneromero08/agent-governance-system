"""Grade all contiguous responses on 18 possible prefix lengths with simultaneous lower and upper witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh span212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import sqrt
from types import SimpleNamespace

from band212 import check, committed, finish, options, pins, require
from enclose212 import SOURCES, assess, records, tighten
from gas_boxes208 import compare,enclose
from gas_gap208 import CUTS,PRIMES,bounds
from lengths212 import LEVELS, SRC as MODEL, analysis,run as predict,segments
from menu210 import CUTOFF,SITES
from witness210 import PAD,attempts,serialize

SRC = ("span212.py","lengths.json","enclosures.json","decisions.json",*MODEL,*SOURCES)
MODES = ("padded","raw")


def extra(case,n):
    _,refs,cells,center,old,more = case
    box = cells[:n]
    base,*den = enclose(PRIMES[:n],box)
    targets = [list(zip(*r,strict=True)) for r in zip(*refs,strict=True)]
    rectangles = [tuple(bounds(pair,PAD) for pair in t) for t in targets]
    raw = [compare(base,d,t) for d,t in zip(den,rectangles,strict=True)]
    low = [Q(v["distance2"][0],v["denominator2"][1])/CUTOFF for v in raw]
    forecast = (old if n<=25 else more)[:n]
    trial = attempts(cells,center,forecast,refs,low)
    cells = []
    for j in SITES:
        a = assess(low[j],trial,j,True)
        tighten(a,j,box,rectangles[j],trial)
        b = assess(Q(a["lower"]),trial,j,False)
        tighten(b,j,box,tuple(bounds(x,Q(1,10**24)) for x in targets[j]),trial)
        require(Q(a["lower"])<=Q(b["lower"]) and Q(a["upper"])<=Q(b["upper"]),"Rectangle ordering")
        cells.append(dict(rectangle=str(low[j]),padded=a,raw=b))
    return dict(cells=cells,attempts={k:serialize(v) for k,v in trial.items()})


def bank():
    for item,(meta,case) in zip(check("enclosures.json")["rows"],records(),strict=True):
        require(all(meta[k]==item[k] for k in meta) and meta["available"],"No common forecast")
        series = {}
        for n in LEVELS:
            if n in CUTS:
                k = CUTS.index(n)
                series[str(n)] = dict(cells=[row[k] for row in item["cells"]],attempts=item["attempts"][k])
            else:
                series[str(n)] = extra(case,n)
        yield dict(**meta,series=series)


def tables(rows,mode,side):
    return [[[Q(r["series"][str(n)]["cells"][j][mode][side]) for n in LEVELS]
             for j in SITES] for r in rows]


def grade(data,answers,cuts,excluded):
    blocks = segments(LEVELS,cuts)
    results = []
    for mat,info in zip(data,answers,strict=True):
        sites = {(a,b):j for a,b,j in info["sites"]}
        order = [sites[x] for x in blocks]
        v,n,j = min((mat[h][k],n,h) for (a,b),h in zip(blocks,order,strict=True)
                    for k,n in enumerate(LEVELS) if a<=n<=b)
        results.append(dict(bound=str(v),worst=n,site=j,actions=order))
    fail = [i for i,z in enumerate(results) if Q(z["bound"])<1 or i in excluded]
    return dict(cuts=list(cuts),passed=len(data)-len(fail),failed=fail,
                minimum=sqrt(min(Q(z["bound"]) for z in results)),rows=results)


def summarize(rows,mode,forecast):
    lo,hi = (tables(rows,mode,k) for k in ("lower","upper"))
    require(all(0<=x<=y for a,b in zip(lo,hi,strict=True) for v,w in zip(a,b,strict=True)
                for x,y in zip(v,w,strict=True)),"Reversed bound")
    lower,upper = (analysis(data,LEVELS) for data in (lo,hi))
    excluded = [r["packet"] for r in rows if not r["reference_ok"]]
    choices = dict(no=[],fixed101=[25],fixed107=[27],best=forecast["best"]["cuts"],
                   exact=list(LEVELS[:-1]),greedy=forecast["restricted"]["cuts"])
    trials = {k:grade(lo,forecast["answers"],c,excluded) for k,c in choices.items()}
    missed = {k:grade(hi,forecast["answers"],c,excluded)["failed"] for k,c in choices.items()}
    cert = [r["cuts"][0] for r in lower["single"] if not r["failed"]]
    feasible = [r["cuts"][0] for r in upper["single"] if not r["failed"]]
    open_cells = [[i,j,n] for i,(a,b) in enumerate(zip(lo,hi,strict=True)) for j in SITES
                  for k,n in enumerate(LEVELS) if a[j][k]<1<=b[j][k]]
    require(set(cert)<=set(feasible),"Inverted feasibility")
    correct = sum(p["bad"]==a["bad"]==b["bad"] for p,a,b in
                  zip(forecast["answers"],lower["answers"],upper["answers"],strict=True))
    print(mode, "certified",cert,"possible",feasible,"open",open_cells,"failed references",excluded)
    print("From forecasts", {k:v["passed"] for k,v in trials.items()}, "exact blocker calls",correct)
    print("Obstructions",[(i,t["bad"]) for i,t in enumerate(upper["answers"]) if t["bad"]])
    return dict(lower=lower,upper=upper,ordered=trials,definite_misses=missed,certified=cert,
                possible=feasible,open=open_cells,excluded=excluded,correct=correct)


def run(write):
    committed("lengths","reflection")
    src = pins(*SRC)
    predict(SimpleNamespace(workers=1,write=False))
    forecast = check("lengths.json")["report"]
    rows = list(bank())
    require(len(rows)==len(forecast["answers"]) and all(r["packet"]==i for i,r in enumerate(rows)),"Admissions")
    reports = {mode:summarize(rows,mode,forecast) for mode in MODES}
    # Four shared columns come unchanged from enclosures.json. Avoid a second copy.
    for row in rows:
        row["series"] = {k:v for k,v in row["series"].items() if int(k) not in CUTS}
    finish("span.json",src,write,rows=rows,reports=reports,shared=CUTS,levels=LEVELS,
           scope="Four columns from the original interval experiment and 14 added. All frozen actions scored. "
           "One reading is chosen for a whole message. Feasibility limits are conditional on the specified boxes.")


def restore():
    d = check("span.json")
    require(tuple(d["levels"])==LEVELS and tuple(d["shared"])==CUTS,"Lost length")
    for r,v in zip(d["rows"],check("enclosures.json")["rows"],strict=True):
        require((r["packet"],r["index"])==(v["packet"],v["index"]),"Lost packet")
        for k,n in enumerate(CUTS):
            require(str(n) not in r["series"],"Duplicate interval data")
            r["series"][str(n)] = dict(cells=[x[k] for x in v["cells"]],attempts=v["attempts"][k])
        require(sorted(map(int,r["series"]))==list(LEVELS),"Missing prefix")
    return d


if __name__ == "__main__":
    run(options(__doc__).write)
