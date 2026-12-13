"""Apply the bounded reflection test to six disjoint historical panels at fixed local spacings.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh gauge220.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose wave readings before seeing the comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from hashlib import sha256

import numpy as np

import band220
from band220 import finish, frozen, options, require
from box220 import solve
from choose188 import loan
from digitbase import check, pins
from normal220 import read
from prime_observer import Dirichlet, gamma_log
from score198 import align
from shift212 import P
from window import grid

BANDS = range(208,220,2)
STEP = (1e-4,1e-5,1e-6)
THRESHOLD = Q(1,200000)
BUDGETS = ((37,),(41,),(37,41),(37,43),(37,41,43))
KEYS = tuple("+".join(map(str,c)) for c in BUDGETS)
EXTRA = (37,41,43)
REG = "9284e4620ca26dc9b07837d3072f0a92d9b095deaef8a3fa1205811fd6a4c151"
SRC = (*band220.COMMON,"GAUGE220.md","gauge220.py","box220.py","normal220.py",
       "rank220.py","choose188.py","score198.py","shift212.py","../node_guard/window.py",
       "../prime_observer.py",*(f"t{b}_{k}.json" for b in BANDS for k in ("eleven","catalogue")))


def prepare(packet,width):
    line,kernel = grid(width,8)
    x,receipt = loan([z/10**6 for z in packet])
    base = Dirichlet(P[:11],x).evaluate(line)
    v = np.stack([base,*[Dirichlet((*P[:11],p),[*x,1.]).evaluate(line)-base for p in EXTRA]])
    v[:,[0,-1]] *= .5
    return (line,kernel,v),receipt


def score(spec,r):
    line,kernel,v = spec
    f = np.exp(gamma_log(line,r)-gamma_log(2.5,r).real)
    z = ((f*v)@kernel).real
    mx = (z+z[:,::-1])[:,4:].T.tolist()
    results = {}
    for primes,key in zip(BUDGETS,KEYS,strict=True):
        a = [[row[0],*(row[1+EXTRA.index(p)] for p in primes)] for row in mx]
        witness = solve(a,len(primes))
        err = read(a,witness,len(primes))
        results[key] = dict(**witness,absolute=str(err),one=str(Q(witness["single"])*max(abs(Q(t[0])) for t in a)))
    return dict(r=r,controls=mx,results=results)


def measure(band,i,packet,form):
    spec,receipt = prepare(packet,band+32)
    r = float(form["r"])
    probes = [r]+[r+d*s for d in STEP for s in (-1,1)]
    rows = [score(spec,t) for t in probes]
    close = abs(Q(form["second_r"])-Q(r))<min(abs(Q(t)-Q(form["second_r"])) for t in probes[1:])
    errors = {}
    for primes,key in zip(BUDGETS,KEYS,strict=True):
        weights = rows[0]["results"][key]["weights"]
        errors[key] = {str(p):str(max(abs(Q(u)-Q(form[k][p-1])) for k in ("first","second")))
                       for p,u in zip(primes,weights,strict=True)}
    return dict(band=band,packet=i,index=form["index"],receipt=receipt,probes=rows,errors=errors,close=close)


def inventory(rows):
    def stats(key):
        stats = {}
        for field in ("absolute","relative","one","single"):
            scores = [[Q(d["results"][key][field]) for d in r["probes"]] for r in rows]
            def at(j):
                pairs = [(a[0],a[j:j+2]) for a in scores]
                y = [min(v) for _,v in pairs]
                return dict(wins=sum(c<min(v) for c,v in pairs),ties=sum(c==min(v) for c,v in pairs),
                            neighbors_accepted=sum(w<THRESHOLD for _,v in pairs for w in v)
                            if field=="absolute" else None,
                            best_other=str(min(y)),common=max(c for c,_ in pairs)<min(y))
            stats[field] = dict(worst_center=str(max(v[0] for v in scores)),
                                centers_accepted=sum(v[0]<THRESHOLD for v in scores) if field=="absolute" else None,
                                spacings=[at(j) for j in (1,3,5)])
        e = [r["errors"][key] for r in rows]
        stats["accurate"] = {p:sum(Q(v[p])<=Q(3,100) for v in e) for p in e[0]}
        stats["all"] = sum(all(Q(v)<=Q(3,100) for v in t.values()) for t in e)
        return stats
    return dict(n=len(rows),close=sum(r["close"] for r in rows),arms={k:stats(k) for k in KEYS})


def run(write):
    require(sha256(frozen("GAUGE220.md")).hexdigest()==REG,"Registration drift")
    src = pins(*SRC)
    rows = []
    for b in BANDS if write else reversed(BANDS):
        def hist(k):
            name = f"t{b}_{k}.json"
            frozen(name)
            return check(name)
        packets = hist("eleven")["packets"]
        forms = align(hist("catalogue")["forms"],packets,11)
        cases = list(enumerate(zip(packets,forms,strict=True)))
        for i,(x,f) in cases if write else reversed(cases):
            rows.append(measure(b,i,x,f))
        print("Replayed",len(rows),flush=True)
    if not write:
        rows.reverse()
    require(len(rows)==203,"Historical inventory drift")
    total = inventory(rows)
    per_band = {str(b):inventory([r for r in rows if r["band"]==b]) for b in BANDS}
    print("Agreement",total["close"])
    for k,stats in total["arms"].items():
        print(k,[(f,[d["wins"] for d in stats[f]["spacings"]]) for f in ("absolute","relative","one")],
              stats["absolute"]["centers_accepted"],stats["absolute"]["spacings"][0]["neighbors_accepted"],
              stats["accurate"],flush=True)
    finish("gauge.json",src,write,rows=rows,summary=total,bands=per_band,step=STEP,cutoff=str(THRESHOLD),
           scope="Historical local test. The evaluator supplies the trial locations. "
                 "No global search or independent new admissions. Comparisons are nested within a packet.")


if __name__=="__main__":
    run(options(__doc__).write)
