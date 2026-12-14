"""Sweep opposite-phase gas probes with an explicit budget for the omitted Euler factors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh sigma224.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 choose a representation before seeing any comparison values
BRANCH_STATUS: OPEN
OFF_MOONSHOT: single free coefficient in a product with an exact prefix
OFF-FRAME: conditional design calculations, no synthetic Maass observations
"""
from bisect import bisect_right
from fractions import Fraction as Q

from digitbase import HERE, finish, options, pins, require
from gas_preflight import ACC, DENSITY, LIMIT, PRIMES, T, bracket, decide, log_budget
from shift212 import PROBES

SIGMAS = tuple(range(12,46))
CUTS = (31,139,157,163,1000,10000,10**5,10**6,10**7,10**8,10**9,10**12)
CAP = 10**40
TARGET = 139


def eligible(p,c,s,b,t):
    return decide(p,c,s,b,tail=t,prefix_exact=True)[0]=="gas"


def reach(c,s,b,t):
    # At fixed c the budget is constant over p and both local scales
    # decrease with p. Check both neighbors of the last certified prime.
    n = bisect_right(PRIMES,c)
    if n==len(PRIMES):
        require(not eligible(PRIMES[-1],c,s,b,t),"Expand the prime grid")
    l,h = 0,n+1
    while h-l>1:
        m = (l+h)//2
        if eligible(PRIMES[m-1],c,s,b,t):
            l = m
        else:
            h = m
    require((l==0 or eligible(PRIMES[l-1],c,s,b,t)) and
            (l==n or not eligible(PRIMES[l],c,s,b,t)),"Adjacent prime check")
    return PRIMES[l-1] if l else 0


def first(s,b,t):
    p = TARGET
    if not eligible(p,CAP,s,b,t):
        return None
    # The rounded upper budget is nonincreasing even at LIMIT.
    l,h = p-1,CAP
    while h-l>1:
        m = (l+h)//2
        if eligible(p,m,s,b,t):
            h = m
        else:
            l = m
    require(eligible(p,h,s,b,t) and (l<p or not eligible(p,l,s,b,t)),"Cut boundary")
    return h


def design(s,b,t):
    p = TARGET
    lo,hi = bracket(p,s,b)
    record = dict(site=s,base=b,model=t,signal=list(map(str,(lo,hi))))
    record["ideal"] = reach(LIMIT,s,b,"known")
    record["first"] = first(s,b,t)
    record["grid"] = []
    for c in CUTS:
        B = log_budget(c,s,b,t)
        record["grid"].append(dict(cut=c,log=None if B is None else str(B),reach=reach(c,s,b,t)))
    return record


def run(args):
    out = "sigma224.json"
    require(not args.write or not (HERE/out).exists(),"Existing grid")
    src = pins("sigma224.py","gas_preflight.py","shift212.py")
    require(T==Q(1,100000) and ACC==Q(3,100) and DENSITY==Q(48,210),"Constants")
    allrows,summary = {},{}
    for label in ("matched","fixed"):
        for t in ("unit","hecke"):
            name = label+"_"+t
            rows = [design(s,s if label=="matched" else 25,t)
                    for s in (SIGMAS if args.write else reversed(SIGMAS))]
            rows.sort(key=lambda r:r["site"])
            allrows[name] = rows
            best = []
            for j,c in enumerate(CUTS):
                k = max(r["grid"][j]["reach"] for r in rows)
                best.append(dict(cut=c,prime=k,sites=[r["site"] for r in rows if r["grid"][j]["reach"]==k]))
            valid = [(r["first"],r["site"]) for r in rows if r["first"] is not None]
            firstcut,site = min(valid) if valid else (None,None)
            count = sum(eligible(p,p,s,s if label=="matched" else 25,t) for p in PROBES for s in SIGMAS)
            summary[name] = dict(best=best,first=firstcut,site=site,endpoint_lights=count,
                                 endpoint_tests=len(PROBES)*len(SIGMAS))
            print(name,firstcut,site,count,[(r["cut"],r["prime"]) for r in best])
    for t in ("unit","hecke"):
        require(allrows["matched_"+t][13]==allrows["fixed_"+t][13],"2.5 anchor")
    finish(out,src,args.write,models=allrows,summary=summary,cap=CAP,target=TARGET,sigmas=SIGMAS,
           scope="Design analysis only. Tenths for sigma, exact non-target prefix, free weight in [-2,2]. "
                 "Matched normalizes at sigma. Fixed keeps 2.5. Threshold at opposite phase only. "
                 "First is the least cutoff passing this particular conservative rule on a row. "
                 "Null means no guarantee by 10^40. Zero reach means no positive decision.")


if __name__=="__main__":
    run(options(__doc__))
