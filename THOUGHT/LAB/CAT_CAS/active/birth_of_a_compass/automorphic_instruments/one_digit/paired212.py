"""Test whether a single rival can fit both paid sites with one vector of weights.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh paired212.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from itertools import combinations
from math import isqrt

import numpy as np
from scipy.optimize import minimize

from band212 import check,finish,options,pins,require
from enclose212 import SOURCES,records
from gas_boxes208 import SCALE,SITES,delta,factor,square_bounds,times
from gas_gap208 import CUTS,PRIMES,bounds
from support210 import dot,jet,negative,product
from witness210 import PAD,inside,trial

SRC = ("paired212.py","decision212.py","enclosures.json","decisions.json",*SOURCES)


def constraint(cells,w,obs,j,pad):
    target = tuple(bounds(pair,pad) for pair in zip(*(x[j] for x in obs),strict=True))
    base,site = SITES[0],SITES[j+1]
    pts = [inside(c,v) for c,v in zip(cells,w,strict=True)]
    fix = tuple(inside(c,sum(c)//2) for c in target)
    def at(s):
        return product(factor(p,x,s) for p,x in zip(PRIMES[:len(w)],pts,strict=True))
    residual = delta(at(base),times(fix,at(site)))
    u = tuple(a+b for a,b in residual)
    _,da = jet(cells,base)
    d,dd = jet(cells,site)
    grad = [dot(u,delta(a,times(target,b))) for a,b in zip(da,dd,strict=True)]
    error = [dot(u,negative(d)),dot(u,(d[1],(-d[0][1],-d[0][0])))]
    mag = sum(t*t for t in u)*square_bounds(times(target,d))[1]
    upper = isqrt(mag//10**10)+1
    require(0<mag<upper**2*10**10,"Projection scale")
    h = dot(u,residual)[0]*SCALE
    for box,value,slopes in zip(target,fix,error,strict=True):
        h += min(g*(x-value[0]) for x in box for g in slopes)
    return dict(gradient=grad,level=h,limit=upper*SCALE,direction=u,target=target)


def mixture(a,b,cells,w):
    # Lower bound a convex combination of two normalized projections.
    # Combining derivatives BEFORE minimizing preserves shared weights.
    def value(x):
        u,v = x/a["limit"],(1-x)/b["limit"]
        h = u*a["level"]+v*b["level"]
        for da,db,c,p in zip(a["gradient"],b["gradient"],cells,w,strict=True):
            g = [u*r+v*s for r,s in zip(da,db,strict=True)]
            h += min((t-p)*m for t in c for m in g)
        return h
    knots = {Q(0),Q(1)}
    for m,n in zip(a["gradient"],b["gradient"],strict=True):
        for x,y in zip(m,n,strict=True):
            p,q = Q(x,a["limit"]),Q(y,b["limit"])
            if p*q < 0:
                knots.add(q/(q-p))
    return max((value(x),x) for x in knots)


def direct(cells,refs,pair,padded):
    # A floating search proposes a point. Only the integer trial can accept it.
    n = len(cells)
    sites = [complex(SITES[j+1][0]/2,SITES[j+1][1]) for j in (-1,*pair)]
    z = np.exp(-np.outer(sites,np.log(PRIMES[:n])))
    observations = np.array([[complex(*map(float,r[j])) for j in pair] for r in refs])
    def lose(v):
        weights = np.array([((a+b)+(b-a)*x)/(2*SCALE) for x,(a,b) in zip(v,cells,strict=True)])
        d = np.prod(1-z*weights+z*z,axis=1)
        diff = d[0]/d[1:]/observations-1
        return (np.abs(diff)*1e5).flatten()
    start = np.zeros(n+1)
    start[-1] = max(lose(start[:-1]))
    r = minimize(lambda v:v[-1],start,method="SLSQP",bounds=[(-1,1)]*n+[(0,10)],
                 constraints=dict(type="ineq",fun=lambda v:v[-1]-lose(v[:-1])),
                 options=dict(ftol=1e-9,maxiter=80))
    w = [max(a+1,min(b-1,round((a+b+Q(float(x))*(b-a))/2))) for x,(a,b) in zip(r.x[:-1],cells,strict=True)]
    pad,raw,t = trial(w,cells,refs)
    high = max(min(pad[j],raw[j]) if padded else raw[j] for j in pair)
    if high<1:
        return dict(status="fits",weights=w,upper=str(high),targets=t)
    return dict(status="open",upper=str(high))


def resolve(cells,refs,pair,mode,bank):
    pad = PAD if mode=="padded" else Q(1,10**24)
    for name,point in bank.items():
        w = point["weights"]
        a,b = [constraint(cells,w,refs,j,pad) for j in pair]
        v,x = mixture(a,b,cells,w)
        if v>=1:
            return dict(status="out",anchor=name,coeff=str(x),lower=str(v),rows=[a,b])
    return direct(cells,refs,pair,mode=="padded")


def run(write):
    src = pins(*SRC)
    d = check("decisions.json")["rows"]
    e = check("enclosures.json")["rows"]
    results = {k:[] for k in ("padded","raw")}
    for (info,case),z,v in zip(records(),d,e,strict=True):
        require(info["index"]==z["index"]==v["index"] and info["reference_ok"],"Evidence mismatch")
        _,refs,cells,*_ = case
        for mode in results:
            for hit in z[mode]["pairs"]:
                if hit["feasible"]:
                    require(Q(hit["feasible"]["upper"])<1,"Rejected fit")
                    continue
                k,pair = hit["k"],hit["sites"]
                result = resolve(cells[:CUTS[k]],refs,pair,mode,v["attempts"][k])
                print(mode,info["packet"],k,pair,result["status"],float(Q(result.get("lower") or result["upper"])))
                results[mode].append(dict(packet=info["packet"],k=k,sites=pair,verdict=result))
    totals = {}
    for mode,verdicts in results.items():
        pairs = []
        for pair in combinations(range(7),2):
            events = [(row["packet"],v) for row in d for v in row[mode]["pairs"] if tuple(v["sites"])==pair]
            fixed = [t for t in verdicts if tuple(t["sites"])==pair]
            wins = sum(t["verdict"]["status"]=="out" for t in fixed)
            lost = {i for i,v in events if v["feasible"]} | {
                t["packet"] for t in fixed if t["verdict"]["status"]=="fits"}
            opened = [t["packet"] for t in fixed if t["verdict"]["status"]=="open"]
            pairs.append(dict(sites=pair,excluded=len(d)-len(lost|set(opened)),lost=sorted(lost),
                              resolved=wins,unsettled=opened))
        totals[mode] = pairs
    finish("paired.json",src,write,results=results,pairs=totals,
           scope="Post hoc simultaneous feasibility for two paid sites with the same prefix and weights. "
           "The original single-site exclusion criterion and all frozen predictions stand.")


if __name__=="__main__":
    run(options(__doc__).write)
