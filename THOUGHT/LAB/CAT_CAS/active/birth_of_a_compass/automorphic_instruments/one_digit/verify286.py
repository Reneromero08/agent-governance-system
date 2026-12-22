"""Grade both sealed readers. Recover a third view from even inversion alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify286.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 recover shared Hecke data across gas, space and complex angles
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: conditional arithmetic readout and finite angular transforms
"""
from collections import Counter
from itertools import combinations
from math import sqrt
from statistics import median

from design282 import Q, pin, check, save
from predict286 import P, PAIRS, fold, load, predictions
from verify280 import NEW, panel, coefficient, add, sub, mul, times, sign, UNIT, windows

SEAL = "da13f21aa54bed9f5ca33f8d6b712a74c78f39f48b17593897f5584972b80deb"
LIM = .03
TARGETS = [P[i]*q for i,j in PAIRS for q in (P[j],P[j].conjugate())]


def sources():
    check(pin("sealed286.json")==SEAL,"sealed")
    d = load("sealed286.json")
    check(all(pin(f)==v for f,v in d["inputs"].items()),"prediction dependencies")
    archived = panel()
    odd = load("first272.json")["rows"]+load("trials271.json")["rows"]
    known = windows()
    for i,r in enumerate(d["rows"]):
        check(i==r["id"]==odd[i]["id"] and
              r["seed"]==odd[i]["seed"]==archived[i][0]["seed"],"seeds")
        if i<12:
            check(known[i][0]==r["seed"],"enclosure")
    return d["rows"],[archived[i][1] for i in range(76)],odd


def mid(box):
    return float(sum(box)/2)


def spatial(ev):
    C = lambda z:coefficient(z,ev)
    s = [C(p) for p in P]
    squares = [mul(Q(1,2),sub(add(UNIT,C(p*p)),C(p*p.conjugate()))) for p in P]
    edges = [mul(Q(1,2),sub(C(P[i]*P[j]),C(P[i]*P[j].conjugate()))) for i,j in PAIRS]
    check(all(b>=0 for a,b in squares) and all(map(sign,edges)),"inconsistent or unsigned")
    touching = [j for j,z in enumerate(squares) if z[0]<=0]
    polarity = [1,sign(edges[0]),sign(edges[1])]
    gaps = [tuple(sorted(v*sqrt(max(0.,float(x))) for x in b)) for v,b in zip(polarity,squares,strict=True)]
    refs = [(float(a)+l,float(b)+h) for (a,b),(u,v) in zip(s,gaps,strict=True)
            for l,h in ((u,v),(-v,-u))]
    # Keep the symmetric channel separate from the branch-sensitive one.
    residual = [sub(mul(Q(1,2),add(C(P[i]*P[j]),C(P[i]*P[j].conjugate()))),times(s[i],s[j]))
                for i,j in PAIRS]
    cycle = sign(edges[0])*sign(edges[1])*sign(edges[2])
    rank = [sign(sub(times(k,k),times(squares[i],squares[j])))
            for k,(i,j) in zip(edges,PAIRS,strict=True)]
    return dict(mu=list(map(mid,s)),d=list(map(mid,gaps)),ref=refs,signs=list(map(sign,edges)),touching=touching,
                mixed=[C(z) for z in TARGETS],sum_fails=list(map(sign,residual)),rank_fails=rank,cycle=cycle)


def endpoints(view):
    return [u+sgn*d for u,d in zip(view["mu"],view["d"],strict=True) for sgn in (1,-1)]


def compare(values,boxes):
    if any(v is None for v in values):
        return None
    return [max(abs(float(l)-x),abs(float(h)-x))
            for x,(l,h) in zip(values,boxes,strict=True)]


def mixed_control(bank):
    # Two symmetric means and two products, archived rational bounds.
    def four(ev):
        return [coefficient(z,ev) for z in [P[0],P[1],*TARGETS[:2]]]
    rows = list(map(four,bank))
    def fails(row):
        x,y,a,b = row
        return sign(sub(mul(Q(1,2),add(a,b)),times(x,y)))!=0
    misses = []
    for i,j in combinations(range(76),2):
        if not fails([mul(Q(1,2),add(x,y)) for x,y in zip(rows[i],rows[j],strict=True)]):
            misses.append((i,j))
    return dict(singles_excluded=sum(map(fails,rows)),unresolved=misses,
                shifted=sum(fails(r[:2]+rows[(i+1)%76][2:]) for i,r in enumerate(rows)))


def summarize(rows):
    result = {}
    for key in rows[0]["errors"]:
        cases = [(r["id"],e) for r in rows if (e:=r["errors"][key]) is not None]
        all_errors = [x for _,v in cases for x in v]
        result[key] = dict(tested=len(all_errors),within=sum(x<=LIM for x in all_errors),
                           all_pass=sum(max(e)<=LIM for _,e in cases),worst=max(all_errors),
                           median=median(all_errors),misses=[i for i,e in cases if max(e)>LIM])
    return result


def run():
    forecasts,bank,odd = sources()
    rows = []
    for i,r in enumerate(forecasts):
        c = spatial(bank[i])
        obs = []
        for z in TARGETS:
            k,o = fold(z)
            y = o*float(odd[i]["coefficients"][k])
            obs.append((y,y))
        errs = {}
        for name in ("gas","angular"):
            v = r[name]
            sham = forecasts[(i+1)%76][name]
            errs[name+"_mixed"] = compare(v["even"],c["mixed"])
            errs[name+"_odd"] = compare(v["odd"],obs)
            errs[name+"_shift"] = compare(sham["even"],c["mixed"])
            errs[name+"_weights"] = compare(endpoints(v),c["ref"]) if v["d"] else None
            errs[name+"_sums"] = compare([v["mu"][a]*v["mu"][b] for a,b in PAIRS
                                          for _ in range(2)],c["mixed"])
            errs[name+"_reversed"] = compare([v["even"][k^1] for k in range(6)],c["mixed"])
        # Don't use the mixed coefficients for this forecast.
        v = dict(mu=c["mu"],d=[abs(x)*(1 if y>0 else -1)
                               for x,y in zip(c["d"],r["angular"]["ratios"],strict=True)])
        errs["spatial_plus_signs"] = compare(predictions(v)["even"],c["mixed"])
        errs["spatial_odd"] = compare(predictions(c)["odd"],obs)
        errs["gas_vs_angular"] = [abs(x-y) for x,y in zip(endpoints(r["gas"]),
                                     endpoints(r["angular"]),strict=True)] if r["angular"]["d"] else None
        rows.append(dict(id=i,errors=errs,reference=c["ref"],signs=c["signs"],cycle=c["cycle"],
                         touching=c["touching"],sum_fails=c["sum_fails"],rank_fails=c["rank_fails"]))
    diag = dict(negative_cycles=sum(r["cycle"]<0 for r in rows),
                excluded_sums=sum(bool(x) for r in rows for x in r["sum_fails"]),
                excluded_rank=sum(bool(x) for r in rows for x in r["rank_fails"]),
                max_cube_closure=max(abs(r["angular"]["closure"]) for r in forecasts))
    files = ["verify286.py","sealed286.json","verify280.py","score280.json"]+NEW
    return dict(inputs={k:pin(k) for k in files},rows=rows,all=summarize(rows),
                first12=summarize(rows[:12]),last64=summarize(rows[12:]),
                control=mixed_control(bank),diagnosis=diag)


if __name__=="__main__":
    obj = run()
    print(obj["diagnosis"],len(obj["control"]["unresolved"]))
    for name,v in obj["all"].items():
        print(name,v["within"],v["all_pass"],round(v["worst"],6),obj["first12"][name]["within"])
    save("score286.json",obj)
