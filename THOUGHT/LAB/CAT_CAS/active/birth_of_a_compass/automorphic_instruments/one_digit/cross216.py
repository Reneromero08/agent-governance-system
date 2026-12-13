"""Independent high-precision checks of the pivot exclusion, exact rounding and opposing witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh cross216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q
from math import isqrt

import mpmath as mp

from band216 import check, committed, finish, options, pins, require

SRC = ("cross216.py","cells.json","pivot.json","gap.json","catalogue.json","direct.json","weights.json",
       "eleven.json","PIVOT216.md")
PRIMES = tuple(p for p in range(2,164) if all(p%d for d in range(2,isqrt(p)+1)))
TOL = mp.iv
EPS = Q(1,2000000)


def real(q):
    return TOL.mpf(q.numerator)/q.denominator


def interval(a,b):
    require(a<=b,"Box order")
    return TOL.mpf([real(a).a,real(b).b])


def powers():
    sites = [(5,0),(7,0),(9,0)]+[(5,t) for t in (1,5,20,50,100)]
    return [[TOL.exp(-TOL.mpc(TOL.mpf(s)/2,t)*TOL.log(p)) for s,t in sites] for p in PRIMES]


def evaluate(weights,z,targets):
    # Use an independent complex interval implementation. Compare before
    # division so a large denominator box cannot manufacture a near-zero.
    acc = [TOL.mpc(1) for _ in range(8)]
    out = {}
    for p,x,v in zip(PRIMES,weights,z,strict=True):
        acc = [a*(1-w*x+w*w) for w,a in zip(v,acc,strict=True)]
        if p<109:
            continue
        values = []
        for mesh in targets:
            for den,(r,i) in zip(acc[1:],mesh,strict=True):
                target = TOL.mpc(real(r),real(i))
                d = den*target
                require(abs(d)>0 and abs(acc[0])>0,"Possible pole")
                values.append(abs(acc[0]-d)/abs(d)*10**6)
        label = "fail" if any(y>10 for y in values) else "pass" if all(y<10 for y in values) else "open"
        out[str(p)] = dict(status=label,ppm=[max(float(x.a) for x in values),max(float(x.b) for x in values)])
    require(len(out)==10,"Missing cutoff")
    return out


def inside(xs,y):
    return [i for i,(x,z) in enumerate(zip(xs[:11],y,strict=True))
            if 2*z-1 <= 2000000*x < 2*z+1]


def run(write):
    committed("pivot")
    src = pins(*SRC)
    TOL.dps = 75
    c,p = check("cells.json"),check("pivot.json")
    known = check("eleven.json")["packets"][32]
    # Reassign this packet using integer inequalities and the second mesh.
    form, = [r for r in check("catalogue.json")["forms"] if len(inside(
             [Q(r["second"][p-1]) for p in PRIMES[:11]],known))==11]
    j = form["index"]
    ref, = [r["values"] for r in check("weights.json")["rows"] if r["index"]==j]
    require(j==check("gap.json")["prefix"]["index"],"Identification")
    target, = [v["ratios"] for v in check("direct.json")["forms"] if v["index"]==j]
    meshes = [[[Q(x) for x in z] for z in m] for m in target]
    intervals = []
    for prime in PRIMES:
        vals = [Q(form[k][prime-1]) for k in ("first","second")] if prime<=47 else list(map(Q,ref[str(prime)]))
        intervals.append((min(vals)-EPS,max(vals)+EPS))
    box = list(intervals)
    a,b = box[0]
    x = Q(known[0],10**6)
    box[0] = max(a,x-EPS),min(b,x+EPS)
    z = powers()
    exclude = evaluate([interval(a,b) for a,b in box],z,meshes)
    require(all(t["status"]=="fail" for t in exclude.values()),"Independent exclusion inconclusive")
    def witness(v,subset,pad=None):
        w = list(map(Q,v["weights"]))
        require(all(a<=x<=b for x,(a,b) in zip(w,intervals,strict=True)),"Weights")
        ids = inside(w,known)
        require(set(subset)<=set(ids),"Wrong cell")
        tt = [[[Q(x) for x in point] for point in mesh] for mesh in v["targets"]]
        if pad is None:
            require(tt==meshes,"Changed direct comparison")
        else:
            require(len(tt)==1,"Ambiguous padded choice")
            for u,m,n in zip(tt[0],*meshes,strict=True):
                require(all(min(a,b)-pad<=value<=max(a,b)+pad for value,a,b in zip(u,m,n,strict=True)),
                        "Wrong target")
        result = evaluate([real(x) for x in w],z,tt)
        label = "pass" if any(q["status"]=="pass" for q in result.values()) else "fail"
        require(all(q["status"]!="open" for q in result.values()) and label==v["verdict"],"Independent verdict")
        return dict(readings=ids,verdict=label,products=result)
    fixed = p["ten"]["fixed"]["points"]
    upper = p["effort"]["bracket"][1]
    row, = [r for r in p["effort"]["trace"] if r["padding"]==upper]
    full, = [r for r in c["rows"] if r["padded"] and len(r["primes"])==11]
    cases = [("ten",fixed,range(1,11),None),("eleven",full["points"],range(11),Q(1,10**7)),
             ("upper",row["points"],range(11),Q(upper))]
    out = {}
    for name,items,ids,pad in cases if write else cases[::-1]:
        out[name] = [witness(q,ids,pad) for q in items]
        require({v["verdict"] for v in out[name]}=={"pass","fail"},"Witness pair missing")
    print("Independent exclusion at 163",exclude["163"]["ppm"])
    print("Witnesses",{k:[r["products"]["163"]["ppm"][1] for r in v] for k,v in out.items()})
    finish("cross.json",src,write,exclusion=exclude,witnesses=out,version=mp.__version__,digits=TOL.dps,
           scope="75-digit complex intervals for all ten products in the fixed single-cell exclusion "
                 "and each decisive witness. Shared data. This check does not verify the optimizer or model.")


if __name__=="__main__":
    run(options(__doc__).write)
