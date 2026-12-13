"""Reduce a product box using divided differences and test exact point witnesses.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh face216.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer prime and wave predictions to unseen states
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite numerical test on odd level-one Maass states
OFF-FRAME: estimates individual Hecke weights and locates individual wave zeros
"""
from fractions import Fraction as Q

from band216 import check, committed, finish, options, pins, require
from cover210 import proof as arithmetic
from gas_boxes208 import (ONE, ZERO, SCALE, SITES, add, delta, enclose, factor, mul,
                          power_box, square_bounds, times, units)
from order212 import engine
from prefix214 import LABELS, scan
from prove210 import le
from score198 import align
from theory194 import proof
from verify_shift212 import T

SRC = ("face216.py","EulerFace.lean","FACE216.md","gap216.py","gas_boxes208.py","order212.py",
       "cover210.py","theory194.py","verify188.py","verify_shift212.py","prove210.py","prefix214.py",
       "score198.py","catalogue.json","weights.json","eleven.json","direct.json","gap.json")
J = 5
N = len(LABELS)
Z = (ZERO,ZERO)
IM = (ZERO,ONE[0])


def hull(xs,padding):
    v = list(map(Q,xs))
    return min(v)-padding,max(v)+padding


def source():
    target = check("gap.json")["prefix"]
    require(target["packet"]==32 and target["arms"]["padded"]["verdict"]=="open","Stress case")
    a = align(check("catalogue.json")["forms"],check("eleven.json")["packets"],11)[32]
    b = check("weights.json")["rows"][32]
    require(a["index"]==b["index"]==target["index"] and SITES[J+1]==(5,50),"Identity or site")
    meshes, = [v["ratios"] for v in check("direct.json")["forms"] if v["index"]==b["index"]]
    weights = [hull([a[k][p-1] for k in ("first","second")] if p<=47 else b["values"][str(p)],
                    Q(1,2*10**6)) for p in LABELS]
    v = [[hull(pair,Q(1,10**7)) for pair in zip(x,y,strict=True)] for x,y in zip(*meshes,strict=True)]
    wide = scan([units(*w) for w in weights],[[[units(*x) for x in t] for t in v]])
    require(wide==target["arms"]["padded"],"Box drift")
    return weights,v


def tangent(s,weights):
    # Product and the slope in each weight, computed without division.
    front = [ONE]
    coeff = [factor(p,w,s) for p,w in zip(LABELS,weights,strict=True)]
    for v in coeff:
        front.append(times(front[-1],v))
    slope = [None]*N
    back = ONE
    for j in reversed(range(N)):
        slope[j] = times(times(front[j],back),delta(Z,power_box(LABELS[j],s)))
        back = times(back,coeff[j])
    return front[-1],slope


def dot(a,b):
    return add(mul(a[0],b[0]),mul(a[1],b[1]))


def bounds(box):
    x = [units(a,b) for a,b in box]
    a,m = tangent(SITES[0],x[:N])
    b,q = tangent(SITES[J+1],x[:N])
    target = tuple(x[N:])
    d = times(b,target)
    n = [times(v,target) for v in q]+[b,times(IM,b)]
    r = delta(a,d)
    slopes = []
    for v,w in zip(m+[Z,Z],n,strict=True):
        # Half the divided difference. At both endpoints r and d lie
        # in these same rectangles, including every intermediate point.
        u = dot(r,delta(v,w))
        z = dot(d,w)
        slopes.append((10**10*u[0]-z[1],10**10*u[1]-z[0]))
    lo,hi = square_bounds(r)
    p,t = square_bounds(d)
    require(p>0 and square_bounds(b)[0]>0,"Zero denominator")
    return slopes,(10**10*lo-t,10**10*hi-p)


def minimize(box):
    current = list(box)
    steps = []
    for _ in range(len(current)+1):
        slopes,l = bounds(current)
        fixed = []
        for i,((a,b),(lo,hi)) in enumerate(zip(current,slopes,strict=True)):
            if a==b:
                continue
            if lo>=0 or hi<=0:
                k = 0 if lo>=0 else 1
                z = current[i][k]
                current[i] = (z,z)
                fixed.append([i,k])
        steps.append(dict(slopes=slopes,loss=l,fixed=fixed))
        if not fixed:
            return current,steps
    raise ValueError("Nonterminating face reduction")


def mid(x):
    return (x[0]+x[1])/2


def closest(products,limits):
    # The center of each enclosing rectangle is used only to propose
    # rationals. All seven unrounded proposals are checked afterward.
    def point(z):
        return complex(*(float(Q(sum(a),2*SCALE)) for a in z))
    base,*ds = map(point,products)
    out = []
    for d,box in zip(ds,limits,strict=True):
        w = base/d
        out.append([max(l,min(r,Q(v))) for v,(l,r) in zip((w.real,w.imag),box,strict=True)])
    return out


def trial(x,targets,original,limits):
    for value,(l,r) in zip(x,original,strict=True):
        require(l<=value<=r,"Weight outside stress set")
    for v,b in zip(targets,limits,strict=True):
        require(all(l<=x<=r for x,(l,r) in zip(v,b,strict=True)),"Target outside stress set")
    state = scan([units(t,t) for t in x],[[[units(t,t) for t in v] for v in targets]])
    return dict(weights=list(map(str,x)),targets=[list(map(str,v)) for v in targets],**state)


def audit(steps,trials):
    clauses = []
    for step in steps:
        for j,k in step["fixed"]:
            low,high = step["slopes"][j]
            require((low>=0 if k==0 else high<=0),"Sign")
            clauses.append(le(Q(0),Q(low if k==0 else -high,SCALE)))
    for t in trials.values():
        for row in t["menu"].values():
            low,high = map(Q,row["worst2"])
            require(0<=low<=high,"Order")
            if row["status"]=="pass":
                require(high<T*T,"Pass")
                clauses.append(le(high,T*T,True))
            elif row["status"]=="fail":
                require(low>=T*T,"Fail")
                clauses.append(le(T*T,low))
            else:
                require(low<T*T<=high,"Open")
                clauses.extend([le(low,T*T,True),le(T*T,high)])
    lo,hi = steps[-1]["loss"]
    require(lo<=hi,"Loss order")
    clauses.append(le(Q(0),Q(lo,SCALE**2)) if lo>=0 else le(Q(0),Q(-lo,SCALE**2),True))
    return arithmetic({"face"+str(i):clauses[i:i+75] for i in range(0,len(clauses),75)})


def run(write):
    committed("gap")
    src = pins(*SRC)
    before = engine()
    laws = proof("EulerFace",("difference","endpoint","opposite"))
    w,t = source()
    final,steps = minimize(w+t[J])
    x = list(map(mid,final[:N]))
    target = [list(map(mid,p)) for p in t]
    proposed = list(target)
    proposed[J] = list(map(mid,final[N:]))
    choices = dict(center=(list(map(mid,w)),target),face=(x,proposed),
                   nearest=(x,closest(enclose(LABELS,[units(r,r) for r in x]),t)))
    trials = {k:trial(*choices[k],w,t) for k in (list(choices) if write else reversed(choices))}
    trials = {k:trials[k] for k in choices}
    certificate = audit(steps,trials)
    positive = steps[-1]["loss"][0]>=0
    labels = {k:v["verdict"] for k,v in trials.items()}
    require(not positive or "pass" not in labels.values(),"Contradiction")
    status = "excluded" if positive else "mixed" if {"pass","fail"}<=set(labels.values()) else "open"
    print(status,labels,[len(s["fixed"]) for s in steps])
    require(engine()==before,"Engine drift")
    finish("face.json",src,write,laws=laws,arithmetic=certificate,engine=before,packet=32,site=J,
           steps=steps,trials=trials,status=status,scale=SCALE,
           scope="A padded product and target set with independent coordinates. No change to the original meshes. "
           "Python encloses factors, directions and rational points. Lean checks the difference identities "
           "and supplied arithmetic comparisons.")


if __name__=="__main__":
    run(options(__doc__).write)
