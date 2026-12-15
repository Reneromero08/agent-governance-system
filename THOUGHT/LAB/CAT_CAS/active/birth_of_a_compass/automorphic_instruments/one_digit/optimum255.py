"""Learn the least expensive safe action for each observed pilot class and prove a matching bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh optimum255.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from fractions import Fraction as F
from collections import Counter
from math import gcd,lcm
from pathlib import Path

from grade255 import (load,check,score,lookup,Instrument,attack_basis,ARM,PATTERNS,N,P,NOISE,U,
                      point,signs,disturb,packets,decide,borrow)
from cool255 import instrument
from route255 import cooler,rows
from transfer252 import D,discover
from peel227 import need,digest,lock,save,mode,encoded


def floor(vectors):
    # Orthogonalize a sign mask against S,Q,H over Q. Divide by the
    # largest absolute entry, so both signs fit the raw error budget.
    a,b,h,g = vectors
    A = [a,b,h]
    sign = [1 if t>=0 else -1 for t in g]
    def dot(x,y):
        return sum(i*j for i,j in zip(x,y,strict=True))
    aug = [[F(dot(x,y)) for y in A+[sign]] for x in A]
    for j in range(3):
        need(aug[j][j]>0,"Independent rows")
        aug[j] = [t/aug[j][j] for t in aug[j]]
        for i in range(3):
            if i!=j:
                aug[i] = [x-aug[i][j]*y for x,y in zip(aug[i],aug[j],strict=True)]
    w = [line[-1] for line in aug]
    m = lcm(*(t.denominator for t in w))
    z = [int(m*t) for t in w]
    v = [m*t-sum(x*y for x,y in zip(vals,z,strict=True))
         for t,vals in zip(sign,zip(*A),strict=True)]
    need(all(dot(v,x)==0 for x in A) and all(sum(x)==0 for x in vectors),"Cancellation")
    size = max(map(abs,v))
    gain = abs(F(dot(v,g)*NOISE,D*size))
    radius = gain/(2*abs(discover(P,64)[1]))
    # Conservatively lose a full display tick on each world.
    need(radius-F(1,U)>F(3,100),"Zero-depth obstruction")
    return dict(mask=digest(encoded(v)),denominator=str(size),coefficients=list(map(str,w)),
                radius=str(radius),lower_ticks=int(radius*U)-1)


def teach():
    src = load("grades255.json")
    alt = load("gradecool255.json")
    check(src["inputs"])
    check(alt["inputs"])
    states = src["rows"][:76]
    options,classes,sites = [],{},[]
    certs = [floor(rows(P,"selected")[0]),floor(cooler()[0])]
    for i,(w,other) in enumerate(zip(states,alt["rows"],strict=True)):
        need(w["method"]=="selected" and w["id"]==other["id"]==i,"Archive")
        primary = w["cost"]
        lower = 1
        if primary["upper"] is None:
            # A clean input is legal at EVERY depth. Test the same clean
            # pilot, followed by an adverse fresh error on the other grid.
            need(w["clean"]["state"]=="miss","Missing clean obstruction")
            cooled = other["cool"]
            lower = cooled["lower"]
            need(lower==cooled["upper"] and
                 cooled["tiers"][lower-1]["witness"]["lower"]>3*U//100,
                 "No matching lower attack")
        sites.append(lower)
        available = {4:primary,5:other["cool"]}
        options.append(available)
        lo,hi = w["prices"]["margin"]
        for k in range(lo,hi+1):
            classes.setdefault(k,[]).append(i)
    actions = {}
    for k,group in sorted(classes.items()):
        good = [(d,s) for d in range(1,12) for s in (4,5) if all(
            (c:=options[i][s]) is not None and lookup(c,d)=="pass" for i in group)]
        need(good,"Refuse an uncovered class")
        d,s = min(good)
        need(all(d==sites[i] for i in group),"Suboptimal common action")
        actions[k] = [s,d]
    return dict(classes={k:len(v) for k,v in classes.items()},actions=actions,attacks=certs,
                minima=sites,readings=2*76*N,bits=N*sum(sites))


def replay(rule):
    # Fit and test use the same archive. The dispatcher only sees the
    # price and the common learned table. Extra data goes to the judge.
    cold = load("cool255.json")["clean"]
    prior = load("grades255.json")["rows"][:76]
    records = []
    for m,i,k,x,y in packets():
        if m!="selected":
            continue
        price = decide(y,m)["margin"]
        action = rule["actions"].get(price)
        need(action is not None,"Unseen quote")
        s,d = action
        center = x if s==4 else cold[str(i)]
        paid = disturb(center,signs("final/"+str(i)+"/"+k),d)
        if s==4:
            ticket = borrow(paid,m)
        else:
            with instrument():
                ticket = borrow(paid,"cool")
        outcome = score(ticket["pair"],prior[i]["ref"])
        need(outcome["state"]=="pass" and d==rule["minima"][i],"Failed learned policy")
        records.append(dict(level=i,pattern=k,quote=price,action=action,
                            error=outcome["worst"],**ticket))
    need(len(records)==380,"Missing trials")
    ctrls = {}
    for name in PATTERNS:
        rows_for = [r for r in records if r["pattern"]==name]
        rev,shift = Counter(),Counter()
        for i,r in enumerate(rows_for):
            ref = prior[i]["ref"]
            rev[score(r["pair"][::-1],ref)["state"]] += 1
            shift[score(rows_for[(i+1)%76]["pair"],ref)["state"]] += 1
        ctrls[name] = dict(reverse=rev,shift=shift,worst=max(r["error"] for r in rows_for))
    return dict(records=records,controls=ctrls)


if __name__=="__main__":
    write = mode()
    pins = {k:digest(lock(k)) for k in ("grades255.json","gradecool255.json","cool255.json",
            "observer255.py","grade255.py","gradecool255.py","route255.py","cool255.py")}
    pins["optimum255.py"] = digest(Path(__file__).read_bytes())
    plan = teach()
    print(plan["classes"],plan["actions"],plan["bits"],
          [a["lower_ticks"] for a in plan["attacks"]],flush=True)
    test = replay(plan)
    print(test["controls"]["random"])
    save("optimum255.json",encoded(dict(inputs=pins,rule=plan,**test)),write)
