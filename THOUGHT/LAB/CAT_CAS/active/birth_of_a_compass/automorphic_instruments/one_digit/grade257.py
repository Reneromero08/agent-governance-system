"""Score the locked six-weight bids and challenge every setting with independent raw errors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh grade257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

import json
from collections import Counter
from fractions import Fraction as F
from pathlib import Path

from bank257 import (rows,N,parts,point,PRIMES,ARMS,POLICIES,SIG,root,discover,
                     width,NOISE,U,quote,decide,propose,members)
from collect257 import pilots,trials,PATTERNS
from cosine257 import MODES,GROUPS,check_modes,seeds
from precision252 import Reader,plus,combine
from grade254 import load,check
from cube254 import attack_basis,cost_grade,ARM,lookup
from grade252 import score,LIMIT
from peel227 import need,digest,encoded,lock,mode,save

REFS = tuple(f"cosine257_{g}.json" for g in range(GROUPS))
SOURCE = ("PLAN257.md","bank257.py","bank257.json","pilot257.json","collect257.py",
          "prices257.json","sealed257.json","observer257.py","cosine257.py","lower256.py",
          "precision252.py","cube254.py","grade252.py","grade254.py","transfer252.py",
          "cosine256_0.json","cosine256_1.json",*REFS)

class Instrument(Reader):
    # Keep the exact inherited radius, bound, and attack evaluator.
    def __init__(self,tape,p,method):
        self.p,self.method = p,method
        self.rows,_ = rows(p,method)
        a,q,f,g = self.rows
        self.z = S,Q,H,G = parts(tape,p,method)
        self.h,self.k,self.l = h,k,l = discover(p,64)
        self.R = H/h
        self.T = (G-l*S*self.R)/k
        self.rad = 2*Q-S*S
        need(self.rad>0,"Nonpositive gap")
        self.X = X = root(self.rad)[0]
        self.center = plus(self.T,X*self.R)
        self.errors = [width(w)/NOISE for w in self.rows]
        self.gap_slope,self.anchor = combine((-S,F(1)),(a,q))
        self.slopes,self.signs = [],[]
        for sign in (1,-1):
            # Add the two response rows before taking the L1 norm.
            t = (-l*self.R/k,0,-l*S/(h*k),1/k)
            y = (-self.R*S/X,self.R/X,X/h,0)
            weights = [(u+sign*v)/F(2) for u,v in zip(t,y,strict=True)]
            size,v = combine(weights,self.rows)
            self.slopes.append(size)
            self.signs.append(v)


def references():
    prior = {a["id"]:a for j in (0,1) for a in load(f"cosine256_{j}.json")["rows"]}
    check_modes()
    data = {}
    for g,f in enumerate(REFS):
        a = load(f)
        check(a["inputs"])
        check(a["seals"])
        need(a["modes"]==list(map(list,MODES)),"Even directions")
        for x in a["rows"]:
            i = x["id"]
            need(i not in data and i%GROUPS==g and x["seed"]==prior[i]["seed"],"Binding")
            ref = data[i] = {}
            for p in PRIMES:
                z = x["primes"][str(p)]
                for (b,c),(d,e) in zip([z["anchor"]]+z["coefficients"][:2],
                                      [prior[i]["anchor"]]+prior[i]["coefficients"][:2],
                                      strict=True):
                    need(max(b,d)<=min(c,e),"Incompatible anchor")
                for q in z["inputs_to_intersection"]:
                    for (b,c),(d,e) in zip(z["weights"],q,strict=True):
                        need(d<=b<=c<=e,"Lost product")
                ref[p] = z["weights"]
    need(len(data)==len(seeds())==76,"Population")
    return data


def measure(v,p,s,truth):
    r = Instrument(v,p,s)
    center = point(v,p,s)
    need(center==[round(u*U) for u in r.center],"Centers")
    clean = score(center,truth)
    if clean["state"]=="miss":
        return dict(clean=clean,point=center,lower=21,upper=None,tests={})
    V = attack_basis(r)
    tests = {}
    def challenge(b):
        if b not in tests:
            z = cost_grade(r,V,b,truth)
            w = z["witness"]
            err = F(NOISE*w["sign"],2**b)
            t = V[ARM.index(w["direction"])]
            attack = [u+err*c for u,c in zip(v,t,strict=True)]
            need(point([u-attack[0] for u in attack],p,s)==w["pair"],"Attack")
            need(z["state"]!="miss" or w["lower"]>LIMIT,"No actual failure")
            tests[b] = z
        return tests[b]["state"]
    # A successful upper bound and a failing perturbation are monotone
    # by inclusion. Open results never count as a successful certificate.
    b = quote(p,s)
    challenge(b)
    j = b
    while j>0 and challenge(j)!="miss":
        j -= 1
        challenge(j)
    j = b
    while j<20 and challenge(j)!="pass":
        j += 1
        if j>b+3 and clean["state"]=="open":
            j = 20
        challenge(j)
    lo = max([0]+[j+1 for j,v in tests.items() if v["state"]=="miss"])
    hi = min([j for j,v in tests.items() if v["state"]=="pass"],default=None)
    need(hi is None or lo<=hi,"Bounds crossed")
    return dict(clean=clean,point=center,lower=lo,upper=hi,tests=tests)


def combine_cost(data):
    return dict(lower=max(d["lower"] for d in data),
                upper=max(d["upper"] for d in data) if all(d["upper"] is not None for d in data)
                else None)


def classify(v,p,k,small):
    span = max(v)-min(v)
    actions = {propose(p,k,z,b)[0] for b in small for z in
               (max(0,span-2*NOISE),span+2*NOISE)}
    # Only an interior jump of the adjusted rule can hide a third choice.
    if k=="adjust" and actions=={4,6}:
        actions.add(5)
    return sorted(actions)


def packet_grade(record,orders,paid):
    x = record["source"]
    r = Instrument(x,73,4)
    delta = 2*NOISE*r.gap_slope
    lo,hi = r.rad-delta-(NOISE*r.errors[0])**2,r.rad+delta
    need(lo>0,"Singular anchor")
    flags = ([True] if lo<F(1,9) else [])+([False] if hi>=F(1,9) else [])
    costs = record["cost"]
    out = {}
    for p in ARMS:
        rows_for = out[p] = {}
        for k in POLICIES:
            possibilities = classify(x,p,k,flags)
            choices = {s:lookup(costs[p][s],quote(p,s)) for s in possibilities}
            trials_for = {}
            for key in PATTERNS:
                s,d = orders[key]["choices"][str(p)][k]
                need(s in choices and d==quote(p,s),"Uncovered action")
                packet = paid[key]["paid"][f"{s}.{d}"]
                selected = {q:packet["ordered"][str(q)] for q in members(p)}
                def judge(pairs):
                    grades = [score(pairs[q],record["truth"][q]) for q in members(p)]
                    return "pass" if all(j["state"]=="pass" for j in grades) else (
                        "miss" if any(j["state"]=="miss" for j in grades) else "open")
                state = judge(selected)
                need(choices[s]!="pass" or state=="pass","Outside guarantee")
                trials_for[key] = dict(s=s,b=d,state=state,ordered=selected,
                                      reverse=judge({q:u[::-1] for q,u in selected.items()}))
            adverse = any(choices[z["s"]]=="miss" or z["state"]=="miss"
                          for z in trials_for.values())
            safe = all(t=="pass" for t in choices.values())
            need(not safe or not adverse,"Inconsistent attack")
            rows_for[k] = dict(state="pass" if safe else "miss" if adverse else "open",
                               choices=choices,trials=trials_for)
    return out


def panel(ref):
    orig = load("pilot257.json")
    check(orig["inputs"])
    quotes = load("prices257.json")["rows"]
    data = load("sealed257.json")
    check(data["inputs"])
    tapes = {4:orig["tapes"],5:data["fresh"]["5"],6:data["fresh"]["6"]}
    orders,paid = {},{}
    for (i,k,v),q,obs in zip(pilots(),quotes,data["rows"],strict=True):
        need(encoded(decide(v))==encoded(q),"Different pilot decision")
        need(trials(i,k,v,q,tapes)==obs,"Paid output drift")
        orders.setdefault(i,{})[k] = q
        paid.setdefault(i,{})[k] = obs
    out = []
    for i,v in enumerate(tapes[4]):
        row = dict(id=i,source=v,truth=ref[i],span=max(v)-min(v))
        cost = {p:{s:measure(tapes[s][i],p,s,ref[i][p]) for s in SIG} for p in PRIMES}
        cost[0] = {s:combine_cost([cost[p][s] for p in PRIMES]) for s in SIG}
        row["cost"] = cost
        row["judge"] = packet_grade(row,orders[i],paid[i])
        row.pop("source")
        out.append(row)
        if i%10==5:
            print("graded",i+1,flush=True)
    return out


def summary(data):
    out = {}
    need([r["id"] for r in data]==list(range(76)),"Order")
    for p in ARMS:
        tab = out[str(p)] = {}
        costs = [r["cost"][str(p)] for r in data]
        # Lower bound is the number needed to rule out a constructed
        # miss, restricted to these three settings and decoders.
        lo = [min(v["lower"] for v in c.values()) for c in costs]
        hi = [min([v["upper"] for v in c.values() if v["upper"] is not None],
                  default=21) for c in costs]
        tab["frontier"] = dict(lows=lo,highs=hi,exact=sum(a==b<21 for a,b in zip(lo,hi)),
                                blocked=lo.count(21),unknown=hi.count(21)-lo.count(21))
        tab["hot"] = [i for i,r in enumerate(data) if r["span"]*5>6*U]
        if p:
            tab["bias"] = {s:{z:[i for i,j in enumerate(costs)
                                 if j[str(s)]["clean"]["state"]==z] for z in ("miss","open")}
                           for s in SIG}
            tab["widest"] = max(b-a for r in data for a,b in r["truth"][str(p)])
        for k in POLICIES:
            v = [r["judge"][str(p)][k] for r in data]
            x = tab[k] = dict(safety=dict(Counter(j["state"] for j in v)),
                missed=[i for i,j in enumerate(v) if j["state"]=="miss"],
                unresolved=[i for i,j in enumerate(v) if j["state"]=="open"],
                setting_bits=0 if k.startswith("constant") else (2 if k=="adjust" else 1),
                readings=2*N*len(v),trial={})
            for key in PATTERNS:
                t = [j["trials"][key] for j in v]
                def state_at(i):
                    m = data[(i+1)%len(t)]["truth"]
                    z = [score(pair,m[q])["state"] for q,pair in t[i]["ordered"].items()]
                    return "miss" if "miss" in z else "pass" if set(z)=={"pass"} else "open"
                x["trial"][key] = dict(settings=dict(Counter(j["s"] for j in t)),
                    bits=N*sum(j["b"] for j in t),grade=dict(Counter(j["state"] for j in t)),
                    reverse=dict(Counter(j["reverse"] for j in t)),
                    shift=dict(Counter(state_at(i) for i in range(len(t)))))
            x["score"] = dict(Counter(a["state"] for j in v for a in j["trials"].values()))
    return out


def report(raw):
    data = json.loads(encoded(raw))
    tab = summary(data)
    for p,r in tab.items():
        a = r["adjust"]
        print(p,r["frontier"]["exact"],a["safety"],a["score"],a["trial"]["random"]["bits"],
              a["missed"],a["unresolved"],flush=True)
    return dict(rows=data,summary=tab)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SOURCE}
    src["grade257.py"] = digest(Path(__file__).read_bytes())
    save("grades257.json",encoded(dict(inputs=src,**report(panel(references())))),write)
