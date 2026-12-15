"""Learn a robust threshold tree for each shared dictionary and match the action lower bound.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh menu256.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations, product
from math import ceil, factorial, lcm, prod
from pathlib import Path
from functools import cache

from grade256 import load,check,score,lookup,PATTERNS,N,P,NOISE,U,signs,disturb,packets,borrow
from observer256 import parts,rows,root,width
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



def box(r,x):
    lo,hi = r["warm"]["pilot"]["gap"]
    H = abs(parts(x,P,("thin",4))[2])
    E = width(rows("thin",4)[0][2])
    return ((lo,hi),(max(0,int((H-E)*U)),ceil((H+E)*U)))


def learn(bounds,labels):
    # Split whole uncertainty boxes. Prefer the least number of nodes,
    # then small integer ratios. Depth three allows four outcome classes.
    cuts = sorted({F(j,k) for k in range(1,13) for j in range(1,2*k+1)},
                  key=lambda q:(q.numerator+q.denominator,q))
    @cache
    def build(ids,depth):
        acts = {labels[i] for i in ids}
        if len(acts)==1:
            return (0,0,dict(action=next(iter(acts))))
        if not depth:
            return None
        candidates = []
        for key in (0,1):
            seen = set()
            for t in cuts:
                a,b = t.numerator,t.denominator
                left = tuple(i for i in ids if bounds[i][key][1]*b<a*U)
                if not left or left==ids or left in seen:
                    continue
                right = tuple(i for i in ids if bounds[i][key][0]*b>=a*U)
                if len(left)+len(right)!=len(ids):
                    continue
                seen.add(left)
                L,R = build(left,depth-1),build(right,depth-1)
                if L and R:
                    candidates.append((1+L[0]+R[0],a+b+L[1]+R[1],
                        dict(feature=key,cut=[a,b],left=L[2],right=R[2])))
        return min(candidates,key=lambda z:z[:2]) if candidates else None
    result = build(tuple(range(len(bounds))),3)
    return result[2] if result else None


def descend(tree,z):
    while "action" not in tree:
        a,b = tree["cut"]
        tree = tree["left" if z[tree["feature"]]*b<a*U else "right"]
    return tuple(tree["action"])


def count(q):
    return factorial(sum(q.values()))//prod(factorial(n) for n in q.values())


def code(actions):
    # One copy of each level, arbitrary order, known multiplicities.
    q = Counter(actions)
    index = 0
    for x in actions:
        for k in sorted(q):
            if k>=x:
                break
            if q[k]:
                q[k] -= 1
                index += count(q)
                q[k] += 1
        q[x] -= 1
    q = Counter(actions)
    size = count(q)
    need(0<=index<size,"Coding interval")
    v = index
    decoded = []
    for _ in actions:
        for k in sorted(q):
            if not q[k]:
                continue
            q[k] -= 1
            a = count(q)
            if v<a:
                decoded.append(k)
                break
            v -= a
            q[k] += 1
    need(v==0 and actions==decoded,"Unrank")
    return dict(rank=index,size=size,bits=(size-1).bit_length())


def teach():
    warm = load("regrade256.json")
    cold = load("cool256.json")
    for f in (warm,cold):
        check(f["inputs"])
    data = warm["rows"][:76]
    tapes = [list(map(int,s.split())) for s in lock("short256.txt").splitlines()]
    bounds = [box(r,x) for r,x in zip(data,tapes,strict=True)]
    attacks = [floor(rows("thin",s)[0]) for s in (4,5)]
    need(attacks[1]["lower_ticks"]>4*(3*U//100+1),"Low-depth escape")
    costs,sites = [],[]
    for i,w in enumerate(data):
        c = cold["rows"][i]
        z = w["warm"]
        need(i==w["id"] and w["method"]=="thin","Binding")
        need(z["tiers"][0]["witness"]["lower"]>3*U//100,"Pilot reuse")
        if z["clean"]["state"]=="miss":
            d = c["lower"]
            need(c["upper"]==d and c["tiers"][d-1]["witness"]["lower"]>3*U//100,
                 "Cooler minimum")
        else:
            d = z["lower"]
            need(d==z["upper"]<=2 and z["tiers"][d-1]["witness"]["lower"]>3*U//100,
                 "Original minimum")
        sites.append(d)
        costs.append({4:z,5:c})

    coarse = []
    for bound,c in zip(bounds,costs,strict=True):
        lo,hi = bound[0]
        choices = []
        if 3*lo<U:
            choices.append((5,5))
        if 3*hi>=U and 2*lo<U:
            choices.append((4,2))
        if 2*hi>=U:
            choices.append((4,1))
        coarse.append(dict(possible=choices,
                           safe=all(lookup(c[s],d)=="pass" for s,d in choices)))

    # The zero-depth attack on each level simultaneously forces a fresh
    # action. A fresh attack may then be chosen independently of it.
    # Forget the setting and quantize the per-level price floors upward.
    plans = {}
    for n in range(1,len(set(sites))+1):
        solutions = []
        for depths in combinations(sorted(set(sites)),n):
            if max(depths)<max(sites):
                continue
            z = tuple(min(k for k in depths if k>=d) for d in sites)
            solutions.append((sum(z),depths,z))
        charge,prices,rounded = min(solutions)
        winners = []
        for configs in product((4,5),repeat=n):
            table = dict(zip(prices,configs,strict=True))
            labels = [(table[d],d) for d in rounded]
            if all(lookup(c[s],d)=="pass" for c,(s,d) in zip(costs,labels,strict=True)):
                tree = learn(bounds,labels)
                if tree is not None:
                    winners.append(dict(tree=tree,table=sorted(set(labels))))
        info = dict(depths=prices,minimum=charge*N,possible=len(winners),
                    control=76*(n-1).bit_length(),sequence=code(list(rounded)))
        if winners:
            info.update(winners[0])
            info["assigned"] = [(next(s for s,k in info["table"] if d==k),d) for d in rounded]
        plans[n] = info
    return dict(bounds=bounds,attacks=attacks,sites=sites,plans=plans,coarse=coarse,
                readings=2*N*76,coarse_safe=sum(t["safe"] for t in coarse),
                coarse_budget=[N*sum(fn(d for _,d in t["possible"]) for t in coarse)
                               for fn in (min,max)])


def features(y):
    # No identity, other packets or clean truth in this interface.
    a,b,h,_ = parts(y,P,("thin",4))
    need(2*b>a*a,"Nonpositive anchor")
    return (root(2*b-a*a)[0]*U,abs(h)*U)


def replay(policy):
    cool = load("cool256.json")["clean"]
    data = load("regrade256.json")["rows"][:76]
    plans = {n:v for n,v in policy["plans"].items() if "tree" in v}
    records = []
    for m,i,k,x,y in packets():
        if m!="thin":
            continue
        z = features(y)
        need(all(a<=v<=b for v,(a,b) in zip(z,policy["bounds"][i],strict=True)),"Pilot escape")
        entries = {n:descend(v["tree"],z) for n,v in plans.items()}
        for n,v in plans.items():
            need(entries[n]==v["assigned"][i],"Cost drift")
        entries[0] = (5,5) if 3*z[0]<U else (4,2) if 2*z[0]<U else (4,1)
        results = {}
        for s,d in sorted(set(entries.values())):
            p = x if s==4 else cool[str(i)]
            t = disturb(p,signs("final/"+str(i)+"/"+k),d)
            t = borrow(t,("thin",s))
            outcome = score(t["pair"],data[i]["ref"])
            ctrl = score(t["pair"][::-1],data[i]["ref"])
            need(outcome["state"]=="pass" or (s,d) not in [entries[n] for n in plans],"Failure")
            results[f"{s}.{d}"] = dict(status=outcome["state"],error=outcome["worst"],
                                       reversed=ctrl["state"],**t)
        records.append(dict(id=i,pattern=k,entries=entries,results=results))
    need(len(records)==380,"Replay")
    stats = {}
    for pat in PATTERNS:
        row = [r for r in records if r["pattern"]==pat]
        need(sorted(t["id"] for t in row)==list(range(76)),"Missing level")
        stats[pat] = {}
        for n in [0,*plans]:
            acts = [r["entries"][n] for r in row]
            paid = [r["results"][f"{s}.{d}"] for r,(s,d) in zip(row,acts,strict=True)]
            bits = N*sum(d for s,d in acts)
            if n:
                need(bits==plans[n]["minimum"],"Lost frontier")
            stats[pat][n] = dict(bits=bits,code=code(acts),
                worst=max(v["error"] for v in paid),states=Counter(v["status"] for v in paid),
                reversed=Counter(v["reversed"] for v in paid),
                shifted=Counter(score(paid[(j+1)%76]["pair"],data[r["id"]]["ref"])["state"]
                                for j,r in enumerate(row)))
    return dict(stats=stats,records=records)


if __name__=="__main__":
    create = mode()
    sources = ("regrade256.json","cool256.json","cool256.py","transfer252.py",
               "observer256.py","collect256.py","thin256.py","short256.txt","grade256.py")
    src = {k:digest(lock(k)) for k in sources}
    src["menu256.py"] = digest(Path(__file__).read_bytes())
    plan = teach()
    for n,v in plan["plans"].items():
        print(n,v["minimum"],v["possible"],v.get("tree"),v["sequence"]["bits"],flush=True)
    print(plan["coarse_safe"],plan["coarse_budget"],flush=True)
    replayed = replay(plan)
    print(replayed["stats"]["random"])
    save("menu256.json",encoded(dict(inputs=src,rule=plan,**replayed)),create)
