"""Check sealed numerators and score paired questions, using integer comparisons.
FRAME: calibration
CARRIER: software_orbit
REPRO: bash replay.sh
"""
from fractions import Fraction as F
from collections import Counter
from itertools import combinations
from math import lcm, comb
import numpy as np
from ledger22 import read,save,pin,need,S,E
from late import menus,digest

PRIOR = "092f04520ae7c4fd3830dceb72abe24ccbec88c0bcec4b4530806bebbf0acec4"
UNIT = 1<<62
Q = 1<<56
T = 1<<24


def field_only(prev,parts,flat):
    # E21's calibrated field payload followed by a field mean lookup.
    y = [round(F(sum(c*x for c,x in zip(row,flat,strict=True))*T,Q*S))
         for row in prev["five"]]
    y.append(T-sum(y))
    mult = lcm(*map(len,parts))
    w = [0]*sum(map(len,parts))
    for g,v in zip(parts,y,strict=True):
        for i in g:
            w[i] = v*(mult//len(g))
    return w


def safe_counts(values,den,margin):
    # A query row can have at most one UNIT^-1 coefficient error.
    # Classify a hit only after accounting for it. Uncertain cases are recorded.
    pad = margin*den
    scale = den*(UNIT if margin else 1)
    ok = [8192*(abs(v)+pad)<scale for v in values]
    unclear = sum(not good and 8192*(abs(v)-pad)<=scale for v,good in zip(values,ok))
    return ok,unclear


def pair_test(panel,parts,pure,primes):
    prime = panel["prime"]
    n = len(pure)
    counts = Counter()
    largest = (0,)
    for i,j in combinations(range(n),2):
        same = panel["field"][i]==panel["field"][j]
        need((pure[i]==pure[j])==same,"field collision")
        v,h = max((abs(row[i]-row[j]),k) for k,row in enumerate(prime))
        signed = any(((a:=row[i])>0)-(a<0)!=((b:=row[j])>0)-(b<0) for row in prime)
        counts["pairs"] += 1
        counts["prime"] += int((v-2)*8192>2*UNIT)
        counts["sign"] += int(signed)
        if same:
            counts["same"] += 1
            counts["lost_prime"] += int((v-2)*8192>2*UNIT)
            counts["lost_sign"] += int(signed)
            largest = max(largest,(v,i,j,primes[h],prime[h][i],prime[h][j]))
    return dict(counts=counts,largest=largest)


def panel_score(p,rows,questions):
    block = read("../entropy/menu")[p]
    plan = read("design")["panels"][p]
    n,k = plan["n"],plan["k"]
    prior = read("../common_record/language")["plans"][p]
    parts = read("../entropy/groups")["groups"][p]["parts"]
    panel = questions["panels"][p]
    need(len({panel["field"][i] for i in range(n)})==6 and
         all(len({panel["field"][i] for i in g})==1 for g in parts),"field map")
    tables = menus(panel)
    methods = ("packed","raw","old","shift")
    stats = {key:Counter() for key in tables}
    worst = {key:{name:F(0) for name in methods} for key in tables}
    peaks = {name:F(0) for name in methods}
    pure = {}
    sizes = Counter()
    # Verified input legality and reference inverse use the full comparison stream only.
    rawmat = np.array([[v for site in block for v in site[i]] for i in range(n)],object)
    inv = np.array(plan["rows"],object)
    errors = []
    for (which,code),sample,(kind,recipe),output in rows:
        if which!=p:
            continue
        true = [0]*n
        for i,w in recipe:
            need(0<=i<n and w>0 and true[i]==0,"recipe")
            true[i] = w
        D = sum(true)
        true = np.array(true,object)
        raw = [v for x in sample for v in x]
        offset = abs(rawmat.T@true-D*np.array(raw,object))+D
        need(all(E**2*(x*x+y*y)<=(D*S)**2 for x,y in zip(offset[::2],offset[1::2])),"noise")
        flat = [S]+raw
        old = field_only(prior,parts,flat)
        if kind=="center":
            i = recipe[0][0]
            need(len(recipe)==1 and i not in pure and raw==rawmat[i].tolist(),"center")
            pure[i] = old
        else:
            need(kind=="blend","source")
            sizes[len(recipe)] += 1
        raw_mass = (inv@np.array(flat,object)).tolist()
        raw_mass.append(S*Q-sum(raw_mass))
        packed = output["weights"]
        need(min(packed)>=0 and sum(packed)==k and len(packed)==n,"packet")
        # Rebuild the bar count without calling the writer.
        need(code==sum(comb(sum(packed[:j])+j-1,j) for j in range(1,n)),"code")
        data = [packed,[max(x,0) for x in raw_mass],old,packed[1:]+packed[:1]]
        den = [sum(v) for v in data]
        delta = np.array(data,object).T*D-true[:,None]*np.array(den,object)
        norms = [F(a,b*D) for a,b in zip(abs(delta).sum(axis=0),den,strict=True)]
        errors.append(str(norms[0]))
        for name,value in zip(methods,norms):
            peaks[name] = max(peaks[name],value)
        need(norms[0]<=F(plan["error"]) and norms[1]<=F(plan["bound"]),"uniform")
        for key,A in tables.items():
            u = int(key=="prime")
            scale = UNIT if u else 1
            hits = {}
            # Recompute and bind every exact numerator to the earlier answer receipt.
            blockout = A@np.array(data+[true.tolist()],object).T
            need(digest(blockout[:,0])==output["hashes"][key],"answer")
            s = stats[key]
            s["count"] += len(A)
            for j,name in enumerate(methods):
                diff = blockout[:,j]*D-blockout[:,-1]*den[j]
                hits[name],unclear = safe_counts(diff,D*den[j],u)
                s[name] += sum(hits[name])
                s["border_"+name] += unclear
                worst[key][name] = max(worst[key][name],F(max(abs(diff)),D*den[j]*scale))
                if name!="packed":
                    s["gain_vs_"+name] += sum(a and not b for a,b in zip(hits["packed"],hits[name]))
                    s["loss_vs_"+name] += sum(b and not a for a,b in zip(hits["packed"],hits[name]))
    need(len(pure)==n and sizes==Counter({i:2 for i in range(1,n+1)}),"panel")
    pairs = pair_test(panel,parts,pure,questions["primes"])
    print(p, pairs, {name:float(x) for name,x in peaks.items()})
    for key,s in stats.items():
        print(key,s["count"],[s[x] for x in methods],float(worst[key]["packed"]))
    return dict(stats=stats,pairs=pairs,peak={x:str(v) for x,v in peaks.items()},
                errors=errors,worst={a:{b:str(c) for b,c in row.items()} for a,row in worst.items()})


if __name__=="__main__":
    need(pin("answers.json")==PRIOR and read("answers")["queries"]==pin("queries.json"),"prior")
    items = list(zip(read("records")["rows"],read("full"),read("recipes"),read("answers")["answers"],strict=True))
    need(len(items)==756 and all(r[0][0] in (0,1) for r in items),"census")
    save("grades",dict(panels=[panel_score(i,items,read("queries")) for i in range(2)],
                       predictions=PRIOR,signals=pin("full.json"),truth=pin("recipes.json")))
