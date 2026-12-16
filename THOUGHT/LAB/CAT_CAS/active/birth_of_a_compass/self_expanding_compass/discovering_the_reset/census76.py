"""Independent shortest-pair census and checks on the sealed deployments.

FRAME: bridge
CONSTRUCTION INPUTS: two unlabeled calibration streams, command operations and candidate-independent games
VERIFICATION INPUTS: private products, fresh button wirings, anonymous replies and legal alternatives
CARRIER: catalytic_tape
REPRO: python -B census76.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer competing programs and generate distinguishing interventions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite words, simulated calibration and a reversible weight register
"""
from collections import Counter,defaultdict
from itertools import combinations,product,permutations
from pathlib import Path
import json
from audit76 import open_all
from world76 import sources,signed,value
from side76 import available
from score76 import trials,inst

HERE = Path(__file__).resolve().parent
DEV = [[[0,0,1,0,1],[1,0,0,1,0]],[[1,0,0,1],[0,1,1,0]],[[1,0,1],[0,1,1]]]


def operations(width,laws):
    m,_ = signed()
    # A physical challenge only. Representations of p and q on the
    # signed group need not be arbitrary independent elements.
    seen = set()
    for k,(name,env,buttons) in enumerate(trials(731077)):
        if name!="signed":
            continue
        for setting in product(buttons,repeat=width):
            p,q = [value(w,setting,m) for w in laws]
            if (p,q) not in seen:
                seen.add((p,q))
                yield setting,p,q


def fail(u,v,table,real):
    m,inv = signed()
    extension = {}
    first = None
    for setting,p,q in real:
        inputs = (0,p,q,inv[q],inv[p])
        for t,initial in enumerate((p,q)):
            a,b = value(u[t],inputs,m),value(v[t],inputs,m)
            reading = (initial==a,initial==b,a==b)
            truth = 2 if p==q else t
            answer = table.get(reading,-1)
            sample = (setting,p,q,u,v,t,initial,a,b,truth,answer)
            if answer==-1:
                first = first or sample
                if extension.setdefault(reading,sample)[-2]!=truth:
                    return "conflict",(extension[reading],sample)
            elif answer!=truth:
                return "wrong",sample
    return ("unseen",first) if first else (None,None)


def census(width,laws,bound):
    groups = {}
    words = defaultdict(list)
    for ops,w in available(width,laws):
        if ops is None:
            continue
        effect = tuple(z.count(i)-z.count(-i) for z in w for i in [1,2])
        if effect not in groups or groups[effect]>len(ops):
            groups[effect] = len(ops)
            words[effect] = []
        if groups[effect]==len(ops):
            words[effect].append(w)
    # Explicit cyclic signatures, independent of the receiver's bit sets.
    experiments = [(m,s,p,q) for m in [2,3,5,7] for p,q in product(range(m),repeat=2)
                   for s in (0,1)]
    signature = {k:[(p*k[s*2]+q*k[s*2+1])%m for m,s,p,q in experiments] for k in groups}
    x = [p if s==0 else q for _,s,p,q in experiments]
    labels = [2 if p==q else s for _,s,p,q in experiments]
    def passes(a,b):
        seen = {}
        for v,w,u,y in zip(x,signature[a],signature[b],labels):
            key = (v==w,v==u,w==u)
            if seen.setdefault(key,y)!=y:
                return None
        return seen
    count = Counter()
    real = list(operations(width,tuple(map(tuple,laws))))
    example = None
    for a,b in combinations(groups,2):
        decoder = passes(a,b)
        if decoder is None:
            continue
        assert groups[a]+groups[b]>=bound
        for leg in (a,b):
            assert leg[0]+leg[1]==leg[2]+leg[3]==1
        shortest = groups[a]+groups[b]==bound
        count["shortest" if shortest else "longer"] += 1
        for u,v in product(words[a],words[b]):
            if not shortest:
                count["longer_representatives"] += 1
                reason,err = fail(u,v,decoder,real)
                if err:
                    count["longer_miss"] += 1
                    count[reason] += 1
                    example = example or err
            else:
                count["physical"] += 1
            if shortest and {u,v}=={((1,),(1,)),((2,),(2,))}:
                count["both"] += 1
    return len(groups),count,example


def orbit(pair):
    names = permutations(range(1+max(map(max,pair))))
    return min(tuple(tuple(p[i] for i in w) for w in law) for p in names
               for law in (pair,pair[::-1]))


def run():
    _,plans,score = open_all()
    counts = Counter()
    types = Counter()
    alt = Counter()
    unseen = Counter()
    excluded = []
    keys = set()
    library = set()
    dup = []
    for i,(case,x,obs) in enumerate(zip(sources(761409),plans["proposals"],score["rows"],strict=True)):
        name,width,laws,_ = case
        keys.add(orbit(laws))
        library.update(map(tuple,laws))
        if orbit(laws) in set(map(orbit,DEV)):
            excluded.append(i)
        else:
            unseen.update(pairs=1,fit=int(obs["recovered"]),active=int(bool(obs["arms"][0])))
            if obs["arms"][0]:
                for row in obs["arms"][0]["by"].values():
                    unseen.update(row)
        a = obs["arms"][0]
        n,s,example = census(width,laws,a["cost"] if a else 7)
        assert n==x["options"][0]["states"] and bool(s)==bool(a)
        if example and not counts["longer_miss"]:
            print("counterexample",i,laws,example)
        counts.update(s)
        types[(name,s["shortest"],s["physical"],s["both"])] += 1
        if laws in DEV:
            dup.append(i)
        elif a:
            for row in a["by"].values():
                alt.update(row)
    print("clock audit",dict(counts))
    print("by family, effects, realizations, universal",types)
    print("duplicate pairs",dup,"out of pilot",dict(alt))
    print("shapes",len(keys),"distinct words",len(library),"excluded",excluded,dict(unseen))
    detail = json.loads((HERE/"contrast_scores76.json").read_bytes())["rows"]
    designs = json.loads((HERE/"contrast_plans76.json").read_bytes())["plans"]
    more = Counter()
    for case,d,s,p in zip(list(sources(761409))[48:],designs,detail,plans["proposals"][48:],strict=True):
        _,width,laws,key = case
        for v in s["stats"].values():
            more.update(v)
        more["valid_controls"] += sum(a["fixed"] for a in d["candidates"])
        old = {(n,tuple(b)) for n,_,b in trials(key)}
        for name,env,b in trials(key+76173281):
            label = "redrawn" if (name,tuple(b)) in old else "new"
            x = [b[i] for i in p["menu"][0]]
            preds = [value(w,x,env[0]) for w in laws]
            for t,w in enumerate(laws):
                more[label] += 1
                for c in d["candidates"]:
                    z = [preds[t] if a is None else value(w,inst(width,a,preds,env),env[0])
                         for a in c["settings"]]
                    if z[0]!=z[1]:
                        assert c["reject"]!=t
                        more[label+"_hit"] += 1
                        break
    assert more["new_hit"]+more["redrawn_hit"]==more["settings_hit"]
    print("contrasts",dict(more))


if __name__=="__main__":
    run()
