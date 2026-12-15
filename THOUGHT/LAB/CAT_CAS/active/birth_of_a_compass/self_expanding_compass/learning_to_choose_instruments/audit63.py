"""Rebuild calibration classes from pairwise cosines and test every world using complex amplitudes.

FRAME: bridge
CONSTRUCTION INPUTS: synthetic calibration families, inherited program, public wiring and paid relative observations
VERIFICATION INPUTS: all compatible paths, unseen topologies, reflected frames, measured work and alternative instruments
CARRIER: catalytic_tape
REPRO: python -B run63.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, acquire new measurement laws and choose instruments before planning
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact simulated ternary probes, bounded sparse interventions and controllable phase
"""
from collections import Counter,defaultdict
from cmath import exp,phase
from itertools import combinations,combinations_with_replacement,product
from math import tau
from random import Random
from source63 import require,seal,fetch
from control63 import digest,files,problems,ACTIONS,READER


def parameters(p):
    j,slot = divmod(p,17)
    mix = list(combinations_with_replacement((1,2,3),3))[j]
    return mix, (slot-1)//4, (slot-1)%4+1


def calibration():
    values = fetch("school63")[0]["study"]
    scores = {}
    for p in (0,1,17,18,35):
        mix,pulse,size = parameters(p)
        levels = [4*sum(a*b for a,b in zip(x,mix)) for x in product(range(2),repeat=3)]
        results = []
        for k in (2,3,4):
            counts = Counter()
            for w in product(range(8),repeat=k):
                angles = [levels[v]+size*(t==pulse) for t,v in enumerate(w)]
                # cos on [0, pi] is injective, so its integer angle suffices.
                counts[tuple(abs((a-b+8)%16-8) for a,b in combinations(angles,2))] += 1
            results.append([sum(x*(x-1)//2 for x in counts.values()),max(counts.values()),len(counts)])
        require(results==values["scores"][p],"pairwise calibration")
        scores[str(p)] = results
    return scores


def follow(tree,deck,w,p,d,angle,sign,noise=0,wrong=False,cancel=False):
    node = tree
    order = []
    before = None
    orient = 0
    if p>=0:
        mix,pulse,size = parameters(p)
    while len(node)==2:
        j,children = node
        t = len(order)
        require(t<d and j not in order and 0<=j<len(deck),"bad path")
        order.append(j)
        sample = [(w>>i)&1 for i in deck[j]]
        if p<0:
            label = sum(sample)%2
        else:
            value = sum(x*y for x,y in zip(mix,sample))
            shift = size if t==pulse else 0
            theta = sign*4*value + (1 if wrong else sign)*shift
            z = exp(1j*angle)*exp(1j*tau*(theta+(-1)**t*noise)/16)
            if cancel:
                z *= exp(-1j*tau*theta/16)
            if before is None:
                before = z
                label = 0
            else:
                raw = (phase(z*before.conjugate())*16/tau)%16
                obs = (orient*raw)%16 if orient else min(raw,16-raw)
                valid = [int(v) for v in children if abs((int(v)-obs+8)%16-8)<1-1e-8]
                if len(valid)!=1:
                    return None,order
                label = valid[0]
                if not orient and label not in (0,8):
                    orient = 1 if raw<8 else -1
        if str(label) not in children:
            return None,order
        node = children[str(label)]
    require(len(node)==1,"invalid terminal")
    return node[0],order


def certify(tree,deck,W,p,d):
    if tree is None:
        return dict(solved=0)
    c = Counter(solved=1)
    def terminals(node):
        if len(node)==1:
            return [node[0]]
        require(node[1],"no choices")
        return [x for child in node[1].values() for x in terminals(child)]
    require(sorted(terminals(tree))==sorted(W),"leaf cover")
    routes = []
    for i,w in enumerate(W):
        path = None
        for s in ([1,-1] if p>=0 else [1]):
            for noise in ([0,0.45,-0.45] if p>=0 else [0]):
                ans,order = follow(tree,deck,w,p,d,0.3017+0.7324*i,s,noise)
                require(ans==w and (path is None or order==path),(w,p,d,s,noise,ans))
                c.update(replays=1,checks=len(order))
                path = order
        if p==18:
            for name,args in (("external",dict(wrong=True)),("drift",dict(cancel=True))):
                answer,used = follow(tree,deck,w,p,d,0.843,-1,**args)
                c[name+("_refuse" if answer is None else "_correct" if answer==w else "_wrong")] += 1
                c["negative_reads"] += len(used)
        depth = len(path)
        routes.append(depth)
        c.update(worlds=1,reads=depth,sites=3*depth,phase=depth*int(p>=0))
        if p>=0:
            a,t,_ = parameters(p)
            c.update(gains=depth*sum(k!=1 for k in a),pulses=int(0<=t<depth))
    c.update(worst=max(routes),histogram_check=sum(routes))
    return dict(c)


def verify_family(case):
    name,n,W,deck,d,bill,info = case
    require(W and len(set(W))==len(W) and all(0<=w<1<<n for w in W),"worlds")
    masks = {sum(1<<j for j in q) for q in deck}
    require(len(masks)==len(deck) and all(len(q)==len(set(q))==3 and
            all(0<=j<n for j in q) for q in deck),"triples")
    if name not in ("ports","whole"):
        wire,m,k,y = info
        require(not masks.intersection(wire) and all(w.bit_count()<=k and
                all((w&r).bit_count()%2==y>>i&1 for i,r in enumerate(wire[:m])) for w in W),
                "opening")
    if name=="ports":
        require(all((w^65535) in W for w in W),"pair symmetry")


def grade(mode):
    ready,ref = fetch("choices63")
    plans,source = fetch("trees63")
    require(ref==plans["choices"] and plans["reader"]==READER and ready["files"]==files(),
            "source drift")
    totals = defaultdict(lambda:defaultdict(Counter))
    counts = defaultdict(Counter)
    rows = []
    for j,(case,receipt,bundle) in enumerate(zip(problems(),ready["records"],plans["records"],strict=True)):
        name,n,W,deck,d,bill,info = case
        verify_family(case)
        require(receipt[:3]==[name,digest(case),bill] and
                set(bundle)==set(ACTIONS.values())|{"greedy","reorder"},"receipt")
        selected = {"policy_"+key:ACTIONS[value] for key,value in receipt[-1].items()}
        scores = {}
        for arm,(p,limit,cost,tree) in bundle.items():
            actual = list(deck)
            if arm=="reorder":
                Random(63194200+j).shuffle(actual)
            require((ACTIONS[p]==arm or (arm in ("greedy","reorder") and p==18))
                    and limit==(2*d-3 if p<0 else d),"budget")
            scores[arm] = certify(tree,actual,W,p,limit)
        if name=="ports":
            require(not scores["plain"]["solved"],"complement")
        if name=="silent":
            require(not scores["sign"]["solved"],"silence")
        rows.append([name,len(W),len(deck),scores,selected])
        for group in [name]+(["fresh"] if name.startswith("new") else []):
            counts[group].update(bill)
            counts[group].update(cases=1,worlds=len(W),menu=len(deck),above32=int(len(W)>32),
                                 above64=int(len(W)>64))
            for label,arm in [(a,a) for a in bundle]+list(selected.items()):
                t = totals[group][label]
                score = scores[arm]
                t.update(score)
                t["max_depth"] = max(t["max_depth"],score.get("worst",0))
                t.update({"plan_"+k:v for k,v in bundle[arm][2].items()})
                t.update(arm_rich=int(bundle[arm][0]>0),arm_plain=int(bundle[arm][0]==0))
                if label.startswith("policy_"):
                    t.update({"feature_"+k:v for k,v in receipt[4].items()})
                t["missed"] += int(not score["solved"] and any(scores[k]["solved"]
                                                              for k in ("sign","plain","learn")))
    require(counts["fresh"]["cases"]==96 and counts["ports"]["cases"]==122 and
            counts["whole"]["worlds"]==384,"panels")
    for g,stats in totals.items():
        print(g,counts[g]["cases"]," ".join(a+"="+str(s["solved"]) for a,s in stats.items()),flush=True)
    seal("results63",dict(source=source,calibration=calibration(),counts=counts,
                          totals=totals,records=rows),mode)
