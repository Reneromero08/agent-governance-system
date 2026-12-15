"""Fit a noise-safe action dictionary, then remove each level before relearning the cuts.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh menu257.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 predict precision for a previously ungraded Gaussian prime
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves individual weights relative to the norm-five pair
"""

from collections import Counter
from fractions import Fraction as F
from itertools import combinations
from math import ceil
from pathlib import Path

from bank257 import PRIMES,ARMS,SIG,N,NOISE,U,parts,rows,width,members,point
from collect257 import noise,pilots,PATTERNS,disturb,borrow
from grade254 import check,load
from grade252 import score,LIMIT
from menu256 import code
from peel227 import mode,need,encoded,digest,lock,save

SOURCE = ("settle257.json","settle257.py","pilot257.json","sealed257.json","menu256.py",
          "bank257.py","collect257.py","grade257.py","cube254.py","grade252.py")


def features(y,expand=False):
    # A reusable span and the linear pilot statistics. No clean
    # differences, response labels or enrollment order enter the reader.
    z = [F(max(y)-min(y),U)]
    eps = [F(2*NOISE,U)]
    for p in PRIMES:
        count = 0 if p==73 else 2
        z.extend(parts(y,p,4)[count:3])
        eps.extend(width(r) for r in rows(p,4)[0][count:3])
    if expand:
        return [[int((v-e)*U//1),ceil((v+e)*U)] for v,e in zip(z,eps,strict=True)]
    return [v*U for v in z]


def splits(bounds):
    # A finite set of simple rational cuts. Reject any that split
    # a training uncertainty box currently present at the node.
    atoms = sorted({F(a,b) for b in (1,2,3,4,5,6,8,10,12,16,20,32)
                    for a in range(-4*b,4*b+1)},key=lambda q:(abs(q.numerator)+q.denominator,q))
    out = []
    for c in atoms:
        a,b = c.numerator,c.denominator
        for j in range(len(bounds[0])):
            mask = tuple(sum(1<<i for i,z in enumerate(bounds)
                          if (z[j][1]*b<a*U if left else z[j][0]*b>=a*U))
                         for left in (True,False))
            if 0 in mask:
                continue
            out.append((*mask,j,a,b))
    return out


def learn(active,labels,tests):
    groups = {q:sum(1<<i for i,v in enumerate(labels) if q==v) for q in sorted(set(labels))}
    def build(ids):
        for tag,v in groups.items():
            if not ids & ~v:
                return dict(action=tag)
        best = None
        for lt,ge,j,a,b in tests:
            l,r = lt&ids,ge&ids
            if not l or not r or l|r!=ids:
                continue
            # Weighted Gini impurity, then prefer shorter cut descriptions.
            nl,nr = l.bit_count(),r.bit_count()
            score = (sum((l&m).bit_count()**2 for m in groups.values())*nr+
                     sum((r&m).bit_count()**2 for m in groups.values())*nl)
            val = (-F(score,nl*nr),abs(a)+b,j,a,b)
            if best is None or val<best[0]:
                best = val,l,r
        if best is None:
            return dict(refuse=True)
        (_,_,j,a,b),l,r = best
        return dict(feature=j,cut=[a,b],left=build(l),right=build(r))
    return build(active)


def reach(node,box):
    if "action" in node:
        return {tuple(node["action"])}
    if "refuse" in node:
        return {None}
    a,b = node["cut"]
    lo,hi = box[node["feature"]]
    values = set()
    if lo*b<a*U:
        values |= reach(node["left"],box)
    if hi*b>=a*U:
        values |= reach(node["right"],box)
    return values


def cautious(bounds,tags,tests,book):
    # Use every single cut that honors the other 75 price labels,
    # including all cuts that tie on them. Require a nested dictionary.
    cheap,dear = sorted(book,key=lambda item:item[1])
    labels = sum(1<<i for i,t in enumerate(tags) if t==cheap)
    full = (1<<len(tags))-1
    answer = []
    for i,box in enumerate(bounds):
        active = full^(1<<i)
        good = []
        for left,right,j,a,b in tests:
            if (left|right)&active!=active or not (left&active and right&active):
                continue
            for l,r,x,y in ((left,right,cheap,dear),(right,left,dear,cheap)):
                if (l&active)==(labels&active):
                    good.append(dict(feature=j,cut=[a,b],left=dict(action=x),right=dict(action=y)))
        need(good,"No consistent rule")
        available = set().union(*(reach(t,box) for t in good))
        answer.append(dict(id=i,models=len(good),rules=good,guarded=dear in available,
                           ambiguous=len(available)>1,action=dear if dear in available else cheap))
    return answer


def price(data,p,k,use):
    # For a fixed setting it suffices to consider depths that
    # occur as a level threshold. Round others down to a breakpoint.
    costs = [r["cost"][str(p)] for r in data]
    levels = [{int(s):m[use] if m[use] is not None else 21 for s,m in t.items()} for t in costs]
    options = sorted({(s,d) for t in levels for s,d in t.items() if 0<d<=20})
    best = None
    for book in (book for n in range(1,k+1) for book in combinations(options,n)):
        assigned = [min(((s,d) for s,d in book if d>=t[s]),default=(0,21),
                        key=lambda q:q[::-1]) for t in levels]
        if max(d for s,d in assigned)>20:
            continue
        cost = sum(d for s,d in assigned)*N
        cand = cost,len(book),book,assigned
        if best is None or cand<best:
            best = cand
    need(best is not None,"No policy")
    return best[0],best[2],best[3]


def classify(r,p,actions):
    costs = r["cost"][str(p)]
    if None in actions:
        return "refuse"
    if any(b<costs[str(s)]["lower"] for s,b in actions):
        return "risk"
    return "safe" if all(costs[str(s)]["upper"] is not None and
                         costs[str(s)]["upper"]<=b for s,b in actions) else "open"


def tree_size(node):
    return 1+tree_size(node["left"])+tree_size(node["right"]) if "cut" in node else 0


def teach(data,pilot):
    bounds = [features(v,True) for v in pilot]
    tests = splits(bounds)
    full = (1<<len(data))-1
    out = {}
    for p in ARMS:
        # A legal pilot forcing purchase is needed even if the reader
        # decides on the fly whether to reuse that same pilot.
        for r in data:
            need(any(r["cost"][str(q)]["4"]["lower"]>=1 for q in members(p)),"Free exit")
        for k in (1,2,3):
            lo = price(data,p,k,"lower")[0]
            cost,book,tags = price(data,p,k,"upper")
            tree = learn(full,tags,tests)
            need(all(reach(tree,x)=={t} for x,t in zip(bounds,tags,strict=True)),"No robust fit")
            need(lo<=cost,"Brackets")
            # Structural sensitivity check. Keep fixed dictionary,
            # remove the test item's assignment when fitting all cuts.
            cases = []
            for i,r in enumerate(data):
                t = learn(full^(1<<i),tags,tests)
                act = reach(t,bounds[i])
                cases.append(dict(id=i,status=classify(r,p,act),optimal=act=={tags[i]},
                                  actions=sorted(act,key=str)))
            out[f"{p}.{k}"] = dict(lower=lo,upper=cost,dictionary=book,assigned=tags,
               coder=code(tags),tree=tree,nodes=tree_size(tree),hold=cases,
               generalization=dict(Counter(v["status"] for v in cases)),
               optimal=sum(v["optimal"] for v in cases))
    plan = out["0.2"]
    guard = cautious(bounds,plan["assigned"],tests,plan["dictionary"])
    for r,g in zip(data,guard,strict=True):
        g["status"] = classify(r,0,set(plan["dictionary"]) if g["ambiguous"] else {g["action"]})
        # At a hard point, an ambiguous union *always* buys the dearer
        # item when at least one rule demands it across the whole box.
        if any(reach(t,bounds[r["id"]])=={g["action"]} for t in g["rules"]):
            g["status"] = classify(r,0,{g["action"]})
    return dict(plans=out,bounds=bounds,cut_count=len(tests),guard=guard,
                conservative=sum(g["action"][1] for g in guard)*N)


def replay(data,prices):
    v = load("sealed257.json")["fresh"]
    clean = {4:load("pilot257.json")["tapes"],5:v["5"],6:v["6"]}
    answer = []
    for i,k,y in pilots():
        z = features(y)
        need(all(l<=a<=h for a,(l,h) in zip(z,prices["bounds"][i],strict=True)),"Pilot bound")
        actions = {}
        paid = {}
        for label,rule in prices["plans"].items():
            p = int(label.split(".")[0])
            options = reach(rule["tree"],[(a,a) for a in z])
            need(len(options)==1,"Not a decision")
            s,b = opt = options.pop()
            need(opt==tuple(rule["assigned"][i]),"Changed cost")
            actions[label] = opt
            name = f"{s}.{b}"
            if name not in paid:
                tape = disturb(clean[s][i],noise(f"final/{i}/{k}"),b)
                paid[name] = borrow(tape,s,PRIMES)
            est = paid[name]["ordered"]
            for q in members(p):
                result = score(est[str(q)],data[i]["truth"][str(q)])
                need(result["state"]=="pass" and result["worst"]<=LIMIT,"Price replay")
        guard = prices["guard"][i]
        act = set().union(*(reach(t,[(a,a) for a in z]) for t in guard["rules"]))
        s,b = max(act,key=lambda q:q[1])
        need(b<=guard["action"][1],"Guard budget")
        label = f"{s}.{b}"
        if label not in paid:
            paid[label] = borrow(disturb(clean[s][i],noise(f"final/{i}/{k}"),b),s,PRIMES)
        need(all(score(pair,data[i]["truth"][p])["state"]=="pass"
                 for p,pair in paid[label]["ordered"].items()),"Guard replay")
        answer.append(dict(id=i,key=k,actions=actions,guard=[s,b],observations=paid))
    need(len(answer)==len(PATTERNS)*76,"Missing pilot")
    return answer


if __name__=="__main__":
    write = mode()
    src = {f:digest(lock(f)) for f in SOURCE}
    src["menu257.py"] = digest(Path(__file__).read_bytes())
    result = load("settle257.json")
    check(result["inputs"])
    plan = teach(result["rows"],load("pilot257.json")["tapes"])
    for label,v in plan["plans"].items():
        print(label,v["lower"],v["upper"],v["dictionary"],v["nodes"],v["coder"]["bits"],
              v["generalization"],v["optimal"],flush=True)
    scorecard = replay(result["rows"],plan)
    save("menu257.json",encoded(dict(inputs=src,schedule=plan,records=scorecard)),write)
