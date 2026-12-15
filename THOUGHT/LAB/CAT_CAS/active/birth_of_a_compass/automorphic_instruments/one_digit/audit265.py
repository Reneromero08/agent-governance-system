"""Verify proofs by set incidence alone and separately check fresh wave oppositions.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh audit265.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 isolate every recoverable finite wave zero from log magnitudes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: conditional calibration on 76 archived numerical Picard levels
OFF-FRAME: resolves locations for finite waves under bounded observation error
"""

from collections import Counter
from judge265 import integer,evaluate,Frame
from grade254 import load,check
from peel227 import need,mode,lock,encoded,digest,save
from whole265 import families
from core265 import SRC as BASE

SRC = BASE+("core265.json","audit265.py","attack265.py","attack265.json")


def support(groups,p):
    # Leave out search, branch order, pivot choice and claimed depths.
    # Every child is an earlier proved absolute demand on its own union.
    need(p["status"]=="proof" and digest(encoded(groups))==p["groups"],"Wrong bank")
    masks = []
    for g in groups:
        m = 0
        for j in g:
            need(0<=j<10240,"Range")
            m |= 1<<j
        need(m and m.bit_count()==len(g),"Set")
        masks.append(m)
    spans,depths = [],[]
    for i,(root,*children) in enumerate(p["nodes"]):
        need(0<=root<len(groups),"Reference")
        union = common = masks[root]
        depth = 1
        for j in children:
            need(0<=j<i,"Acyclic")
            common &= spans[j]
            union |= spans[j]
        if children:
            need(common==0,"Uncovered branch")
            depth = 1+min(depths[j] for j in children)
        spans.append(union)
        depths.append(depth)
    idx = p["root"]
    need(idx==len(depths)-1 and depths[idx]==p["depth"],"Incomplete proof")
    todo,seen = [idx],set()
    while todo:
        i = todo.pop()
        if i not in seen:
            seen.add(i)
            todo.extend(p["nodes"][i][1:])
    used = {p["nodes"][i][0] for i in seen}
    return dict(lower=depths[idx],used=len(used),omitted=len(groups)-len(used),
                support=spans[idx].bit_count(),reachable=len(seen),
                nodes=len(depths),profile=Counter(depths),reduced=4*len(used)<=3*len(groups))


def oppose(A,f,t):
    def grade(q):
        if q is None:
            return None
        r,v = evaluate(f,A,q)
        need(set(t["ids"]).isdisjoint(r),"Unpaid site")
        return v
    old = grade(t["old"]["candidate"])
    choices = [grade(p.get("q")) for p in t["energy"]]
    j = t["chosen"]
    pick = choices[j] if j is not None else None
    s = dict(old=old["size"] if old else None,compact=pick["size"] if pick else None,
             both=bool(old and pick and old["ok"] and pick["ok"]),
             gain=old["size"]-pick["size"] if old and pick else None)
    return dict(maximum=old,proofs=choices,pick=j,summary=s)


def run():
    old,p,t = [load(k+"265.json") for k in ("whole","core","attack")]
    for item in (old,p,t):
        check(item["inputs"])
    banks = families()
    top = {}
    for name,bank in banks.items():
        a = old["arms"][name]["answer"]
        need(len(a)==len(set(a)) and all(set(r).intersection(a) for r in bank),"Schedule")
        top[name] = len(a)
    need(old["arms"]["active"]["answer"]==t["ids"],"Binding")
    v = support(banks["active"],p)
    need(v["lower"]==top["active"] and top["initial"]==top["uniform"]==6,"Equality")
    f = Frame()
    q = oppose(integer(f),f,t)
    print("Direct proof",v,top,q["summary"],flush=True)
    return dict(core=v,upper=top,challenge=q)


if __name__=="__main__":
    write = mode()
    src = {k:digest(lock(k)) for k in SRC}
    save("audit265.json",encoded(dict(inputs=src,**run())),write)
