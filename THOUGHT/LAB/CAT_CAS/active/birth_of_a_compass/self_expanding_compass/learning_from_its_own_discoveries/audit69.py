"""Independent replay of the physical version sets and paired decision criteria.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved public families, permitted site tuples, response alphabet, inherited reader and priced bench replies
VERIFICATION INPUTS: sealed transfer chains, unseen laws and presentations, all rotations and substitutions, rival readers, costs and rollback
CARRIER: catalytic_tape
REPRO: python -B run69.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can an acquired measurement help the machine make its own next discovery
BRANCH_STATUS: OPEN
OFF_MOONSHOT: controlled finite instruments with discrete phase and a reversible neural register
"""
from collections import Counter
from hashlib import sha256
from itertools import product
import numpy as np
from chambers69 import P,ORDER,bench
from tally69 import FIXED,records,loss,price


def fingerprint(data):
    return sha256(data).hexdigest()


def physical():
    # Construct the law space through the physical simulator. No import
    # of the learner, ranking rules, family builder, or response grammar.
    roots = {}
    by_first = {}
    all_laws = set()
    for s in P:
        for q in P:
            if q[0]:
                continue
            op = bench((q,s))
            roots[fingerprint(op)] = op
            group = {bench((q,s),z) for z in product(ORDER,range(2),range(4),range(2))}
            by_first[op] = group
            all_laws.update(group)
    assert len(roots)==144 and len(all_laws)==3872
    return roots,by_first,{fingerprint(row):row for row in all_laws}


def replay(item,truth,catalog,subset,cap,cost):
    if "trial" not in item:
        return
    trial = item["trial"]
    keep = set(catalog)
    asked = set()
    for j,y,size,local in trial["trace"]:
        assert len(keep)>1 and j not in asked and truth[j]==y
        asked.add(j)
        keep = {row for row in keep if row[j]==y}
        assert len(keep)==size and len(keep&subset)==local
    assert len(asked)<=cap and truth in keep
    assert trial["remain"]==len(keep)
    if len(keep)==1:
        assert item["prediction"]==truth.hex()
    else:
        assert "prediction" not in item and len(asked)==cap
    cost.update(dialogues=1,replies=len(asked),certified=int(len(keep)==1))


def compare(rows):
    keys = ["student","erased","minimax","random","switched",*FIXED[2:]]
    def total(key,rows):
        return sum(loss(b,r,key) for _,b,r in rows)
    def wins(key,rows):
        return sum(r["arms"][key]["ok"] for _,_,r in rows)
    gates = []
    for f in ("ports","groups"):
        sample = [row for row in rows if row[2]["family"]==f]
        assert len(sample)==24
        for key in keys[1:5]:
            gates.append(wins("student",sample)>=wins(key,sample) and
                         total("student",sample)<total(key,sample))
    costs = {key:total(key,rows) for key in keys}
    harder = all(costs["student"]<costs[k] and wins("student",rows)>=wins(k,rows)
                 for k in keys if k not in ("student","random","switched"))
    print("costs",costs,"first-page-only best",min((costs[k],k) for k in keys[5:]))
    print("by calibration count",Counter((price(b["arms"]["erased"]),
                                            price(b["arms"]["student"])) for _,b,r in rows))
    return all(gates),harder


def main():
    image,rows = records()
    roots,children,space = physical()
    assert len(rows)==48
    first = set(roots.values())
    second = set(space.values())
    count = Counter()
    evidence = []
    for i,(a,b,r) in enumerate(rows):
        assert i==r["i"]
        f,t = roots[a["law"]],space[b["law"]]
        replay(a["response"],f,first,set(),10,count)
        branch = children[f]
        examples = sorted(y for y in branch if sha256(y).digest()[0]<128)
        assert t in branch and t not in examples
        lesson = a["response"].get("lesson")
        if lesson:
            assert lesson["examples"]==fingerprint(b"".join(examples))
            assert min(lesson["scores"])[-1]==lesson["policy"]
            assert b["arms"]["student"]["mode"]==FIXED[lesson["policy"]]
        wrong = rows[(i+1)%len(rows)][0]
        alternative = children[roots[wrong["law"]]] if wrong["pages"] else set()
        for name,out in b["arms"].items():
            prior = branch if a["pages"] else set()
            if name in ("erased","minimax","random"):
                prior = set()
            if name=="switched":
                prior = alternative
            replay(out,t,second,prior,12,count)
        active = b["arms"]["student"]
        if lesson:
            picked = active["mode"]
            frozen = b["arms"]["erased" if picked=="uniform" else picked]
            assert [z[:3] for z in active["trial"]["trace"]]==[
                z[:3] for z in frozen["trial"]["trace"]]
            assert active.get("plan")==frozen.get("plan")
        assert r["arms"]["student"]["status"]!="false law"
        for name,out in b["arms"].items():
            if name!="repeat" and out.get("plan",{}).get("ok"):
                assert r["arms"][name]["ok"]
        if b.get("pages"):
            assert b["transfer"]["prediction"]==active["prediction"]
            assert b["adequate"]["skip"]==1
        s = r["stress"]["site"]
        other = bytearray(t)
        other[s] = (other[s]+1)%4
        assert bytes(other) not in second and fingerprint(other)==r["stress"]["other"]
        assert all(other[j]==v for j,v,*_ in active["trial"]["trace"])
        count.update(first_ok=r["first"]["ok"],practice=len(examples),
                     prior_pool=len(branch),switched_contains=int(t in alternative),
                     retained=r.get("retain",{}).get("ok",0),changed=int(t not in alternative))
        ok = r["first"]["ok"] and r["arms"]["student"]["ok"]
        extra = ok and all(r.get(q,{}).get("ok",0) for q in ("retain","transfer","adequate"))
        count.update(chain=int(ok),complete=int(extra))
        evidence.append(not any(r[k]["required"]["ok"] for k in ("a","b","c"))
                        and all(r[k]["clean"]["ok"] for k in ("b","c")))
        for name in ("first","transfer","retain","adequate"):
            assert r.get(name,{}).get("status")!="false law"
    costs,better = compare(rows)
    print("counts",dict(count))
    print("all pre-change channels reliable",all(r["b"]["clean"]["ok"] and
          r["c"]["clean"]["ok"] for _,_,r in rows))
    print("aliases",sum(evidence),"protected",image["charges"]["protected"])
    print("primary",all(evidence) and count["complete"]>=43 and costs,"policy",better)


if __name__=="__main__":
    main()
