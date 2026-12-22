"""Grade the frozen mask obligations and construct shortest merger paths.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify290.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 test common labels with an independently calibrated spatial reader
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: seed-only numerical cosine waves and synthetic digitization
"""
from collections import deque, Counter
from itertools import combinations
from pathlib import Path
import json

from design282 import check, pin, save
from exchange289 import common, blocks
from audit289 import unpack, relation

PINS = {"spatial290.json":"b9c9e9fa2ee1c732808162872c5f19b352a5039c5f5c2cf1ab1076a510c36213",
        "cross289.json":"5163a019f4838e270fe2fe4110aec0577c8e151a69ac50a3c556c4f32349fe23",
        "audit289.json":"9efeb941d7a66da832ee47b1f6d6b1b851bd0802b5f89bd824d3436872d544b8"}
ACTIONS = ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2))


def decode(a,b,scale):
    # Exact in units of 1/(2*(100*scale)^2).
    q = 100*scale
    boxes = [tuple(99*l+h for l,h in zip(x["box"],y["box"],strict=True))
             for x,y in zip(a,b,strict=True)]
    entries = []
    for k,(i,j) in enumerate(ACTIONS):
        products = [x*y for x in boxes[i] for y in boxes[j]]
        if i==j and boxes[i][0]<=0<=boxes[i][1]:
            products.append(0)
        u,v = boxes[3+2*k:5+2*k]
        lo = (u[0]+v[0]+(i==j)*q)*q-2*max(products)
        hi = (u[1]+v[1]+(i==j)*q)*q-2*min(products)
        check(lo<=hi and (i!=j or hi>=0),"variance")
        entries.append((lo,hi))
    return entries


def mask(entries):
    return sum(1<<k for k,(l,h) in enumerate(entries) if l>0 or h<0)


def path(primary,ids,old,new,start,end,tag):
    """Each hop has a common observed symbol at two actual candidates."""
    pending = deque([(start,[])])
    seen = {start}
    while pending:
        i,steps = pending.popleft()
        if i==end:
            return steps
        for j in ids:
            if j in seen:
                continue
            opts = [(x,"old","old") for x in old[i]&old[j]]
            if new[i]==new[j]:
                opts.append((new[i],"new","new"))
            if not tag:
                if new[i] in old[j]:
                    opts.append((new[i],"new","old"))
                if new[j] in old[i]:
                    opts.append((new[j],"old","new"))
            if opts:
                seen.add(j)
                letter,left,right = min(opts)
                pending.append((j,steps+[[primary[i],primary[j],letter,left,right]]))
    return []


def grade(p,prior,rows,scale,expected):
    pairs = p["pairs"]
    keys = list(map(tuple,p["public"]))
    n = len(keys)
    old = [set() for _ in pairs]
    for view in p["views"].values():
        for support,t in zip(old,unpack(view,n,722),strict=True):
            support.update(t)
    before = [sorted(t) for t in old]
    labels = common(keys,before)
    check(labels==prior["labels"]==relation(keys,before)[1],"previous closure")
    targets = [(i,j) for i,j,d,h,g,k in prior["distinctions"] if g]
    rebuilt = [(i,j) for i,j in combinations(range(n),2) if keys[i]==keys[j] and
               p["original"][i]!=p["original"][j] and labels[i]!=labels[j]]
    check(sorted(targets)==rebuilt and len(targets)==expected,"frozen obligations")
    observed = [decode(rows[a],rows[b],scale) for a,b in pairs]
    new = list(map(mask,observed))
    failures = sum(int((lo>0)-(hi<0) not in (0,s))
                   for u,k in zip(observed,keys) for (lo,hi),s in zip(u,[1,1,1,*k[1:]],strict=True))
    # Keep the original sign information public. Never split K using a new answer.
    fresh = common(keys,[[m] for m in new])
    def augmented(columns):
        return [r+[t] for r,t in zip(before,columns,strict=True)]
    check(common(keys,augmented([r[0] for r in before]))==labels,"reinsertion")
    collapsed = common(keys,augmented([0]*n))
    check(all(collapsed[i]==collapsed[j] for i,j in targets),"constant reply")
    tagged = common(keys,augmented([m+64 for m in new]))
    union = [s.copy() for s in old]
    snapshots = tuple(map(frozenset,union))
    try:
        for s,m in zip(union,new,strict=True):
            s.add(m)
        pooled = common(keys,union)
        direct = [frozenset(s) for s in union]
        check(pooled==relation(keys,union)[1],"closure replay")
    finally:
        for s,m,t in zip(union,new,snapshots,strict=True):
            if m not in t:
                s.discard(m)
    check(tuple(map(frozenset,union))==snapshots,"loan return")

    groups = blocks(keys)
    lookup = {(keys[i],m):labels[i] for i in range(n) for m in old[i]}
    status = []
    for i,m in enumerate(new):
        prior_label = lookup.get((keys[i],m))
        status.append("novel" if prior_label is None else
                      "same" if prior_label==labels[i] else "conflict")
    def extendable(labels_after):
        return sum(len({labels_after[i] for i in g})==len({labels[i] for i in g})
                   for g in groups)
    obligations = []
    for i,j in targets:
        g = next(g for g in groups if i in g)
        item = dict(first=pairs[i],second=pairs[j],masks=[new[i],new[j]],
                    fresh=fresh[i]!=fresh[j],disjoint=direct[i].isdisjoint(direct[j]),
                    tagged=tagged[i]!=tagged[j],pooled=pooled[i]!=pooled[j])
        for k in ("tagged","pooled"):
            witness = path(pairs,g,old,new,i,j,k=="tagged")
            check(bool(witness)!=item[k],"independent reachability")
            item[k+"_path"] = witness
        check(not item["pooled"] or item["disjoint"] and item["tagged"],"monotone")
        obligations.append(item)
    stats = {k:sum(t[k] for t in obligations) for k in ("fresh","disjoint","tagged","pooled")}
    stats.update(targets=len(targets),context_count=len(groups),
                 extend_tagged=extendable(tagged),extend_pooled=extendable(pooled),
                 contexts_with_labels=sum(len({labels[i] for i in g})>1 for g in groups),
                 paths=Counter(len(t["pooled_path"]) for t in obligations),
                 decoder=Counter(status),sign_conflicts=failures,old_components=len(set(labels)),
                 tagged_components=len(set(tagged)),pooled_components=len(set(pooled)))
    print(stats)
    return dict(stats=stats,pairs=pairs,new=new,entries=observed,old_labels=labels,
                tagged_labels=tagged,pooled_labels=pooled,decoder=status,obligations=obligations)


def run():
    check(all(pin(p)==h for p,h in PINS.items()),"sealed inputs")
    data,cross,audit = (json.loads(Path(f).read_bytes()) for f in PINS)
    check(all(pin(f)==h for f,h in data["inputs"].items()),"calibration")
    check(data["passed"]==76 and [x["id"] for x in data["rows"]]==list(range(76)),"levels")
    scale = data["scale"]
    rows = [x["channels"] for x in data["rows"]]
    false = sum(mask(decode(r,r,scale)).bit_count() for r in rows)
    check(false==0,"pure calibration")
    print("single exclusions",false)
    panels = [grade(p,a,rows,scale,n) for p,a,n in
              zip(cross["panels"],audit["panels"],(20,45),strict=True)]
    save("transfer290.json",dict(inputs=PINS,denominator=2*(100*scale)**2,
                                 false_exclusions=false,panels=panels))


if __name__=="__main__":
    run()
