"""Choose frames with the frozen program set, then test all predictions by traversing the actual trees.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B test_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks
"""
from collections import Counter
from hashlib import sha256
from random import Random
import json
import sys

from infer_rule import ROOT,check,scalar,save

RULE = "8c711743e3c5db3152f194a1c966c46b8a4663bf5c2ab94aaa90d236d1b19396"
OLD = "3aa691396478ed8f5042218a4bdd22d97d5c1fb217b4228ae0f51c60494aecce"


def checked(path,pin):
    raw = path.read_bytes()
    check(sha256(raw).hexdigest()==pin,"Unpinned input")
    return json.loads(raw)


def interaction(r,rule):
    n = 4**r
    tables = {tuple(w^scalar(f,r,w) for w in range(n)) for f in rule["exact"]}
    check(len(tables)==1,"Programs disagree")
    partner, = tables
    check(all(partner[t]==j for j,t in enumerate(partner)),"Nonreciprocal predictions")
    return [(j,t) for j,t in enumerate(partner) if j<t]


def draw(rng,r,width):
    occupied = {0}
    out = []
    while len(out)<width:
        x = rng.randrange(1,1<<r)
        if x not in occupied:
            occupied |= {j^x for j in occupied}
            out.append(x)
    return out


def tasks(r):
    rng = Random(917170000+r)
    n = 4**r
    for kind in ("and","three","table"):
        for j in range(32):
            if kind=="table":
                task = rng.getrandbits(n)
            else:
                masks = draw(rng,2*r,2 if kind=="and" else 6)
                offsets = [rng.randrange(2) for x in masks]
                task = 0
                for w in range(n):
                    terms = [((w&x).bit_count()+b)&1 for x,b in zip(masks,offsets,strict=True)]
                    task |= (sum(a*b for a,b in zip(terms[::2],terms[1::2],strict=True))%2)<<w
            yield kind,j,task,draw(rng,r,r)


def move(r,basis):
    vs = [0]
    for k in basis:
        vs.extend([v^k for v in vs])
    check(len(set(vs))==1<<r,"Singular frame")
    return [i+(j<<r) for j in vs for i in vs]


def options(r,random):
    axes = [1<<i for i in range(r)]
    yield axes
    for i in range(r):
        for j in range(r):
            if i!=j:
                frame = axes[:]
                frame[i] ^= frame[j]
                yield frame
    yield random


def select(r,rule,base):
    edges = interaction(r,rule)
    data = []
    for kind,j,task,random in tasks(r):
        estimates = []
        for basis in options(r,random):
            mapping = move(r,basis)
            changed = sum(((task>>mapping[x])^(task>>mapping[y]))&1 for x,y in edges)
            estimates.append(base+rule["weight"]*changed)
        pick = estimates.index(min(estimates))
        data.append(dict(kind=kind,index=j,task=hex(task),random=random,pick=pick,prices=estimates))
    return dict(rank=r,edges=len(edges),reference=base,estimates=data)


def direct(tree,task,basis):
    # Independently expand each request on all signed hypotheses.
    # A route is constant on a family exactly when the traversal
    # can stop there. Restore the borrowed bit register.
    r = tree["rank"]
    n = 4**r
    width = n//4
    loan = (1<<(2*n))//5
    before = sha256(loan.to_bytes(width,"little")).digest()
    signal = 0
    for w in range(n):
        new = 0
        for i,d in enumerate(basis):
            if w>>i&1:
                new ^= d
            if w>>(i+r)&1:
                new ^= d<<r
        signal |= (1 if task>>new&1 else 2)<<(2*w)
    meter = 0
    for turn in range(2):
        meter ^= loan
        loan ^= signal
        meter ^= loan
        if not turn:
            pending = [0]
            paid = 0
            while pending:
                nd = tree["nodes"][pending.pop()]
                live = int(nd["family"],16)
                if meter&live not in (0,live):
                    paid += live.bit_count()
                    pending.extend(k for k in nd["next"] if k is not None)
        loan ^= signal
    check(not meter and sha256(loan.to_bytes(width,"little")).digest()==before,"Restoration")
    return paid


def verify(block,tree):
    r = block["rank"]
    stats = {}
    for row in block["estimates"]:
        truth = [direct(tree,int(row["task"],16),b) for b in options(r,row["random"])]
        check(row["prices"]==truth and truth[row["pick"]]==min(truth),"Wrong price")
        costs = stats.setdefault(row["kind"],Counter())
        best = min(truth)
        costs.update(dict(trials=1,bills=len(truth),selected=best,identity=truth[0],
                          random=truth[-1],gain=truth[0]-best,better=int(best<truth[0]),
                          beat_random=int(best<truth[-1]),random_selected=int(row["pick"]==len(truth)-1)))
    print(r,block["edges"],{k:dict(s) for k,s in stats.items()},flush=True)
    return stats


def run(write):
    rule = checked(ROOT/"rule.json",RULE)
    packet = checked(ROOT.parent/"learning_when_to_stop"/"first.holo",OLD)
    trees = [b["tree"] for b in packet["geometry"]["coordinates"]["data"]["blocks"]]
    del packet
    check([t["rank"] for t in trees]==[4,5],"Missing tree")
    blocks = []
    for t in trees:
        r = t["rank"]
        base = direct(t,0,[1<<i for i in range(r)])
        blocks.append(select(r,rule,base))
    predictions = sha256(json.dumps(blocks,sort_keys=True).encode()).hexdigest()
    print("Predicted",predictions,flush=True)
    stats = [verify(b,t) for b,t in zip(blocks,trees,strict=True)]
    save("prediction.json",dict(program=RULE,trees=OLD,predictions=predictions,blocks=blocks,
                                 stats=stats),write)


if __name__=="__main__":
    check(sys.argv[1:] in (["check"],["record"]),"Use check or record")
    run(sys.argv[1]=="record")
