"""Analyst diagnostics AFTER scoring. Neither repair is a training input.

FRAME: bridge
CONSTRUCTION INPUTS: clock alphabet, unresolved public row families, three-site grammar, paid calibration replies, miniature labelled families and tariffs
VERIFICATION INPUTS: locked choices, hidden responses, all offsets, complete substitution balls, distinct rivals and restoration
CARRIER: catalytic_tape
REPRO: python -B run72.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, which phase symmetries can a reader learn to preserve or break
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic calibration and single-fault deployment using a reversible neural register
"""
from collections import Counter
from itertools import combinations,permutations

from audit72 import distance,records
from worlds72 import cases,panel
from grade72 import physical
from deploy71 import prepare,design


def scaffold(task):
    # Recognize the panel from its public rows. No device reads.
    q = task["q"]
    rows = task["x"]
    defects = {}
    clean = set()
    for a in rows:
        base,count = Counter(a).most_common(1)[0]
        if count==8:
            clean.add(base)
            continue
        if count!=7:
            return None
        k, = [i for i,x in enumerate(a) if x!=base]
        delta = (a[k]-base)%q
        if defects.setdefault(k,delta)!=delta:
            return None
    if len(defects)!=3 or len(clean)!=q:
        return None
    fixed = sorted(set(range(8))-set(defects))
    wires = [[1,*abc] for abc in list(combinations(fixed,3))[:3]]
    # Old contacts must notice each of the two relevant single-site
    # changes. Check every shifted background, including zero.
    def sees(abc,spot):
        for x in range(q):
            i,j,k = [(x+defects[spot])%q if a==spot else x for a in abc]
            if task["t"][q*q*i+q*j+k]==x:
                return False
        return True
    for a,b in combinations(sorted(defects),2):
        for order in permutations([a,b,fixed[0]]):
            if sees(order,a) and sees(order,b):
                wires.append([0,*order])
                break
        else:
            return None
    return wires


def flip(task,device,f):
    # Test every single branch exchange at one node of the binary tree.
    q = task["q"]
    u,g = device
    assert q==16
    z = [(x+y)%q for x,y in zip(u,f,strict=True)]
    base = prepare(task)
    successes = []
    tested = events = 0
    for depth in range(4):
        m = 1<<depth
        for node in range(m):
            v = [a^m if a%m==node else a for a in z]
            assert all(len({(a+b*r)%q for a,b in zip(v,g,strict=True)})==q for r in range(q))
            revised = [(a-b)%q for a,b in zip(v,u,strict=True)]
            channel = [[(v[t]+g[t]*(t+d))%q for d in range(q)] for t in range(q)]
            path = design(base,channel)
            check = physical(task,device,revised,path)
            assert distance(task,device,revised,path["actions"])==check["ok"]
            tested += 1
            events += check["events"]
            if check["ok"]:
                successes.append((depth,node,check["contacts"]))
    return tested,successes,events


def replay():
    _,_,plans,scores = records()
    stats = Counter()
    families = set()
    for (key,device),v,s in zip(cases(),plans["rows"],scores["full"],strict=True):
        if not s["possible"]:
            continue
        f = v["reader"]["program"]
        task = panel(key)
        actions = scaffold(task)
        assert actions is not None
        assert distance(task,device,f,actions)
        check = physical(task,device,f,dict(actions=actions,ok=1))
        stats.update(plans=1,events=check["events"],contacts=check["contacts"])
        families.add((task["q"],key[-1]))
        if not s["arms"]["free"]["ok"]:
            print("miss",key,"wiring alone",actions,check)
            print("tree exchanges",flip(task,device,f))
    print("six contacts",len(families),"panels",dict(stats))
    # A legal translation-covariant, idempotent ternary that reports
    # only its first argument can never see two distinct changed sites.
    bad = dict(task,t=[i for i in range(task["q"]) for _ in range(task["q"]**2)])
    assert scaffold(bad) is None
    print("first-site projection refused")


if __name__=="__main__":
    replay()
