"""Infer an interaction model of the inherited stopping costs from integer bills only.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B pilot_effects.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer missing interactions by perturbing tasks and observing the inherited controller's response costs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible software query trees with public hypothetical tasks
"""
from hashlib import sha256
from pathlib import Path
from random import Random
import json
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"learning_when_to_stop"))
from decision_memory import previous,reopen
from cost_pilot import check,measure,plan,states
from introspect_cost import STOPS
from tree_memory import digest,ident,pack

PARENT = "fe6f52de62ce1649214af662e979144cb1bda2d2552ed0dc8428bcb236415767"


def outputs(marked,n,loan):
    # The signed task toggles the assignment for each marked world.
    # Compute from an arbitrary register and clear it and the meter.
    size = (n+7)//8
    old = sha256(loan.to_bytes(size,"little")).digest()
    meter = 0
    for turn in range(2):
        meter ^= loan
        loan ^= marked
        meter ^= loan
        if not turn:
            labels = [((j&1)^(meter>>(j//2)&1),) for j in range(2*n)]
        loan ^= marked
    check(not meter and sha256(loan.to_bytes(size,"little")).digest()==old,"Dirty counter")
    return labels,old.hex()


def instrument(tree,mode):
    n = 4**tree["rank"]
    observed = {}
    def bill(subset):
        check(0<=subset<1<<n,"Invalid task")
        if subset not in observed:
            rng = Random(f"receipt/{n}/{subset}")
            labels,pre = outputs(subset,n,rng.getrandbits(n))
            paid,errors = measure(tree,labels,mode)
            check(not errors,"Incorrect transfer")
            observed[subset] = [paid,pre]
        return observed[subset][0]
    return bill,observed


def infer(n,bill):
    # Only an oracle for the total price of a binary task is visible.
    base = bill(0)
    effects = [bill(1<<j)-base for j in range(n)]
    full = (1<<n)-1
    residual = bill(full)-base-sum(effects)
    if min(effects)<0 or not residual:
        return dict(status="outside",reason="no positive interaction witness")
    support = [i for i,v in enumerate(effects) if v]
    edges = []
    while support:
        j = support.pop(0)
        weight = effects[j]
        viable = [k for k in support if effects[k]==weight]
        if not viable:
            return dict(status="outside",reason="unmatched",index=j)
        while len(viable)>1:
            p = len(viable)//2
            group = sum(1<<i for i in viable[:p])
            change = bill(group|(1<<j))-bill(group)
            if abs(change)!=weight:
                return dict(status="outside",reason="nonbinary effect",index=j,
                            group=group,expected=weight,actual=change)
            viable = viable[:p] if change<0 else viable[p:]
        k, = viable
        if bill((1<<j)|(1<<k))!=base:
            return dict(status="outside",reason="residual",left=j,right=k)
        edges.append([j,k,weight])
        support.remove(k)
    return dict(status="candidate",base=base,additive_error=residual,edges=edges)


def estimate(model,marked):
    return model["base"]+sum(cost for i,j,cost in model["edges"]
                             if (marked>>i^marked>>j)&1)


def audit(tree):
    # No queries to the learner. Each node costs its cardinality
    # exactly if the desired outputs across that family disagree.
    # Once a parent is constant all descendants are constant too.
    constant = 0
    terms = {}
    for node in tree["nodes"]:
        if "act" not in node:
            continue
        xs = list(states(int(node["family"],16)))
        worlds = sorted({x//2 for x in xs})
        if len(worlds)<len(xs):
            constant += len(xs)
        else:
            check(len(xs)==2 and xs[0]%2==xs[1]%2,"Unsupported family")
            key = tuple(worlds)
            terms[key] = terms.get(key,0)+len(xs)
    return constant,sorted([i,j,c] for (i,j),c in terms.items())


def independent(tree):
    n = 4**tree["rank"]
    full = (1<<(2*n))-1
    mask = full//3
    # Expand task bits to both wirings. This evaluator traverses
    # the original tree for every requested test function.
    nodes = [(int(nd["family"],16),[j for j in nd.get("next",[]) if j is not None])
             for nd in tree["nodes"]]
    def price(marked):
        values = (mask<<1)^sum(3<<(2*j) for j in states(marked))
        paid = 0
        live = [0]
        while live:
            family,children = nodes[live.pop()]
            if values&family not in (0,family):
                paid += family.bit_count()
                live.extend(children)
        return paid
    return price


def control(n):
    # A different legal decision tree in a supplied abstract control
    # vocabulary: first expose h, then the digits of the world index.
    def quote(subset):
        def walk(group):
            if subset&group in (0,group):
                return 0
            s = group.bit_count()
            m = ((1<<(s//2))-1) * (group&-group)
            return s+walk(m)+walk(group^m)
        return 2*n+2*walk((1<<n)-1)
    return quote


def evaluate(r,program,mode):
    tree = plan(r,program)
    bill,observed = instrument(tree,mode)
    n = 4**r
    model = infer(n,bill)
    check(model["status"]=="candidate","No candidate")
    # Freeze before inspecting internal nodes or held-out prices.
    fingerprint = ident([model,list(observed.items())])
    constant,edges = audit(tree)
    check((model["base"],model["edges"])==(constant,edges),"Bad interaction model")
    evaluator = independent(tree)
    rng = Random(917003000+r)
    tests = (range(1<<n) if r<=2 else
             sorted({rng.getrandbits(n) for _ in range(4096)}))
    unseen = 0
    for task in tests:
        if task in observed:
            continue
        unseen += 1
        check(evaluator(task)==estimate(model,task),"Counterexample")
    check(all(estimate(model,k)==v[0] for k,v in observed.items()),"Failed training task")
    negative = infer(n,control(n))
    check(negative["status"]=="outside","Control wrongly accepted")
    print("worlds",n,"bills",len(observed),"edges",len(edges),"fresh",unseen,
          "control",negative["reason"],flush=True)
    return dict(worlds=n,model=model,probes=len(observed),fingerprint=fingerprint,
                log=list(observed.items()),unseen=unseen,control=negative,tree=ident(tree))


def run(write):
    body,program = reopen(PARENT)
    mode = STOPS[program[0]]
    old = previous()[1]
    data = dict(parent=PARENT,reader=body["native"],stop=mode,old=old,
                studies=[evaluate(r,old,mode) for r in (1,2,3)])
    raw = pack(data)+b"\n"
    path = ROOT/"pilot.json"
    if write:
        with path.open("xb") as stream:
            stream.write(raw)
    check(path.read_bytes()==raw,"Pilot replay failed")
    print("pilot.json",len(raw),digest(raw))


if __name__=="__main__":
    check(sys.argv[1:] in (["check"],["record"]),"Use check or record")
    run(sys.argv[1:]==["record"])
