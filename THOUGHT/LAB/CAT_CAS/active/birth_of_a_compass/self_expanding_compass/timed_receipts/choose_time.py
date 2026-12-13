"""Plan one-bit measurements from a controller's public search and precommit to all resulting families.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, find an informative instant inside a provably cheapest service with a constant total
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with one additional bit from a depth counter
"""
from collections import Counter
from itertools import combinations
from pathlib import Path
from random import Random
import sys

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/"extending_the_probe"))
from bind_extension import model,prior
from edit_memory import check,cli,digest,ident,open_record,pack,reopen
from fast_tree import build,previous
from geometry import envelope,transition

PARENT = "3df184eb3b758e958b06164a95e6788f6e7aeb9d68e7697a410b7cacc4ade9f1"
KIND = "compass.one_timed_bit.v1"


def queue(r):
    terms = list(combinations(range(2*r),2))
    return [(x,) for x in terms]+list(combinations(terms,2))


def schedule_costs(tree,agent):
    # Public prediction from the inherited procedure, with no
    # labels for any chosen installation. At a given depth a family
    # containing both wirings always pays. Other terms are cuts.
    n = agent.n
    fixed = np.zeros(tree["maximum"],dtype=np.int64)
    layers = Counter()
    stack = [(0,0)]
    while stack:
        j,d = stack.pop()
        node = tree["nodes"][j]
        if "act" not in node:
            continue
        stack.extend((i,d+1) for i in node["next"] if i is not None)
        xs = int(node["family"],16)
        if xs&(xs>>1)&(((1<<(2*n))-1)//3):
            fixed[d] += xs.bit_count()
        else:
            p,q = (xs&-xs).bit_length()-1,xs.bit_length()-1
            check(xs.bit_count()==2 and p%2==q%2,"Unsupported stopping site")
            layers[(d,p//2,q//2)] += 2
    counts = Counter()
    for (d,i,j),weight in layers.items():
        counts[(i,j)] += weight
    check(counts==Counter({k:prior()[1][1] for k in agent.edges}),"Unsupported schedule")
    return fixed,layers


def vector(bits):
    return int.from_bytes(np.packbits(bits,bitorder="little"),"little")


def bank(agent,tree):
    fixed,layers = schedule_costs(tree,agent)
    n = agent.n
    costs = []
    admitted = {}
    clocks = {}
    x = np.arange(n)
    width = (2*n).bit_length()
    for m,q in enumerate(queue(agent.r)):
        table = [v.bit_count()*prior()[1][1]+int(fixed.sum()) for v in agent.effect(q)]
        costs.append(table)
        if min(table)!=max(table):
            continue
        values = np.zeros(n,dtype=np.int64)
        for a,b in q:
            values ^= (x>>a)&(x>>b)&1
        predicted = np.repeat(fixed[:,None],n,axis=1)
        for (d,i,j),weight in layers.items():
            predicted[d] += weight*(values[x^i]^values[x^j])
        check(np.array_equal(predicted.sum(axis=0),table),"Schedule did not integrate to the total")
        clocks[m] = ident(predicted.tolist())
        candidates = {}
        for d in np.flatnonzero(np.ptp(predicted,axis=1)):
            for j in range(width):
                bit = vector((predicted[d]>>j)&1)
                if bit and bit!=(1<<n)-1:
                    candidates.setdefault((d.item(),j),bit)
        admitted[m] = candidates
    return costs,admitted,clocks


def refine(groups,mask):
    return [h for g in groups for h in (g&~mask,g&mask) if h]


def loss(groups):
    sizes = [h.bit_count() for h in groups]
    return max(sizes),sum(z*z for z in sizes)


def select(admitted,n,fixed=False):
    pool = dict(admitted)
    groups = [(1<<n)-1]
    actions = []
    work = 0
    while pool:
        winner = None
        current = loss(groups)
        for m in list(pool):
            for (d,j),mask in pool[m].items():
                work += 1
                cells = refine(groups,mask)
                key = loss(cells)
                if key<current:
                    winner = m,d,j,cells
                    current = key
            if fixed:
                del pool[m]
                break
        if winner is None:
            if fixed:
                continue
            break
        m,d,j,groups = winner
        if not fixed:
            del pool[m]
        actions.append([m,d,j])
    return actions,work


def predicted_families(n,admitted,sequence):
    groups = [(1<<n)-1]
    for m,d,j in sequence:
        groups = refine(groups,admitted[m].get((d,j),0))
    return sorted(hex(z) for z in groups)


def propose(r):
    agent = model(r)
    tree = build(r,previous()[1])
    n = agent.n
    costs,allowed,clocks = bank(agent,tree)
    greedy,count = select(allowed,n)
    fixed,comparisons = select(allowed,n,True)
    arms = dict(selected=greedy,total=[],original=fixed,budget=fixed[:len(greedy)])
    for j in range(64):
        rng = Random(945030000+r*1000+j)
        arms["random%02d"%j] = [[m,rng.randrange(tree["maximum"]),rng.randrange((2*n).bit_length())]
                               for m in rng.sample(list(allowed),len(greedy))]
    families = {name:predicted_families(n,allowed,row) for name,row in arms.items()}
    print("Proposed",r,len(allowed),len(costs),len(greedy),len(fixed),flush=True)
    return dict(rank=r,depth=tree["maximum"],catalogue=ident(queue(r)),tree=ident(tree["nodes"]),
                costs=ident(costs),per_job=[row[0] for row in costs],allowed=list(allowed),
                clocks=ident(sorted(clocks.items())),policies=arms,families=families,
                search=[count,comparisons],variable_jobs=sum(bool(v) for v in allowed.values()),
                candidates=sum(map(len,allowed.values())))


def release(prediction,live):
    # Bind a single action only if it is cheapest for the whole cell.
    best = min(prediction)
    for i,v in enumerate(prediction):
        if v==best:
            shift = i^live[0]
            if all(prediction[u^shift]==best for u in live):
                return shift,best
    return None


def save(name,raw,write):
    path = ROOT/name
    if write and not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    check(path.read_bytes()==raw,"Replay mismatch "+name)
    print(name,digest(raw),flush=True)
    return digest(raw)


def bind(write):
    _,edits = reopen(PARENT)
    blocks = [propose(r) for r in (3,4)]
    source = {k:digest((ROOT/k).read_bytes()) for k in (
        "PROTOCOL.md","choose_time.py","../extending_the_probe/fast_tree.py",
        "../extending_the_probe/repair_question.py")}
    data = dict(parent=PARENT,edits=edits,source=source,blocks=blocks)
    raw = envelope(KIND,data,[transition({},data,"predict_depth_bit",0)],
                   "keep every origin with the observed bits")
    pin = save("schedules.holo",raw,write)
    check(ident(open_record(raw,pin,KIND))==ident(data),"Damaged plans")


if __name__=="__main__":
    bind(*cli(0))
