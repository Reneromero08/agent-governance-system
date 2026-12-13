"""Infer a policy's missing interactions and synthesize discriminatory questions using only development counters.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesize probes that distinguish response costs invisible to every affine request
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software planners with a hidden change of origin and an aggregate purchase counter
"""
from itertools import product
from pathlib import Path
import sys

from build_questions import Model,check,evaluate
ROOT = Path(__file__).resolve().parent
PILOTS = ROOT.parent/"interacting_requests"
sys.path.insert(0,str(PILOTS))
from pilot_effects import audit,control,infer,instrument
from infer_rule import BINARY,NAMES,UNARY,scalar
from decision_memory import ident,previous,reopen
from decision_tasks import analyze
from introspect_cost import STOPS,plan

PARENT = "fe6f52de62ce1649214af662e979144cb1bda2d2552ed0dc8428bcb236415767"
STRATEGIES = list(product(range(1,8),range(3),(1,0),range(6)))


def probe(n,r,tree,mode):
    bill,log = instrument(tree,mode)
    learned = infer(n,bill)
    guard = infer(n,control(n))
    check(guard["status"]=="outside","Orientation-first control must fail")
    if learned["status"]!="candidate":
        return None
    # Hold out an exhaustive structural audit until after inference.
    lock = ident([learned,list(log.items())])
    base,edges = audit(tree)
    check((base,edges)==(learned["base"],learned["edges"]),"Misidentified cost structure")
    return dict(rank=r,observations=list(log.items()),price=learned,guard=guard,lock=lock)


def witnessed(records):
    rows,charges = [],set()
    for row in records:
        r = row["rank"]
        target = [0]*4**r
        for i,j,c in row["price"]["edges"]:
            check(i!=j and not target[i] and not target[j],"Nonmatching")
            target[i] = target[j] = i^j
            charges.add(c)
        for j,t in enumerate(target):
            y,x = divmod(j,1<<r)
            rows.append((r,(0,1,x,y,j),t))
    check(len(charges)==1,"Nonuniform cost")
    return rows,charges.pop()


# Same grammar as infer_rule, accepting newly acquired bills instead
# of calling its pilot-specific file reader.
def synthesize(rows,price):
    # Pack the training rows into the bits of one integer. Each
    # 2r-bit lane has one empty guard for shifts, carries and borrow.
    inputs = [0]*len(NAMES)
    offset = mask = guard = goal = 0
    for r,values,target in rows:
        for i,value in enumerate(values):
            inputs[i] |= value<<offset
        mask |= (4**r-1)<<offset
        guard |= (4**r)<<offset
        goal |= target<<offset
        offset += 2*r+1
    levels = [list(zip(inputs,NAMES,strict=True))]
    def extend(size):
        if not size:
            yield from levels[0]
            return
        for a,expr in levels[size-1]:
            for op,y in zip(UNARY,(guard-a,mask^a,a<<1,a>>1),strict=True):
                yield y&mask,[op,expr]
        for k in range(size):
            for a,expr in levels[k]:
                for b,other in levels[size-1-k]:
                    for op,y in zip(BINARY,(a&b,a|b,a^b,a+b,(a|guard)-b),strict=True):
                        yield y&mask,[op,expr,other]
    work = []
    for size in range(4):
        trials = 0
        exact = []
        layer = []
        for ys,program in extend(size):
            trials += 1
            if ys==goal:
                exact.append(program)
            if 0<size<3:
                layer.append((ys,program))
        work.append(trials)
        if exact:
            check(all(scalar(p,r,v[-1])==t for p in exact for r,v,t in rows),"Packing error")
            return dict(exact=exact,checked=work,weight=price)
        if size:
            levels.append(layer)
    raise ValueError("No exact program through three operators")


def predict(r,expr):
    mates = [scalar(expr,r,j)^j for j in range(4**r)]
    check(all(mates[k]==j for j,k in enumerate(mates)),"Broken reciprocal prediction")
    return [(j,k) for j,k in enumerate(mates) if j<k]


def assess(models,index):
    policy = STRATEGIES[index]
    seen = sum(m.comparisons for m in models)
    trees = [m.build(policy,m.r) for m in models]
    score = (sum(t["missed"] for t in trees),sum(t["total"] for t in trees),
             sum(len(nd["live"])*len(nd.get("request",())) for t in trees for nd in t["nodes"]),
             policy[0].bit_count())
    return dict(index=index,score=score,comparisons=sum(m.comparisons for m in models)-seen)


def inspect_choice(tree,model,record,policy,mode,weight):
    graph = model.build(policy,model.r)
    bill,log = instrument(tree,mode)
    first = record["price"]["base"]
    trials = 0
    for node in graph["nodes"]:
        if "request" not in node:
            continue
        y = evaluate(model.r,node["request"]).tolist()
        for z,k in node["children"]:
            for shift in graph["nodes"][k]["live"]:
                task = sum(value<<(w^shift) for w,value in enumerate(y))
                check(bill(task)==first+weight*z,"Development intervention failed")
                trials += 1
    # Demonstrate the missing distinction by an explicit collision.
    question = graph["nodes"][0].get("request")
    if not question:
        return dict(verified=False)
    values = evaluate(model.r,question).tolist()
    _,conflict = analyze(values)
    replies = model.counts(question)
    a,b = int(replies.argmin()),int(replies.argmax())
    old = [model.counts([(0,i,i)]) for i in range(2*model.r)]
    ok = (conflict is not None and replies[a]!=replies[b] and
          all(int(x.min())==int(x.max()) for x in old) and graph["missed"]==0)
    return dict(verified=bool(ok),witness=conflict,indices=[a,b],question=question,
                prices=[first+int(replies[j])*weight for j in (a,b)],checks=trials,
                unique=len(log),cost=sum(v[0] for v in log.values()),receipt=ident(list(log.items())))


def discover():
    _,incumbent = reopen(PARENT)
    mode = STOPS[incumbent[0]]
    older = previous()[1]
    trees = [plan(r,older) for r in (1,2,3)]
    records = [probe(4**r,r,tree,mode) for r,tree in enumerate(trees,1)]
    if None in records:
        return dict(accepted=False,reason="No supported interaction model",records=records)
    law = synthesize(*witnessed(records))
    expr = law["exact"][0]
    models = [Model(r,predict(r,expr)) for r in (1,2,3)]
    scores = [assess(models,i) for i in range(len(STRATEGIES))]
    best = min(row["score"] for row in scores)
    tied = [row["index"] for row in scores if row["score"]==best]
    index = tied[0]
    policy = STRATEGIES[index]
    checks = [inspect_choice(t,m,d,policy,mode,law["weight"])
              for t,m,d in zip(trees,models,records,strict=True)]
    admitted = all(c["verified"] for c in checks) and best[0]==0
    return dict(accepted=admitted,records=records,law=law,trials=scores,checks=checks,
                ties=tied,chosen=[index,law["weight"],expr],score=best,policy=policy,
                comparisons=sum(m.comparisons for m in models),
                products=sum(m.products for m in models),tables=sum(m.evaluations for m in models))
