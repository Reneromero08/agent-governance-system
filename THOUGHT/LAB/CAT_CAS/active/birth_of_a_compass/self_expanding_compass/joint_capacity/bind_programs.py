"""Commit to new measurements, complete possible families and conditional downstream releases before scoring.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python -B run.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn which lost distinctions to follow when individual omissions fail to diagnose a stalled schedule
BRANCH_STATUS: OPEN
OFF_MOONSHOT: synchronous software stopping trees with binary depth counters and independently checked observation budgets
"""
from random import Random

import numpy as np

from depth_model import ROOT,bank,check,cli,digest,envelope,ident,inspect,predict,save,transition
from path_rules import assess,extend,greedy,legacy
from policy_memory import reopen
from queues import batches,later

PLANS = "compass.joint_placements.v1"


def controls(catalogue,seed,d):
    old = legacy(catalogue,d)
    cheap = greedy(catalogue,sorted(range(len(catalogue)),key=lambda i:len(catalogue[i])))
    rng = Random(seed+74601)
    order = rng.sample(range(len(catalogue)),len(catalogue))
    mixed = [rng.sample(cols,len(cols)) for cols in catalogue]
    shuffled = greedy(mixed,order)
    def complete(start):
        final,count = extend(catalogue,start,range(len(catalogue)))
        return dict(one=start,final=final,extra_tests=count)
    free = greedy(catalogue,free=True)
    return dict(parent=old,fewest=complete(cheap),random=complete(shuffled),
                replace_any=complete(old["one"]),free=dict(final=free))


def alternatives(n,plan):
    groups = {}
    for s in range(n):
        bits = sum(((s&v).bit_count()%2)<<k for k,(m,v) in enumerate(plan))
        groups.setdefault(bits,[]).append(s)
    return list(groups.values())


def charges(spec,tasks):
    r,changed,kind,seed = spec
    fixed,pairs,_ = inspect(r,changed)
    n = 4**r
    xs = np.arange(n,dtype=np.uint16)
    values = np.asarray([[f>>j&1 for j in range(n)] for f in tasks],dtype=np.int32)
    due = np.full_like(values,int(fixed.sum()))
    for (d,x,y),size in pairs.items():
        due += size*(values[:,x^xs]^values[:,y^xs])
    return due.tolist()


def offer(tables,groups):
    minima = []
    for row in tables:
        floor = min(row)
        minima.append((floor,[s for s,v in enumerate(row) if v==floor]))
    answers = []
    for cell in groups:
        approved = []
        for row,(floor,indices) in zip(tables,minima,strict=True):
            for i in indices:
                shift = cell[0]^i
                if all(row[w^shift]==floor for w in cell):
                    approved.append([shift,floor])
                    break
            else:
                approved.append(None)
        answers.append(approved)
    return answers


def case(data,policies):
    r,changed,kind,seed = data["spec"]
    n = 4**r
    goal = 2*r-1
    catalogue = bank(data)
    tasks = later(r,seed)
    tables = charges(data["spec"],tasks)
    plans = controls(catalogue,seed,goal)
    for label,policy in zip(("first","active"),policies,strict=True):
        plans[label] = assess(catalogue,goal,policy) if policy is not None else legacy(catalogue,goal)
    cells = {}
    for name,plan in plans.items():
        for k in ("initial","one","final"):
            if k in plan:
                live = alternatives(n,plan[k])
                plan[k+"_cells"] = ident(live)
                if name=="active":
                    cells[k] = live
                if k=="final":
                    plan["offer"] = ident(offer(tables,live))
    print("Proposed",r,changed,kind,len(plans["parent"]["one"]),
          len(plans["active"]["one"]),len(plans["active"]["final"]),
          plans["active"].get("classification"),flush=True)
    return dict(data=data,plans=plans,live=cells,tasks=ident(tasks),prices=ident(tables))


def build(write,pin):
    learned,edits = reopen(1,pin)
    _,first = reopen(0,learned["ancestor"])
    policies = [first[-1] if first else None,edits[-1] if edits else None]
    transfer = [case(predict(spec),policies) for spec in batches(2)]
    data = dict(reader=pin,policies=policies,cases=transfer,
                code=digest((ROOT/"bind_programs.py").read_bytes()))
    raw = envelope(PLANS,data,[transition({},data,"prepare_from_public_search",0)],
                   "return only shifts optimal for the entire surviving family")
    save("plans.holo",raw,write)


if __name__=="__main__":
    build(*cli(1))
