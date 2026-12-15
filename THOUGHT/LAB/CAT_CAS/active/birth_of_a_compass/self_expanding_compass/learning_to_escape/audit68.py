"""Check guarded copies, history exposure, explicit branch order and charged work.

FRAME: bridge
CONSTRUCTION INPUTS: inherited machine, anonymous row families, verified branch costs, public probes and previous openings
VERIFICATION INPUTS: new error channels, fixed references, all single faults, novel solutions, matched budgets and rollback
CARRIER: catalytic_tape
REPRO: python -B run68.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, reuse equivalent branches and learn how to leave a solved pair
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite signed phase readings with one fault and reordered connections
"""
from collections import Counter
import numpy as np
from source68 import require
from fold68 import certify
from play68 import new
from search67 import Job
from contest67 import charge
from worlds67 import world
from read67 import get


def guard(job,a,law):
    V = (job.raw-job.raw[:,a,None])%4
    p = law["replies"]
    offsets = law["offsets"]
    cert = certify(V,law)
    require(cert and len(cert)==job.m+8,"symmetry missing")
    mates = np.array(cert[8:])
    # Explicit bijection on every shifted explanation and its inverse.
    checked = 0
    for c,q in enumerate(offsets):
        mapped = np.array(p)[(V+c)%4]
        expected = (V[mates]+q)%4
        require(np.array_equal(mapped,expected) and offsets[q]==c,"spent image")
        checked += V.size
    # No genuine relative matrix has a nonzero anchor column. Also
    # corrupt a single non-anchor reading to break just one orbit.
    broken = V.copy()
    j = (a+1)%job.n
    broken[0,j] = (broken[0,j]+1)%4
    require(not certify(broken,law),"accepted unpaired row")
    return checked


def legacy(engine,p,law):
    results = get("results67")
    walks = get("orbit67")
    witnesses = {(v["name"],v["i"]):v["path"][-1]
                 for v in walks["rows"] if v["end"]=="failure" and len(v["path"])>1}
    require(len(witnesses)==9,"history")
    costs = Counter()
    for prior in results["rows"]:
        name,i = prior["domain"],prior["i"]
        if (name,i) not in witnesses:
            continue
        W,D,k,_,_ = world(name,i)
        from worlds67 import signature
        require(signature(W,D,k)==prior["public"],"menu")
        entry = witnesses[name,i]
        a = entry["a"]
        arena,first,T = new(engine,(W,D,k,a,{}),p,law,costs)
        require(first["plan"]==entry["first"],"old planner")
        yield name,i,entry,arena,first,costs


def controls(engine,p,law,code):
    records = []
    for name,i,entry,arena,first,costs in legacy(engine,p,law):
        a = entry["a"]
        prior = arena.repair(a,first,code,"reciprocal")
        require(prior.get("plan")==entry.get("retry") and not prior["ok"],"old replay")
        arms = {h:arena.repair(a,first,code,h) for h in
                ("policy","forward","wide","unfolded","blank","pilot","random")}
        records.append(dict(name=name,i=i,anchor=a,first=first["plan"],arms=arms))
    return dict(rows=records,costs=costs)


def verify_ancestor(arena,reference,a,first,work):
    job = arena.job
    old = Job(reference,job.W,job.D,job.k)
    check,T = old.solve(a)
    charge(work,check)
    require(check["plan"]==first["plan"] and first["events"]==check["events"],"planner altered")
    work["explicit"] += guard(job,a,arena.law)
    folded,U = arena.run(a,fold=True)
    require(not first["work"]["ok"] or folded["work"]["ok"],"lost initial success")
    return folded


def compare(arena,a,first,code,variants):
    compiled = {name:arena.repair(a,first,code,name) for name in variants}
    # Rebuild the learned ranking from raw counts. No helper ranks,
    # cached planner orders or prepared history vector are used.
    job = arena.job
    from audit67 import numbers
    order = numbers(job.raw,a,job.k)
    marks = Counter()
    for j,x,y in zip(first["tried"],[1]+first["ends"],first["ends"]):
        marks[j%job.n] += 1+3*(y-x)//first["work"]["visits"]
    m,g,*_ = code
    keys = [(4*i+marks[j%job.n]*m+4*g*(j>=job.n),i,j) for i,j in enumerate(order)]
    require(compiled["policy"]["proposed"]==[j for _,_,j in sorted(keys)[:12]],"deployed order")
    return compiled
