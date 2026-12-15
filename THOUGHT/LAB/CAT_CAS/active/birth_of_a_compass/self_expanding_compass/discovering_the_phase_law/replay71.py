"""Physical replay from the locked programs. No planning imports.

FRAME: bridge
CONSTRUCTION INPUTS: unresolved families, anonymous switch tables, calibration responses, contact grammar, fault budget and reversible pages
VERIFICATION INPUTS: sealed circuits and deployments, fresh clocks, physical drifts, all substitutions, counterfactuals and parent bytes
CARRIER: catalytic_tape
REPRO: python -B run71.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, can the reader compose a new phase response and test competing extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic phase instruments and a reversible neural register
"""
from collections import Counter
from math import gcd
import numpy as np


def failures(q,a,b,table):
    seen = {}
    collisions = []
    for t in range(q):
        for d in range(q):
            raw = (t+d)%q
            output = (table[(t+a*d)%q]+b*d)%q
            if (raw,output) in seen:
                collisions.append((seen[raw,output],t*q+d))
            seen[raw,output] = t*q+d
    return collisions


def verify_program(spec,info,mix):
    q,a,b = spec
    # Enumerate the inferred transfer candidates independently from
    # the learner's grid. Check both signed lifts as finite hypotheses.
    mapping = {"raw":list(range(q))}
    for proposal in info["both"]:
        h = proposal["step"]
        f = [h*t%q for t in range(q)]
        mapping[h] = f
        assert f==proposal["table"]
        fail = failures(q,a,b,f)
        assert bool(fail)==bool(proposal["miss"])
        if fail:
            assert tuple(proposal["miss"]) in fail
        assert bool(fail)==(gcd((1-a)*h-b,q)!=1)
    for key in ("transfer","erased"):
        r = info[key]
        if r["kind"]=="impossible":
            left,right = (divmod(n,q) for n in r["witness"])
            u,d = left
            v,e = right
            assert u!=v and (u+d-v-e)%q==0 and (u+a*d-v-a*e)%q==0
            assert all((z+b*d-z-b*e)%q==0 for z in range(q))
            continue
        if r["kind"]=="unresolved":
            continue
        if key=="erased":
            assert r["origin"]=="raw"
        f = mapping[r["origin"]]
        for j in r["word"]:
            f = [mix[j][v][t] for t,v in enumerate(f)]
        assert f==r["table"] and not failures(q,a,b,f)


def events(case,spec,f,plan):
    # Every contact, all absolute drifts, no anchor normalization.
    q,a,b = spec
    words = []
    assert len(plan["actions"])<=6 and case["q"]==q
    supports = set()
    for mode,*w in plan["actions"]:
        assert mode in (0,1) and len(set(w))==len(w)==3 and all(0<=u<8 for u in w)
        supports.add(tuple(sorted(w)))
    assert len(supports)==len(plan["actions"])
    for x in case["x"]:
        raw = [case["t"][(x[u]*q+x[v])*q+x[w]] for mode,u,v,w in plan["actions"]]
        for d in range(q):
            y = [(v+d)%q for v in x]
            for t,action in zip(raw,plan["actions"],strict=True):
                y.append((f[(t+a*d)%q]+b*d)%q if action[0] else (t+d)%q)
            words.append(y)
    matrix = np.asarray(words,dtype=np.int64)
    n = matrix.shape[1]
    assert q**n<1<<63
    powers = q**np.arange(n,dtype=np.int64)
    packed = matrix@powers
    histories = [packed]
    for j,p in enumerate(powers):
        for change in range(1,q):
            delta = (matrix[:,j]+change)%q-matrix[:,j]
            histories.append(packed+p*delta)
    values = np.concatenate(histories)
    ok = int(np.unique(values).size==values.size)
    assert plan["ok"]==ok
    return dict(ok=ok,histories=len(values),contacts=len(plan["actions"]))


def verify(case,spec,arms,plans):
    cache = {}
    results = {}
    assert arms.keys()==plans.keys()
    for name,f in arms.items():
        p = plans[name]
        key = tuple(f or []),tuple(map(tuple,p["actions"]))
        if key not in cache:
            cache[key] = events(case,spec,f,p)
        results[name] = cache[key]
        assert p["ok"]==results[name]["ok"]
    return results
