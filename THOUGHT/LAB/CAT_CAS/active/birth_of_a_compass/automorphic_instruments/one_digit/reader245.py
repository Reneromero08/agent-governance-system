"""Synthesize numerical tests from anonymous, conflicting yes/no lessons.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh train245.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 synthesize shared measurements to schedule a zero-error rank code
BRANCH_STATUS: OPEN
OFF_MOONSHOT: four-packet calibration on the 76 archived Picard levels
OFF-FRAME: separates specified rival assignments under the saved probe 7 model
"""
from hashlib import sha256
from itertools import product
import json
from math import gcd
import sys


def forms(d):
    # Arbitrary repeated addition and subtraction. Remove positive multiples.
    for f in product(range(-2,3),repeat=d):
        if sum(map(abs,f))<=8 and gcd(*f)==1:
            yield f


def key(f):
    return sum(map(abs,f)),sum(bool(x) for x in f),f


def dot(f,x):
    return sum(a*b for a,b in zip(f,x,strict=True))


def predict(model,x):
    values = [dot(f,x)>=0 for f in model["atoms"]]
    return sum(1<<j for j,k in enumerate(model["outputs"])
               if all(values[i] for i in model["rules"][k]))


def fit(data,n,grammar):
    rows = list(data)
    goals = [sum(((data[x]>>j)&1)<<i for i,x in enumerate(rows)) for j in range(n)]
    full = (1<<len(rows))-1
    targets = sorted(set(goals))
    # Collapse equivalent tests, retaining the shortest syntax. An atom
    # which drops a positive example cannot be part of that conjunction.
    variants = {}
    for f in grammar:
        nz = [(i,a) for i,a in enumerate(f) if a]
        lost = 0
        for k,x in enumerate(rows):
            v = 0
            for i,a in nz:
                v += x[i]*a
            if v<0:
                lost |= 1<<k
                if all(t&lost for t in targets):
                    break
        else:
            if lost:
                variants.setdefault(lost,f)
    used,programs,ambiguity = [],[],[]
    for t in targets:
        allowed = [(mask,f) for mask,f in variants.items() if not mask&t]
        ambiguity.append(len(allowed))
        todo = full^t
        parts = []
        # Greedy conjunction. No assertion of shortest program length.
        while todo:
            if not allowed:
                raise ValueError("No separating conjunction")
            mask,f = max(allowed,key=lambda item:(item[0]&todo).bit_count())
            if not mask&todo:
                raise ValueError("Grammar exhausted")
            if f not in used:
                used.append(f)
            parts.append(used.index(f))
            todo &= ~mask
        programs.append(parts)
    model = dict(atoms=used,rules=programs,outputs=[targets.index(t) for t in goals],
                 usable=ambiguity,lessons=len(rows))
    if not all(predict(model,x)==label for x,label in data.items()):
        raise ValueError("Inconsistent fit")
    return model


def run(seed,n,knobs,oracle):
    data = {tuple(x):label for x,label in seed}
    width = len(seed[0][0])
    labels = list(data.values())
    different = 0
    for v in labels:
        different |= v^labels[0]
    if not different:
        return dict(constant=labels[0],varying=0,queries=0)
    grammar = sorted(forms(width),key=key)
    passive = fit(data,n,grammar)
    count = len(data)
    controls = {}
    trace = sha256()
    brackets = {}

    def ask(x):
        if x not in controls:
            controls[x] = oracle(x)
            trace.update(repr((x,controls[x])).encode("ascii"))
        return controls[x]

    # Seek changes in the entire response, one knob at a time. Use
    # predicted transitions first. If a change is unexplained, locate
    # it to one integer tick by bisection. Endpoints assume monotonicity.
    def explore(base,j):
        limit = 1+sum(map(abs,base))
        def probe(value):
            x = list(base)
            x[j] = value
            return tuple(x)
        points = {0,limit}
        for f in passive["atoms"]:
            if f[j]:
                r = -dot(f,base)//f[j]
                points.update(i for i in range(r-1,r+2) if 0<i<limit)
        grid = sorted(points)
        stack = list(zip(grid,grid[1:]))
        while stack:
            l,h = stack.pop()
            a,b = probe(l),probe(h)
            lo,hi = ask(a),ask(b)
            if lo&~hi:
                raise ValueError("Response is not monotone in this control")
            if lo!=hi and h-l>1:
                m = (l+h)//2
                stack.extend(((l,m),(m,h)))
            elif lo!=hi or l==0 or h==limit:
                brackets[a],brackets[b] = lo,hi

    # Numeric ordering and position labels play no role in choosing anchors.
    anchors = sorted(data,key=lambda x:sha256(str(sorted(x)).encode("ascii")).digest())[:3]
    for x in anchors:
        base = tuple(0 if j in knobs else v for j,v in enumerate(x))
        for j in knobs:
            explore(base,j)
    # Discard the interior search points only during synthesis. Verify on all.
    active = fit(data|brackets,n,grammar)
    missed = sum((predict(passive,x)^y).bit_count() for x,y in controls.items())
    if any(predict(active,x)!=y for x,y in controls.items()):
        raise ValueError("A discarded query disproves the program")
    return dict(passive=passive,active=active,grammar=len(grammar),training=count,
                varying=different.bit_count(),queries=len(controls),trace=trace.hexdigest(),
                passive_probe_errors=missed,anchors=anchors)


if __name__=="__main__":
    def ask(row):
        print(json.dumps({"ask":row}),flush=True)
        return int(input())
    msg = json.loads(input())
    outcome = run(msg["seed"],msg["tasks"],msg["knobs"],ask)
    print(json.dumps({"result":outcome},sort_keys=True),flush=True)
