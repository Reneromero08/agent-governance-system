"""Infer relations by their counterexamples. No generator or answer key.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous bit rows and responses, available calibration states and target pairs after learning
VERIFICATION INPUTS: hidden generators, complete response tables, alternate completions and target outcomes
CARRIER: catalytic_tape
REPRO: python -B run79.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer predictive relations and design a follow-up probe
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite binary simulation with reversible register transport
"""
from functools import lru_cache
from itertools import combinations

ALL = (1<<256)-1


def minimal(edges):
    # Grow only in response to a disagreement still unexplained.
    frontier = {0}
    for edge in sorted(edges,key=lambda e:(e.bit_count(),e)):
        keep = {m for m in frontier if m & edge}
        for m in frontier-keep:
            for j in range(8):
                if (1<<j)&edge:
                    keep.add(m | (1<<j))
        frontier = {m for m in keep if not any(v!=m and v&m==v for v in keep)}
    k = min(m.bit_count() for m in frontier)
    return sorted(m for m in frontier if m.bit_count()==k)


def learn(rows):
    return [minimal({x^z for (x,a),(z,b) in combinations(rows,2) if a[j]!=b[j]})
            for j in range(6)]


@lru_cache(None)
def cell(mask,key):
    return sum(1<<x for x in range(256) if x&mask==key)


def encode(rows,supports):
    laws = []
    for j,masks in enumerate(supports):
        models = []
        for m in masks:
            marks = [0,0]
            for x,v in rows:
                marks[v[j]] |= cell(m,x&m)
            if marks[0]&marks[1]:
                raise ValueError("contradiction")
            models.append((m,*marks))
        laws.append(models)
    return laws


def common(models,x=None):
    # For each feasible reply, intersect predictions of surviving models.
    for bit in ([0,1] if x is not None else [None]):
        left = right = ALL
        for m,a,b in models:
            if bit is not None:
                if ((b if bit==0 else a)>>x)&1:
                    continue
                if bit:
                    b |= cell(m,x&m)
                else:
                    a |= cell(m,x&m)
            left &= a
            right &= b
        if not left & right:
            yield left,right


def acquire(rows,pool):
    laws = encode(rows,learn(rows))
    def coverage(x):
        return sum(min((a|b).bit_count() for a,b in common(models,x))
                   for models in laws)
    return max(pool,key=coverage)


def predictions(rows,supports):
    out = []
    for models in encode(rows,supports):
        a,b = next(common(models))
        out.append([int(b>>x&1) if (a|b)>>x&1 else None for x in range(256)])
    return out


def choose(pred,pairs):
    return [next(((j,p[x]) for j,p in enumerate(pred)
                  if None not in (p[x],p[y]) and p[x]!=p[y]),None)
            for x,y in pairs]
