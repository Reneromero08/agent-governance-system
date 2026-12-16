"""A pure receiver. The job contains only public samples or local equality replies.

FRAME: bridge
CONSTRUCTION INPUTS: anonymous equality data, one aligned slice, local gate calibration and tiny labelled comparisons
VERIFICATION INPUTS: sealed wiring, concealed translations, original tables, absolute words and one output substitution
CARRIER: catalytic_tape
REPRO: python -B run75.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, infer a reference frame and lift a reduced distance certificate
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite cyclic transducers, supplied construction language and a reversible weight register
"""
from collections import Counter, defaultdict
from itertools import combinations, islice
import json
import sys

RULES = ("symbols","histogram","multiplicities","cardinality","offset","partition")


def key(col, rule, q):
    if rule == 0:
        return tuple(col)
    if rule == 1:
        return tuple(sorted(Counter(col).items()))
    if rule == 2:
        return tuple(sorted(Counter(col).values()))
    if rule == 3:
        return len(set(col))
    if rule == 4:
        return tuple((i-col[0])%q for i in col)
    names = {}
    return tuple(names.setdefault(i,len(names)) for i in col)


def fit(pair_data, distances):
    error = [sum((key(a,i,q)==key(b,i,q))!=ok for q,a,b,ok in pair_data)
             for i in range(len(RULES))]
    # First zero-error relation and minimum required extra differences
    # for each observed raw distance. No layout appears in training.
    margin = []
    for m in range(3):
        cuts = [sum((n>=k)!=ok for raw,n,ok in distances if raw==m) for k in range(6)]
        assert cuts.count(0)==1
        margin.append(cuts.index(0))
    assert error.count(0)==1
    return dict(words=[error.index(0),*margin],errors=error,names=RULES)


def groups(q,rows,rule):
    seen = defaultdict(list)
    for i,col in enumerate(zip(*rows,strict=True)):
        seen[key(col,rule,q)].append(i)
    return sorted(seen.values(),key=lambda v:(-len(v),v))


def incidences(n,degree,pair):
    # Each vertex is a check, each column is a set of incident vertices.
    # Assign a cycle, then disjoint cross edges. Only the triangle lacks
    # a fourth distinct edge. There use all three vertices for that site.
    if degree < 1 or n < 4:
        return []
    k = (n*degree+2)//3
    if not pair:
        # Same capacity budget, but columns can repeat. Use all positions
        # in order, cycling through the data sites an entire layer at a time.
        return [
            [j%n for j in range(i,min(i+3,n*degree))] for i in range(0,n*degree,3)]
    if degree==1:
        return [[i] for i in range(n)]
    if degree>2 or pair>1:
        # This grammar has no compact program for larger margins.
        return []
    cols = [(i,(i+1)%k) for i in range(k)]
    if n>k and k==3:
        cols.append(tuple(range(k)))
    else:
        cols.extend((i,i+k//2) for i in range(n-k))
    assert len(cols)==len(set(map(frozenset,cols)))==n
    triples = [[] for _ in range(k)]
    for i,col in enumerate(cols):
        for j in col:
            triples[j].append(i)
    return triples


def layout(width,group,margins):
    refs,degree,pair = margins
    base = [list(s) for s in islice(combinations(group,3),refs)]
    data = sorted(set(range(width))-set(group))
    idx = incidences(len(data),degree,pair)
    if not idx or len(base)!=refs:
        return None
    triples = []
    for j,row in enumerate(idx):
        padding = [group[(j+i)%len(group)] for i in range(3-len(row))]
        triples.append([data[v] for v in row]+padding)
    assert all(len(v)==len(set(v))==3 for v in triples)
    return [base,triples]


def project(rows,triples):
    asks = []
    for abc in triples:
        reps = {}
        for i,x in enumerate(rows):
            reps.setdefault(tuple(x[j] for j in abc),i)
        asks.append(list(reps.values()))
    return asks


def orient(projections,values):
    selections = []
    for rows,replies in zip(projections,values,strict=True):
        pairs = [(i,j) for i,j in combinations(range(len(rows)),2)
                 if sum(a!=b for a,b in zip(rows[i],rows[j]))==1]
        hits = [i for i,out in enumerate(replies) if all(out[a]!=out[b] for a,b in pairs)]
        selections.append(hits[0] if hits else None)
    return selections


def respond(op,inputs):
    if op=="fit":
        return fit(*inputs)
    if op=="groups":
        return groups(*inputs)
    if op=="layout":
        return layout(*inputs)
    if op=="project":
        return project(*inputs)
    if op=="orient":
        return orient(*inputs)
    raise ValueError(op)


if __name__=="__main__":
    for request in sys.stdin:
        print(json.dumps(respond(*json.loads(request))),flush=True)
