"""Enumerate every shallow alternative and check deployment without the designer.

FRAME: readout
OFF-FRAME: recovery of finite mixtures from independent groups of linked replies
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_unison.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize instruments from invisible population differences
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software reference, no hardware claim
"""
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from random import Random
import numpy as np
from sympy import ZZ
from sympy.polys.matrices import DomainMatrix
from audit_vantage import pack, digest
from _lib.observability import mixture_kernel
from _lib.modular_rank import rank_mod


def standards(n, plus, minus):
    # Independent enumeration by support and sign, using original site numbering.
    reps = set()
    for p in combinations(range(n), plus):
        for m in combinations(sorted(set(range(n))-set(p)), minus):
            a = tuple(int(i in p)-int(i in m) for i in range(n))
            reps.add(min(tuple(s*a[(j+r*i)%n] for i in range(n))
                         for r in (-1, 1) for s in (-1, 1) for j in range(n)))
    order = list(range(n))
    Random(5300+n).shuffle(order)
    return np.asarray(sorted(reps), dtype=np.int8), order


def dictionary(reps, perm):
    # Average over original signs, rotations and reflections by translating
    # the requested sites, without consulting the calibration tensor.
    n = len(perm)
    frames = np.array([[(j+r*i)%n for i in perm]
                       for r in (-1, 1) for j in range(n)])
    lookup = {}
    groups = defaultdict(list)
    for d in (2, 4, 6, 8):
        words = list(combinations_with_replacement(range(n), d))
        for start in range(0, len(words), 128):
            block = words[start:start+128]
            scores = np.ones((len(reps), len(block), 2*n), dtype=np.int8)
            for cols in zip(*block):
                scores *= reps[:, frames[:, list(cols)].T]
            for w, row in zip(block, 2*scores.sum(axis=2).T, strict=True):
                key = tuple(row.tolist())
                lookup[w] = key
                groups[key].append(w)
    return lookup, groups


def kernel(rows):
    a = np.array(list(rows), dtype=int)
    v = mixture_kernel(a)
    assert all(sum(r)==0 and any(r) for r in v)
    return v


def exposes(key, v):
    return next((i for i, row in enumerate(v) if np.dot(key, row)), None)


def risk(bank, lookup, n, events):
    # Integer inverse with common denominator. Re-evaluate the pair average
    # by direct summation of the sign variances.
    if len(bank) != n-1:
        return None
    a = [[events]*n]+[list(lookup[tuple(w)]) for w in bank]
    mat = DomainMatrix.from_list(a, ZZ)
    inv, den = mat.inv_den()
    assert (inv*mat).to_list() == (DomainMatrix.eye(n, ZZ)*den).to_list()
    den = int(den)
    cols = list(zip(*inv.to_list()))
    result = Fraction()
    for j, w in enumerate(bank, 1):
        y = a[j]
        spread = sum(4*events**2-(p+q)**2 for p in y for q in y)
        size = sum(int(t)**2 for t in cols[j])
        result += Fraction(size*spread, den**2 * 4*n*n * (24//len(w)))
    v = np.array(a,dtype=float)/events
    err = (1-(v[1:].mean(1)**2+(v[1:]**2).mean(1))/2)*np.array(list(map(len,bank)))/24
    check = np.sum(np.linalg.inv(v)[:, 1:]**2 @ err)
    assert result>0 and abs(float(result)-check) <= 1e-7*float(result)
    return result


def factors(words, lookup):
    # Odd internal sensors have zero public means but are legal raw circuits.
    required = None
    cuts = 0
    for w in words:
        d = len(w)
        if d <= 4:
            return set(), 0
        for k in range(d-4, d//2+1):
            for subset in combinations(range(d), k):
                if k*2 == d and 0 not in subset:
                    continue
                other = tuple(w[i] for i in range(d) if i not in subset)
                left = tuple(w[i] for i in subset)
                parents = {lookup[u] for u in (left, other) if len(u)%2 == 0}
                required = parents if required is None else required & parents
                cuts += 1
    return required, cuts


def verify_bank(design, lookup, groups, n, events, cold):
    # Reconstruct the licensed wire set independently stage by stage.
    steps = []
    licensed = {(i,) for i in range(events//4)}
    available = set()
    seen = set()
    for stage in design['stages']:
        if cold:
            available = set(lookup)
        else:
            available.update(tuple(sorted(a+b)) for a, b in
                             combinations_with_replacement(licensed, 2))
        for w, parents, _ in stage['steps']:
            if not cold:
                assert len(parents)==2 and all(tuple(p) in licensed for p in parents)
                assert sorted(sum(parents, []))==w
            assert tuple(w) in available
            steps.append(w)
            seen.add(lookup[tuple(w)])
        assert stage['rank']==len(steps)+1 and len(seen)==len(steps)
        licensed = {w for w in available if lookup[w] in seen}
        if design.get('mode')=='single':
            licensed = {min((w for w in groups[v] if w in available),
                            key=lambda w:(len(w),w)) for v in seen}
        assert len(licensed)==stage['installed']
    assert len(available)==design['generated']
    assert digest(repr(sorted((w,lookup[w]) for w in available)).encode('ascii'))==design['mean_pin']
    assert steps==design['raw']
    pool = {}
    for w in sorted(available,key=lambda w:(len(w), w)):
        pool.setdefault(lookup[w], list(w))
    replacement = list(pool.values())
    for j, a in design['swaps']:
        steps[j] = replacement[a]
    assert steps==design['final']
    for w, pp in zip(steps, design['parents'], strict=True):
        assert tuple(w) in available and (cold or sorted(sum(pp, []))==w)
    out = {}
    for where in ('raw','final'):
        bank = design[where]
        assert rank_mod([[events]*n]+[lookup[tuple(w)] for w in bank])==len(bank)+1
        f = risk(bank, lookup, n, events)
        out[where] = None if f is None else str(f)
    return out


def audit(spec, record):
    reps, perm = standards(*spec)
    n = len(reps)
    events = 4*spec[0]
    assert digest(pack([reps.tolist(),perm])) == record['labels']
    lookup, groups = dictionary(reps, perm)
    mass = (events,)*n
    old = {}
    for degree in (1, 2, 4, 8):
        rows = {mass:None}
        rows.update({v:None for v,ws in groups.items() if len(ws[0])<=degree})
        old[degree] = kernel(rows)
    scores = {}
    for name, a in record['designs'].items():
        scores[name] = verify_bank(dict(a,mode=name),lookup,groups,n,events,name.startswith('global'))
    live = record['designs']['live']
    # Locate a signed pair from the *complete* preceding null space.
    steps = []
    for j,stage in enumerate(live['stages']):
        v = old[2**j]
        steps.append([(w,exposes(lookup[tuple(w)], v)) for w,_,_ in stage['steps']])
    second = {lookup[tuple(w)]:w for w,k in (steps[1] if len(steps)>1 else []) if k is not None}
    tested = []
    for w in live['final']:
        y = lookup[tuple(w)]
        k = exposes(y, old[4])
        if k is None:
            continue
        required, cuts = factors(groups[y],lookup)
        keep = sorted(second[p] for p in required if p in second)
        tested.append(dict(word=w, witness=k, cuts=cuts, implementations=len(groups[y]),
                           necessary=keep))
    denied = {}
    for word in sorted({tuple(p) for test in tested for p in test['necessary']}):
        key = lookup[word]
        rows = [mass]+[v for v,ws in groups.items()
                       if len(ws[0])<=4 or key not in factors(ws,lookup)[0]]
        denied[str(word)] = n-len(kernel(rows))
    nulls = {str(h):[[int(c) for c in row] for row in v] for h,v in old.items()}
    return dict(shapes=n, physical_words=len(lookup), responses=len(groups),
                ranks=[n-len(v) for v in old.values()], nulls=nulls, steps=steps,
                tests=tested, excluded_rank=denied, scores=scores,
                links=sum(bool(test['necessary']) for test in tested))
