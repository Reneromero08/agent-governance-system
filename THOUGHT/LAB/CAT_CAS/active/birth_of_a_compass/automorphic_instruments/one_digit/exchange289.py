"""Decompose label information under independently crossed nuisance profiles.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: bash ../compass_cpu.sh verify289.py --check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 separate signal and precision effects on uncertainty masks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: same 76 archived Picard levels only, no new spectral bands
OFF-FRAME: crossed counterfactual precision profiles on the archived readouts
"""
from collections import Counter, defaultdict
from itertools import chain, combinations
from math import fsum, log2

from design282 import check


def entropy(seq):
    sizes = Counter(seq).values()
    total = sum(sizes)
    return fsum(v/total*log2(total/v) for v in sorted(sizes))


def blocks(keys):
    groups = defaultdict(list)
    for i,key in enumerate(keys):
        groups[key].append(i)
    return list(groups.values())


def common(keys,table):
    """Finest X-label recoverable from (K,M) for every hidden donor.

    Within a public context, equate cases sharing even one possible output,
    then take transitive closure. Components need not be cliques.
    """
    labels = list(range(len(keys)))
    for group in blocks(keys):
        owner = {}
        def root(i):
            while labels[i]!=i:
                i = labels[i]
            return i
        for i in group:
            for m in set(table[i]):
                u,v = root(i),root(owner.setdefault(m,i))
                labels[max(u,v)] = min(u,v)
        for i in group:
            labels[i] = root(i)
    return labels


def decompose(keys,table):
    """Uniform rows X, independent uniform columns R, K = key(X)."""
    n = len(table)
    check(n==len(keys)>0 and len({len(t) for t in table})==1 and len(table[0]),"rectangle")
    d = len(table[0])
    groups = blocks(keys)
    total = fsum(len(g)*entropy(chain.from_iterable(table[i] for i in g))
                 for g in groups)/n
    at_x = fsum(map(entropy,table))/n
    at_r = fsum(len(g)*fsum(map(entropy,zip(*(table[i] for i in g),strict=True)))
                for g in groups if len(g)>1)/(n*d)
    labels = common(keys,table)
    shared = fsum(len(g)*entropy(labels[i] for i in g) for g in groups)/n
    wave,reader,joint = total-at_x,total-at_r,at_x+at_r-total
    check(min(wave-shared,reader,joint)>-1e-10 and
          abs(wave+reader+joint-total)<1e-10,"information identity")
    return dict(total=total,wave=wave,reader=reader,interaction=joint,
                known_profile=at_r,common_bits=shared,components=labels,
                variable_rows=sum(len(set(row))>1 for row in table))


def witnesses(keys,original,table,labels):
    """Same-sign candidate pairs. Report old distinctions and old ties separately."""
    sets = list(map(set,table))
    out = []
    for g in blocks(keys):
        for i,j in combinations(g,2):
            diff = sum(a!=b for a,b in zip(table[i],table[j],strict=True))
            disjoint = sets[i].isdisjoint(sets[j])
            robust = labels[i]!=labels[j]
            check((not robust or disjoint) and (not disjoint or diff==len(table[i])),"claims")
            out.append([i,j,int(original[i]!=original[j]),diff,int(disjoint),int(robust)])
    return out


def controls():
    # Pure effects, pure interaction, and a three-case overlap chain.
    for table,target in [([[0,0],[1,1]],(1,0,0)),([[0,1],[0,1]],(0,1,0)),
                         ([[0,1],[1,0]],(0,0,1))]:
        d = decompose([0,0],table)
        check(tuple(d[k] for k in ("wave","reader","interaction"))==target,"synthetic control")
    check(common([0,0,0,1],[[0,0],[0,1],[1,1],[1,1]])==[0,0,0,3],"transitive closure")
