"""Post-score audit of the longest chain. Search over evidence, not recipes.

FRAME: readout
OFF-FRAME: anonymous finite recipe systems with binary product descriptions
CARRIER: catalytic_tape
REPRO: python3 -B audit_kiln.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, using a learned consequence to generate another experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: bounded software services, no hardware claim
"""
from itertools import product
from math import prod
import json

import numpy as np
from kiln_check import ROOT, boards, hypotheses, reachable


def survivors(versions,matrix,t,y):
    return [v[matrix[v,t]==((y>>i)&1)] for i,v in enumerate(versions)]


def reach_worlds(versions,matrix,held,t,y,target,d):
    # Even grant the actual measured product as an extra stock.
    # Also try patching only the probed cell in each contradicting table.
    misses = patched = before = after = 0
    for m in product(*versions):
        agree = all(matrix[v,t]==((y>>i)&1) for i,v in enumerate(m))
        pool = np.array(sorted(held))
        before += 1
        after += agree
        for patch in (False,True):
            items = pool
            while True:
                cols = (items[:,None]+(items<<d)).ravel()
                z = np.sum(matrix[list(m)][:,cols].astype(int)<<np.arange(d)[:,None],axis=0)
                if patch:
                    z[cols==t] = y
                added = np.union1d(items,z)
                if target in added:
                    break
                if len(added)==len(items):
                    assert not agree
                    misses += int(not patch)
                    patched += int(patch)
                    break
                items = added
    print('ingredient',target,'worlds before and after',before,after,
          'unreachable before',misses,'with one override',patched)
    assert misses and patched and after


def distinguishing(rows,truth,d,domain):
    # Each binary rival is independent. A single change on a reachable
    # pair breaks the answer, even if it changes the reachable set too.
    columns = [a+(b<<d) for a,b in product(sorted(domain),repeat=2)]
    deviations = []
    for j,rules in enumerate(rows):
        differences = rules[:,columns]!=((np.array(truth)[columns]>>j)&1)
        deviations.extend(differences[differences.any(axis=1)])
    masks = dict(zip(columns,[int.from_bytes(np.packbits(row,bitorder='little').tobytes(),'little')
                              for row in np.array(deviations).T],strict=True))
    return (1<<len(deviations))-1,masks


def available(mask,tests,truth,stock,d):
    have = set(stock)
    while True:
        legal = [a+(b<<d) for a,b in product(sorted(have),repeat=2)]
        more = {truth[t] for t in legal if not tests[t]&mask}-have
        if not more:
            return legal
        have |= more


def fewest(left,tests,truth,stock,d,free=False,block=frozenset()):
    # Hindsight lower bound. More evidence cannot shrink the executable
    # closure. Discard only supersets of another residual at equal depth.
    layer = {left:[]}
    counts = []
    while layer:
        counts.append(len(layer))
        if 0 in layer:
            return counts,[(t%(1<<d),t>>d) for t in layer[0]]
        children = {}
        for rest,path in layer.items():
            legal = tests if free else available(rest,tests,truth,stock,d)
            for t in legal:
                if t not in block and rest & tests[t]:
                    children.setdefault(rest & ~tests[t],path+[t])
        layer = {}
        for k in sorted(children,key=int.bit_count):
            if not any(not (v & ~k) for v in layer):
                layer[k] = children[k]
    return counts,None


def main():
    assert __debug__
    seed,d,stock,truth = list(boards())[19]
    e = json.loads((ROOT/'kiln_stream.jsonl').read_text().splitlines()[19])
    assert e['seed']==seed==995304 and d==6
    trace = e['live']['trace']
    matrix,support = hypotheses(d)
    versions = [np.arange(len(matrix)) for _ in range(d)]
    held = set(stock)
    measured = 0
    domain = reachable(stock,d,truth)
    probes = [a+(b<<d) for a,b,y,r in trace if r]
    for step,(a,b,y,r) in enumerate(trace):
        if r:
            t = a+(b<<d)
            if measured==10:
                residual,tests = distinguishing([matrix[v] for v in versions],truth,d,domain)
                print('before reading 11',prod(map(len,versions)),'models',residual.bit_count(),
                      'distinct field rivals counted separately')
                for free in (True,False):
                    counts,path = fewest(residual,tests,truth,held,d,free)
                    print('free ingredient access',free,counts,path)
                    assert len(path)==(3 if free else len(probes)-10)
                print('forbid measuring all three',fewest(residual,tests,truth,held,d,
                                                         block=set(probes[10:13])))
                now = residual
                for j in range(10,len(probes)):
                    assert probes[j] in available(now,tests,truth,held,d)
                    now &= ~tests[probes[j]]
                assert now==0
                # A narrower one-left, one-right prior with both essential.
                mixed = [v[[int(h & 63).bit_count()==int(h>>6).bit_count()==1
                            for h in support[v]]] for v in versions]
                rem,tab = distinguishing([matrix[v] for v in mixed],truth,d,domain)
                print('mixed only',fewest(rem,tab,truth,held,d))
            if measured in (10,11,12):
                assert y in held
                assert not trace[step+1][-1]
                reach_worlds(versions,matrix,held,t,y,trace[step+1][2],d)
            versions = survivors(versions,matrix,t,y)
            measured += 1
        held.add(y)
    # Off-class falsifier. Redirect the first implicit ingredient only.
    u,v,w,_ = next(row for row in trace if not row[3])
    assert (u+(v<<d)) not in probes
    mutant = truth.copy()
    mutant[u+(v<<d)] = w^1
    assert all(mutant[t]==truth[t] for t in probes)
    # Check the actual physical transcript separately after a silent error.
    for a,b,y,r in trace:
        if (a,b)==(u,v):
            break
        assert mutant[a+(b<<d)]==y
    print('first unsupported silent result outside class',u,v,w,w^1)
    # A truly silent error on an entry never used in either phase.
    used = set(probes)|{a+(b<<d) for a,b,*_ in trace+e['live']['program']}
    t = next(z for z in tests if z not in used)
    other = truth.copy()
    other[t] ^= 1
    assert all(other[p]==truth[p] for p in used)
    assert not any(np.array_equal(x, np.asarray(other)%2) for x in matrix)
    assert reachable(stock,d,other) >= domain
    print('unseen handbook flip',t%64,t>>d,truth[t],other[t])


if __name__=='__main__':
    main()
