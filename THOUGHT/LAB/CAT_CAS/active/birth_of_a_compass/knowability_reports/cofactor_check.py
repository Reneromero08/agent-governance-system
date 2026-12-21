"""Independent local truth tables and substitution counterfactuals.

FRAME: readout
OFF-FRAME: integer observations with diminishing returns
CARRIER: catalytic_tape
REPRO: python3 -B audit_cofactor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering equivalences before measuring extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from functools import reduce
from math import prod
from operator import or_
from cofactor import predict


def truth(kind, items):
    if kind == 'cover':
        return sum(any(v & (1<<j) for v in items) for j in range(5))
    if kind == 'cap':
        return min(len(items), items[0]) if items else 0
    labels = list(range(5))
    for u,v in items:
        a,b = labels[u],labels[v]
        labels = [a if t == b else t for t in labels]
    return 5-len(set(labels))


def certify(spec, out):
    # Rebuild the independent tables by brute force only on hidden blocks.
    blocks, assignment = {}, []
    for i,(j,k,v) in enumerate(spec):
        blocks.setdefault(j,[]).append((1<<i,v))
        assignment.append(j)
    masks, tables = {}, {}
    for j,items in blocks.items():
        masks[j] = sum(b for b,_ in items)
        table = tables[j] = {0:0}
        for b,_ in items:
            for x in list(table):
                table[x|b] = truth(spec[b.bit_length()-1][1],
                                   [v for w,v in items if (x|b)&w])
    def score(x):
        return sum(tables[j][x & m] for j,m in masks.items())
    log = out['log']
    assert all(score(x) == y for x,y in log)
    start = checks = savings = links = 0
    active, path = {}, {}
    witness = None
    for i,(end,changed) in enumerate(out['steps']):
        bit = 1<<i
        group = assignment[i]
        bound = masks[group] & (2*bit-1)
        domain = changed[-1][0]
        assert domain & bit and not domain & ~bound
        assert start < end and all(bit <= x < bit*2 for x,_ in log[start:end])
        experiment, y = log[start]
        assert experiment == bit | sum(p[-1][1] for p in active.values())
        best = []
        for m in list(active):
            if not m & domain:
                continue
            assert m & domain == m
            p = active.pop(m)
            _,r,v = p[-1]
            # Removing this factor strictly raises the new marginal.
            assert score(experiment & ~r) + v > y
            if m != r:
                undo = experiment | m
                assert score(undo) == y and undo.bit_count() > experiment.bit_count()
                savings += (m ^ r).bit_count()
                links += 1
                if len(path[m]) > len(best):
                    best = path[m]
                if witness is None:
                    # Before the first read, extend the old function by
                    # a private contribution of either one or two.
                    assert score(m) == score(r) == v and all(x<bit for x,_ in log[:start])
                    assert score(bit-1) + 2 <= 1023
                    witness = dict(step=i+1, bundle=m, generator=r, before=v,
                                   possible=[v+1,v+2], observed=score(r|bit))
        path[domain] = best + [i+1]
        active[domain] = changed
        assert sum(active) == 2*bit-1 and reduce(or_,active) == 2*bit-1
        local = [p for m,p in active.items() if m & bound]
        table = tables[group]
        for c,r,v in changed:
            assert r & ~c == 0 and table[r] == table[c] == v
            assert all(table[c|b] > v for b,_ in blocks[group] if b & (domain ^ c))
        assert len(set(c for c,_,_ in changed)) == len(changed)
        x = bound
        while True:
            assert predict(local,x) == table[x]
            checks += 1
            if not x:
                break
            x = (x-1) & bound
        start = end
    assert start == len(log) and len(out['steps']) == len(spec)
    return dict(local=checks, factors=len(active), classes=prod(map(len,active.values())),
                rows=sum(map(len,active.values())), links=links, saved=savings,
                longest=max(path.values(),key=len), witness=witness)


def controls():
    # One plateau fails on a monotone service with a complementary pair.
    f = lambda x:int(bool(x&1)) + int(x&6 == 6)
    assert f(1) == f(3) and f(5) != f(7)
    # Pairwise independence still misses a three-way cap.
    g = lambda x:min(2,x.bit_count())
    assert g(3) == g(5) == g(6) == g(7) == 2


if __name__ == '__main__':
    import json
    from pathlib import Path
    assert __debug__
    controls()
    for line in Path(__file__).with_name('cofactor_stream.jsonl').read_text().splitlines():
        e = json.loads(line)
        for arm in ('live','mid','single','direct','neg'):
            assert certify(e['spec'],e[arm]) == e['certificate']
        print(e['label'],e['certificate'])
