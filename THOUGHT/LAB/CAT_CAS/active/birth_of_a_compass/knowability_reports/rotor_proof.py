"""After the seal, recover the switch atlas with only three-pulse tests.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_rotor.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning context substitutions and recursively factoring actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim
"""
from collections import Counter
from itertools import product
from math import factorial
from random import Random
import json
from pathlib import Path

from audit_rotor import Tape,alphabet,truth


def atlas(ids,read):
    cost = Counter()
    cache = {}

    def blocked(x,y):
        if (x,y) not in cache:
            cache[x,y] = read((x,y,x)) == 3
        return cache[x,y]

    def top(group):
        x = group[0]
        for y in group[1:]:
            if blocked(x,y):
                x = y
        return x

    def shape(group):
        if len(group) == 2:
            return None,*group
        a = top(group)
        rest = [i for i in group if i != a]
        u = top(rest)
        split = {i for i in rest if i == u or blocked(i,u)}
        assert len(rest) == 2*len(split)
        return (a,shape([i for i in rest if i in split]),
                shape([i for i in rest if i not in split]))

    def name(obj):
        return obj if isinstance(obj,int) else obj[0]

    compared = {}

    def match(x,a,y):
        if (x,a,y) not in compared:
            compared[x,a,y] = read((x,a,y)) == 1
        return compared[x,a,y]

    def orient(a,left,right,perm):
        if isinstance(left,int):
            perm[left] = right
            return
        x,p,q = left
        y,r,s = right
        if x is not None:
            perm[x] = y
        cost['bits'] += 1
        if name(p) is None:
            # No pulse addresses a leaf as a whole. Either color can
            # witness branch membership. Reuse the first hit below.
            if not any(match(p[1],a,c) for c in r[1:]):
                r,s = s,r
        elif not match(name(p),a,name(r)):
            r,s = s,r
        orient(a,p,r,perm)
        orient(a,q,s,perm)

    def equations(tree):
        a,l,r = tree
        if a is None:
            return {}
        perm = {}
        orient(a,l,r,perm)
        first = equations(l)
        second = {(perm[b],perm[c]):perm[d] for (b,c),d in first.items()}
        both = {(a,x):y for x,y in perm.items()}
        both.update({(a,y):x for x,y in perm.items()})
        return first | second | both

    tree = shape(ids)
    cost['shape'] = len(cache)
    eq = equations(tree)
    cost['orients'] = len(compared)
    return eq,cost


def counterexamples():
    labels = alphabet(1)
    alt = labels[:]
    alt[3],alt[4] = alt[4],alt[3]
    x,y = Tape(labels),Tape(alt)
    for a,b in product(range(5),repeat=2):
        assert x.measure((a,b,a)) == y.measure((a,b,a))
    assert (x.measure((1,0,3)),y.measure((1,0,3))) == (1,3)
    w = (0,1,0,3)
    assert x.measure(w) == 0 and y.measure(w) == 2
    # Same visible simulator at every length with one extra, invisible bit.
    assert w.count(1)%2 == 1 and x.effect(w) == x.effect(())


def study():
    records = list(map(json.loads,Path(__file__).with_name(
        'rotor_stream.jsonl').read_text().splitlines()))
    assert len(records)==19
    total = Counter()
    for d in range(6):
        stats = Counter()
        for r in records[1+3*d:4+3*d]:
            labels = alphabet(d)
            Random(r['seed']).shuffle(labels)
            n = len(labels)
            t = Tape(labels)
            actual,cost = atlas(list(range(n)),t.measure)
            assert actual == {(a,b):c for (a,b),c in truth(labels).items()
                              if c is not None and c != b}
            assert cost['bits'] == 2**(d+1)-2-d
            assert abs(cost['bits']-cost['orients']) <= max(0,2**(d-1)-1)
            assert cost['orients']+cost['shape'] == t.work['reads']
            stats.update(cost)
            stats['atlas'] += t.work['pulses']
            stats['atlas_forks'] += t.work['forks']
            stats['sparse'] += len(actual)
            stats['lower'] += (factorial(n) // (2**(d+1))-1).bit_length()
            for mode,c in r['calibration'].items():
                stats[mode+'_setup'] += c['pulses']
                stats[mode+'_reads'] += c['reads']
                stats[mode+'_forks'] += c['forks']
            c = r['calibration']['live']
            stats.update({k:c.get(k,0) for k in ('cells','observed','inferred','attempts')})
            stats['verify'] += r['verify']['pulses']
            jobs = r['jobs'].values()
            for x in jobs:
                stats.update(x['lengths'])
                stats['raw'] += x['original']
                stats['wrong'] += int(bool(x['wrong']))
                stats['strict'] += int(x['lengths']['live'] < x['lengths']['fixed'])
                stats.update(x['live'])
                stats['literal_cmp'] += x['literal_cmp']
                stats['fixed_cmp'] += x['fixed_cmp']
            for name in ['live','cold','direct','atlas']:
                setup = t.work['pulses'] if name=='atlas' else r['calibration'][name]['pulses']
                saved = sum(x['original']-x['lengths']['live'] for x in jobs)
                stats[name+'_net_wins'] += int(saved>setup)
        print(d,*[stats[k] for k in ('raw','literal','fixed','live','wrong',
            'cold_setup','live_setup','direct_setup','atlas','shape','bits','orients','lower',
            'live_net_wins','atlas_net_wins')])
        total.update(stats)
    print(dict(sorted(total.items())))


if __name__ == '__main__':
    counterexamples()
    study()
