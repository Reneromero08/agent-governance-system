"""Audit logical uniqueness, exact activation depths, negative controls and cost.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_fusion.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning when a branching control can become a reusable operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import product
from pathlib import Path
import json

from lantern_reference import library,probe


def truth():
    # On each address use the most favorable other choice to lower-bound
    # the required function and the best possible fixed bit to upper-bound it.
    for side in (0,1):
        feasible = []
        for f in range(16):
            def holds(z,x):
                out = (f>>(2*z+x))&1
                return (all((v if z==side else x)<=out for v in (0,1))
                        and any((v if z==side else x)>=out for v in (0,1)))
            if all(holds(z,x) for z,x in product((0,1),repeat=2)):
                feasible.append(f)
        print('side, unique operator',side,feasible)
        assert feasible == ([11] if side==0 else [14])


def activation(r):
    n = r['n']
    universe = frozenset(range(n))
    words = library(n,r['cols'])
    actions = {frozenset(x for x in universe if p[x]==r['goal'][x]) for p in words}
    questions = {frozenset(x for x in universe if r['lamp'][p[x]]) for p in words}

    @lru_cache(None)
    def possible(S,h):
        if any(S<=a for a in actions):
            return True
        return h>0 and any(possible(S&q,h-1) and possible(S-q,h-1)
                           for q in questions if S&q and S-q)

    def read(bits):
        return frozenset(x for x in universe if bits>>x&1)
    a = r['live']
    events = []
    for h,log in enumerate(a['layers']):
        # Independently decide the first horizon of each side.
        blocked = {q for q in questions if not (possible(q,h) or possible(universe-q,h))}
        events.append(len(blocked))
        if 'missing' in log:
            assert blocked==set(map(read,log['missing']))
        if h<len(a['layers'])-1:
            assert blocked
    if a['status']=='compiled':
        assert not blocked
        for change,q,side,f,w in a['layers'][-1]['ops']:
            assert f==(14 if side else 11)
            need = read(q) if side else universe-read(q)
            assert need==read(change) and need<=read(w) and possible(read(w),h)
        assert possible(read(a['origin']),h)
        permitted = {read(p) for p,q,side,f,w in a['layers'][-1]['ops']}
        end = read(a['origin'])
        for move in a['path']:
            assert read(move) in permitted
            end = end|read(move)
        assert end==universe
    else:
        assert possible(universe,h)
    return events


def totals(rows):
    print(len(rows),'devices',sum(r['n'] for r in rows),'starts')
    for item in ('paid','acquisition'):
        print(item,dict(sum((Counter(r[item]) for r in rows),Counter())))
    print('activation',Counter((r['live']['status'],len(r['live']['layers'])-1) for r in rows))
    for mode in ('live','cold','previous','binary','erase','sham'):
        arms = [r[mode] for r in rows]
        print(mode,dict(Counter(a['status'] for a in arms)),
              dict(sum((Counter(a['work']) for a in arms),Counter())),
              dict(sum((Counter(a.get('bill',{})) for a in arms),Counter())))
    print('direct splits',sum(r['direct']['splits'] for r in rows),
          'caps',Counter(r['direct'].get('cap') for r in rows))
    print('prior matched depth',sum(r['previous']['bill']['reads']==r['optimum'] for r in rows))
    print('lower sham',sum(r['sham']['depth']<r['optimum'] for r in rows))
    print('movement changes',Counter((x>y)-(x<y) for x,y in
          [(r['live']['bill']['probing']+r['live']['bill']['final'],
            r['previous']['bill']['probing']+r['previous']['bill']['final']) for r in rows]))


def loss(r):
    # Post-score counterexample. No changes to the submitted policy.
    words = library(r['n'],r['cols'])
    U = set(range(r['n']))
    correct = {w:{x for x in U if a[x]==r['goal'][x]} for a,w in words.items()}
    def walk(t,S):
        if 'ask' in t:
            q = probe(r['cols'],r['lamp'],t['ask'])
            for bit,c in enumerate(t['children']):
                yield from walk(c,{x for x in S if q[x]==bit})
        else:
            key = tuple(t['act'])
            assert S<=correct[key]
            for w,E in correct.items():
                if len(w)<len(key) and S<=E<correct[key]:
                    yield (sorted(S),w,sorted(E),key,sorted(correct[key]))
                    break
    return list(walk(r['live']['tree'],U))


def main():
    records = list(map(json.loads,Path(__file__).with_name('fusion_stream.jsonl').read_text().splitlines()))
    assert len(records)==41
    truth()
    for r in records:
        assert r['live']['bill']['reads']==r['optimum']
        assert not r['previous']['certified']
        assert r['erase']['status']=='no_rewrite'
        assert r['live']['tree']==r['cold']['tree']
        events = activation(r)
        if len(events)>=4 or r['i'] in (1,35,36):
            print('activation',r['i'],events,'optimal readings',r['optimum'])
    witnesses = [loss(r) for r in records[3:]]
    print('strict dominance losses',sum(map(bool,witnesses)),sum(map(len,witnesses)),witnesses[0])
    totals(records[:3])
    totals(records[3:])
    totals(records[31:])


if __name__=='__main__':
    assert __debug__
    main()
