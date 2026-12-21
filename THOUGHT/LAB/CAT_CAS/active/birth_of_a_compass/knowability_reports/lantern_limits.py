"""Audit suffix provenance, aggregate bills and certify the singleton limit.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_lantern.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating restored experiments from impossible joint actions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter,deque
import json
from pathlib import Path

from lantern_reference import library,probe


def lineage(r):
    lamp,cols = r['lamp'],r['model']
    instruments = {():lamp}
    for task in r['tasks']:
        live = task['live']
        for w,(x,y) in live['new']:
            word = tuple(w)
            assert word[1:] in instruments and word not in instruments
            col = cols[word[0]]
            parent = instruments[word[1:]]
            result = tuple(parent[i] for i in col)
            assert result[x] != result[y] and result == probe(cols,lamp,w)
            instruments[word] = result
        assert len(instruments) == live['cache']
        stack = [live['tree']] if live.get('tree') else []
        while stack:
            t = stack.pop()
            if 'ask' in t:
                assert tuple(t['ask']) in instruments
                stack.extend(t['children'])
        for mode in ('live','cold','sham','direct','identify'):
            assert not task[mode].get('cost',{}).get('cap')
            assert task[mode].get('status') != 'cap'
        assert not live.get('remove',{}).get('cap')
        if live['status']=='ok':
            assert live['cost']['radius']==task['cold']['cost']['radius']==task['direct']['radius']


def totals(rows):
    tasks = [a for r in rows for a in r['tasks']]
    print('boards',len(rows),'tasks',len(tasks),'calibration',
          dict(sum((Counter(r['paid']) for r in rows),Counter())))
    for mode in ('live','cold','sham','direct','identify'):
        counts,work,stats = Counter(),Counter(),Counter()
        for a in tasks:
            item = a[mode]
            work.update(item.get('work',{}))
            stats['new'] += len(item.get('new',[]))
            if 'cost' not in item:
                counts['wall'] += 1
                continue
            v = item['cost']
            counts[('open' if v['radius']==-1 else 'raw' if not v['radius'] else 'invent')] += 1
            for k in ('max_reads','max_moves','all_reads','all_probing','all_act','size','branches'):
                stats[k] += v[k]
        print(mode,dict(counts),dict(stats),dict(work))
    ok = [a for a in tasks if 'cost' in a['live']]
    def cmp(a,b):
        return (a>b)-(a<b)
    for m in ('direct','cold','identify'):
        print(m,Counter(cmp(a['live']['cost']['max_reads'],a[m]['cost']['max_reads'])
                        for a in ok if 'cost' in a[m]))
    cuts = [a['live']['remove'] for a in ok if 'remove' in a['live']]
    print('fully necessary generation depths',
          Counter(len(x['cuts']) for x in cuts if all(y['build_block'] for y in x['cuts'])))
    print('exact read census',Counter((a['live']['cost']['max_reads'],
            a['live']['remove']['best']) for a in ok if a['live'].get('remove',{}).get('best') is not None))
    print('worst storage',max(a['live']['symbols'] for a in tasks),
          'verified starts',sum(len(a['goal']) for a in ok),
          'hits',sum(bool(a['live']['work'].get('earlier_hits')) for a in ok))


def agreement(r):
    # Separate proof on paths. Each permitted question isolates one address.
    cols,lamp = r['model'],r['lamp']
    assert sum(lamp)==1
    n = len(lamp)
    paths = {lamp.index(1):()}
    q = deque(paths)
    while q:
        x = q.popleft()
        for p,c in enumerate(cols):
            y = c[x]
            if y not in paths:
                paths[y] = (p,)+paths[x]
                q.append(y)
    assert len(paths)==n
    group = library(n,cols)
    assert len(group)==r['group']
    for x,w in paths.items():
        assert probe(cols,lamp,w) == tuple(int(i==x) for i in range(n))
    for j,a in enumerate(r['tasks'][:2]):
        g,v = a['goal'],a['live']['cost']
        # Price all leaves by exactly the addresses where they need exceptions.
        candidates = []
        for op,w in group.items():
            error = tuple(x for x,y in enumerate(op) if y != g[x])
            d = max((len(paths[x]) for x in error),default=-1)
            candidates.append((d,len(error),sum(len(paths[x]) for x in error),w,error))
        d,m,price,leaf,errors = min(candidates)
        assert d==v['radius']
        for x in errors:
            assert any(op[x]==g[x] for op in group)
        print('agreement',n,j,'radius',d,'read optimum/live',m,v['max_reads'],
              'all-negative sensing',2*price,'live worst moves',v['max_moves'])
        if n==64 and j==0:
            assert sorted(len(paths[x]) for x in errors)==[59,60]
            assert not leaf and price==119 and m==2
            # Even with no read limit, any alternate default action
            # at this radius would require more than 238 sensing moves.
            assert all(2*c>238 or not w for h,_,c,w,_ in candidates if h<=d)
            previous = 0
            for x in errors:
                assert any(col[x]==g[x] for col in cols)
                previous += 2*len(paths[x])
            assert previous+1==239
            # Execute the two-question policy on all 64 starts.
            costs = []
            for start in range(n):
                state = start
                moves = 0
                for x in errors:
                    w = paths[x]
                    for p in w:
                        state = cols[p][state]
                    flag = lamp[state]
                    for p in reversed(w):
                        state = cols[p][state]
                    assert state == start
                    moves += 2*len(w)
                    if flag:
                        p = next(i for i,c in enumerate(cols) if c[x]==g[x])
                        state = cols[p][state]
                        moves += 1
                        break
                assert state==g[start]
                costs.append(moves)
            assert max(costs)==239


if __name__ == '__main__':
    assert __debug__
    rows = list(map(json.loads,Path(__file__).with_name('lantern_stream.jsonl').read_text().splitlines()))
    assert len(rows)==31
    for r in rows:
        lineage(r)
    for section in (rows[:2],rows[2:10],rows[10:22],rows[22:],rows[2:]):
        totals(section)
    for r in rows:
        if r['kind']=='end':
            agreement(r)
