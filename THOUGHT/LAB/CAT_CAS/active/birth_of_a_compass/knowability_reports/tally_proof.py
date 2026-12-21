"""Reconstruct rule evidence independently and bound two-point sensors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_tally.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, deriving recursive decision costs from self-generated subproblems
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
from functools import lru_cache
from itertools import product
import json
from pathlib import Path

from lantern_reference import library


def tables(r):
    n = r['n']
    U = frozenset(range(n))
    words = library(n,r['cols'])
    win = {frozenset(x for x in U if a[x]==r['goal'][x]) for a in words}
    fixed = {frozenset(x for x in U if a[x]==x) for a in words}
    reply = {frozenset(x for x in U if r['lamp'][a[x]]) for a,w in words.items()
             if len(w)<=r['radius']}
    rows = dict(point={frozenset([x]) for x in U},action=win,lamp=reply,fixed=fixed)
    return U,rows


def infer(r):
    U,rows = tables(r)
    tags = {k:{x:frozenset(s for s in values if x in s) for x in U}
            for k,values in rows.items()}

    def predict(rule,B):
        f,invert,op,offset,lens = rule
        agg = max if op=='max' else min
        scores = [len({tags[lens][x] for x in B if (x in s)!=invert}) for s in rows[f]]
        return max(0,agg(scores)-offset)

    @lru_cache(None)
    def exact(B):
        if any(B<=s for s in rows['action']):
            return 0
        return 1+min(max(exact(B-s),exact(B&s)) for s in rows['lamp'] if B-s and B&s)

    evidence = []
    for q in r['study']['questions']:
        B = frozenset(x for x in U if q['on']>>x & 1)
        assert len(B)<=8 and q['actual']==exact(B)
        assert predict(q['rule'],B)==q['expected']
        if q['violated']:
            w = q['rule']
            expected = (0 if any(B<=s for s in rows['action']) else
                        1+min(max(predict(w,B-s),predict(w,B&s))
                              for s in rows['lamp'] if B-s and B&s))
            assert expected!=q['expected']
        evidence.append((B,q['actual']))
    expressions = list(product(rows,(0,1),('min','max'),(0,1),rows))
    def eligible(ev):
        return [e for e in expressions if all(predict(e,b)==y for b,y in ev)]
    for i in range(len(evidence)+1):
        left = eligible(evidence[:i])
        physical = [e for e in left if e[-1]=='point']
        print('after',i,'physical',len(physical),'extended',len(left))
        if i:
            assert (len(physical) or len(left))==r['study']['questions'][i-1]['after']
    assert len(left)==1 and list(left[0])==r['live']['rule']
    print('withhold one label from final evidence',
          [len(eligible(evidence[:i]+evidence[i+1:])) for i in range(len(evidence))])
    return list(left[0])


def paired(r):
    U,rows = tables(r)
    replies = rows['lamp']
    edges = {min((s,U-s),key=len) for s in replies}
    assert all(len(e)==2 for e in edges) and frozenset().union(*edges)==U
    assert all(any(len(e&s)==1 for s in replies) for e in edges)
    def terminal(B):
        return any(B<=s for s in rows['action'])

    @lru_cache(None)
    def matching(B):
        if not B:
            return 0
        x = min(B)
        return max([matching(B-{x})]+[1+matching(B-e) for e in edges if x in e and e<=B])

    k = min(len(U-s)-matching(U-s) for s in rows['action'])
    # All minimum covers are represented by their unions. Examine which
    # final deviations could themselves stop immediately.
    unions = {frozenset()}
    for _ in range(k-1):
        unions = {a|e for a in unions for e in edges}
    assert not any(terminal(U-a) for a in unions)
    last = [(a,e) for a in unions for e in edges if terminal(U-a-e)]
    assert last
    easy = [(a,e) for a,e in last if terminal(e-a)]
    optimum = k+int(not easy)
    assert optimum==r['reference']['recursion']==r['live']['receipt']['reads']
    assert not r['live']['certified'] and r['live']['loss']==2
    print('paired',len(U),'prediction',r['live']['prediction'],'cover',k,
          'last can stop',bool(easy),'optimal',optimum)


def counts(rows):
    print('boards',len(rows),'states',sum(r['n'] for r in rows))
    for group in ('paid','acquisition'):
        print(group,dict(sum((Counter(r[group]) for r in rows),Counter())))
    for arm in ('live','cold','physical','corrupted','erase','direct'):
        receipts = [r[arm] if arm=='direct' else r[arm]['receipt']
                    for r in rows if arm in r and (arm=='direct' or 'receipt' in r[arm])]
        if not receipts:
            continue
        print(arm,sum(bool(r[arm].get('certified')) for r in rows),
              dict(sum(map(Counter,receipts),Counter())))
    print('live work',dict(sum((Counter(r['live']['work']) for r in rows),Counter())))


def main():
    rows = list(map(json.loads,Path(__file__).with_name('tally_stream.jsonl').read_text().splitlines()))
    assert len(rows)==34
    rule = infer(rows[0])
    for r in rows:
        assert r['live']['rule']==rule
        if r['train'] and r['i']:
            assert not r['study']['questions']
        if r['kind']!='adverse':
            assert r['live']['certified'] and r['live']['receipt']['reads']==r['direct']['reads']
        if r['kind']=='history':
            assert (r['live']['receipt']['reads'],r['live']['receipt']['moves'])==(2,239)
        if not r['train']:
            assert r['physical']['status']==r['corrupted']['status']=='no_rule'
    for group in (rows[:12],rows[12:30],rows[30:31]):
        counts(group)
    print('training search',rows[11]['study']['work'])
    for r in rows[31:]:
        paired(r)


if __name__=='__main__':
    assert __debug__
    main()
