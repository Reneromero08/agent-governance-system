"""Independently check the fitted language, truth tables, and serialized detectors.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B check_induction.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, derive a path evaluator and test aggregation from stock collisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: one finite primitive, unknown reversible slot, stock lamps
"""
from itertools import product
import json
from pathlib import Path
from audit_induction import transfer,training
from audit_cover import cases

HERE = Path(__file__).resolve().parent


def evaluate(w,q,x):
    stack = []
    for c in reversed(q):
        if c=='+':
            stack.append(w.table[tuple(stack.pop() for _ in range(w.d))])
        else:
            stack.append(x if c=='?' else 'ab'.index(c))
    assert len(stack)==1
    return stack[0]


def solve():
    receipt = json.loads((HERE/'induction_results.json').read_text())
    assert receipt['deleted'] is None
    words = receipt['words']
    for w,row in zip(training(),receipt['teaching'],strict=True):
        collapsed = []
        for i,word in enumerate(words):
            values = {0,1}
            for j in reversed(word):
                values = {w.table[(x,0) if j==0 else (0,x)] for x in values}
            if len(values)==1:
                collapsed.append(i)
        assert collapsed==row['collapse']
    assert receipt['learned']==dict(accept=[True,False],transitions=[1,0,1,1],
                                     inner='any',outer='all')
    for d in (2,3,4):
        for h in range(1,9):
            for word in product(range(d),repeat=h):
                for slot in range(d):
                    state = 0
                    for j in word:
                        state = receipt['learned']['transitions'][2*state+(slot==j)]
                    assert receipt['learned']['accept'][state]==(set(word)=={slot})
    for (panel,name,w),r in zip(transfer(),receipt['rows'],strict=True):
        assert r['correct'] and not r['broken'] and r['name']==name and w.slot in r['slots']
        ids = [0,1]
        for sample,tests in r['rules']:
            i = evaluate(w,sample,None)
            matched = [x for x in w.states if all(evaluate(w,p,x)=='ab'.index(c)
                                                  for c,p in tests)]
            assert matched==[i]
            ids.append(i)
        assert sorted(ids)==w.states

    rows = list(map(json.loads,(HERE/'cover_stream.jsonl').read_text().splitlines()))
    for tick,(_,name,w) in enumerate(cases()):
        if tick==442:
            assert name=='K' and rows[tick]['arms']['first']['correct'] is False
            assert [x for x in w.states if evaluate(w,'+a?',x)==0]==[2,3,4]
            assert [x for x in w.states if evaluate(w,'+?b',x)==0]==[2]
            assert evaluate(w,'++aab',None)==0 and evaluate(w,'++abb',None)!=0
    for panel in ('cold','stream','path'):
        pool = [r['arms'] for r in rows if r['panel']==panel]
        for arm in ('live','trusted','erased','flat','first'):
            group = [r[arm] for r in pool]
            print(panel,arm,len(group),'bill',sum(r['bill'] for r in group),
                  'broken',sum(bool(r['broken']) for r in group),
                  'wrong',sum(r['correct'] is False for r in group),
                  'open',sum(r['correct'] is None for r in group))
    print('verified')


if __name__=='__main__':
    assert __debug__
    solve()
