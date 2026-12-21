"""Independent reference count, teaching causality and the indistinguishable join.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B replay_access.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learn when an extra reference can be replaced
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible tables with declared extra sensor access
"""
from collections import Counter
from itertools import product
from pathlib import Path
import json

from audit_reference import Lab, load_law, worlds
from access import run


def evaluate(w,q):
    stack = []
    for c in reversed(q):
        if c=='+':
            x,y = stack.pop(),stack.pop()
            stack.append(w[y][x])
        else:
            stack.append('abc'.index(c))
    assert len(stack)==1
    return stack[0]


def closure(w,initial,controllers):
    # Independent saturation operating directly on the true carrier.
    reached = set(initial)
    while True:
        more = set()
        for x,y in product(reached,controllers|reached):
            more.add(w[y][x])
        if more<=reached:
            return reached
        reached |= more


def payment(w,k,expressions):
    stock = set(range(k))
    side = stock|{evaluate(w,q) for q in expressions}
    # Regardless of whether a stock was already known or bought, it
    # belongs to the closure of that prefix at the next decision.
    return sum(i not in closure(w,range(i),side) for i in range(1,k))


def minimum(w,k):
    all_states = closure(w,range(k),set())
    counted = set()
    charge = -1
    for i in range(k):
        if i in counted:
            continue
        charge += 1
        todo = [i]
        counted.add(i)
        for x in todo:
            for r in all_states:
                y = w[r][x]
                if y not in counted:
                    todo.append(y)
                    counted.add(y)
    assert counted==all_states
    return charge


def late_join(n):
    # a alone, b starts an invisible cycle. Until the last control
    # is prepared, all replies equal those on a two-state identity bench.
    base = (0,)+tuple(range(2,n+2))+(1,)
    final = list(base)
    final[0],final[-1] = final[-1],final[0]
    w = (base,)*(n+1)+(tuple(final),)
    assert minimum(w,2)==0
    assert all(sorted(c)==list(range(len(w))) for c in w)
    q = 'b'
    for j in range(n):
        assert evaluate(w,'+a'+q)==0
        q = '+'+q+'a'
    assert evaluate(w,'+a'+q)!=0
    return w


def check():
    data = json.loads(Path(__file__).with_name('access_results.json').read_text())
    law = load_law()
    stats = {}
    history = []
    for family,i,stocks,w in worlds():
        panel = data['panels'][family]
        if family not in stats:
            assert history==panel['start']
            stats[family] = Counter()
        offset = i if family=='teach' else i-1
        k = len(stocks)
        paid = payment(w,k,history)
        floor = minimum(w,k)
        c = stats[family]
        c['minimum'] += floor
        assert paid>=floor
        modes = dict(live=paid, none=payment(w,k,()),
                     pairs=payment(w,k,[f'+{a}{b}' for a in stocks for b in stocks]),
                     prepay=k-1, withhold='O' if paid else '0')
        if family=='five':
            modes['frozen'] = payment(w,k,panel['start'])
        for arm,v in modes.items():
            assert str(v)==panel['arms'][arm]['status'][offset], (family,i,arm)
        c['wins vs none'] += paid<modes['none']
        c['wins vs pairs'] += paid<modes['pairs']
        c['losses vs pairs'] += paid>modes['pairs']
        c['no paid access'] += paid==0
        c['possible free'] += floor==0
        change = dict(panel['learning']).get(i,[])
        if paid>floor:
            assert change
            # Confirm the credit from the new expressions on a rerun
            # with no new teachers. This never changes the original score.
            extra = run(Lab(w,stocks),stocks,law,history+change)
            assert extra['model'] and len(extra['activated'])-1==floor
            c['relearned'] += 1
            c['replay reads'] += extra['reads']
            c['replay operations'] += extra['operations']
        else:
            assert not change
        history += change
        assert payment(w,k,history)==floor
        compatible = [q for q in data['memory'] if k==3 or 'c' not in q]
        assert payment(w,k,compatible)==floor
    assert history==data['memory']
    for family,c in stats.items():
        assert data['panels'][family]['minimum']==c['minimum']
        print(family,dict(c))
    assert minimum(((0,1),(0,1)),2)==1
    for n in (3,9,129):
        late_join(n)
    print('Late joins checked at 3, 9, 129')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    check()
