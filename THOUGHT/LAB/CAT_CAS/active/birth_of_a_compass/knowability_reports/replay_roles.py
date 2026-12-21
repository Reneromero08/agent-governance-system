"""Independent value-space proof replay, without program search or lamp feedback.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B replay_roles.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generative role transfer and limits of free experimentation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments and a worst-case theorem
"""
from collections import Counter
from itertools import product
from pathlib import Path
import json
from audit_roles import panels
from audit_reference import sid


def closed(w,known,ops):
    # Invert the graph relation instead of following recipes.
    while True:
        extra = {x for x in range(len(w)) if x not in known and
                 any(w[j][x] in known for j in known|ops)}
        if not extra:
            return known
        known = known|extra


def cost(w,stocks):
    fixed = set(stocks)
    known = closed(w,{stocks[0]},fixed)
    while not fixed<=known:
        # True values reachable by all unfiltered recipes of size <=2.
        atoms = known|fixed
        pairs = {w[r][x] for x,r in product(atoms,repeat=2)}
        triples = {w[r][x] for x,r in product(atoms,pairs)}
        triples |= {w[r][x] for x,r in product(pairs,atoms)}
        ops = atoms|pairs|triples
        more = closed(w,known,ops)
        if more==known:
            break
        known = more
    else:
        return 0
    # Once stable, the named atoms and previously used controllers
    # are contained in the final full bank of physical values.
    paid = 0
    for x in stocks:
        if x not in known:
            paid += 1
            known = closed(w,known|{x},ops)
    return paid


def main():
    data = json.loads(Path(__file__).with_name('role_results.json').read_text())
    totals = Counter()
    for panel,i,letters,w in panels():
        ix = i-(panel=='star')
        arms = data[panel]['arms']
        want = str(cost(w,list(map(sid,letters))))
        assert arms['roles']['status'][ix]==want
        full = arms['full']['status'][ix]
        assert full in ('X',want)
        if panel=='reversed':
            assert want==data['seven']['arms']['roles']['status'][ix]
            continue
        totals['worlds'] += 1
        totals['caps_full'] += full=='X'
        for a,r in arms.items():
            if r['status'][ix]=='X':
                continue
            d = int(r['status'][ix])-int(want)
            totals[a+' delta'] += d
            totals[a+' wins'] += d>0
            totals[a+' losses'] += d<0
    print(dict(totals))


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    main()
