"""Finite witnesses for a sharp observation lower bound on typed recipes.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B role_witnesses.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generative role transfer and limits of free experimentation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible experiments and a worst-case theorem
"""
from itertools import product
from pathlib import Path
import json

from roles import produce


def census(d,bits):
    # Independent syntax, integer states assigned to all normal forms.
    # The lit atom a=0 is a fixed point in the null world.
    rows = [['a','b','c']]
    states = {q:i for i,q in enumerate(rows[0])}
    assigned = {}
    for n in range(1,d+1):
        layer = []
        for left in range(n):
            for x,y in product(rows[left],rows[n-left-1]):
                if x=='a':
                    continue
                q = '+'+x+y
                layer.append(q)
                assigned[states[x],states[y]] = len(states)
                states[q] = len(states)
        rows.append(layer)
    generated,_ = produce([('a',1),('b',0),('c',0)],bits,d)
    assert set(generated)==set(states)-set('abc')
    spare = len(states)
    universe = set(range(spare+1))
    cols = []
    for r in sorted(universe):
        prescribed = {0:0}
        prescribed.update({x:y for (x,c),y in assigned.items() if c==r})
        free = iter(sorted(universe-set(prescribed.values())))
        column = tuple(prescribed[x] if x in prescribed else next(free)
                       for x in sorted(universe))
        assert set(column)==universe
        cols.append(column)

    def reads(w):
        # All raw recipes up through d+1 including noncanonical spellings.
        levels = [dict(a=0,b=1,c=2)]
        for n in range(1,d+2):
            vals = {}
            for i in range(n):
                for (x,l),(y,r) in product(levels[i].items(),levels[n-1-i].items()):
                    vals['+'+x+y] = w[r][l]
            levels.append(vals)
        return {q:v==0 for level in levels for q,v in level.items()}

    null = reads(cols)
    differences = set()
    bridges = set()
    for q in rows[-1]:
        changed = cols.copy()
        k = states[q]
        assert changed[k]==tuple(range(spare+1))
        changed[k] = (spare,)+tuple(range(1,spare))+(0,)
        assert set(changed[k])==universe
        hits = {recipe for recipe,light in reads(changed).items() if light!=null[recipe]}
        assert hits=={'+a'+q}
        differences.update(hits)
        # A second version actually connects the lit component to b.
        changed[k] = (1,0)+tuple(range(2,spare+1))
        other = {recipe for recipe,light in reads(changed).items() if light!=null[recipe]}
        assert other=={'+a'+q,'+b'+q} and not other.intersection(bridges)
        bridges.update(other)
    assert len(differences)==len(rows[-1])
    return len(rows[-1]),len(null),len(differences)


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    law = json.loads(Path(__file__).with_name('role_law.json').read_text())
    for n in (1,2,3):
        print(n,census(n,law['native']['fits'][0]))
