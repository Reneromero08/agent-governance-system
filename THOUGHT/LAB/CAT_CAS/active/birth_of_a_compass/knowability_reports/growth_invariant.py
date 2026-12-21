"""Post-run falsifier. No changes to the learner or primary count.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B growth_invariant.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, recursive construction and reuse of observations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: deterministic reversible finite tables, no speed claim
"""
from collections import Counter
from pathlib import Path
import json
from replay_growth import parse, evaluate


def transient(model):
    # Exact future-equivalence quotient before checking reversibility.
    table = model['table']
    states = range(len(table))
    color = model['lamp']
    while True:
        rows = [(color[x],tuple((color[table[x][y]],color[table[y][x]])
                                for y in states)) for x in states]
        new = [rows.index(row) for row in rows]
        if len(set(new))==len(set(color)):
            break
        color = new
    return any(len({color[table[x][y]] for x in states})<len(set(color))
               for y in states)


def ring(n):
    # Stock b is inert, stock a rotates the remaining n samples.
    fixed = tuple(range(n+1))
    active = list(fixed)
    cycle = [0]+list(range(2,n+1))
    for a,b in zip(cycle,cycle[1:]+cycle[:1]):
        active[a] = b
    return [active]+[fixed]*n


def check():
    data = json.loads(Path(__file__).with_name('growth_results.json').read_text())
    fresh = data['worlds'][216:]
    for arm in ('live','cold','flat'):
        tally = Counter()
        for r in fresh:
            v = r[arm]
            if v['model'] is None:
                continue
            impossible = transient(v['model'])
            assert not impossible or v['miss']
            tally['flagged' if impossible else 'missed' if v['miss'] else 'correct'] += 1
        print(arm,dict(tally))
    # Direct counterexample from the first live model. It predicts that
    # once b turns the light off, no further application of b can relight it.
    model = fresh[0]['live']['model']
    assert transient(model)
    w = fresh[0]['table']
    states = [0]
    while True:
        states.append(w[1][states[-1]])
        if not states[-1]:
            break
    assert model['table'][0][1]==model['table'][1][1]==1
    print('Repeat b from a:',states)
    # Two finite worlds can agree beyond any fixed recipe limit.
    for n in (3,9,129):
        first,second = ring(n),ring(n+1)
        q = 'a'
        for k in range(n+1):
            x,y = [evaluate(parse(q),lambda a,b:w[b][a]) for w in (first,second)]
            assert ((x==0)!=(y==0))==(k==n)
            q = '+'+q+'a'
    print('First distinguishing return on the tested spines: 3, 9, 129')


if __name__=='__main__':
    if not __debug__:
        raise SystemExit('Assertions required')
    check()
