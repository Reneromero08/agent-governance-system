"""Certify recipe transfer, movement load and a central-symmetry obstruction.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_motifs.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning portable action patterns from incompatible movements
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible switchboards, no hardware claim
"""
from collections import Counter
from fractions import Fraction
from itertools import permutations, product
import json
from math import ceil
from pathlib import Path

from audit_kindling import plant
from motifs import Transport, deploy, pad, signature
from switchyard import join


def execute(table, word):
    state = list(range(len(table[0])))
    for p in word:
        state = [table[p][x] for x in state]
    return state


def load(p):
    # Twice the number of moved points plus the number in transpositions.
    active = [x for x,y in enumerate(p) if x != y]
    return 2*len(active)+sum(p[p[x]] == x for x in active)


def lower_bound(r):
    table = plant(r['basis'],r['gates'])
    n = len(table[0])
    density = []
    for shape,w in r['seeds']:
        p = execute(table,w)
        assert load(p) == 2*(sum(shape)+shape.count(2))
        density.append(Fraction(len(w),load(p)))
    return ceil(3*n*min(density))


def obstruction(r):
    table = plant(r['basis'],r['gates'])
    assert len(r['seeds']) == 1
    _,w = r['seeds'][0]
    mask, = {x ^ y for x,y in enumerate(execute(table,w)) if x != y}
    assert all(col[x ^ mask] == y ^ mask for col in table for x,y in enumerate(col))
    missing = [v for p,v in enumerate(r['dirs']) if p not in dict(r['fixed'])]
    assert missing and all(v not in (0,mask) for v in missing)
    print('preserved pairs', r['i'], mask, 'requested', missing)


def lift(rows):
    # Separate counterexample to the six-point workspace. Reuse the
    # learner's own anonymous triple recipe without changing it.
    r = rows[49]
    assert r['historical'] == 12
    t = plant(r['basis'],r['gates'])
    central = [m for m in r['dirs'] if all(col[x ^ m] == y ^ m
               for col in t for x,y in enumerate(col))]
    assert central == [5]
    keep = [p for p,v in enumerate(r['dirs']) if v != central[0]]
    assert keep == [0,1,2] and [p for p,_ in r['fixed']] == [3]
    base = [0]
    for p in keep:
        base += [x ^ r['dirs'][p] for x in base]
    assert sorted(base+[x ^ central[0] for x in base]) == list(range(16))
    cols = [pad(bytes(base.index(t[p][x]) for x in base)) for p in keep]
    quotient = {x ^ z:i for i,x in enumerate(base) for z in (0,central[0])}
    for shape,w in r['seeds']:
        perm = execute(t,w)
        downstairs = [quotient[perm[x]] for x in base]
        assert signature(downstairs) in ((),(3,))
        if shape == [3,3]:
            assert all(p in keep for p in w)
            seed = tuple(w)
    recipe = next(e for _,e in rows[29]['live']['issued'] if e['shape'] == [3])
    route = tuple(bytes(op) for op in recipe['recipe'])
    counts, lengths = Counter(), []
    engine = Transport(cols,seed,counts)
    for p in keep:
        v = r['dirs'][p]
        goal = pad(bytes(base.index(x ^ v) for x in base))
        word, status = deploy(cols,engine,route,bytes(recipe['effect']),goal)
        assert status == 'ok' and execute(t,word) == [x ^ v for x in range(16)]
        lengths.append(len(word))
    print('post-score lift, board 12', lengths, 'transport expansions',counts['expansions'])


def test_load():
    # Adversarial small examples independent of pulse labels.
    actions = list(permutations(range(4)))
    for seq in product(actions,repeat=3):
        out = list(range(4))
        for a in seq:
            out = [a[i] for i in out]
        if all(x != y and out[y] == x for x,y in enumerate(out)):
            assert sum(map(load,seq)) >= 12
    # Raw seed price is not a lower bound on a reduced word.
    t = [[1,0,2,3],[1,0,3,2]]
    seed = (0,1,0)
    assert load(execute(t,seed)) == 12
    assert join((0,),seed,(0,)) == (1,)


def check_reuse(rows):
    for r in rows:
        if 'live' not in r:
            continue
        t = plant(r['basis'],r['gates'])
        for p,origin,hit,legal in r['transfers']:
            assert origin < r['i']
            entry = dict(r['live']['issued'])[p]
            previous = next(a for _,a in rows[origin]['live']['issued']
                            if (a['shape'],a['recipe'],a['effect']) ==
                            (entry['shape'],entry['recipe'],entry['effect']))
            goal = [x ^ r['dirs'][p] for x in range(1 << r['n'])]
            assert execute(t,entry['word']) == goal
            assert legal == (max(previous['word']) < r['n'])
            assert hit == (legal and execute(t,previous['word']) == goal)


def report(rows):
    t = [r for r in rows if 'live' in r]
    print('boards',Counter(r['stop'] for r in rows),'reachable',
          sum(r['reach'] == 1 << r['n'] for r in rows),
          'raw reads',sum(r['paid']['reads'] for r in rows))
    print('fixed directions, symbols',sum(len(r.get('fixed',[])) for r in rows),
          sum(len(e['word']) for r in rows for _,e in r.get('fixed',[])))
    print('mining',sum((Counter(r['mining']) for r in t),Counter()),
          'peak seed pool',max(r['mining']['pool_symbols'] for r in t))
    for m in ('live','cold','direct'):
        issued = [a for r in t for _,a in r[m]['issued']]
        counts = sum((Counter(r[m]['counts']) for r in t),Counter())
        print(m,'completed, directions, pulses, expansions, local products, peak forward nodes',
              sum(len(r.get('fixed',[]))+len(r.get(m,{}).get('issued',[])) == r['n'] for r in rows),
              len(issued),sum(len(a['word']) for a in issued),counts['expansions'],counts['local_products'],
              max(r[m]['counts'].get('forward_nodes',0) for r in t))
        print('attempts',Counter(v[2] for r in t for v in r[m]['attempts']))
    print('program types',Counter(tuple(a['shape']) for r in t for _,a in r['live']['issued']))
    print('transfer outcomes',Counter((legal,hit) for r in t for _,_,hit,legal in r['transfers']))
    print('alternative found',Counter(bool(r['deletion']['issued']) for r in t if 'deletion' in r))
    print('new pairs, unvisited',sum(len(r['live']['issued'])*(1 << r['n']) for r in t),
          sum(len(r['live']['issued'])*((1 << r['n'])-r['paid']['visited']) for r in t))


def main():
    rows = list(map(json.loads,Path(__file__).with_name('motifs_stream.jsonl').read_text().splitlines()))
    assert len(rows) == 59
    test_load()
    check_reuse(rows)
    report(rows[:48])
    report(rows[48:])
    lift(rows)
    for r in rows:
        if r.get('seeds') and not r['live']['issued']:
            print('copy bound',r['i'],r['historical'],lower_bound(r))
            if len(r['seeds']) == 1:
                obstruction(r)


if __name__ == '__main__':
    assert __debug__
    main()
