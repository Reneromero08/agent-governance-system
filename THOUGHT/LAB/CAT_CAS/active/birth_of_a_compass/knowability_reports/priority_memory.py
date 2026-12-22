"""Pre-task rule selection by retained partial computations.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_priority_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve evaluation diversity before future tasks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from itertools import combinations
from random import Random
import numpy as np

from archive_beam import coverage
from byte_examples import random_rows
from byte_induction import sub
from search_policy import priority
from search_practice import fitness

TEAMS = [(*team,41) for team in combinations(range(41),3)]


def context(seed):
    rng = Random(seed)
    x = random_rows(6,64,seed)
    pool = [(v,0) for v in x.T]+[(np.full_like(x[:,0],k),0) for k in (0,255)]
    seen = {v.tobytes() for v,_ in pool}
    work = 0
    for draw in range(1,4097):
        a,i = rng.choice(pool)
        b,j = rng.choice(pool)
        if i+j+1>16:
            continue
        z = sub(a,b)
        work += 1
        key = z.tobytes()
        if key in seen or z.min()==z.max():
            continue
        pool.append((z,i+j+1))
        seen.add(key)
        if len(pool)==73:
            break
    assert len(pool)==73
    fresh = pool[8:]
    rng.shuffle(fresh)
    y,_ = fresh.pop()
    z,size = zip(*fresh)
    return np.stack(z),y,np.array(size),work,draw


def nominate(rules,z,y,size):
    err = np.abs(z-y).sum(axis=1)
    return [np.lexsort((np.arange(len(z)),size,priority(rule,z,y,err,size,None)))[:8].tolist()
            for rule in rules]


def probe(rules,start,reverse):
    votes,work,draws = [],0,0
    for seed in range(start,start+64):
        z,y,size,n,d = context(seed)
        votes.append(nominate(rules,z,y,size))
        if reverse:
            assert votes[-1]==nominate(rules,z[:,::-1],y[::-1],size)
        work += n
        draws += d
    return dict(votes=votes,vectors=work,draws=draws,calls=len(rules)*64*64*(1+int(reverse)))


def totals(bank):
    masks = [[sum(1<<i for i in order) for order in row] for row in bank['votes']]
    return [sum((v[a]|v[b]|v[c]|v[d]).bit_count() for v in masks) for a,b,c,d in TEAMS]


def select(slate):
    rules = [r['rule'] for r in slate]+['corr']
    assert len(set(rules))==len(rules)==42
    bank = probe(rules,990000,True)
    counts = totals(bank)
    chosen = TEAMS[counts.index(max(counts))]
    perm = list(range(41))
    Random(99140).shuffle(perm)
    ids = dict(live=list(chosen),
               coverage=sorted(rules.index(p) for p in coverage(slate)['rules']),
               top=sorted(rules.index(t['rule']) for t in sorted(slate,key=fitness)[:3])+[41],
               sham=sorted(perm[i] for i in chosen[:3])+[41],
               corr=[41],error=[0])
    return dict(rules=rules,ids=ids,train=bank,counts=counts)


def route(ops):
    # All inputs are calibration-only. One byte per team, 255 denotes abstention.
    order = sorted(range(len(ops)),key=lambda i:(
        ops[i]['code'] is None,(ops[i]['code'] or '').count('-'),ops[i]['code'] or '',i))
    index = {i:j for j,i in enumerate(order)}
    def pick(team):
        i = min(team,key=index.get)
        return i if ops[i]['code'] else 255
    return bytes(pick(t) for t in TEAMS).hex()
