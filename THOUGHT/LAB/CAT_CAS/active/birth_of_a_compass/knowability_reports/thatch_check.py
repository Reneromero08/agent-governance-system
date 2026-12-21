"""Blind verification on predeployment fleets and endpoint tickets.

FRAME: readout
OFF-FRAME: deciding which policy wins under future rollout choices
CARRIER: catalytic_tape
REPRO: python3 -B audit_thatch.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating instruments from unresolved decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from random import Random
from itertools import product
from time import process_time

from thatch import bits,run


def public(n,states,hide,stats):
    # Each bill is encoded by its low, middle and high bit planes.
    # The decoder can reconstruct which positions were observed from the mask.
    all_sites = (1<<n)-1
    rows = [0]*len(states)
    for m in range(1,all_sites+1):
        buckets = {}
        for i,x in enumerate(states):
            for sign in (1,-1):
                bill = [0,0,0]
                present = m if hide else all_sites
                for j in bits(present):
                    due = 2+2*((x>>j)&1)+(sign if m>>j&1 else 0)
                    for k in range(3):
                        bill[k] |= ((due>>k)&1)<<j
                key = tuple(bill)
                if key not in buckets:
                    buckets[key] = [0,0]
                buckets[key][sign<0] |= 1<<i
        for plus,minus in buckets.values():
            if minus:
                for i in bits(plus):
                    rows[i] |= minus
        stats['public_worlds'] += 2*len(states)
        stats['bills'] += 2*len(states)*(m.bit_count() if hide else n)
    expected = tuple(sum(1<<j for j,y in enumerate(states)
                         if x!=y and (bool(y&~x) if hide else x&y==x))
                     for x in states)
    assert expected==tuple(rows)
    return expected


def rank(rows):
    incoming = [0]*len(rows)
    for r in rows:
        for j in bits(r):
            incoming[j] += 1
    todo = [i for i,c in enumerate(incoming) if not c]
    labels = [0]*len(rows)
    for i in todo:
        for j in bits(rows[i]):
            labels[j] = max(labels[j],labels[i]+1)
            incoming[j] -= 1
            if not incoming[j]:
                todo.append(j)
    assert len(todo)==len(rows)
    return labels


def check(rows,labels):
    return all(labels[i]!=labels[j] for i,r in enumerate(rows) for j in bits(r))


def emit(labels,width):
    # One experiment at each possible hidden state, then universal decoding
    # checked via all opposing public-receipt pairs. No order or edge hints.
    assert all(0<=x<(1<<width) for x in labels)
    loan = bytearray([205]*len(labels))
    for i,x in enumerate(labels):
        loan[i] ^= x
    delivered = [a^205 for a in loan]
    for i,x in enumerate(labels):
        loan[i] ^= x
    assert loan==bytearray([205]*len(labels)) and labels==delivered
    return delivered


def score(program,rows,mode,stats,clock,trace):
    n = len(rows)
    stats['jobs'] += 1
    stats['states'] += n
    stats['conflicts'] += sum(x.bit_count() for x in rows)
    t = process_time()
    if mode=='masked':
        direct = list(range(n))
    else:
        direct = rank(rows)
    width = max(direct).bit_length()
    assert check(rows,emit(direct,width))
    clock['direct'] += process_time()-t
    stats['direct_bits'] += width
    stats['direct_table_bits'] += width*n
    stats['index_bits'] += (n-1).bit_length()
    t = process_time()
    flaw,sensors,labels = run(program,rows,width,stats)
    valid = check(rows,emit(labels,len(sensors)))
    assert valid==(flaw is None)
    clock['live'] += process_time()-t
    stats['attempt_bits'] += len(sensors)
    stats['attempt_table_bits'] += len(sensors)*n
    stats['solved'] += int(valid)
    stats['worlds_certified'] += stats['here']*int(valid)
    assert not valid or len(sensors)==width
    witnesses = []
    if valid:
        for k in range(width):
            alt = [c&~(1<<k) for c in labels]
            assert not check(rows,alt)
            i,j = next((i,j) for i,r in enumerate(rows) for j in bits(r)
                       if alt[i]==alt[j])
            witnesses.append((i,j))
        stats['necessary_bits'] += len(witnesses)
    trace.append([mode,n,width,flaw,sensors,witnesses])


def transfer(program):
    rng = Random(372112)
    trace,clock = [],Counter()
    totals = {}
    for n in range(3,9):
        if n==3:
            families = [list(bits(f)) for f in range(1,256)]
        else:
            families = [[x for x in range(1<<n) if rng.random()<(0.25,0.75)[j%2]]
                        or [0] for j in range(8)]
        for states in families:
            for hide in (False,True):
                mode = 'masked' if hide else 'fleet'
                stats = totals.setdefault(mode,Counter())
                rows = public(n,states,hide,stats)
                stats['here'] = 2*len(states)*((1<<n)-1)
                score(program,rows,mode,stats,clock,trace)
    for dims in [(i,) for i in (8,16,32,64,128,256)]+[(5,11),(12,12),(7,19),(4,4,4)]:
        pts = list(product(*(range(i) for i in dims)))
        rng.shuffle(pts)
        rows = tuple(sum(1<<j for j,y in enumerate(pts)
                         if x!=y and all(a<=b for a,b in zip(x,y))) for x in pts)
        # The two endpoints of each ticket give the same public receipt
        # but opposite directions. Both require distinct encoded messages.
        stats = totals.setdefault('ticket',Counter())
        stats['here'] = 2*sum(r.bit_count() for r in rows)
        stats['public_worlds'] += stats['here']
        assert max(rank(rows))==sum(d-1 for d in dims)
        score(program,rows,'ticket',stats,clock,trace)
    for stats in totals.values():
        del stats['here']
    print('execution CPU',clock)
    return dict(totals=totals,trace=trace)
