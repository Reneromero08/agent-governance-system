"""Exact cost of replacing a law with point evidence on the observed device.

FRAME: readout
OFF-FRAME: integer observations with diminishing returns
CARRIER: catalytic_tape
REPRO: python3 -B cofactor_price.py
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering equivalences before measuring extensions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
import json
from pathlib import Path
from itertools import product
from cofactor import predict


def ends(table, bits):
    low, high = set(), set()
    for x,v in table.items():
        if all(table[x^b] < v for b in bits if x&b):
            low.add(x)
        if all(table[x|b] > v for b in bits if not x&b):
            high.add(x)
    return low, high


def price(receipt):
    active = {}
    for _,p in receipt['steps']:
        new = p[-1][0]
        active = {m:q for m,q in active.items() if not m&new}
        active[new] = p
    parts = list(active.values())
    n = len(receipt['steps'])
    assert sum(active) == (1<<n)-1
    print('full value',predict(parts,(1<<n)-1))
    assert predict(parts,(1<<n)-1) < 1023
    # Total count and number of enabled handles over a Cartesian product.
    measures = [(1,0)]*3
    observed = {x for x,_ in receipt['log']} | {0}
    already = [observed]*3
    for m,p in active.items():
        bits = [1<<i for i in range(n) if m>>i&1]
        table = {0:0}
        for b in bits:
            for x in list(table):
                table[x|b] = predict([p],x|b)
        low, high = ends(table,bits)
        assert high == {c for c,_,_ in p}
        for i,s in enumerate((low,high,low&high)):
            count, visits = measures[i]
            measures[i] = count*len(s), visits*len(s)+count*sum(map(int.bit_count,s))
            already[i] = {x for x in already[i] if x&m in s}
    (l,a),(h,b),(both,c) = measures
    covered = already[0] | already[1]
    assert 0 in covered and already[2] == already[0]&already[1]
    calls = l+h-both-len(covered)
    visits = a+b-c-sum(map(int.bit_count,covered))
    print('minimal, maximal, both',l,h,both)
    print('paid anchors',len(covered)-1,'extra calls',calls,'extra price',64*calls+visits)
    # Try to invalidate the actual first witnessed extension. If its
    # smaller input was paid, look for another singleton continuation.
    r, whole = 1<<4, (1<<4)|(1<<12)
    assert predict(parts,r) == predict(parts,whole) == 4
    for i in range(32,n):
        e = 1<<i
        x = r|e
        v = predict(parts,x)
        if x in observed or v <= max(predict(parts,e),4):
            continue
        def alternative(z):
            return predict(parts,z)-int(z==x)
        assert all(alternative(z)==y for z,y in receipt['log'])
        assert alternative(whole) == alternative(r)
        assert alternative(whole|e) > alternative(x)
        print('counterexample',i+1,x,v,alternative(x),alternative(whole|e))
        return
    raise AssertionError('no matching alternative')


def renewal(event):
    # Post hoc, stricter than mere substitution. Does the representative
    # itself acquire a fresh handle on each successive coupled update?
    active = {}
    longest = []
    hits = 0
    log = event['live']['log']
    start = 0
    for i,(end,p) in enumerate(event['live']['steps'],1):
        m,r,_ = p[-1]
        prev = []
        for x in list(active):
            if x&m:
                g,chain = active.pop(x)
                if x != g and r & (1<<(i-1)):
                    assert log[start][0]&x == g
                    hits += 1
                    if len(chain)>len(prev):
                        prev = chain
        chain = prev+[i]
        active[m] = r,chain
        if len(chain)>len(longest):
            longest = chain
        start = end
    print('incoming handle enters representative',hits,'longest',longest)



def exhaustive():
    # All monotone maps on three handles into 0..3 with f(empty)=0.
    # At the public ceiling only the lower endpoint needs a reading.
    bits = [1,2,4]
    count = 0
    for seq in product(range(4),repeat=7):
        table = dict(enumerate((0,)+seq))
        if any(table[x]>table[x|b] for x in table for b in bits):
            continue
        low, high = ends(table,bits)
        anchors = low | {x for x in high if table[x]<3}
        for x,v in table.items():
            if x:
                lo = max(table[t] for t in table if t!=x and x&t==t)
                hi = min([3]+[table[t] for t in table if t!=x and x&t==x])
                assert (lo<hi) == (x in anchors)
            assert max(table[t] for t in anchors if x&t==t) == v
            assert min([3]+[table[t] for t in anchors if x&t==x]) == v
        count += 1
    print('monotone tables',count)


if __name__ == '__main__':
    assert __debug__
    exhaustive()
    stream = Path(__file__).with_name('cofactor_stream.jsonl')
    event, = stream.read_bytes().splitlines()
    e = json.loads(event)
    renewal(e)
    price(e['live'])
