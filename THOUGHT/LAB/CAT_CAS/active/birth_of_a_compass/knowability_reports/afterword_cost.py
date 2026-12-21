"""Certificate size versus the cost of finding a certificate.

FRAME: readout
OFF-FRAME: endpoint audits on anonymous finite histories
CARRIER: catalytic_tape
REPRO: python3 -B audit_afterword.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning signed tests and reusing their failures as probes
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software models, no hardware claim
"""
from collections import Counter
from itertools import product
from time import process_time

from audit_afterword import fixtures, ROOT
import json


def price(s, alphabet):
    a = s[-1]
    m = len(alphabet)
    if len(set(s)) == 1:
        return m-1
    t = len(s)-len(s.rstrip(a))
    return m+any(a*t+b in s for b in alphabet if b!=a)


def factors(s):
    return {s[i:j] for j in range(1,len(s)+1) for i in range(j)}


def lower(s, alphabet):
    # A finite subset of incorrect worlds suffices. Include every
    # question separating any of them, regardless of its length.
    a = s[-1]
    rivals = [b for b in set(s) if b!=a]
    for b in alphabet:
        if b != a:
            rivals.extend([s+b,s+a*(len(s)+1)+b])
    answers = factors(s)
    changes = [answers ^ factors(r) for r in rivals]
    masks = {sum(1<<i for i,c in enumerate(changes) if w in c) for w in set().union(*changes)}
    costs = {0:0}
    for mask in masks:
        for old, size in list(costs.items()):
            costs[old | mask] = min(size+1,costs.get(old | mask,100))
    return costs[(1<<len(rivals))-1]


def counts():
    for abc,n in [('0',3),('01',7),('012',5)]:
        hist = Counter()
        for k in range(1,n+1):
            for tokens in product(abc,repeat=k):
                s = ''.join(tokens)
                p = price(s,abc)
                assert p == lower(s,abc)
                hist[p] += 1
        print('lower checks', abc, sorted(hist.items()))
    live = {g['group']:g for g in map(json.loads,(ROOT/'afterword_stream.jsonl').read_text().splitlines())
            if 'group' in g}
    hist = Counter()
    for name,_,s,limit in fixtures():
        if not isinstance(s,str) or limit is not None:
            continue
        if name.endswith('.py'):
            row = live[name]['longest']['arm']['live']
            paid = dict(row['trace'])
            w = row['returned']
            abc = sorted(set(s))
            assert paid[w] and all(not paid[w+c] for c in abc)
            assert w[-1]==s[-1] and price(s,abc)==len(abc)+1
            print(name,'proof',price(s,abc),'of',len(paid),'queries, length',len(w))
        else:
            hist[price(s,'01')] += 1
    print('scored binary logs',sorted(hist.items()))


def rotations():
    for n in range(2,11):
        classes = {}
        for bits in product('01',repeat=n):
            p = ''.join(bits)
            if len(set(p)) == 1:
                continue
            orbit = {p[i:]+p[:i] for i in range(n)}
            classes[min(orbit)] = orbit
        owner = {}
        for root,orbit in classes.items():
            assert {s[-1] for s in orbit} == {'0','1'}
            # The set of n+1 factors determines every shorter answer.
            signatures = {frozenset((s+s)[j:j+n+1] for j in range(n)) for s in orbit}
            assert len(signatures)==1
            for s in orbit:
                for j in range(n-1):
                    # The prefix of any positive longer question already
                    # fixes its rotation class, even for a short period.
                    block = (s+s)[j:j+n]
                    assert owner.setdefault(block,root)==root
        assert len(classes)*n >= (1<<n)-2 and len(owner)==(1<<n)-2
        print('period',n,'classes',len(classes),'depth at least',len(classes).bit_length())
    for n in (48,128,512):
        print('length',2*n,'depth at least',(((1<<n)-2+n-1)//n).bit_length())


if __name__ == '__main__':
    assert __debug__
    start = process_time()
    counts()
    rotations()
    print('seconds',process_time()-start)
