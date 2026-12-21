"""Check the learned triangle language and a counterexample to contradiction alone.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_kinship.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, discovering shorter sensors and revising relational constraints
BRANCH_STATUS: OPEN
OFF_MOONSHOT: reversible switches with unbounded stacks, no hardware claim
"""
from collections import Counter
from itertools import combinations,permutations,product
import json
from pathlib import Path

from audit_kinship import Meter,Student,Tape,world,truth,Compiler
from kinship import roles


def patterns():
    possible = set()
    for p,q,r in product(('==','--','*-','-*'),repeat=3):
        t = {(0,1):p,(1,2):q,(0,2):r}
        t.update({(j,i):v[::-1] for (i,j),v in t.items()})
        for a,b,c in permutations(range(3)):
            if t[a,b] == '--' and (t[a,c] != t[b,c] or t[a,c]=='*-'):
                break
            if t[a,b] == t[b,c] == '*-' and t[a,c]!='*-':
                break
            if t[a,c] == t[b,c] == '*-' and t[a,b] not in ('*-','-*'):
                break
        else:
            possible.add((p,q,r))
    return possible


def labels_for(partition):
    # Static routing. Distinct colors occur at each shared address.
    bits = len(partition).bit_length()
    return [(tuple((v>>j)&1 for j in range(bits)),i) for i,v in enumerate(partition)]


def silent(r):
    s = Student()
    s.acquire(5,Meter(world(0)[1]))
    views = []
    for partition in ((0,1,2),(0,1,1)):
        labels = labels_for(partition)
        m = Meter(labels)
        table,trace = s.acquire(3,m,allow=False)
        assert 'conflict' not in trace
        assert (table==truth(labels)) == (partition[-1]==1)
        views.append((m.cache,table))
        query = (1,2,1,2)
        assert Compiler(table,3).run(query)[0] == query
        assert Tape(labels).measure(query) == (0 if partition[-1]==2 else 4)
    assert views[0]==views[1]
    _,labels,_ = world(1)
    real = roles(truth(labels),15)
    assert real[3,4]=='==' and real[5,3]=='--'
    assert r[1]['scores']['live']['trace']['conflict']==['empty role',5,3,4,'--','--']
    s.acquire(15,Meter(labels))
    for partition in ((0,1,2),(0,1,1)):
        labels = labels_for(partition)
        assert s.acquire(3,Meter(labels),allow=False)[0] == truth(labels)
    assert patterns()==set(map(tuple,s.describe()['triangles']))


def partitions(n,p=(0,)):
    if len(p)==n:
        yield p
    else:
        for v in range(max(p)+2):
            yield from partitions(n,p+(v,))


def audit_words(p):
    same,heads = [],[]
    for i in range(max(p)+1):
        a,*others = [j for j,k in enumerate(p) if k==i]
        heads.append(a)
        if others:
            same.append(a)
            for x in others:
                same.extend((x,a))
    return tuple(same),tuple(heads+heads[:-1])


def height(t,w):
    t.run(w)
    result = sum(len(stack) for stack in t.stacks.values())
    t.run(reversed(w))
    t.clean()
    return result


def two_views():
    count = 0
    bills = Counter()
    for n in range(2,7):
        jobs = [(p,*audit_words(p)) for p in partitions(n)]
        for actual,_,_ in jobs:
            t = Tape(labels_for(actual))
            for guess,within,across in jobs:
                a,b = height(t,within),height(t,across)
                assert len(within)+len(across) <= 2*n+max(guess)
                assert (a==len(within) and b==1)==(actual==guess)
                count += 1
            bills.update(t.work)
    print('two tests',count,dict(bills))


def short():
    base = Tape(labels_for(range(4)))
    pairs = []
    for a,b in combinations(range(4),2):
        p = list(range(4))
        p[b]=a
        pairs.append(Tape(labels_for(p)))
    for k in range(1,5):
        hits = []
        for w in product(range(4),repeat=k):
            h = height(base,w)
            hits.append(sum(height(t,w)!=h for t in pairs))
        assert max(hits) == max(0,k-2)


def totals(r):
    for i,row in enumerate(r):
        assert row['lessons']==min(i+1,2)
        for name,s in row['scores'].items():
            if name=='frozen':
                assert s['errors'] is None
            else:
                assert s['errors']==0
        assert all(x['correct'] for x in row['jobs'].values())
    for a,b in [(0,14),(2,14),(0,2),(2,5),(5,8),(8,11),(11,14)]:
        subset = r[a:b]
        print(a,b,'raw, adjacent, compiled',*[sum(x[k] for row in subset
              for x in row['jobs'].values()) for k in ('raw','literal','output')])
        for mode in subset[0]['scores']:
            bill = sum((Counter(x['scores'][mode]['bill']) for x in subset),Counter())
            print(mode,bill['reads'],bill['pulses'],bill['forks'])
    print('live work',sum((Counter(x['scores']['live']['trace']['work'])
                           for x in r[2:]),Counter()))
    print('verify',sum((Counter(x['verify']) for x in r),Counter()))
    print('per device including setup',[x['scores']['live']['bill']['pulses']+
          sum(q['output'] for q in x['jobs'].values()) for x in r])


if __name__ == '__main__':
    rows = list(map(json.loads,Path(__file__).with_name(
        'kinship_stream.jsonl').read_text().splitlines()))
    assert len(rows)==14 and __debug__
    totals(rows)
    silent(rows)
    short()
    two_views()
