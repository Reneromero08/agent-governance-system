"""Frozen hidden trees, paid interventions, cold and restricted controls.

FRAME: readout
OFF-FRAME: sparse interventions on hidden finite controllers
CARRIER: catalytic_tape
REPRO: python3 -B audit_peel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, generating order constraints from failed predictions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software controllers, no hardware claim
"""
from collections import Counter
from copy import deepcopy
from itertools import product
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,transition,envelope,open_record
from audit_graft import seal
from peel import build
from peel_check import direct,replay,exhaustive,play

KIND = 'compass.peel.v1'


def evaluate(tree,x):
    if isinstance(tree,int):
        return x.get(tree,0)
    gate,children = tree
    return gate[tuple(evaluate(t,x) for t in children)]


def worlds():
    rng = Random(1006101)
    def gate(k,kind):
        table = {}
        for v in product(range(3),repeat=k):
            y = sum(v)%3
            if kind=='noise':
                draw = rng.randrange(3)
                if sum(a!=0 for a in v)>1:
                    y = draw
            if kind=='bent' and all(v):
                y = int(v==(2,2))
            if kind=='spike' and all(a==1 for a in v):
                y = (y+1)%3
            table[v] = y
        return table
    b = gate(2,'bent')
    yield 3,2,(b,[(b,[0,1]),2])
    yield 3,2,(b,[0,(b,[1,2])])
    for r in (3,4):
        for kind in ('sum','spike'):
            yield r,r,(gate(r,kind),list(range(r)))
    def block(n,r):
        for kind in ('bent','noise','tree','sum'):
            leaves = list(range(n))
            rng.shuffle(leaves)
            while len(leaves)>1:
                if kind=='tree':
                    k = rng.randint(2,min(r,len(leaves)))
                    j = rng.randrange(len(leaves)-k+1)
                else:
                    j,k = 0,2
                op = gate(k,'noise' if kind=='tree' else kind)
                leaves[j:j+k] = [(op,leaves[j:j+k])]
            yield n,r,leaves[0]
    for r in (2,3,4):
        for _ in range(6):
            yield from block(6,r)
    for n,r in [(15,4),(24,3),(37,2)]:
        yield from block(n,r)


def source(tree,work):
    tape = bytearray([193])
    def read(key):
        y = evaluate(tree,dict(key))
        work['reads'] += 1
        work['touched'] += len(key)
        tape[0] ^= y
        answer = tape[0]^193
        tape[0] ^= y
        assert tape[0]==193
        return answer
    return read


def run(record):
    rng = Random(1006201)
    bank,path,rows = {},[],[]
    cpu = Counter()
    for idx,(n,r,tree) in enumerate(worlds()):
        d = max(3,r)
        row = dict(idx=idx,n=n,r=r)
        for mode in ('live','cold','thin','fixed'):
            start = process_time()
            inputs = Counter()
            updated = deepcopy(bank) if mode=='live' else {}
            sol = build(n,3,d-int(mode=='thin'),source(tree,inputs),updated,mode)
            assert inputs['reads']==sol['work']['queries']
            sol['work'].update(inputs)
            row[mode] = sol
            cpu[mode] += process_time()-start
            if mode=='live':
                start = process_time()
                path.append(transition(bank,updated,'retain_probe',idx))
                packet = envelope(KIND,updated,path,'order challenge')
                row.update(pin=digest(packet),size=len(packet))
                bank = open_record(packet,row['pin'],KIND)
                cpu['holo'] += process_time()-start
        start = process_time()
        charge = Counter()
        states,values,tests = direct(n,3,d,source(tree,charge))
        row['direct'] = dict(options=[opts for _,opts in states],tests=tests,**charge)
        cpu['direct'] += process_time()-start
        start = process_time()
        feasible = bool(states[-1][1])
        for mode in ('live','cold','thin'):
            sol = row[mode]
            replay(sol,values if mode!='thin' else {k:v for k,v in values.items() if len(k)<d},n,3)
            if mode!='thin' and sol['status']!='cap':
                assert (sol['status']=='compiled')==feasible
                if feasible:
                    assert [i for i,_ in sol['model'][1]][:0:-1]==[s[1][0] for s in states]
        if n<=6:
            cases = list(product(range(3),repeat=n))
        else:
            cases = [tuple(rng.randrange(3) for _ in range(n)) for _ in range(64)]
        answers = [evaluate(tree,dict(enumerate(x))) for x in cases]
        if n<=6:
            score = exhaustive(n,3,answers)
            row['oracle'] = score
            assert bool(score[0])==feasible
            assert (row['fixed']['status']=='compiled')==score[2]
            for active,legal in states:
                sub = [evaluate(tree,dict(zip(active,x))) for x in product(range(3),repeat=len(active))]
                _,alt,_ = exhaustive(len(active),3,sub)
                assert [active[i] for i in alt]==(legal if feasible else [])
        for mode in ('live','cold','thin','fixed'):
            sol = row[mode]
            if sol['status']=='compiled':
                wrong = sum(play(sol['model'],dict(enumerate(x)))!=y for x,y in zip(cases,answers))
                sol['wrong'] = wrong
                sol['sparse_errors'] = sum(play(sol['model'],dict(key))!=y for key,y in values.items())
                if mode!='thin':
                    assert wrong==sol['sparse_errors']==0
        cpu['validation'] += process_time()-start
        rows.append(row)
        if n>6 or idx<6:
            print(idx,n,r,sol['status'],row['live']['status'],row['live']['work'],flush=True)
    start = process_time()
    seal('peel.holo',packet,record)
    seal('peel_stream.json',pack(rows)+b'\n',record)
    cpu['archive'] += process_time()-start
    print('status',Counter(row['live']['status'] for row in rows))
    print('cpu',dict(cpu),'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    run(sys.argv[1]=='record')
