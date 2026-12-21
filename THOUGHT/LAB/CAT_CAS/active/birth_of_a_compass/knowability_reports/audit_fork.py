"""Frozen unknown wiring, direct comparison and history deletion.

FRAME: readout
OFF-FRAME: binary controllers with a common set of context inputs
CARRIER: catalytic_tape
REPRO: python3 -B audit_fork.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, turning failed implications into new experiment choices
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software service, no hardware claim
"""
from collections import Counter
import json
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time

from audit_vantage import ROOT,pack,digest,transition,envelope,open_record
from audit_graft import seal
from fork import learn
from fork_check import contexts,bounds,limit,verify,brute,block

KIND = 'compass.fork.v1'
ORIGIN = '8cfee31a57382931fbba9850567c4539ba9ba9712b4581eaeebe47df5c47cf92'


def lines():
    old = (ROOT/'slope_outside.json').read_bytes()
    assert digest(old)==ORIGIN
    t = json.loads(old)['first']['wrong']
    yield 'slope',4,1,[[(t>>x)&1 for x in range(16)]]
    rng = Random(1009101)
    for n,k in ((7,2),(9,3),(10,4)):
        for family in ('pair','table'):
            hidden = rng.sample(range(n),k)
            rest = sorted(set(range(n))-set(hidden))
            line = []
            for _ in range(2*n):
                if family=='pair':
                    a,b = rng.choice(hidden),rng.choice(rest)
                    pair = (1<<a)|(1<<b)
                    sign,quota = rng.getrandbits(n),rng.randint(1,n-1)
                    def value(x):
                        z = x^sign
                        return int((z&~pair).bit_count()+((z&pair).bit_count()%2)>=quota)
                else:
                    subset = rng.randrange(1,1<<k)
                    axes = [v for i,v in enumerate(hidden) if subset>>i&1]
                    mask = sum(1<<v for v in axes)
                    laws = [(rng.getrandbits(n),rng.randint(1,n-len(axes)))
                            for _ in range(1<<len(axes))]
                    def value(x):
                        idx = sum(((x>>v)&1)<<i for i,v in enumerate(axes))
                        sign,quota = laws[idx]
                        return int(((x^sign)&~mask).bit_count()>=quota)
                line.append([value(x) for x in range(1<<n)])
            yield family+str(n),n,k,line


def probe(truth):
    tape = bytearray([99])
    def read(x):
        tape[0] ^= truth[x]
        result = tape[0]^99
        tape[0] ^= truth[x]
        assert tape[0]==99
        return result
    return read


def census():
    tables = {t:bounds(3,1,[t>>i&1 for i in range(8)]) for t in range(256)}
    exact = brute(3,1,tables)
    rows = []
    for t,gs in exact.items():
        truth = [t>>i&1 for i in range(8)]
        out,r = learn(3,1,probe(truth),[0])
        if gs:
            assert out==truth
            verify(3,1,r,set(contexts(3,1)),truth,tables[t])
        else:
            assert out!=truth
        rows.append([t,sorted(gs),r])
    return rows


def main(record):
    cpu = Counter()
    rows = {}
    start = process_time()
    for name,n,k,line in lines():
        bank,history = dict(front=[0]),[]
        all_sets = set(contexts(n,k))
        prior = all_sets
        constraints = []
        rows[name] = []
        cpu['setup'] += process_time()-start
        for j,truth in enumerate(line):
            start = process_time()
            model,r = learn(n,k,probe(truth),bank['front'])
            cpu['live'] += process_time()-start
            assert model==truth
            start = process_time()
            updated = dict(front=r['front'])
            history.append(transition(bank,updated,'revise_context',j))
            packet = envelope(KIND,updated,history,'transfer surviving contexts')
            row = dict(live=r,pin=digest(packet),size=len(packet))
            bank = open_record(packet,row['pin'],KIND)
            assert updated==bank
            cpu['holo'] += process_time()-start
            start = process_time()
            standalone,cold = learn(n,k,probe(truth),[0])
            assert standalone==truth
            row['cold'] = dict(peak=cold['access'],paid=len(cold['asked']),work=cold['work'])
            cpu['cold'] += process_time()-start
            start = process_time()
            flat,naive = learn(n,0,probe(truth),[0])
            row['flat'] = dict(correct=flat==truth,paid=len(naive['asked']))
            cpu['flat'] += process_time()-start
            start = process_time()
            read = probe(truth)
            assert [read(x) for x in range(1<<n)]==truth
            row['full'] = 1<<n
            cpu['full'] += process_time()-start
            start = process_time()
            prof = bounds(n,k,truth)
            row['must'],row['width'] = limit(prof,prior)
            row['blank'] = limit(prof,all_sets)
            cpu['bounds'] += process_time()-start
            start = process_time()
            after,row['fits'] = verify(n,k,r,prior,truth,prof)
            cpu['raw'] += process_time()-start
            start = process_time()
            assert len(r['asked'])<=len(truth)
            assert len({x for x,_ in r['asked']})==len(r['asked'])
            assert verify(n,k,cold,all_sets,truth,prof)[0]=={g for g in all_sets if prof[g][0]}
            erase = []
            for i in range(j):
                retained = all_sets.intersection(*(s for a,s in enumerate(constraints) if i!=a))
                erase.append(limit(prof,retained))
            row.update(erase=erase,before=len(prior),after=len(after))
            constraints.append({g for g in all_sets if prof[g][0]})
            prior = after
            rows[name].append(row)
            cpu['counterfactual'] += process_time()-start
        print(name,len(line),'survivors',len(prior),'live',sum(len(t['live']['asked']) for t in rows[name]),
              'cold',sum(t['cold']['paid'] for t in rows[name]),flush=True)
        start = process_time()
    small = census()
    cpu['census'] += process_time()-start
    start = process_time()
    seal('fork.holo',packet,record)
    seal('fork_stream.json',pack(rows)+b'\n',record)
    seal('fork_small.json',pack(small)+b'\n',record)
    cpu['archive'] += process_time()-start
    print('small in class',sum(bool(t[1]) for t in small),'block cache',block.cache_info())
    print('cpu',dict(cpu),'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert __debug__ and sys.argv[1] in ('record','check')
    main(sys.argv[1]=='record')
