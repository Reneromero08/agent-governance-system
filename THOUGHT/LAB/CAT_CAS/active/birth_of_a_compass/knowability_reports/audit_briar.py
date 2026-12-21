"""Freeze, meter and replay the developing learner, direct controls and independent audits.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_briar.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, synthesizing a recurring challenge from surviving models
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from random import Random
from resource import getrusage,RUSAGE_SELF
from time import process_time
import sys

from audit_vantage import ROOT,digest,envelope,open_record,pack,transition
from audit_graft import seal
from briar import forecast
from briar_school import train
from briar_check import branch,direct,ends,force,necessity,parallel,budget,settle

KIND = 'compass.briar.v1'


def panel():
    rng = Random(331507)
    for n in (12,32,64,128):
        for m in (2,4,6):
            rules = []
            for _ in range(m*n):
                *inputs,target = rng.sample(range(n),rng.randint(1,4)+1)
                rules.append([sum(1<<j for j in inputs),1<<target])
            seeds = [sum(1<<i for i in range(n) if rng.random()<0.125) for _ in range(16)]
            yield n,rules,[],seeds
    for d in (1,2,4,8,16,32,64):
        picks = [rng.randrange(2) for _ in range(d)]
        handles = [1<<i for i in range(2*d)]
        rng.shuffle(handles)
        pairs = [[handles[2*i+b],handles[2*i+1-b]] for i,b in enumerate(picks)]
        yield 2*d,[],pairs,[0]


class Meter:
    def __init__(self,n,oracle):
        self.n = n
        self.oracle = oracle
        self.log = []
        self.cache = {}
        self.hits = 0

    def read(self,x):
        assert 0<=x<1<<self.n
        if x in self.cache:
            self.hits += 1
            return self.cache[x]
        # Add an explicit high bit so even a zero result disturbs the loan.
        length = self.n//8+1
        old = bytes([167])*length
        raw = (self.oracle(x)|(1<<self.n)).to_bytes(length,'little')
        tape = bytearray(old)
        for j,b in enumerate(raw):
            tape[j] ^= b
        got = bytes(a^b for a,b in zip(tape,old))
        assert bytes(tape)!=old
        for j,b in enumerate(raw):
            tape[j] ^= b
        assert tape==old and got==raw
        y = int.from_bytes(got,'little')^(1<<self.n)
        self.log.append([x,y])
        self.cache[x] = y
        return y


def literal(u,x,read):
    path = []
    while x!=u:
        y = read(x)
        path.append(x)
        if x==y:
            break
        x = y
    return x,path


def outside(code):
    table = [1,1,2,3]
    # Extensive, violates monotonicity. The learner can stop without noticing.
    meter = Meter(2,table.__getitem__)
    log = []
    first = forecast(2,0,log,meter.read,code)
    second = forecast(2,2,log,meter.read,code)
    return dict(table=table,first=first,second=second,true=table[2],log=log)


def main(mode):
    assert mode in ('record','check') and __debug__
    start = process_time()
    times = Counter()
    code,school = train()
    times['school'] = process_time()-start
    print(code,school,times,flush=True)
    t = process_time()
    assert train()==(code,school)
    times['cold_school'] = process_time()-t
    t = process_time()
    memory = {}
    history = []
    packets = []
    def reload_state(current):
        nonlocal memory
        history.append(transition(memory,current,'revise',len(history)))
        raw = envelope(KIND,current,history,'predict a terminal active set')
        pin = digest(raw)
        memory = open_record(raw,pin,KIND)
        assert pack(memory)==pack(current)
        packets.append([pin,len(raw)])
        return raw
    policy = reload_state(dict(controller=code,log=[]))
    miss = outside(memory['controller'])
    print('outside',miss,flush=True)
    times['archive'] += process_time()-t
    stats = {a:Counter() for a in ('live','direct','literal','cold')}
    pages = []
    for n,rules,pairs,seeds in panel():
        u = (1<<n)-1
        def oracle(x):
            if pairs:
                return branch(pairs,x)
            y = x
            for guard,out in rules:
                if x&guard==guard:
                    y |= out
            return y
        meters = {arm:Meter(n,oracle) for arm in stats}
        t = process_time()
        reload_state(dict(controller=memory['controller'],log=[]))
        times['archive'] += process_time()-t
        page = dict(n=n,rules=rules,pairs=pairs,seeds=seeds,requests=[])
        baseline = []
        off = 0
        for s in seeds:
            results = {}
            for arm,meter in meters.items():
                t = process_time()
                begin = len(meter.log)
                if arm=='live':
                    log = list(memory['log'])
                    result,path = forecast(n,s,log,meter.read,memory['controller'])
                elif arm=='direct':
                    result,path = direct(u,baseline,s,meter.read)
                elif arm=='literal':
                    result,path = literal(u,s,meter.read)
                else:
                    meter.cache.clear()
                    result,path = forecast(n,s,[],meter.read,memory['controller'])
                times[arm] += process_time()-t
                paid = len(meter.log)-begin
                assert paid<=n
                results[arm] = [result,path,paid]
            t = process_time()
            assert log==meters['live'].log
            reload_state(dict(controller=memory['controller'],log=log))
            times['archive'] += process_time()-t
            t = process_time()
            expected = sum(a for a,_ in pairs) if pairs else settle(rules,s)
            assert all(v[0]==expected for v in results.values())
            assert ends(u,memory['log'],s)==(expected,expected)
            live = results['live'][1]
            assert live==results['direct'][1]
            off += sum(q not in results['literal'][1] for _,_,_,q,_ in live)
            page['requests'].append(results)
            times['audit'] += process_time()-t
        t = process_time()
        page['log'] = {a:m.log for a,m in meters.items()}
        page['hits'] = {a:m.hits for a,m in meters.items()}
        for arm,m in meters.items():
            stats[arm].update(calls=len(m.log),bits=2*n*len(m.log),hits=m.hits)
        page['needed'] = necessity(u,meters['live'].log,seeds)
        page['off_orbit'] = off
        if pairs:
            d = len(pairs)
            answer = force(pairs,meters['live'].log)
            assert len(page['needed'])==d+1
            page['rounds'] = [next(r for r in range(1,d+2) if budget(d,r)<=b)
                              for b in (d+1,2*(d+1),(2*d)**2)]
            page['parallel'] = [parallel(pairs,w) for w in (2,3,4)]
            assert all(z==answer for _,_,z in page['parallel'])
        times['audit'] += process_time()-t
        pages.append(page)
        print(n,len(rules),[len(m.log) for m in meters.values()],len(page['needed']),
              off,page.get('rounds'),flush=True)
    data = dict(plan=digest((ROOT/'BRIAR_TEST.md').read_bytes()),school=school,miss=miss,
                sites=pages,packets=packets)
    seal('briar.holo',policy,mode=='record')
    seal('briar_stream.json',pack(data)+b'\n',mode=='record')
    print(stats,'archive',len(packets),sum(size for _,size in packets))
    print(times,process_time()-start,getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
