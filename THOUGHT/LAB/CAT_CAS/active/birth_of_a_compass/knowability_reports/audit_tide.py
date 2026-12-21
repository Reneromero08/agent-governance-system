"""Single frozen stream with timing, fleet substitution and controls.

FRAME: readout
OFF-FRAME: terminal predictions from anonymous one-step processes
CARRIER: catalytic_tape
REPRO: python3 -B audit_tide.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, inventing a paid departure from one-job optimality
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite software services, no hardware claim
"""
from collections import Counter
from random import Random
from resource import RUSAGE_SELF,getrusage
import sys
from time import process_time
from audit_vantage import ROOT,pack,digest,open_record,envelope,transition
from audit_graft import seal
from audit_briar import Meter,KIND as BRIAR
from tide import Agent,learn
from tide_check import plant,transition as advance,census,verify

KIND = 'compass.tide.v1'
ARMS = ('live','wait','always','direct','wrong','delayed')


def sites():
    rng = Random(351222)
    groups = ['busy','coupled','quiet','random']
    rng.shuffle(groups)
    for epoch,d in enumerate((5,5,8,16,32,64,16)):
        order = list(range(4))
        rng.shuffle(order)
        for tag in order:
            mode = groups[tag]
            if epoch==6:
                mode = {'busy':'quiet','quiet':'busy'}.get(mode,mode)
            n = 2*d+1
            if mode=='random':
                rules = []
                for _ in range(4*n):
                    *inputs,y = rng.sample(range(n),rng.randint(1,4)+1)
                    rules.append((sum(1<<i for i in inputs),1<<y))
                requests = [sum(1<<i for i in range(n) if rng.random()<1/8)
                            for _ in range(2*d-1)]
                tracks = None
            else:
                handles = [1<<i for i in range(n)]
                rng.shuffle(handles)
                g,v,w = handles[0],handles[1:d+1],handles[d+1:]
                tracks = g,v,w
                rules = plant(g,v,w,mode=='coupled')
                initial = [a|b for a,b in zip(v,w[1:])]
                follow = initial.copy() if mode=='quiet' else v[:-1]
                rng.shuffle(initial)
                rng.shuffle(follow)
                requests = initial+[g]+follow
            yield epoch,d,str(tag),mode,tracks,rules,requests


def run(n,code,program,reader,requests,delay):
    agent = Agent(n,code,program,reader.read)
    for s in requests:
        agent.job(s)
        if delay and agent.departure is None:
            _,_,b,e,trace = agent.jobs[-1]
            if trace:
                p,l = trace[0]
                old = 0
                for a in agent.jobs[:-1]:
                    old |= a[0]
                q = p|(l&old)
                if q!=l and q not in dict(agent.log):
                    agent.departure = [len(agent.jobs)-1,e,q,l]
                    agent.log.append([q,reader.read(q)])
    assert agent.log==reader.log and reader.hits==0
    return agent


def main(mode):
    assert __debug__ and mode in ('record','check')
    start = process_time()
    base = (ROOT/'briar.holo').read_bytes()
    pin = '6e651ffa5293c0debc2ac70f039f9d60bff1182148bd5fa04af078c157068530'
    code = open_record(base,pin,BRIAR)['controller']
    small = census()
    print('all probes',small,flush=True)
    times = Counter()
    data = []
    memory = {}
    path = []
    for epoch,d,key,family,tracks,rules,requests in sites():
        n = 2*d+1
        u = (1<<n)-1
        page = dict(epoch=epoch,d=d,key=key,mode=family,tracks=tracks,
                    rules=rules,requests=requests)
        for arm in ARMS:
            if arm=='wrong' and epoch<2 or arm=='delayed' and (tracks is None or epoch<2):
                continue
            t = process_time()
            previous = memory.get(arm+key)
            if arm=='wrong':
                previous = memory['live'+str((int(key)+1)%4)]
            policy = previous['program'] if previous else None
            if arm=='always':
                policy = 'split'
            meter = Meter(n,lambda x:advance(rules,x))
            a = run(n,code,policy,meter,requests,arm=='delayed')
            result = dict(policy=policy,log=a.log,jobs=a.jobs,departure=a.departure,
                          cost=len(a.log),bits=2*n*len(a.log))
            times[arm] += process_time()-t
            if arm in ('live','direct') and epoch<2:
                t = process_time()
                learned,candidates = learn(n,a.jobs,a.log,previous,arm)
                result.update(learned=learned,candidates=candidates)
                times[arm+'_learn'] += process_time()-t
                t = process_time()
                now = memory|{arm+key:learned}
                path.append(transition(memory,now,'price_program',len(path)))
                packet = envelope(KIND,now,path,'decide whether to depart')
                memory = open_record(packet,digest(packet),KIND)
                assert pack(now)==pack(memory)
                result.update(size=len(packet),pin=digest(packet))
                times['archive'] += process_time()-t
            t = process_time()
            verify(u,rules,a.log,a.jobs)
            if arm=='delayed':
                assert a.departure is not None
                assert a.departure[2]==page['always']['departure'][2]
            times['check'] += process_time()-t
            page[arm] = result
        print(epoch,d,key,family,[page[a]['cost'] if a in page else None for a in ARMS],
              page['live'].get('learned',page['live']['policy']),flush=True)
        data.append(page)
    print('memory',memory)
    for arm in ARMS:
        rows = [p[arm] for p in data if arm in p]
        print(arm,sum(r['cost'] for r in rows),sum(r['bits'] for r in rows),
              sum(r.get('size',0) for r in rows))
    print('cpu',times)
    evidence = dict(plan=digest((ROOT/'TIDE_TEST.md').read_bytes()),small=small,
                    sites=data,base=pin)
    seal('tide.holo',packet,mode=='record')
    seal('tide_stream.json',pack(evidence)+b'\n',mode=='record')
    print('process',process_time()-start,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
