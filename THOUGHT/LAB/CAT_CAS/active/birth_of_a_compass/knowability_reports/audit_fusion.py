"""Frozen composition challenge with all-start and independent cost checks.

FRAME: calibration
CARRIER: catalytic_tape
REPRO: python3 -B audit_fusion.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, learning when a branching control can become a reusable operation
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite reversible lamp controllers, no hardware claim
"""
from collections import Counter
import json
from pathlib import Path
from random import Random
from resource import getrusage,RUSAGE_SELF
import sys
from time import perf_counter,process_time

from audit_lantern import Device
from audit_tally import replay
from fusion import run
from fusion_check import direct,ring_bound,verify_rule,verify_horizon
from lantern import calibrate
from tally import Game,solve

HERE = Path(__file__).resolve().parent


def cases():
    rows = list(map(json.loads,(HERE/'tally_stream.jsonl').read_text().splitlines()))
    rule = tuple(rows[0]['live']['rule'])
    for r in rows[31:]:
        yield 'historical',r['n'],2,tuple(map(bytes,r['cols'])),bytes(r['lamp']),bytes(r['goal']),None,rule,r
    rng = Random(921371)
    configurations = [('ring',n,w) for n in (8,12,16) for w in (2,3,4,0)]
    configurations += [('product',n,3) for n in (12,16)]
    configurations += [('scale',n,2) for n in (24,48,96)]+[('scale',n,3) for n in (20,24)]
    for name,n,width in configurations:
        for _ in range(2):
            if name=='product':
                cols = [[((d-i//4)%(n//4))*4+i%4 for i in range(n)] for d in range(2)]
                cols += [[(i//4)*4+(d-i%4)%4 for i in range(n)] for d in range(2)]
                sites = rng.sample(range(n),3)
            else:
                cols = [[(d-i)%n for i in range(n)] for d in range(2)]
                sites = range(width) if width else rng.sample(range(n),n//2)
            target = rng.sample(range(n),n)
            labels = rng.sample(range(n),n)
            rng.shuffle(cols)
            flip = rng.randrange(2)
            def encode(col):
                data = bytearray(n)
                for i,y in enumerate(col):
                    data[labels[i]] = labels[y]
                return bytes(data)
            lamp = bytes(int(labels.index(i) in sites)^flip for i in range(n))
            yield name,n,width,tuple(map(encode,cols)),lamp,encode(target),labels,rule,None


def score(i,case,memory,clocks):
    name,n,width,cols,lamp,goal,labels,rule,old = case
    device = Device(cols,lamp)
    now = process_time()
    measured,bulb = calibrate(device)
    assert (measured,bulb)==(cols,lamp) and device.x==0
    g = Game(measured,bulb,goal,n)
    clocks['setup'] += process_time()-now
    now = process_time()
    parent = solve(g,rule)
    if old:
        assert parent['prediction']==old['live']['prediction']
    if parent['status']=='plan':
        parent['bill'] = replay(cols,lamp,goal,n,parent['tree'])
        parent['certified'] = parent['lower'] and parent['bill']['reads']==parent['prediction']
        if old:
            assert parent['bill']==old['live']['receipt']
    clocks['prior'] += process_time()-now
    rec = dict(i=i,kind=name,n=n,width=width,labels=labels,cols=list(map(list,cols)),
               lamp=list(lamp),goal=list(goal),paid=dict(device.bill),previous=parent,
               acquisition=dict(g.acquisition),memory_before=list(memory))
    now = process_time()
    ref = direct(n,g.finish,g.probes)
    rec['direct'] = ref
    clocks['direct'] += process_time()-now
    now = process_time()
    if name=='scale':
        rec['independent'] = ring_bound(cols,lamp,goal,labels,width)
        optimum = rec['independent']['value']
        assert ref.get('value',optimum)==optimum
    else:
        optimum = ref['value']
    rec['optimum'] = optimum
    clocks['separate'] += process_time()-now
    for mode in ('live','cold','binary','erase','sham'):
        now = process_time()
        out = run(g,memory if mode=='live' else [],mode)
        clocks[mode] += process_time()-now
        now = process_time()
        if 'tree' in out:
            bill = replay(cols,lamp,goal,n,out['tree'])
            assert bill['reads']==out['depth']==optimum
            out['bill'] = bill
        if out['status']=='wall':
            assert optimum>n
        if mode=='live':
            verify_rule(g,out)
            rec['verified_horizons'] = verify_horizon(g,out)
        if mode=='cold':
            for field in ('tree','depth','status','layers'):
                assert rec['live'].get(field)==out.get(field)
        rec[mode] = out
        clocks['verify'] += process_time()-now
    return rec


def main(write):
    path = HERE/'fusion_stream.jsonl'
    old = path.read_text().splitlines(True) if path.exists() else []
    clocks,memory = Counter(),[]
    start,cpu = perf_counter(),process_time()
    with path.open('a' if write else 'r') as f:
        for i,case in enumerate(cases()):
            r = score(i,case,memory,clocks)
            line = json.dumps(r,sort_keys=True,separators=(',',':'))+'\n'
            if i<len(old):
                assert old[i]==line,i
            else:
                assert write
                f.write(line)
                f.flush()
            a = r['live']
            print(i,r['kind'],r['n'],r['width'],r['optimum'],a['status'],len(a['layers'])-1,
                  a.get('limit'),r['binary']['status'],r['direct'].get('cap'),r['sham'].get('depth'),
                  flush=True)
        assert i==40 and len(old)<=41
    print(perf_counter()-start,process_time()-cpu,getrusage(RUSAGE_SELF).ru_maxrss,dict(clocks))


if __name__=='__main__':
    assert __debug__ and sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
