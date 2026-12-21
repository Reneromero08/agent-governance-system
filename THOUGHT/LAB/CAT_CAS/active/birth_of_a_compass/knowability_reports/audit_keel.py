"""Restore paid priors, seal adaptive decisions and replay every control.

FRAME: readout
OFF-FRAME: choosing which remembered experimental permissions to challenge
CARRIER: catalytic_tape
REPRO: python3 -B audit_keel.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q31 and Q34, transferring knowledge across silent changes of frame
BRANCH_STATUS: OPEN
OFF_MOONSHOT: exact software instrument, no hardware claim
"""
from collections import Counter
import json
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time
from audit_vantage import ROOT,pack,open_record,envelope,digest,transition
from audit_graft import seal
from quay import control,Space,tensor,total
from quay_check import Specimen,unit,lines
from keel import frame,discover
from keel_check import audit,dominance,last_pair,omissions,panel,plus,rank

ARMS = ('live','calibrate','erase','cold','trust')
KIND = 'compass.keel.v1'


def replay(j,n,records):
    memory = Space()
    for row in records[8*j:8*j+8]:
        assert row['line']==j
        y = []
        for op,v,z in row['live']['log']:
            if op=='launch':
                y.append(z)
            else:
                assert op=='read'
                memory.add(tensor(v,total(y))+[-z])
    prior = dict(equations=list(memory.rows.values()))
    # The last random packet was saved by Quay. Its transition is
    # stationary, so all final packets can be reconstructed byte for byte.
    kind = 'compass.quay.v1'
    data = envelope(kind,prior,[transition(prior,prior,'project',0)],
                    'protect future launches')
    if j==11:
        assert data==(ROOT/'quay.holo').read_bytes()
    obj = open_record(data,row['live']['pin'],kind)
    return frame(n,obj['equations']),len(data)


def run(record):
    assert __debug__
    started = process_time()
    raw = (ROOT/'quay_stream.jsonl').read_bytes()
    assert digest(raw)=='cb29dd2f9afaa6e72f7067bff7249c088f45042f550f24a3de0c6fb614b370cb'
    records = [json.loads(s) for s in raw.splitlines()]
    cpu = Counter()
    cache = {}
    jobs = []
    bills = {a:Counter() for a in ARMS}
    for j,(n,g,_) in enumerate(lines()):
        if j==12:
            break
        t = process_time()
        g0,size = replay(j,n,records)
        cpu['prior'] += process_time()-t
        assert g0==g
        cache[j] = size
        for c,r,h,m,target in panel(j,g0):
            jobs.append((j,c,r,g0,h,m,target))
    eye = unit(8)
    base = [[64*x for x in v] for v in eye]
    for i in range(8):
        h = plus(base,eye[i+1],eye[i]) if i<7 else [[2*x for x in v] for v in base]
        jobs.append((12,i,1,base,h,eye,[1]*8))
    ledger = []
    witness = None
    for j,c,r,g,h,m,target in jobs:
        n = len(g)
        ceiling = n*(n-1)//2+(1 if r==1 else n-1)
        change = rank([[a-b for a,b in zip(x,y)] for x,y in zip(h,g)])
        assert dominance(h,m)>0 and dominance(g,m)>0
        job = dict(line=j,case=c,n=n,r=r,actual=change,allowance=ceiling,target=target)
        previous = {}
        sizes,pins = [],[]

        def carry(obj):
            nonlocal previous,witness
            t0 = process_time()
            data = envelope(KIND,obj,[transition(previous,obj,'project',0)],
                            'choose the next legal experiment')
            sizes.append(len(data))
            pins.append(digest(data))
            previous = open_record(data,pins[-1],KIND)
            assert previous==obj
            if (j,c,len(sizes))==(11,4,3):
                witness = data
            cpu['wire'] += process_time()-t0
            return previous

        for arm in ARMS:
            dev = Specimen(h,m)
            t = process_time()
            result = discover(g,r,dev.launch,dev.read,arm,carry)
            solved = result['status']=='solved'
            if solved:
                result['command'] = control(result['model'],target)
            cpu[arm] += process_time()-t
            paid = sum(e[0]=='read' for e in dev.log)
            assert paid==sum(s['paid'] for s in result['steps'])
            promised = change<=r
            result.update(log=dev.log,paid=paid,within=paid<=ceiling,
                          promised=promised,attempts=len(dev.log)-paid)
            if arm=='live':
                result.update(pins=pins,sizes=sizes)
            t = process_time()
            audit(g,h,m,target,r,result,arm)
            cpu['audit'] += process_time()-t
            if arm=='live' and j<12 and c==0:
                t = process_time()
                job['omissions'] = omissions(g,m,dev.log)
                assert sum(job['omissions'])==paid
                cpu['twins'] += process_time()-t
            if promised:
                bills[arm].update(done=int(solved),within=int(solved and paid<=ceiling),
                                  reads=paid,launches=len(dev.log)-paid,
                                  log=len(pack(dev.log)))
            job[arm] = result
        ledger.append(job)
    assert len(jobs)==80 and witness
    print('last',last_pair(),'prior bytes',sum(cache.values()),'peak',max(cache.values()))
    seal('keel_stream.jsonl',b''.join(pack(x)+b'\n' for x in ledger),record)
    seal('keel.holo',witness,record)
    print(bills)
    print('CPU inclusive',cpu,'total',process_time()-started,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    run(sys.argv[1]=='record')
