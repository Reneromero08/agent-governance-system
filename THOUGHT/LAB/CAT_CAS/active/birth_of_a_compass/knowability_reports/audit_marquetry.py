"""Seal training experiments and prospective alternatives before raw-data checks.

FRAME: readout
OFF-FRAME: aggregate acquisition for bounded binary prediction
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_marquetry.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize observations whose absence excludes every common optimal decision
BRANCH_STATUS: OPEN
OFF_MOONSHOT: archived bits and anonymous aggregate access in software
"""
from collections import Counter
from hashlib import sha256
import json
import os
from resource import getrusage,RUSAGE_SELF,RUSAGE_CHILDREN
from statistics import stdev
import subprocess
import sys
from time import monotonic,process_time

os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
from audit_graft import ROOT,digest,pack,seal,envelope,open_record,transition
from geometry import move
from marquetry import BITS,LOW,COVER,MODES,plan
from verify_marquetry import verify
from latticework_proof import PACKET
from audit_latticework import KIND as PREVIOUS

LAB = ROOT.parents[3]
REV = '2629fbffd9a86cff429a1b9699cff37b902c09f6'
PLAN = LAB/'_research/gates/compass-counterfactual/061.plan.json'
PIN = 'b1249eaef74631ebf91cbfdda27de2978a9b781ed4e2dd21f2b780b8b03ecb25'
KIND = 'compass.marquetry.v1'


def archive(base,suffix,seen):
    tree = subprocess.check_output(['git','ls-tree','-rz',REV,'--',base],cwd=LAB)
    files = {}
    for item in tree.split(b'\0'):
        if item.endswith(suffix.encode()) and not item.endswith(b'/AGENTS.md'):
            tag,path = item.split(b'\t',1)
            files[path] = tag.split()[-1]
    paths = sorted(files,key=lambda p:(digest(b'marquetry/'+p),p))
    picked,data = [],[]
    with subprocess.Popen(['git','cat-file','--batch'],cwd=LAB,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        for path in paths:
            proc.stdin.write(files[path]+b'\n')
            proc.stdin.flush()
            blob,kind,n = proc.stdout.readline().split()
            assert blob==files[path] and kind==b'blob'
            prefix = proc.stdout.read(int(n))[:4096]
            assert proc.stdout.read(1)==b'\n'
            code = digest(prefix)
            if len(prefix)<4096 or code in seen:
                continue
            seen.add(code)
            picked.append(dict(path=path.decode(),blob=blob.decode(),sha=code))
            data.append(prefix)
            if len(data)==64:
                break
        proc.stdin.close()
        assert proc.wait()==0
    assert len(picked)==64
    return [(picked[i:i+4],data[i:i+4]) for i in range(0,64,4)]


def bank(data):
    raw = np.frombuffer(b''.join(data),dtype=np.uint8).reshape(4,4096)
    a = np.unpackbits(raw,axis=1,bitorder='little')[:,:3640*9].reshape(-1,9).astype(int)
    return a[:,:8],a[:,8]


class Sensor:
    def __init__(self,x,y):
        self.x,self.y = x,y
        self.tape = sha256()
        self.charge = 0
        self.volume = 0

    def release(self,table):
        raw,receipt = move(np.asarray(table,dtype='<u2').tobytes())
        self.tape.update(pack(receipt))
        self.charge += 1
        self.volume += len(raw)
        return np.frombuffer(raw,dtype='<u2').reshape(table.shape).astype(int)

    def read(self,state,size):
        ix = ((state[:,None]*8+np.arange(8))*2+self.x)*2+self.y[:,None]
        table = np.bincount(ix.ravel(),minlength=size*32).reshape(size,8,2,2)
        return self.release(table)

    def start(self):
        counts = np.bincount(self.x@(1<<np.arange(8)),minlength=256)
        inventory = self.release(counts).tolist()
        prior = {}
        for i in range(7):
            reply = self.read(self.x[:,i],2)
            prior[0] = int(reply[:,0,:,1].sum())
            for j in BITS:
                prior[1<<j] = int(reply[:,j,1,1].sum())
                if j>i:
                    prior[1<<i|1<<j] = int(reply[1,j,1,1])
        assert sorted(prior)==LOW
        return inventory,prior

    def request(self,q):
        i,j,k = q
        address = 2*self.x[:,i]+np.where(self.x[:,i],self.x[:,k],self.x[:,j])
        return self.read(address,4)


def train(data,files,times):
    x,y = bank(data)
    arms = {}
    for mode in MODES:
        start = monotonic()
        sensor = Sensor(x,y)
        inv,prior = sensor.start()
        history = sha256()
        def acquire(q,witness):
            # Bind the two possible laws and query before exposing the reading.
            history.update(pack([list(q),witness]))
            table = sensor.request(q)
            history.update(table.astype('<u2').tobytes())
            _,j,k = q
            reply = {}
            for v in BITS:
                if v not in q[:2]:
                    reply[1<<q[0]|1<<j|1<<v] = prior[1<<j|1<<v]-int(table[1,v,1,1])
                if v!=q[0] and v!=k:
                    mask = 1<<q[0]|1<<k|1<<v
                    value = int(table[3,v,1,1])
                    assert value==reply.get(mask,value)
                    reply[mask] = value
            assert set(reply)==COVER[q]
            return reply
        arm = plan(inv,prior,mode,acquire)
        assert sensor.charge==8+len(arm['trace'])
        arms[mode] = dict(**arm,tape=sensor.tape.hexdigest(),path=history.hexdigest(),volume=sensor.volume)
        times[mode] += monotonic()-start
    return dict(files=files,inventory=inv,initial={str(k):v for k,v in prior.items()},arms=arms)


def grade(cases):
    values = {m:sum(c['scans'][m] for c in cases) for m in MODES}
    best = min(MODES[1:],key=values.get)
    delta = [c['scans'][best]-c['scans']['live'] for c in cases]
    noise = sum(c['noise'] for c in cases)
    depths = [c['depth'] for c in cases]
    print(values,'best',best,'paired 2SE on total',stdev(delta)*8,'wins',sum(d>0 for d in delta),
          'verified',sum(c['verified'] for c in cases),'depth',depths,'noise',noise,flush=True)
    def entry(m):
        n = values[m]
        return dict(value=n,costs=dict(banks=16,scans=n,visits=n*14560,address_bits=2,prediction_reads=3))
    return dict(candidate=entry('live'),baseline=entry(best),signal=sum(d>=2 for d in depths),
                noise=noise,valid=noise==0,uncertainty=0)


def main(mode):
    assert mode in ('record','check','grade') and __debug__
    start = monotonic()
    assert digest(PLAN.read_bytes())==PIN
    keys = json.loads(PLAN.read_bytes())['holdouts']
    old = open_record((ROOT/'latticework.holo').read_bytes(),PACKET,PREVIOUS)
    seen = {f['sha'] for k in ('latticework-python','latticework-lean') for p in old[k] for f in p['files']}
    assert len(seen)==256
    groups,payload,times = {},dict(rev=REV,plan=PIN),Counter()
    for key,base,ext in zip(keys,('AGENTS','CAT_CAS/active'),('.py','.md'),strict=True):
        groups[key] = archive(base,ext,seen)
        payload[key] = []
        for files,data in groups[key]:
            payload[key].append(train(data,files,times))
            if len(payload[key])%4==0:
                print('locked',key,len(payload[key]),monotonic()-start,flush=True)
    raw = envelope(KIND,payload,[transition({},payload,'project',0)],'freeze decision programs')
    seal('marquetry.holo',raw,mode=='record')
    saved = open_record(raw,digest(raw),KIND)
    assert saved==payload
    end = monotonic()
    print('sealed',end-start,'controller incl audits',dict(times),flush=True)
    ledger,rows = {},{}
    for key in keys:
        results = []
        for p,(files,data) in zip(saved[key],groups[key],strict=True):
            assert files==p['files']
            results.append(verify(p,*bank(data)))
        ledger[key] = results
        rows[key] = grade(results)
    seal('marquetry_ledger.json',pack(ledger)+b'\n',mode!='check')
    seal('marquetry_pairs.json',pack(dict(plan_sha256=PIN,trials=['marquetry'],rows=rows))+b'\n',mode!='check')
    kids = getrusage(RUSAGE_CHILDREN)
    print('verification',monotonic()-end,'wall',monotonic()-start,
          'CPU',process_time()+kids.ru_utime+kids.ru_stime,'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
