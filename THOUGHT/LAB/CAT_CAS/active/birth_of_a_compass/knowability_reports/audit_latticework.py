"""Commit programs and training replies before transferring onto fresh files.

FRAME: readout
OFF-FRAME: prediction from distributed aggregate measurements of archived bits
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_latticework.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, use the consequences of an invented measurement to construct another
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference with anonymous data sources
"""
from hashlib import sha256
import json
import os
from resource import getrusage,RUSAGE_SELF,RUSAGE_CHILDREN
from statistics import stdev
import subprocess
import sys
from time import monotonic,process_time
from zlib import compress,decompress

os.environ['OPENBLAS_NUM_THREADS'] = os.environ['MKL_NUM_THREADS'] = '1'
import numpy as np
from audit_graft import ROOT,digest,pack,seal,envelope,open_record,transition
from geometry import move
from latticework import MODES,DEPTH,learn
from verify_latticework import check,causality

LAB = ROOT.parents[3]
REV = '26373cbe721593519689fbfeb30d783bd7be1e7a'
PIN = 'b172fa40131ee83e047311686b90aa56492a624852b7c8b5f263e3dd77ef98e1'
PLAN = LAB/'_research/gates/compass-counterfactual/060.plan.json'
KIND = 'compass.latticework.v1'
SHARDS = np.repeat(np.arange(2),3854)


def archive(base,suffix,seen):
    tree = subprocess.check_output(['git','ls-tree','-rz',REV,'--',base],cwd=LAB)
    files = {}
    for item in tree.split(b'\0'):
        if item.endswith(suffix.encode()):
            tag,path = item.split(b'\t',1)
            files[path] = tag.split()[-1]
    paths = sorted(files,key=lambda p:(digest(b'latticework/'+p),p))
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
            if len(data)==128:
                break
        proc.stdin.close()
        assert proc.wait()==0
    assert len(picked)==128
    return [(picked[i:i+8],data[i:i+8]) for i in range(0,128,8)]


def bank(prefixes):
    rows = np.frombuffer(b''.join(prefixes),dtype=np.uint8).reshape(4,4096)
    matrix = np.unpackbits(rows,axis=1,bitorder='little')[:,:1927*17].reshape(-1,17)
    return matrix[:,:16].astype(int),matrix[:,16].astype(int)


def step(s,x,layer):
    inst = np.asarray(layer)[s]
    return inst[np.arange(len(s)),1+x[np.arange(len(s)),inst[:,0]]]


def deploy(x,program):
    s = np.zeros(len(x),dtype=int)
    for layer in program['layers']:
        s = step(s,x,layer)
    return np.array(program['forecast'])[s]


def train(x,y,mode):
    s = np.zeros(len(x),dtype=int)
    log = []
    meter = sha256()
    def measure(layer):
        nonlocal s
        if layer is not None:
            s = step(s,x,layer)
        ids = (((SHARDS*16+s)[:,None]*16+np.arange(16))*2+x)*2+y[:,None]
        counts = np.bincount(ids.ravel(),minlength=2048)
        data,receipt = move(counts.astype('<u2').tobytes())
        meter.update(pack(receipt))
        log.append(compress(data).hex())
        return unpack(log[-1])
    return dict(program=learn(mode,measure),tape=meter.hexdigest(),log=log)


def unpack(item):
    return np.frombuffer(decompress(bytes.fromhex(item)),dtype='<u2').astype(int).reshape(2,16,16,2,2)


def privileged(x,y,test):
    keys = x@(1<<np.arange(16))
    n = np.bincount(keys,minlength=65536)
    p = np.bincount(keys[y==1],minlength=65536)
    rates = np.rint(4096*(p+1)/(n+2)).astype(int)
    return rates[test@(1<<np.arange(16))]


def assess(raw,records):
    x,y = bank(raw[:4])
    test,answers = bank(raw[4:])
    losses = {}
    noise = 0
    for mode,record in records.items():
        inputs = [unpack(item) for item in record['log']]
        program = record['program']
        result = deploy(test,program)
        losses[mode] = int(((4096*answers-result)**2).sum())
        noise += check(mode,x,y,test,result,program,inputs)
    losses['full'] = int(((4096*answers-privileged(x,y,test))**2).sum())
    return dict(loss=losses,noise=noise)


def scores(cases):
    denominator = 16*7708*4096**2
    values = {m:round(sum(c['loss'][m] for c in cases)*1000000/denominator)
              for m in (*MODES,'full')}
    best = min(MODES[1:],key=values.get)
    widths = [c['proof']['depth'] for c in cases]
    noise = sum(c['noise'] for c in cases)
    signal = sum(w>=2 for w in widths)
    differences = [(c['loss'][best]-c['loss']['live'])*16000000/denominator for c in cases]
    print(values,'best',best,'2SE',stdev(differences)/2,'wins',sum(d>0 for d in differences),
          'depths',widths,'signal',signal,'noise',noise,flush=True)
    def entry(m):
        n = DEPTH[m]
        costs = dict(panels=16,states=16,layers=n,reads=16*(n+1),
                     training_rows_read=16*(n+1)*7708,testing_rows=16*7708)
        return dict(value=values[m],costs=costs)
    return dict(candidate=entry('live'),baseline=entry(best),signal=signal,noise=noise,
                valid=noise==0,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check','grade')
    start = monotonic()
    assert digest(PLAN.read_bytes())==PIN
    keys = json.loads(PLAN.read_bytes())['holdouts']
    seen,banks,payload = set(),{},dict(plan=PIN,rev=REV)
    for k,base,ext in zip(keys,['EIGEN_HOLO','CAT_CAS'],['.py','.lean'],strict=True):
        banks[k] = archive(base,ext,seen)
        payload[k] = []
        for paths,raw in banks[k]:
            x,y = bank(raw[:4])
            payload[k].append(dict(files=paths,arms={m:train(x,y,m) for m in MODES}))
        print('trained',k,monotonic()-start,flush=True)
    buf = envelope(KIND,payload,[transition({},payload,'project',0)],'commit aggregate probes')
    seal('latticework.holo',buf,mode=='record')
    saved = open_record(buf,digest(buf),KIND)
    assert saved==payload
    end = monotonic()
    ledger = {k:[assess(raw,r['arms']) for (_,raw),r in zip(banks[k],saved[k],strict=True)] for k in keys}
    verify = monotonic()
    print('sealed',end-start,'scored and replayed',verify-end,flush=True)
    rows = {}
    for k in keys:
        for i,(_,raw) in enumerate(banks[k]):
            live = saved[k][i]['arms']['live']
            ledger[k][i]['proof'] = causality(*bank(raw[:4]),live['program'],
                                             [unpack(item) for item in live['log']])
        rows[k] = scores(ledger[k])
    seal('latticework_ledger.json',pack(ledger)+b'\n',mode!='check')
    outcome = dict(plan_sha256=PIN,trials=['latticework'],rows=rows)
    seal('latticework_pairs.json',pack(outcome)+b'\n',mode!='check')
    kids = getrusage(RUSAGE_CHILDREN)
    print('causal',monotonic()-verify,'wall',monotonic()-start,
          'CPU',process_time()+kids.ru_utime+kids.ru_stime,'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
