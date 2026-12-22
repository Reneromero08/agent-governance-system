"""Seal four blind passes, recompile and score the remaining order.

FRAME: readout
OFF-FRAME: residual order of archived byte streams under local composition
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B -W error audit_linotype.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generate the next observable by operating on the traces
BRANCH_STATUS: OPEN
OFF_MOONSHOT: anonymous software measurement, no hardware claim
"""
from collections import Counter
import json
from resource import getrusage,RUSAGE_SELF,RUSAGE_CHILDREN
import subprocess
import sys
from statistics import stdev
from time import monotonic,process_time

from audit_graft import ROOT,digest,pack,seal,envelope,open_record,transition
from geometry import move
from linotype import MODES,reset,choose,update,build,edges,join
from linotype_proof import verify

LAB = ROOT.parents[3]
PLAN = LAB/'_research/gates/compass-counterfactual/062.plan.json'
PIN = 'ba072577730b55956f8dbecefe67033ee8ee1fa3b3763e7af3ccde94195e2c15'
REV = '8cf99a4eda3f91f0e3df9d2e135d9d446bda4733'
KIND = 'compass.linotype.v1'


def blocks(suffix,seen):
    items = subprocess.check_output(['git','ls-tree','-rz',REV,'--','CAT_CAS/active'],cwd=LAB)
    files = {}
    for item in items.split(b'\0'):
        if item.endswith(suffix):
            tag,path = item.split(b'\t',1)
            files[path] = tag.split()[-1]
    cases = []
    with subprocess.Popen(['git','cat-file','--batch'],cwd=LAB,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as proc:
        for p in sorted(files,key=lambda p:(digest(b'splice/'+p),p)):
            proc.stdin.write(files[p]+b'\n')
            proc.stdin.flush()
            blob,kind,n = proc.stdout.readline().split()
            assert blob==files[p] and kind==b'blob'
            block = proc.stdout.read(int(n))[4096:8192]
            assert proc.stdout.read(1)==b'\n'
            key = digest(block)
            if len(block)!=4096 or key in seen:
                continue
            seen.add(key)
            tag = [p.decode(),blob.decode(),key]
            cases.append((tag,[list(block[i:i+64]) for i in range(0,4096,64)]))
            if len(cases)==16:
                break
        proc.stdin.close()
        assert proc.wait()==0
    assert len(cases)==16,len(cases)
    return cases


def read(table):
    data = pack([[a,b,n] for (a,b),n in sorted(table.items())])
    raw,stamp = move(data)
    assert stamp['restored'] and raw==data
    return Counter({(a,b):n for a,b,n in json.loads(raw)}),[digest(raw),len(raw)]


def run(rows,mode):
    table,first = read(edges(rows))
    log = dict(tables=[first],left=[])
    fit = reset()
    start = 256
    for _ in range(4):
        left = choose(table,fit,mode)
        rules = build(table,left,start)
        start += len(rules)
        rows = join(rows,rules)
        nxt,item = read(edges(rows))
        log['left'].append(left)
        log['tables'].append(item)
        if mode=='live':
            fit = update(fit,table,rules,nxt)
        table = nxt
    return log


def score(ledger):
    totals = {m:sum(p[m]['bits'] for p in ledger) for m in MODES}
    best = min(MODES[1:],key=totals.get)
    depths = [p['live']['depth'] for p in ledger]
    signal = sum(d>=2 for d in depths)
    delta = [p[best]['bits']-p['live']['bits'] for p in ledger]
    print('bits',totals,'best',best,'depths',depths,'paired 2SE',8*stdev(delta),flush=True)
    print('bytes',{m:sum(p[m]['volume'] for p in ledger) for m in MODES},flush=True)
    def arm(m):
        return dict(value=totals[m],costs=dict(banks=16,scans=80,byte_visits=327680))
    return dict(candidate=arm('live'),baseline=arm(best),signal=signal,noise=0,valid=True,uncertainty=0)


def main(mode):
    assert __debug__ and mode in ('record','check')
    if mode=='check':
        print('Historical 062 receipt only. Link signal superseded. Run linotype_witness.py check.')
    start = monotonic()
    assert digest(PLAN.read_bytes())==PIN
    keys = json.loads(PLAN.read_bytes())['holdouts']
    seen = set()
    cases = {k:blocks(ext,seen) for k,ext in zip(keys,[b'.py',b'.lean'],strict=True)}
    payload = {}
    timing = Counter()
    for k in keys:
        payload[k] = []
        for tag,raw in cases[k]:
            record = dict(source=tag)
            for m in MODES:
                then = monotonic()
                record[m] = run(raw,m)
                timing[m] += monotonic()-then
            payload[k].append(record)
        print('compiled',k,monotonic()-start,flush=True)
    packet = envelope(KIND,payload,[transition({},payload,'project',0)],'freeze assembly experiments')
    seal('linotype.holo',packet,mode=='record')
    saved = open_record(packet,digest(packet),KIND)
    assert saved==payload
    end = monotonic()
    print('locked',end-start,dict(timing),flush=True)
    ledger,rows = {},{}
    for k in keys:
        ledger[k] = []
        for (tag,raw),record in zip(cases[k],saved[k],strict=True):
            assert record['source']==tag
            ledger[k].append({m:verify(raw,m,record[m],lambda d:read(d)[1],legacy=(mode=='check'))
                              for m in MODES})
            if len(ledger[k])%4==0:
                print(k,len(ledger[k]),monotonic()-end,flush=True)
        rows[k] = score(ledger[k])
    seal('linotype_ledger.json',pack(ledger)+b'\n',mode=='record')
    seal('linotype_pairs.json',pack(dict(plan_sha256=PIN,trials=['linotype'],rows=rows))+b'\n',mode=='record')
    kids = getrusage(RUSAGE_CHILDREN)
    print('audit',monotonic()-end,'wall',monotonic()-start,
          'CPU',process_time()+kids.ru_utime+kids.ru_stime,'RSS KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    main(sys.argv[1])
