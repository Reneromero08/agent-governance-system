"""Frozen gate for the online diagnostic and reversible instrument experiment.

FRAME: readout
OFF-FRAME: certify a fresh return using three observed inverse constraints
CARRIER: catalytic_tape
REPRO: bash chisel.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn contradictory inverse measurements into executable test programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: native CPU software, forward recontact and local instrument edits, no hardware claim
"""
import time
START = time.monotonic()
import json
import resource
import sys
from pathlib import Path
import numpy as np
import torch
import chisel_lab as lab
from chisel_lab import FILE,HERE,LAB,check,sha,encode,alg,bank,old,previous

PLAN = LAB/'_research/gates/compass-counterfactual/095.plan.json'
TRIAL = 'chisel-once-095'


def paths():
    files = [PLAN,lab.cap.OLD,
             *(HERE/name for name in ('CHISEL_TEST.md','Chisel.lean','chisel_run.py',
                  'chisel.py','chisel_lab.py','chisel.sh','replant_lab.py','replant.py',
                  'backcast_lab.py','backcast.py','afterimage_lab.py','afterimage.py','recoup.py',
                  'recoup_code.py','recoup_lab.py','recoup_bank.py','interchange.py',
                  'interchange_lab.py','kinetic_bank.py')),
             *(LAB/n for n in ('_lib/evidence/compass.py','_lib/experiments/__init__.py')),
             *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                     previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in files}


def path(k):
    return HERE/('chisel_'+k+'.json')


def record(mode,k,item):
    raw = encode(item)+b'\n'
    if mode=='score':
        with path(k).open('xb') as f:
            f.write(raw)
    check(raw==path(k).read_bytes(),'seal mismatch '+k)
    return sha(raw)


def usage():
    jobs = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,5),cpu=round(sum(x.ru_utime+x.ru_stime for x in jobs),5),
                peak=round(max(x.ru_maxrss for x in jobs)/1024,4))


def preflight():
    plan = json.loads(PLAN.read_text())
    def reject(fn,*args):
        try:
            fn(*args)
        except RuntimeError:
            return
        raise AssertionError('permitted invalid call')
    b = lab.Budget(plan)
    for j in range(7):
        rows = list(lab.MANIFEST)
        r = rows[1]
        rows[1] = r[:j]+(0,)+r[j+1:]
        reject(b.validate,rows)
    reject(b.draw,lab.MANIFEST[-1])
    for row in lab.MANIFEST:
        seed = row[0]
        b.draw(row)
        reject(b.draw,row)
        reject(b.ask,seed,'start',np.arange(row[5]+1))
        b.ask(seed,'start',np.arange(row[5]))
        b.indices['signed'] = np.arange(3)
        b.ask(seed,'signed',np.arange(3))
        reject(b.ask,seed,'signed',np.arange(3))
        b.indices['third'] = np.arange(2)
        reject(b.ask,seed,'third',np.arange(2))
        for k in range(1,13):
            b.sibling(seed,k)
        reject(b.sibling,seed,13)
        b.ask(seed,'third',np.arange(2))
        b.indices['fourth'] = np.arange(1)
        reject(b.ask,seed,'learned',np.arange(1))
        for kind in alg.ADAPT:
            b.search(kind)
            reject(b.search,kind)
        for k in range(13,49):
            b.sibling(seed,k)
        reject(b.sibling,seed,49)
        reject(b.ask,seed,'direct',np.arange(2))
        for kind in alg.ALL:
            b.ask(seed,kind,np.arange(1))
    b.complete()
    check(alg.witness(np.array([[1],[-1]]),linear=True) is None,'false linear separator')
    check(alg.witness(np.array([[1],[-1]]))['k']==1,'failed nonlinear example')
    check(alg.witness(np.array([[0],[1]])) is None,'excluded exact fit')
    cert = previous.certify_lean_source((HERE/'Chisel.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('manifest, dispatch, separation and Lean verified',flush=True)
    return lab.Budget(plan),dict(seal=paths(),trial=TRIAL,manifest=lab.MANIFEST,
                                 proof=[cert.certificate_sha256,cert.compiler_output])


def measure(cases):
    totals = {k:sum(c['counts'][k] for c in cases) for k in alg.ALL}
    best = max(alg.ALL[1:],key=totals.get)
    signal = max(0,totals['learned']-max(totals[k] for k in ('direct','static','once','rotate')))
    novel,dep = [sum(len(c[key]) for c in cases) for key in ('positions','dependent')]
    common = [sum(len(c[key]) for c in cases) for key in ('first_misses','unresolved','fourth')]
    calls = 4096+sum(common)
    return dict(totals=totals,best=best,signal=signal,valid=novel>=4 and dep>=2,
                novel=novel,dependent=dep,misses=common,calls=calls,query_bytes=calls*256,
                reply_bytes=16*cases[0]['width']*calls,policy_bytes=common[-1]*256,
                diagnostic={k:sum(c['diagnostic'][k] for c in cases) for k in cases[0]['diagnostic']},
                edits={k:sum(c['costs'][k] for c in cases) for k in cases[0]['costs']})


def registry(panels,cost):
    rows = {}
    for name,m in panels.items():
        def arm(k):
            cap = 0 if k in ('initial','branch') else 12 if k=='once' else 36
            return dict(value=m['totals'][k],costs={'target tapes':4096,
              'live forward rows':m['calls'],'initial sibling maps':12,
              'additional maps per unresolved row':cap,
              'program bytes per unresolved row':256 if k in alg.ADAPT else 0,
              'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']})
        rows[name] = dict(candidate=arm('learned'),baseline=arm(m['best']),valid=m['valid'],
                          noise=0,uncertainty=0,signal=m['signal'])
    return dict(plan_sha256=sha(PLAN.read_bytes()),trials=[TRIAL],rows=rows)


@torch.no_grad()
def run(mode):
    check(mode in ('score','replay','preflight'),'mode')
    budget,ledger = preflight()
    if mode=='preflight':
        return
    if mode=='score':
        check(not FILE.exists() and not any(path(k).exists() for k in
              ('ledger','records','cost','gate','interrupt')),'already attempted')
    record(mode,'ledger',ledger)
    prior = lab.cap.memory()
    bank.FILE,bank.NONCE = FILE,lab.NONCE
    store = bank.Archive(mode)
    cases,times = [],{}
    for row in lab.MANIFEST:
        start = time.monotonic()
        r = lab.case(row,store,prior,budget)
        cases.append(r)
        times[str(row[0])] = round(time.monotonic()-start,5)
        print(row[0],len(r['fourth']),len(r['positions']),len(r['dependent']),r['counts'],flush=True)
    budget.complete()
    panels = {}
    for name,target in zip(budget.plan['holdouts'],(cases[:4],cases[4:]),strict=True):
        panels[name] = measure(target)
        print(name,panels[name],flush=True)
    check(ledger['seal']==paths(),'source drift')
    record(mode,'records',dict(archive=sha(FILE.read_bytes()),dispatch=budget.receipts,panels=panels,rows=cases))
    cost = dict(**usage(),times=times,archive_bytes=FILE.stat().st_size,
                receipt_bytes=path('records').stat().st_size)
    if mode=='score':
        record(mode,'cost',cost)
    record(mode,'gate',registry(panels,json.loads(path('cost').read_text())))
    print(mode,cost,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except (Exception,KeyboardInterrupt) as exc:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            record('score','interrupt',dict(error=str(exc),cost=usage()))
        raise
