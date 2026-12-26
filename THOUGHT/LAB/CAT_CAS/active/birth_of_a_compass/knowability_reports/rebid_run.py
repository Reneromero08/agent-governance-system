"""One chronological score. Independent captures, immutable programs and ledger.

FRAME: readout
OFF-FRAME: reallocate paid returns after a reversible sender update
CARRIER: catalytic_tape
REPRO: bash rebid.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a reply archive to invent and transfer a choice of experiments
BRANCH_STATUS: OPEN
OFF_MOONSHOT: offline development and fresh native CPU weight corrections, no installed changes
"""
import time
START = time.monotonic()
import json
import resource
import sys
from pathlib import Path
import numpy as np
import torch
import scipy
import rebid_lab as lab
import rebid_lessons as lessons
from rebid_lab import HERE,LAB,FILE,bank,previous,alg,check,sha,encode

PLAN = LAB/'_research/gates/compass-counterfactual/097.plan.json'
TRIAL = 'rebid-once-097'


def paths():
    sources = [PLAN,lab.cap.OLD,*(HERE/k for k in lessons.PARENT),*(HERE/k for k in ('REBID_TEST.md','Rebid.lean','rebid.py','rebid.sh',
        'rebid_lab.py','rebid_run.py','rebid_lessons.py','audit_weft.py','audit_afterimage.py','weft.py',
        'weft_lab.py','replant_lab.py','replant.py','backcast_lab.py',
        'backcast.py','afterimage_lab.py','afterimage.py','recoup.py','recoup_code.py',
        'recoup_lab.py','recoup_bank.py','interchange.py','interchange_lab.py','kinetic_bank.py')),
        *(LAB/k for k in ('_lib/evidence/compass.py','_lib/experiments/__init__.py')),
        *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in sources}


def path(k):
    return HERE/('rebid_'+k+'.json')


def record(mode,k,item):
    raw = encode(item)+b'\n'
    if mode=='score':
        with path(k).open('xb') as f:
            f.write(raw)
    check(raw==path(k).read_bytes(),'different '+k)


def usage():
    jobs = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,5),cpu=round(sum(x.ru_utime+x.ru_stime for x in jobs),5),
                peak=round(max(x.ru_maxrss for x in jobs)/1024,4))


def preflight():
    plan = json.loads(PLAN.read_text())
    b = lab.Budget(plan)
    def reject(fn,*args):
        try:
            fn(*args)
        except RuntimeError:
            return
        raise AssertionError('accepted invalid call')
    for j in range(7):
        rows = list(lab.MANIFEST)
        row = rows[1]
        rows[1] = row[:j]+(0,)+row[j+1:]
        reject(b.validate,rows)
    reject(b.draw,lab.MANIFEST[0])
    b.sealed = True
    reject(b.draw,lab.MANIFEST[-1])
    for row in lab.MANIFEST:
        b.draw(row)
        reject(b.draw,row)
        s = row[0]
        reject(b.ask,s,'start',lab.SEED+1)
        b.ask(s,'start',lab.SEED)
        reject(b.ask,s,'start',lab.SEED)
        reject(b.ask,s,'second',np.repeat(512,256))
        reject(b.ask,s,'second',lab.POOL[:256]+1024)
        b.ask(s,'second',lab.POOL[:256])
        for name in alg.ALL:
            ids = np.arange(768,row[5])
            reject(b.ask,s,name,ids[:-1])
            reject(b.ask,s,name,ids+1)
            b.ask(s,name,ids)
            reject(b.ask,s,name,ids)
    b.complete()
    cert = previous.certify_lean_source((HERE/'Rebid.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('policy seal, dispatch, budget and Lean verified',flush=True)
    ledger = dict(seal=paths(),trial=TRIAL,manifest=lab.MANIFEST,arms=alg.ALL,
                  versions=[str(torch.__version__),np.__version__,scipy.__version__],
                  proof=[cert.certificate_sha256,cert.compiler_output])
    return lab.Budget(plan),ledger


def registry(panels,rows,cost):
    pairs = {}
    for i,(key,p) in enumerate(panels.items()):
        def arm(a):
            name = 'expand' if a=='rotate' or a=='rollback' else a
            charges = {'live forward rows':p['live'],'retired replay rows':14336,
              'fit passes per policy':(1 if name=='linear' else 5 if name in alg.PROGRAMS else 0),
              'new weight fits per sender':max(sum(t['fits'] for t in r['updates'])
                                                 for r in rows[2*i:2*i+2]),
              'policy bytes':1024 if name in alg.PROGRAMS else 256 if name=='signed' else 0,
              'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']}
            return dict(value=p['totals'][a],costs=charges)
        pairs[key] = dict(candidate=arm('expand'),baseline=arm(p['best']),valid=p['valid'],
                          signal=p['signal'],noise=0,uncertainty=0)
    return dict(plan_sha256=sha(PLAN.read_bytes()),rows=pairs,trials=[TRIAL])


@torch.no_grad()
def run(mode):
    check(__debug__ and mode in ('preflight','score','replay'),'mode')
    budget,ledger = preflight()
    if mode=='preflight':
        return
    if mode=='score':
        check(not FILE.exists() and not any(path(k).exists() for k in
              ('ledger','program','records','cost','gate','interrupt')),'trial already opened')
    record(mode,'ledger',ledger)
    bank.FILE,bank.NONCE = FILE,lab.NONCE
    store = bank.Archive(mode)
    start = time.monotonic()
    programs,training = lessons.learn(store)
    record(mode,'program',training)
    check(training['replayed']==14336 and list(programs)==list(alg.PROGRAMS),'policy stage')
    print('remounted',training['history']['expand'],flush=True)
    prior = lab.cap.memory()
    budget.sealed = True
    cases,times = [],dict(training=round(time.monotonic()-start,6))
    for row in lab.MANIFEST:
        start = time.monotonic()
        case = lab.case(row,store,budget,programs,prior)
        cases.append(case)
        times[str(row[0])] = round(time.monotonic()-start,6)
        print(row[0],case['score']['totals'],len(case['score']['dependent']),flush=True)
        check(usage()['wall']<=1800 and usage()['peak']<=4096,'budget expired')
    budget.complete()
    panels = {}
    for key,c in zip(budget.plan['holdouts'],[cases[i:i+2] for i in range(0,8,2)],strict=True):
        panels[key] = lab.panel(c)
        print(key,panels[key]['best'],panels[key]['valid'],panels[key]['signal'],flush=True)
    check(ledger['seal']==paths(),'input drift')
    record(mode,'records',dict(archive=sha(FILE.read_bytes()),dispatch=budget.dispatch,panels=panels,rows=cases))
    cost = dict(**usage(),times=times,archive_bytes=FILE.stat().st_size,
                receipt_bytes=path('records').stat().st_size)
    if mode=='score':
        record(mode,'cost',cost)
    record(mode,'gate',registry(panels,cases,json.loads(path('cost').read_text())))
    print(mode,cost,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except (Exception,KeyboardInterrupt) as exc:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            record('score','interrupt',dict(error=str(exc),cost=usage()))
        raise
