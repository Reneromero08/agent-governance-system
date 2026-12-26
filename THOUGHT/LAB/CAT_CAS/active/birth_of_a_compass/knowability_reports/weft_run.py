"""One chronological score. Independent captures, immutable programs and ledger.

FRAME: readout
OFF-FRAME: one paid return per loan on a shared reversible sender
CARRIER: catalytic_tape
REPRO: bash weft.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 transfer a learned inverse into the next experiment across loans
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software with a forward service and local weight updates only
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
import weft_lab as lab
from weft_lab import HERE,LAB,FILE,bank,previous,alg,check,sha,encode

PLAN = LAB/'_research/gates/compass-counterfactual/096.plan.json'
TRIAL = 'weft-once-096'


def paths():
    sources = [PLAN,*(HERE/k for k in ('WEFT_TEST.md','Weft.lean','weft.py','weft.sh',
        'weft_lab.py','weft_run.py','replant_lab.py','replant.py','backcast_lab.py',
        'backcast.py','afterimage_lab.py','afterimage.py','recoup.py','recoup_code.py',
        'recoup_lab.py','recoup_bank.py','interchange.py','interchange_lab.py','kinetic_bank.py')),
        *(LAB/k for k in ('_lib/evidence/compass.py','_lib/experiments/__init__.py')),
        *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in sources}


def path(k):
    return HERE/('weft_'+k+'.json')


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
    reject(b.draw,lab.MANIFEST[-1])
    for row in lab.MANIFEST:
        b.draw(row)
        reject(b.draw,row)
        reject(b.ask,row[0],'unknown',0,lab.SEED)
        for a in alg.ALL:
            def bad(stage,ids):
                reject(b.ask,row[0],a,stage,ids)
            ids = lab.POOL[:256]
            bad(1,ids)
            bad(0,lab.SEED+1)
            b.ask(row[0],a,0,lab.SEED)
            bad(0,lab.SEED)
            bad(1,ids[:255])
            bad(1,np.full(256,512))
            bad(1,ids+1024)
            b.ask(row[0],a,1,ids)
            bad(2,lab.rest(ids+1))
            b.ask(row[0],a,2,lab.rest(ids))
            bad(2,lab.rest(ids))
    b.complete()
    cert = previous.certify_lean_source((HERE/'Weft.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('manifest, dispatch, isolation and Lean checked',flush=True)
    ledger = dict(seal=paths(),trial=TRIAL,manifest=lab.MANIFEST,arms=alg.ALL,
                  versions=[str(torch.__version__),np.__version__,scipy.__version__],
                  proof=[cert.certificate_sha256,cert.compiler_output])
    return lab.Budget(plan),ledger


def registry(panels,rows,cost):
    pairs = {}
    for key,p in panels.items():
        family = [r for r in rows if key.startswith(r['family']+'-')]
        check(len(family)==4,'selection')
        def arm(a):
            return dict(value=p['total'][a],costs={'target tapes':10240,'forward rows':10240,
                'update fits per sender':max(sum(u[a]['fits'] for u in r['updates']) for r in family),
                'parameter frames per sender':max(sum(f['frames'] for f in r['frames']) for r in family),
                'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']})
        pairs[key] = dict(candidate=arm('adaptive'),baseline=arm(p['best']),valid=p['valid'],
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
              ('ledger','records','cost','gate','interrupt')),'trial already opened')
    record(mode,'ledger',ledger)
    bank.FILE,bank.NONCE = FILE,lab.NONCE
    store = bank.Archive(mode)
    cases,times = [],{}
    for row in lab.MANIFEST:
        start = time.monotonic()
        case = lab.case(row,store,budget)
        cases.append(case)
        times[str(row[0])] = round(time.monotonic()-start,6)
        print(row[0],case['score']['total'],case['score']['terminal'],flush=True)
        check(usage()['wall']<=1800 and usage()['peak']<=4096,'budget expired')
    budget.complete()
    panels = {}
    for key,c in zip(budget.plan['holdouts'],(cases[:4],cases[4:]),strict=True):
        panels[key] = lab.panel(c)
        print(key,panels[key],flush=True)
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
