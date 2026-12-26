"""One frozen calibration competition and read-only replay.

FRAME: readout
OFF-FRAME: match native forward predictions after a CatOS precision change
CARRIER: catalytic_tape
REPRO: bash resound.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 learn how to generate new calibration tapes from deployment errors
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical V4 software fidelity study, widened calibration range, no installed changes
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
import resound_lab as lab
from resound_lab import HERE,LAB,FILE,bank,previous,alg,check,sha,encode

PLAN = LAB/'_research/gates/compass-counterfactual/100.plan.json'
TRIAL = 'resound-once-100'


def paths():
    sources = [PLAN,*(HERE/k for k in lab.PARENT),*(HERE/k for k in ('RESOUND_TEST.md','Resound.lean','resound.py','resound.sh',
        'resound_lab.py','resound_run.py','retrace.py','retrace_lab.py','rebid_lessons.py','audit_retrace.py',
        'audit_backcast.py','audit_afterimage.py','audit_weft.py','rebid.py','rebid_lab.py','weft.py','weft_lab.py','replant_lab.py','replant.py','backcast_lab.py',
        'backcast.py','afterimage_lab.py','afterimage.py','recoup.py','recoup_code.py',
        'recoup_lab.py','recoup_bank.py','interchange.py','interchange_lab.py','kinetic_bank.py')),
        *(LAB/k for k in ('_lib/evidence/compass.py','_lib/experiments/__init__.py')),
        *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in sources}


def path(k):
    return HERE/('resound_'+k+'.json')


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
    b.ready = True
    reject(b.draw,lab.MANIFEST[-1])
    for row in lab.MANIFEST:
        b.draw(row)
        reject(b.draw,row)
        x = np.zeros((16,row[3]*2),dtype=int)
        for a in alg.SEARCH:
            ids = np.arange(16)
            reject(b.ask,row[0],'unknown',ids,x)
            reject(b.ask,row[0],a,ids+49,x)
            reject(b.ask,row[0],a,ids,x+alg.R+1)
            reject(b.ask,row[0],a,ids*0,x)
            b.ask(row[0],a,ids,x)
            reject(b.ask,row[0],a,ids,x)
            b.ask(row[0],a,ids+16,x)
            reject(b.ask,row[0],a,ids+32,x)
            b.finish(a,2)
    b.complete()
    for v in alg.UNIT:
        check(np.array_equal(alg.unpack(alg.pack(v)),v),'expression')
    for mode,d in [('euler',6),('analytic',5),('ordinary',4)]:
        torch.random.default_generator.manual_seed(17)
        c = lab.prev.canonical(lab.bank.make_block(mode,d).float().double(),mode,d)
        p = lab.wt.zero(c)
        p[::2] = -32767
        p[1::2] = 32767
        class Echo:
            def slot(self,name,buf):
                return buf
        back,receipt = lab.send(Echo(),42)('learn',1,p)
        check(receipt['frames']<=16 and np.array_equal(back,p),'packet ceiling')
        h = tuple(torch.randn(3,2,3,dtype=torch.float64).unbind(1))
        base,jac = alg.linearize(c,h)
        v = np.random.default_rng(7).standard_normal(len(p))
        delta = v*lab.cap.radius(c)*128./np.sqrt(3.)
        def evaluate(sign):
            return alg.continuous(lab.cap.move(c,sign*delta),torch.stack(h,1).reshape(-1,3),3,2).numpy()
        fd = (evaluate(1)-evaluate(-1))/256.
        check(np.linalg.norm(fd-jac@v)<2.e-6*max(1.,np.linalg.norm(fd)),'finite difference')
        ids = np.arange(16)
        q = np.full((16,2*d),alg.R,dtype=int)
        idx,test,_ = lab.exchange(Echo(),42,'learn',1,ids,q,torch.zeros(16,2*d))
        check(np.array_equal(ids,idx) and np.array_equal(lab.tape.tape(test),q),'tape channel')
    cert = previous.certify_lean_source((HERE/'Resound.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('manifest, dispatch, isolation and Lean checked',flush=True)
    ledger = dict(seal=paths(),trial=TRIAL,manifest=lab.MANIFEST,arms=alg.ALL,
                  versions=[str(torch.__version__),np.__version__,scipy.__version__],
                  proof=[cert.certificate_sha256,cert.compiler_output])
    return lab.Budget(plan),ledger


def registry(panels,rows,cost,training):
    pairs = {}
    for key,p in panels.items():
        family = [r for r in rows if r['seed'] in range(int(key.split('-')[-1]),int(key.split('-')[-1])+4000,1000)]
        check(len(family)==4,'selection')
        def arm(a):
            k = 'learn' if a=='rollback' else a
            logs = [r['logs'].get(k,[]) for r in family]
            taught = k in ('learn','twice','freeze','rotate','erase','normal')
            return dict(value=p['total'][a],costs={'fresh jobs':4096,
                'calibration rows':768+16*sum(map(len,logs)),
                'peak probe ticks':max((abs(z) for log in logs for v in log for q in v['tapes'] for z in q),default=0),
                'edits per sender':max(map(len,logs)),
                'frames per edit':max((v['frame']['frames'] for log in logs for v in log),default=0),
                'law bytes':(512 if k=='twice' else 1024) if taught else 0,
                'practice probes':training['probes'] if taught else 0,
                'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']})
        pairs[key] = dict(candidate=arm('learn'),baseline=arm(p['best']),valid=p['valid'],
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
              ('ledger','training','records','cost','gate','interrupt')),'trial already opened')
    record(mode,'ledger',ledger)
    bank.FILE,bank.NONCE = FILE,lab.NONCE
    store = bank.Archive(mode)
    start = time.monotonic()
    programs,training = lab.learn(store,budget)
    record(mode,'training',training)
    cases,times = [],dict(training=round(time.monotonic()-start,6))
    print('programs frozen',training['probes'],[v['law'] for v in training['history']],flush=True)
    for row in lab.MANIFEST:
        start = time.monotonic()
        case = lab.case(row,store,budget,programs)
        cases.append(case)
        times[str(row[0])] = round(time.monotonic()-start,6)
        print(row[0],case['score']['total'],case['score']['chain'],flush=True)
        check(usage()['wall']<=1800 and usage()['peak']<=4096,'budget expired')
    budget.complete()
    panels = {}
    for key,c in zip(budget.plan['holdouts'],(cases[:4],cases[4:]),strict=True):
        panels[key] = lab.panel(c)
        print(key,panels[key],flush=True)
    check(ledger['seal']==paths(),'input drift')
    record(mode,'records',dict(archive=sha(FILE.read_bytes()),dispatch=budget.dispatch,panels=panels,rows=cases))
    cost = dict(**usage(),times=times,archive_bytes=FILE.stat().st_size,
                receipt_bytes=path('records').stat().st_size+path('training').stat().st_size)
    if mode=='score':
        record(mode,'cost',cost)
    record(mode,'gate',registry(panels,cases,json.loads(path('cost').read_text()),training))
    print(mode,cost,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except (Exception,KeyboardInterrupt) as exc:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            record('score','interrupt',dict(error=str(exc),cost=usage()))
        raise
