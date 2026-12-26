"""One practice election and a frozen transfer to both unseen families.

FRAME: readout
OFF-FRAME: certify a proposed return by forwarding it through the original source
CARRIER: catalytic_tape
REPRO: bash backcast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a failed test into labeled experience and a transferable repair experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software, forward service, local trace access, no hardware or space claim
"""
import time
START = time.monotonic()
import resource
import sys
from pathlib import Path
import json
import numpy as np
import torch

import backcast_lab as lab
import backcast_policy as policy
from backcast_lab import HERE,LAB,FILE,check,sha,encode,previous,bank,alg

PLAN = LAB/'_research/gates/compass-counterfactual/093.plan.json'
TRIAL = 'backcast-once-093'


def paths():
    files = [PLAN,lab.cap.OLD,
             *(HERE/name for name in ('BACKCAST_TEST.md','Backcast.lean','backcast_run.py',
                 'backcast.py','backcast_lab.py','backcast_policy.py','backcast.sh',
                 'afterimage_lab.py','afterimage.py','recoup.py','recoup_code.py','recoup_lab.py',
                 'recoup_bank.py','interchange.py','interchange_lab.py','kinetic_bank.py')),
             *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                     previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in files}


def path(k):
    return HERE/('backcast_'+k+'.json')


def record(mode,k,item):
    raw = encode(item)+b'\n'
    if mode=='score':
        with path(k).open('xb') as f:
            f.write(raw)
    check(raw==path(k).read_bytes(),'seal mismatch '+k)
    return sha(raw)


def preflight():
    plan = json.loads(PLAN.read_text())
    def reject(fn,*args):
        try:
            fn(*args)
        except RuntimeError:
            return
        raise AssertionError('accepted malformed dispatch')
    probe = lab.Budget(plan)
    a,b = lab.MANIFEST[:2]
    for i in range(len(a)):
        bad = list(lab.MANIFEST)
        bad[0] = a[:i]+(0,)+a[i+1:]
        reject(probe.validate,bad)
    reject(probe.draw,b)
    probe.draw(a)
    reject(probe.draw,a)
    reject(probe.ask,a[0],'first_call',np.arange(511))
    probe.ask(a[0],'first_call',np.arange(512))
    probe.misses = np.array([7])
    reject(probe.ask,a[0],'first',np.arange(512))
    for name in alg.ALL:
        probe.ask(a[0],name,probe.misses)
    reject(probe.ask,a[0],'learned',probe.misses)
    probe.draw(b)
    reject(probe.ask,a[0],'learned',probe.misses)
    cert = previous.certify_lean_source((HERE/'Backcast.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('manifest, rejection checks and Lean verified',flush=True)
    return lab.Budget(plan),dict(seal=paths(),trial=TRIAL,manifest=lab.MANIFEST,
                                 proof=[cert.certificate_sha256,cert.compiler_output])


def usage():
    jobs = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,5),cpu=round(sum(x.ru_utime+x.ru_stime for x in jobs),5),
                peak=round(max(x.ru_maxrss for x in jobs)/1024,4))


def tally(cases):
    return {k:sum(c['repairs'][k] for c in cases) for k in alg.ALL}


def measure(practice,target,choice):
    allcases = practice+target
    net,held = tally(allcases),tally(target)
    candidate = choice['learned']
    rivals = [k for k in alg.ALL if k!='learned' and (k!='rollback' or candidate['promoted'])]
    best = max(rivals,key=net.get)
    signal = max(0,net['learned']-max(net[k] for k in ('end','linear','rotate')))
    valid = (sum(map(abs,candidate['expression']))>1 and held['learned']>=24
             and held['learned']>held['end'])
    calls = sum(c['n']+len(c['misses']) for c in allcases)
    return dict(best=best,net=net,held=held,valid=valid,signal=signal,forward_rows=calls,
                missed=sum(len(c['misses']) for c in target),
                hindsight=sum(len(c['possible']) for c in target),questions_bytes=256*calls,
                reply_bytes=sum((c['n']+len(c['misses']))*16*c['width'] for c in allcases))


def registry(panels,cost):
    rows = {}
    for name,m in panels.items():
        def arm(k):
            return dict(value=m['net'][k],costs={'practice tapes':1024,'target tapes':4096,
                'policy bytes':0 if k in alg.FIXED else 256,'forward rows':m['forward_rows'],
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
              ('ledger','choice','records','cost','gate','interrupt')),'already attempted')
    record(mode,'ledger',ledger)
    prior = lab.cap.memory()
    # Point both standalone adapters at this study's bank only.
    bank.FILE,bank.NONCE = previous.FILE,previous.NONCE = FILE,lab.NONCE
    store = bank.Archive(mode)
    depot = policy.Depot(store)
    practice,teaching,cases,times = [],[],[],{}
    for row in lab.MANIFEST[:2]:
        start = time.monotonic()
        receipt,t = lab.case(row,store,budget,prior,None)
        practice.append(receipt)
        teaching.append(t)
        times[str(row[0])] = round(time.monotonic()-start,5)
        print(row[0],len(receipt['misses']),'self-labels',flush=True)
    choice,readers = {},{}
    for kind in alg.VARIANTS:
        start = time.monotonic()
        readers[kind] = policy.Reader()
        info = readers[kind].fit(*teaching,kind,store,depot)
        choice[kind] = info
        times[kind] = round(time.monotonic()-start,5)
        print(kind,info['expression'],info['features'],info['validation'],flush=True)
    seal = record(mode,'choice',choice)
    for row in lab.MANIFEST[2:]:
        start = time.monotonic()
        receipt,_ = lab.case(row,store,budget,prior,readers)
        cases.append(receipt)
        times[str(row[0])] = round(time.monotonic()-start,5)
        print(row[0],len(receipt['misses']),receipt['repairs'],flush=True)
    panels = {}
    for name,target in zip(budget.plan['holdouts'],(cases[:4],cases[4:]),strict=True):
        panels[name] = measure(practice,target,choice)
        print(name,panels[name],flush=True)
    check(ledger['seal']==paths() and seal==sha(path('choice').read_bytes()),'source drift')
    record(mode,'records',dict(archive=sha(FILE.read_bytes()),dispatch=budget.close(),
           panels=panels,practice=tally(practice),rows=practice+cases,choice=seal,
           restores={k:v.restores for k,v in readers.items()}))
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
