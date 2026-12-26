"""One sealed counterfactual practice generation and a strictly subsequent native test.

FRAME: readout
OFF-FRAME: recover interrupted native loans after two rejected forward challenges
CARRIER: catalytic_tape
REPRO: bash replant.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use counterfactual failures to expand the set of executable repairs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU replay, forward service, bounded integer grammar, no hardware claim
"""
import time
START = time.monotonic()
import json
import sys
from pathlib import Path
import resource
import numpy as np
import torch
import replant_lab as lab
import replant_policy as policy
from replant_lab import FILE,HERE,LAB,check,sha,encode,alg,bank,old,previous

PLAN = LAB/'_research/gates/compass-counterfactual/094.plan.json'
TRIAL = 'replant-once-094'


def paths():
    files = [PLAN,old.FILE,lab.cap.OLD,
             *(HERE/name for name in ('REPLANT_TEST.md','Replant.lean','replant_run.py',
                 'replant.py','replant_lab.py','replant_policy.py','replant.sh',
                 'backcast_policy.py','backcast_lab.py','backcast.py',
                 'afterimage_lab.py','afterimage.py','recoup.py','recoup_code.py','recoup_lab.py',
                 'recoup_bank.py','interchange.py','interchange_lab.py','kinetic_bank.py')),
             *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                     previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in files}


def path(k):
    return HERE/('replant_'+k+'.json')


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
        b.indices['signed'] = np.arange(2)
        b.ask(seed,'signed',np.arange(2))
        reject(b.ask,seed,'signed',np.arange(2))
        b.indices['third'] = np.arange(1)
        reject(b.ask,seed,'learned',np.arange(1))
        for k in range(1,13):
            b.sibling(seed,k)
        reject(b.sibling,seed,13)
        if row[1]=='transfer':
            reject(b.ask,seed,'vote',np.arange(2))
            for name in alg.ALL:
                b.ask(seed,name,np.arange(1))
    b.complete()
    check(sha(old.FILE.read_bytes())==lab.PARENT,'prior bank changed')
    cert = previous.certify_lean_source((HERE/'Replant.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('manifest, dispatch guards, parent and Lean verified',flush=True)
    return lab.Budget(plan),dict(seal=paths(),trial=TRIAL,manifest=lab.MANIFEST,
                                 proof=[cert.certificate_sha256,cert.compiler_output])


def measure(cases,choice):
    info = choice['learned']
    totals = {k:sum(c['repairs'][k] for c in cases) for k in alg.ALL}
    competitors = [k for k in alg.ALL if k!='learned' and (k!='rollback' or info['enabled'])]
    best = max(competitors,key=totals.get)
    controls = ('primitive','deleted','omit','rotate')
    signal = max(0,totals['learned']-max(totals[k] for k in controls))
    remaining = sum(len(c['unresolved']) for c in cases)
    first = sum(len(c['first_misses']) for c in cases)
    reached = np.asarray([k for c in cases for k in c['first_register']])
    new = int((reached>=alg.BASE).sum())
    hits = sum(c['novel_hits'] for c in cases)
    calls = 4096+first+remaining
    return dict(totals=totals,best=best,signal=signal,valid=new>=8 and hits>=2,
                first_misses=first,remaining=remaining,primitive=int(((reached>=0)&(reached<8)).sum()),
                new=new,new_hits=hits,outside_fixed=sum(c['outside_fixed'] for c in cases),
                outside_models=sum(c['outside_models'] for c in cases),
                by_op=[int((reached==i+8).sum()) for i in range(len(info['opcodes']))],
                calls=calls,query_bytes=256*calls,answer_bytes=16*cases[0]['width']*calls)


def registry(panels,cost,choice):
    rows = {}
    for name,m in panels.items():
        def arm(k):
            fitted = k in alg.LEARN
            return dict(value=m['totals'][k],costs={'simulated practice tapes':4096 if fitted else 0,
                 'target tapes':4096,'siblings per task':0 if k in ('branch','repeat','cold') else 12,
                 'live forward rows':m['calls'],'policy bytes':256 if fitted else 0,
                 'new operations':len(choice['learned']['opcodes']) if fitted and k not in
                    ('deleted','primitive') else 0,'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']})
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
    bank.FILE,bank.NONCE = previous.FILE,previous.NONCE = FILE,lab.NONCE
    store = bank.Archive(mode)
    depot = policy.prev.Depot(store)
    sets = {'learn':[],'select':[]}
    cases,times = [],{}
    for row in lab.MANIFEST[:8]:
        start = time.monotonic()
        judge,idx,raw,_ = lab.prefix(row,store,prior,budget)
        sets[row[1]].append((raw,lab.tape.tape(judge.w[idx])))
        cases.append(judge.record)
        times[str(row[0])] = round(time.monotonic()-start,5)
        print(row[0],len(idx),'unresolved simulated',flush=True)
    train,valid = [tuple(np.concatenate(v) for v in zip(*samples,strict=True)) for samples in sets.values()]
    start = time.monotonic()
    ops,history = alg.induce(*train)
    times['grow'] = round(time.monotonic()-start,5)
    print(history,flush=True)
    readers,choice = {},dict(history=history)
    for name in ('learned','primitive'):
        start = time.monotonic()
        readers[name] = policy.Policy()
        primitive = name=='primitive'
        choice[name] = readers[name].fit([] if primitive else ops,train,valid,store,depot,primitive)
        times[name] = round(time.monotonic()-start,5)
        print(name,choice[name]['selection'],flush=True)
    seal = record(mode,'choice',choice)
    for row in lab.MANIFEST[8:]:
        start = time.monotonic()
        judge,idx,raw,repeat = lab.prefix(row,store,prior,budget)
        record_row = lab.score(judge,idx,raw,repeat,readers)
        cases.append(record_row)
        times[str(row[0])] = round(time.monotonic()-start,5)
        print(row[0],len(idx),record_row['newly_covered'],record_row['novel_hits'],
              record_row['repairs'],flush=True)
    budget.complete()
    panels = {}
    for name,target in zip(budget.plan['holdouts'],(cases[8:12],cases[12:]),strict=True):
        panels[name] = measure(target,choice)
        print(name,panels[name],flush=True)
    check(ledger['seal']==paths() and seal==sha(path('choice').read_bytes()),'source drift')
    record(mode,'records',dict(archive=sha(FILE.read_bytes()),dispatch=budget.receipts,
           panels=panels,rows=cases,choice=seal,restores={k:v.restores for k,v in readers.items()}))
    cost = dict(**usage(),times=times,archive_bytes=FILE.stat().st_size,
                receipt_bytes=path('records').stat().st_size)
    if mode=='score':
        record(mode,'cost',cost)
    record(mode,'gate',registry(panels,json.loads(path('cost').read_text()),choice))
    print(mode,cost,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except (Exception,KeyboardInterrupt) as exc:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            record('score','interrupt',dict(error=str(exc),cost=usage()))
        raise
