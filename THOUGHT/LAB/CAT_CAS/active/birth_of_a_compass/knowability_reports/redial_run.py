"""Single dispatch for the registered finite-author study.

FRAME: readout
OFF-FRAME: identify the original tape batch within a declared finite model set
CARRIER: catalytic_tape
REPRO: bash redial.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 generate a separating experiment from compatible histories
BRANCH_STATUS: OPEN
OFF_MOONSHOT: finite observer contract, no deployment or general identifiability claim
"""
import time
START = time.monotonic()
import resource
import sys
from pathlib import Path
import json
from copy import deepcopy
import torch

import redial_lab as lab
from redial_lab import HERE,LAB,FILE,check,sha,encode,previous,bank,policy

PLAN = LAB/'_research/gates/compass-counterfactual/092.plan.json'
TRIAL = 'redial-once-092'


def paths():
    files = [PLAN,lab.capture.OLD,
             *(HERE/name for name in ('REDIAL_TEST.md','Redial.lean','redial_run.py','redial.py',
                 'redial_lab.py','redial.sh','afterimage_lab.py','afterimage.py',
                 'recoup.py','recoup_code.py','recoup_lab.py','recoup_bank.py',
                 'interchange.py','interchange_lab.py','kinetic_bank.py')),
             *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                     previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in files}


def path(k):
    return HERE/('redial_'+k+'.json')


def record(mode,k,item):
    raw = encode(item)+b'\n'
    if mode=='score':
        with path(k).open('xb') as f:
            f.write(raw)
    check(raw==path(k).read_bytes(),'seal mismatch '+k)
    return sha(raw)


def preflight():
    plan = json.loads(PLAN.read_text())
    panel = plan['holdouts'][0]
    def reject(fn,*args):
        try:
            fn(*args)
        except RuntimeError:
            return
        raise AssertionError('budget allowed invalid call')
    bad = deepcopy(lab.MANIFEST)
    bad[panel][2][1] = bad[panel][2][0]+1
    probe = lab.Budget(plan)
    reject(probe.validate,bad)
    reject(probe.draw,panel,151093)
    probe.draw(panel,151092)
    reject(probe.draw,panel,151092)
    reject(probe.model,panel,151092,8)
    probe.model(panel,151092,7)
    reject(probe.simulate,panel,151092,'learned',8,64)
    reject(probe.simulate,panel,151092,'learned',0,65)
    probe.simulate(panel,151092,'learned',7,64)
    probe.ask(panel,151092,'learned',0)
    reject(probe.ask,panel,151092,'learned',0)
    cert = previous.certify_lean_source((HERE/'Redial.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('manifest checked, seven malformed dispatches rejected, Lean verified',flush=True)
    return lab.Budget(plan),dict(seal=paths(),trial=TRIAL,manifest=lab.MANIFEST,
                                 proof=[cert.certificate_sha256,cert.compiler_output])


def usage():
    jobs = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,5),cpu=round(sum(x.ru_utime+x.ru_stime for x in jobs),5),
                peak=round(max(x.ru_maxrss for x in jobs)/1024,4))


def registry(panels,cost):
    rows = {}
    for name,m in panels.items():
        def arm(k):
            return dict(value=m['counts'][k],costs={'source captures':6,'candidate authors':48,
                'simulated probe rows':3072,'sender questions per case':1,
                'frame bytes per question':256,'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']})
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
    prior = lab.capture.memory()
    bank.FILE,bank.NONCE = FILE,lab.NONCE
    store = bank.Archive(mode)
    panels,times = {},{}
    for name,(_,_,seeds) in lab.MANIFEST.items():
        begin = time.monotonic()
        cases = []
        for seed in seeds:
            row = lab.case(name,seed,store,prior,budget)
            cases.append(row)
            print(seed,row['distinct'],row['plans']['learned']['curve'],row['checks']['learned']['outside'],flush=True)
        panels[name] = lab.measure(cases)
        times[name] = round(time.monotonic()-begin,4)
        print(name,panels[name]['counts'],flush=True)
    dispatch = budget.finish()
    check(ledger['seal']==paths(),'source drift')
    record(mode,'records',dict(archive=sha(FILE.read_bytes()),dispatch=dispatch,panels=panels))
    cost = dict(**usage(),panels=times,archive_bytes=FILE.stat().st_size,
                receipt_bytes=path('records').stat().st_size)
    if mode=='score':
        record(mode,'cost',cost)
    record(mode,'gate',registry(panels,json.loads(path('cost').read_text())))
    print(mode,cost,dispatch,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except (Exception,KeyboardInterrupt) as exc:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            record('score','interrupt',dict(error=str(exc),cost=usage()))
        raise
