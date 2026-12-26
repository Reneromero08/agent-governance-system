"""One registered attempt. Keep the selection and each native sender partition on disk.

FRAME: readout
OFF-FRAME: isolate a numerical change on local CatOS model handoff
CARRIER: catalytic_tape
REPRO: bash faultline.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn failed invariants into reusable experiment programs
BRANCH_STATUS: OPEN
OFF_MOONSHOT: CPU software fidelity under a terminal-only test interface, no installed changes
"""
import time
START = time.monotonic()
import json
import resource
import sys
from pathlib import Path

import numpy as np
import torch
import faultline_lab as lab
from faultline_lab import alg,HERE,LAB,bank,previous,check,sha
from _lib.experiments.outputs import record

PLAN = LAB/'_research/gates/compass-counterfactual/101.plan.json'
TRIAL = 'faultline-once-101'


def seals():
    paths = [PLAN,lab.OLD,*(HERE/k for k in
            ('FAULTLINE_TEST.md','Faultline.lean','faultline.py','faultline_lab.py',
             'faultline_run.py','faultline.sh','recoup_bank.py','interchange_lab.py',
             'kinetic_bank.py','interchange.py','recoup.py','recoup_code.py')),
             *(LAB/k for k in ('_lib/evidence/compass.py','_lib/experiments/__init__.py',
                '_lib/experiments/outputs.py','_lib/experiments/compass.py','_refactor/local_paths.py',
                'CAT_CAS/_lib/holo_schema.py')),
             *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                  previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in paths}


def path(name):
    return HERE/f'faultline_{name}.json'


def usage():
    rs = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,5),cpu=round(sum(x.ru_utime+x.ru_stime for x in rs),5),
                peak=round(max(x.ru_maxrss for x in rs)/1024,4))


def preflight():
    plan = json.loads(PLAN.read_text())
    assert list(lab.PANELS)==plan['holdouts'] and plan['trial_limit']==1
    assert list(plan['caps'].values())==[96,alg.LIMIT,alg.CAP,512,1024,1800,4096]
    assert (alg.LIMIT,alg.CAP)==(3456,64)
    assert len(set(alg.ARMS))==len(alg.ARMS)==16
    assert [s for _,_,seeds in lab.PANELS.values() for s in seeds]==list(range(261101,269101,1000))
    assert sha(lab.OLD.read_bytes())==lab.PRIOR
    assert len(alg.RULES)==62 and len(set(alg.RULES))==62
    for i in range(27):
        obs = [[i%3],[i//3%3],[i//9]]
        assert not alg.loses(alg.DIRECT,obs) and not alg.loses(alg.OTHER,obs)
    for mode,d in [('euler',6),('analytic',5),('ordinary',4)]:
        torch.random.default_generator.manual_seed(23)
        a = bank.make_block(mode,d)
        from copy import deepcopy
        b = deepcopy(a).float().double()
        route = lab.Path(a,b)
        positions = [0,route.k,route.k-1,1,route.k//2,3,route.k-2,0,1]
        for j in positions:
            m = route.at(j)
            for p,(name,index,left,right) in enumerate(route.changes):
                assert m.state_dict()[name].flatten()[index].item()==(right if p<j else left)
        q = lab.Terminal(route,[1]*(2*d),np.ones((2,3)))
        for j in positions:
            q(0,j)
        for i,j in ((1,-1),(0,route.k+1),(-1,0),(alg.N+1,0)):
            try:
                q(i,j)
            except RuntimeError:
                continue
            raise RuntimeError('off-grid read')
    class Echo:
        def slot(self,name,body):
            return body
    assert lab.transfer(Echo(),'unit',dict(example=[1,-2,3]),6)[0]['example']==[1,-2,3]
    cert = previous.certify_lean_source((HERE/'Faultline.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    ledger = dict(seal=seals(),trial=TRIAL,manifest=lab.PANELS,arms=alg.ARMS,practice=lab.TRAIN,
                  versions=[str(torch.__version__),np.__version__],
                  proof=[cert.certificate_sha256,cert.compiler_output])
    print('Dispatch, checkpoint path, contrast, packet and proof checked',flush=True)
    return ledger


def registry(ledger,practice,panels,cost):
    rows = {}
    for key,p in panels.items():
        def arm(a):
            charged = practice['calls'] if a in alg.TRAINED else 0
            return dict(value=p['totals'][a],costs={
                'jobs':p['attempted'][a],'terminal evaluations':p['charges'][a],
                'evaluations per job':max(len(r['traces'][a]['asks']) for c in p['cases']
                                for r in c['rows'] if a in r['traces']),
                'practice calls':charged,'program bytes':1024 if charged else 0,
                'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']})
        rows[key] = dict(candidate=arm('learn'),baseline=arm(p['best']),valid=p['valid'],
                         signal=p['signal'],noise=0,uncertainty=0)
    return dict(plan_sha256=ledger['seal'][str(PLAN.relative_to(LAB))],trials=[TRIAL],rows=rows)


@torch.no_grad()
def run(mode):
    check(__debug__ and mode in ('score','replay','preflight'),'mode')
    ledger = preflight()
    if mode=='preflight':
        return
    writing = mode=='score'
    if writing:
        check(not lab.FILE.exists() and not any(path(k).exists() for k in
              ('ledger','training','records','cost','gate','interrupt')),'spent trial')
    def store(k,data):
        record(path(k),data,check=not writing)
    store('ledger',ledger)
    bank.FILE,bank.NONCE = lab.FILE,lab.NONCE
    archive = bank.Archive(mode)
    start = time.monotonic()
    practice = lab.practice(archive)
    store('training',practice)
    times = dict(training=round(time.monotonic()-start,5))
    print('Locked programs',practice['programs'],'practice calls',practice['calls'],flush=True)
    panels = {}
    for key in lab.PANELS:
        start = time.monotonic()
        p = panels[key] = lab.play(archive,key,practice)
        times[key] = round(time.monotonic()-start,5)
        print(key,p['totals'],'chains',len(p['chains']),'reverse',len(p['reverse']),flush=True)
        assert usage()['wall']<=1800 and usage()['peak']<=4096
    store('records',dict(archive=sha(lab.FILE.read_bytes()),panels=panels))
    check(ledger['seal']==seals(),'input drift')
    cost = dict(**usage(),times=times,archive_bytes=lab.FILE.stat().st_size,
                receipt_bytes=sum(path(k).stat().st_size for k in ('training','records')))
    if writing:
        store('cost',cost)
    store('gate',registry(ledger,practice,panels,json.loads(path('cost').read_text())))
    print(mode,cost,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except (Exception,KeyboardInterrupt) as exc:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            record(path('interrupt'),dict(error=repr(exc),cost=usage()),check=False)
        raise
