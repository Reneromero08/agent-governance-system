"""Seal one repair trial and replay only the recorded native releases.

FRAME: readout
OFF-FRAME: exact repair of an observed batch after local CatOS precision export
CARRIER: catalytic_tape
REPRO: bash recast.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 turn a false equivalence between failed repairs into a reusable experiment
BRANCH_STATUS: OPEN
OFF_MOONSHOT: numerical software regression, known inputs, no installed edits
"""
import time
START = time.monotonic()
import json
import resource
import sys
from pathlib import Path

import numpy as np
import torch
import recast_lab as lab
from recast_lab import alg,HERE,LAB,bank,previous,check,sha
from _lib.experiments.outputs import record

PLAN = LAB/'_research/gates/compass-counterfactual/102.plan.json'
TRIAL = 'recast-once-102'


def seals():
    paths = [PLAN,lab.old.FILE,*(HERE/k for k in
            ('RECAST_TEST.md','Recast.lean','recast.py','recast_lab.py','recast_run.py','recast.sh','faultline.py','faultline_lab.py',
             'recoup_bank.py','interchange_lab.py',
             'kinetic_bank.py','interchange.py','recoup.py','recoup_code.py')),
             *(LAB/k for k in ('_lib/evidence/compass.py','_lib/experiments/__init__.py',
                '_lib/experiments/outputs.py','_lib/experiments/compass.py','_refactor/local_paths.py',
                'CAT_CAS/_lib/holo_schema.py')),
             *(Path(m.__file__) for m in (previous.core,previous.quant,previous.bridge,previous.storage,
                  previous.channel,sys.modules[previous.certify_lean_source.__module__]))]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in paths}


def path(name):
    return HERE/f'recast_{name}.json'


def usage():
    rs = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,5),cpu=round(sum(x.ru_utime+x.ru_stime for x in rs),5),
                peak=round(max(x.ru_maxrss for x in rs)/1024,4))


def preflight():
    plan = json.loads(PLAN.read_text())
    assert list(lab.PANELS)==plan['holdouts'] and plan['trial_limit']==1
    assert list(plan['caps'].values())==[6,33000,alg.LIMIT,10000,1800,4096]
    assert len(set(alg.ARMS))==len(alg.ARMS)==13 and alg.LIMIT==128
    assert [s for _,_,seeds in lab.PANELS.values() for s in seeds]==list(range(271102,283102,1000))
    prog = lab.program()
    assert prog==[27,[0,0,23]]
    for arm in alg.ARMS:
        for bits in (0,1,3,17,255):
            answer = alg.Search(arm,1,8,[6,1],lambda x:int(x&bits!=bits),prog[0]).run()
            assert int(answer['solution'],16)&bits==bits and len(answer['paid'])<=128
    from copy import deepcopy
    for mode,d,_ in lab.PANELS.values():
        torch.random.default_generator.manual_seed(17)
        a = bank.make_block(mode,d)
        b = deepcopy(a).float().double()
        route = lab.old.Path(a,b)
        assert 2+10*route.k<=10000
        w = torch.zeros(1,2*d,dtype=torch.float64)
        h = torch.ones(1,3,dtype=torch.float64)
        batch = lab.Batch(w,h,w,w)
        oracle = lab.Overlay(route,batch)
        for i in [0,route.k//2,route.k]:
            patch = ((1<<route.k)-1)^((1<<i)-1)
            assert oracle.query(patch)==0
            assert bank.fingerprints(oracle.m)==bank.fingerprints(lab.apply(b,oracle.send(patch)))
            assert bank.fingerprints(route.at(i))==bank.fingerprints(oracle.m)
    cert = previous.certify_lean_source((HERE/'Recast.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    print('Parent frames, route, controls, masks, proof and caps verified',flush=True)
    return dict(seal=seals(),trial=TRIAL,manifest=lab.PANELS,arms=alg.ARMS,program=prog,
                versions=[str(torch.__version__),np.__version__],proof=[cert.certificate_sha256,cert.compiler_output])


def registry(ledger,panels,cost):
    rows = {}
    for key,data in panels.items():
        p = data['summary']
        def arm(name):
            t = p['methods'][name]
            return dict(value=t['entries'],costs={'senders':len(data['cases']),
                'terminal calls':t['calls'],'search batches per sender':t['batches'],
                'patch bytes per sender':t['bytes_max'],'wall seconds':cost['wall'],'peak RSS MiB':cost['peak']})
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
              ('ledger','records','cost','gate','interrupt')),'spent trial')
    def store(k,data):
        record(path(k),data,check=not writing)
    store('ledger',ledger)
    bank.FILE,bank.NONCE = lab.FILE,lab.NONCE
    archive = bank.Archive(mode)
    prog,receipt = lab.old.transfer(archive,'operator',ledger['program'],1020000)
    assert prog==ledger['program']
    panels,times = {},{}
    for key,(family,d,seeds) in lab.PANELS.items():
        start = time.monotonic()
        cases = []
        for s in seeds:
            cases.append(lab.run_case(archive,s,family,d,prog))
            assert usage()['wall']<=1800 and usage()['peak']<=4096
        times[key] = round(time.monotonic()-start,5)
        p = lab.summary(cases)
        panels[key] = dict(cases=cases,summary=p)
        print(key,{a:v['entries'] for a,v in p['methods'].items()},'chains',p['chains'],flush=True)
        assert all(t['calls']<=33000 and t['batches']<=128 and t['bytes_max']<=10000
                   for t in p['methods'].values())
    store('records',dict(archive=sha(lab.FILE.read_bytes()),operator=receipt,panels=panels))
    check(ledger['seal']==seals(),'input drift')
    cost = dict(**usage(),times=times,archive_bytes=lab.FILE.stat().st_size,
                receipt_bytes=path('records').stat().st_size)
    if writing:
        store('cost',cost)
    store('gate',registry(ledger,panels,json.loads(path('cost').read_text())))
    print(mode,cost,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except (Exception,KeyboardInterrupt) as exc:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            record(path('interrupt'),dict(error=repr(exc),cost=usage()),check=False)
        raise
