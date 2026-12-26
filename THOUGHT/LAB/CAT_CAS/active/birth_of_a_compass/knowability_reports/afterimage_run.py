"""One registered run. Replays reconstruct every source and score using the existing archive.

FRAME: readout
OFF-FRAME: identify conflicting native tape returns at a fixed promoted model
CARRIER: catalytic_tape
REPRO: bash afterimage.sh replay
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34 use a successful return to generate an experiment on missing information
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software model handoff, supplied experiment interface and local derivatives
"""
import time
START = time.monotonic()
from collections import defaultdict
import json
import sys
import resource
from pathlib import Path
import base64
import zlib
import numpy as np
import torch

import afterimage as alg
import afterimage_lab as lab
from afterimage_lab import HERE,LAB,FILE,check,sha,bank,previous
from recoup_bank import encode

TRIAL = 'afterimage-091-once'
PLAN = LAB/'_research/gates/compass-counterfactual/091.plan.json'
LEVELS = dict(learned=2,without_tree=1,cold=0)
PANELS = {'euler-silent-123091':(123091,'euler',5),'analytic-silent-135091':(135091,'analytic',6)}
SPLITS = ('reset','rotate')
FRAME = 147091
TIMES = defaultdict(float)


def seal():
    modules = (previous.core,previous.bridge,previous.storage,previous.quant,previous.channel,
               previous.certify_lean_source)
    files = [PLAN,lab.OLD,HERE/'Afterimage.lean',HERE/'AFTERIMAGE_TEST.md',
             *(HERE/name for name in ('afterimage.py','afterimage_run.py','afterimage_lab.py',
                 'afterimage.sh','recoup.py','recoup_code.py','recoup_lab.py','recoup_bank.py',
                 'interchange.py','interchange_lab.py','kinetic_bank.py')),
             *(Path(sys.modules[obj.__module__].__file__ if callable(obj) else obj.__file__)
               for obj in modules)]
    return {str(p.resolve().relative_to(LAB)):sha(p.read_bytes()) for p in files}


def path(name):
    return HERE/('afterimage_'+name+'.json')


def freeze(mode,name,doc):
    data = encode(doc)+b'\n'
    if mode=='score':
        with path(name).open('xb') as f:
            f.write(data)
    check(path(name).read_bytes()==data,'replay mismatch '+name)
    return sha(data)


def packet(d):
    # Preserve each applied direction exactly, including continuous controls.
    data = d.astype('i1' if np.all(d==np.rint(d)) else '<f8')
    return dict(kind=data.dtype.str,bytes=base64.b64encode(zlib.compress(data.tobytes())).decode('ascii'))


def deploy(store,name,level,code):
    fields = [91,level,len(code)]+[int(k) for expr in code for k in expr]
    _,hexwire = previous.transport(fields,FRAME)
    raw = store.slot('afterimage-'+name,bytes.fromhex(hexwire))
    a,b = previous.channel.make_j_frame(FRAME),previous.channel.make_j_frame(FRAME+1)
    received = np.frombuffer(raw,'<f8')@(a.T@b)@b.T
    nums = np.rint(received).astype(int).tolist()
    check(len(raw)==256 and nums==fields+[0]*(32-len(fields)),'bad policy')
    return dict(level=nums[1],code=np.array(nums[3:3+3*nums[2]]).reshape(-1,3).tolist(),
                frame_hash=sha(raw))


def prepare(seed,mode,d,store,prior):
    start = time.monotonic()
    world,eligible,meta = lab.origin(seed,mode,d,store)
    TIMES['capture_and_controls'] += time.monotonic()-start
    start = time.monotonic()
    obs = lab.derivatives(world['c'],world['u'],world['x'],world['base'],prior)
    TIMES['derivatives'] += time.monotonic()-start
    meta.update(jacobian_bytes=obs[1].nbytes,jacobian=sha(obs[1].tobytes()),
                silent_pool=np.flatnonzero(eligible).tolist())
    return world,obs,eligible,meta


def learn(dev,level):
    experiments = [alg.Experiment(*obs,level) for _,obs,_,_ in dev]
    keys = experiments[0].keys
    programs = list(alg.language(len(keys)))
    code,trace = [],[]
    for _ in range(3):
        scores = sum(e.imagine(programs) for e in experiments)
        pick = alg.winner(scores)
        expr = programs[pick]
        code.append(expr)
        stage = dict(expr=alg.name(expr,keys),attempts=len(scores),
                     objective=scores[pick].tolist(),ranking=sha(scores.tobytes()),results=[])
        for (world,_,_,meta),e in zip(dev,experiments,strict=True):
            action,weights = e.propose(expr)
            hits,y,params = lab.test(world,action)
            stage['results'].append(dict(seed=meta['seed'],rows=np.flatnonzero(hits).tolist(),
                extra=int((hits&~e.covered).sum()),model=sha(params.tobytes()),
                origin=lab.lab.fingerprint(y),direction=packet(action)))
            e.observe(action,weights,hits)
        trace.append(stage)
    return code,trace


def fit(store,prior):
    cert = previous.certify_lean_source((HERE/'Afterimage.lean').read_text())
    check(cert.passed and cert.status=='lean_kernel_verified',cert.compiler_output)
    dev = [prepare(s,'ordinary',4,store,prior) for s in range(119091,123091)]
    hist = dict(captures=[m for _,_,_,m in dev],programs={},
                proof=[cert.certificate_sha256,cert.compiler_output])
    for key,level in LEVELS.items():
        start = time.monotonic()
        code,trace = learn(dev,level)
        p = deploy(store,key,level,code)
        check(p['level']==level and p['code']==[list(a) for a in code],'changed instructions')
        p['trace'] = trace
        hist['programs'][key] = p
        print(key,[t['expr'] for t in trace],flush=True)
        TIMES['fit_'+key] += time.monotonic()-start
    return hist


def run_arm(key,world,obs,policies,seed):
    fixed = key in alg.FIXED
    pol = policies.get(key,policies['learned'])
    e = alg.Experiment(*obs,0 if fixed else pol['level'],key)
    calls = []
    rng = np.random.default_rng(seed+(1000000 if key=='uniform' else 2000000))
    for i in range(4 if fixed else 3):
        if fixed:
            direction = e.fixed(key,i,rng)
            field = np.zeros_like(e.z)
        else:
            direction,field = e.propose(pol['code'][i])
        changed,y,params = lab.test(world,direction)
        calls.append(dict(direction=packet(direction),model=sha(params.tobytes()),
                          origin=lab.lab.fingerprint(y),rows=np.flatnonzero(changed).tolist()))
        e.observe(direction,field,changed)
    return calls


def evaluate(spec,store,prior,policies):
    first,mode,d = spec
    arms = [*LEVELS,*SPLITS,*alg.FIXED]
    totals = {k:np.zeros(4 if k in alg.FIXED else 3,dtype=int) for k in arms}
    all_rows = dict.fromkeys(arms,0)
    cases = []
    for seed in range(first,first+12):
        world,obs,eligible,meta = prepare(seed,mode,d,store,prior)
        meta['arms'] = {}
        for key in arms:
            start = time.monotonic()
            calls = run_arm(key,world,obs,policies,seed)
            TIMES[mode+'_'+key] += time.monotonic()-start
            meta['arms'][key] = calls
            seen = set()
            for i,c in enumerate(calls):
                seen.update(c['rows'])
                totals[key][i] += len(seen.intersection(meta['silent_pool']))
            all_rows[key] += len(seen)
        cases.append(meta)
    curves = {k:v.tolist() for k,v in totals.items()}
    counts = {k:v[-1] for k,v in curves.items()}
    best = max(arms[1:],key=counts.get)
    signal = max(0,counts['learned']-max(counts[k] for k in ('cold',*SPLITS)))
    return dict(cases=cases,curves=curves,counts=counts,all_rows=all_rows,best=best,signal=signal,
                eligible=sum(len(m['silent_pool']) for m in cases),noise=0)


def registry(result,usage):
    rows = {}
    for panel,m in result['panels'].items():
        def arm(key):
            fixed = key in alg.FIXED
            costs = {'development tapes':0 if fixed else 256,'target tapes':768,
                     'frame bytes':0 if fixed else 256,'native proposals':48,
                     'wall seconds':usage['wall'],'peak RSS MiB':usage['peak']}
            return dict(value=m['counts'][key],costs=costs)
        rows[panel] = dict(baseline=arm(m['best']),candidate=arm('learned'),noise=m['noise'],
                           signal=m['signal'],uncertainty=0,valid=m['counts']['learned']>=24)
    return dict(plan_sha256=sha(PLAN.read_bytes()),trials=[TRIAL],rows=rows)


def usage():
    procs = [resource.getrusage(x) for x in (resource.RUSAGE_SELF,resource.RUSAGE_CHILDREN)]
    return dict(wall=round(time.monotonic()-START,5),
                cpu=round(sum(p.ru_utime+p.ru_stime for p in procs),5),
                peak=round(max(p.ru_maxrss for p in procs)/1024,4),
                by_stage={k:round(v,6) for k,v in TIMES.items()})


def run(mode):
    check(mode in ('score','replay'),'bad mode')
    if mode=='score':
        check(not FILE.exists() and not any(path(k).exists() for k in
              ('ledger','choice','records','gate','cost','interrupt')),'already attempted')
    hashes = seal()
    freeze(mode,'ledger',dict(trial=TRIAL,seal=hashes))
    store = lab.archive(mode)
    prior = lab.memory()
    hist = fit(store,prior)
    choice = freeze(mode,'choice',hist)
    print('sealed before holdouts',choice,flush=True)
    panels = {}
    for name,spec in PANELS.items():
        p = evaluate(spec,store,prior,hist['programs'])
        panels[name] = p
        print(name,p['eligible'],p['curves'],p['best'],p['signal'],flush=True)
    check(seal()==hashes,'changed sources')
    result = dict(choice=choice,archive=sha(FILE.read_bytes()),panels=panels)
    freeze(mode,'records',result)
    cost = usage()
    cost.update(archive_bytes=FILE.stat().st_size,receipt_bytes=path('records').stat().st_size)
    if mode=='score':
        freeze(mode,'cost',cost)
    freeze(mode,'gate',registry(result,json.loads(path('cost').read_text())))
    print(mode,cost,flush=True)


if __name__=='__main__':
    try:
        run(sys.argv[1])
    except Exception as err:
        if sys.argv[1]=='score' and path('ledger').exists() and not path('interrupt').exists() and not path('gate').exists():
            freeze('score','interrupt',dict(error=str(err),cost=usage()))
        raise
