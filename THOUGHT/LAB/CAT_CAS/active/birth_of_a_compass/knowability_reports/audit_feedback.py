"""One sealed census for adaptive measurement discovery and whole-program transfer.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_feedback.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, generating a measurement from whole-decision failures
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
from hashlib import sha256
import json
from resource import getrusage,RUSAGE_SELF
from time import process_time
import sys
import numpy as np

from byte_examples import ROOT,grid,random_rows,images,tests
from byte_induction import fit,run,interpolate
from feedback_service import channel,cases,teacher
from feedback_observer import discover,verify_choice

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/036.plan.json'
PIN = '335f42719065a7d37e19044276dc6b55f983d6c4da8e5658fc36503a508ec88f'
ARMS = ('live','rename','passive','corner','scramble')
FIXED = ('cold','prior','analytic')
RIVALS = FIXED+ARMS[2:]


def seal(name,obj,record):
    path = ROOT/('feedback_'+name+'.json')
    raw = (json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode()
    if record:
        with path.open('xb') as stream:
            stream.write(raw)
    assert path.read_bytes()==raw
    print(name,sha256(raw).hexdigest(),flush=True)
    return json.loads(raw)


def preflight():
    assert __debug__
    for path,pin in [(PLAN,PIN),
       (ROOT/'FEEDBACK_TEST.md','54437f4e894ee1758960bb7188ce9c19a9b88c1b46027f276bd2e6bd90e91336'),
       (ROOT/'byte_induction.py','c2861cbb4c3216c0a62d321d5b8084cbe02dadbb2f9e8892ce094ff836459133'),
       (ROOT/'bytecode_library.json','ed963b9408b41c8bee4a49005a59cb61001077fb8c87772d7fccee04474bf8a5'),
       (ROOT/'byte_examples.py','ec5fc15ef4f628f26355a3a12b760310e1b6864e469c7e2f517237b57d18b5a8')]:
        assert sha256(path.read_bytes()).hexdigest()==pin
    return json.loads(PLAN.read_bytes())


def study(record):
    attempts = {}
    for a in ARMS:
        attempts[a] = discover(a,channel(a=='rename'),attempts.get('live') if a=='scramble' else None)
    assert attempts['live']==attempts['rename']
    attempts = seal('selection',attempts,record)
    audit = {a:verify_choice(attempts[a]['choice'],channel(a=='rename'),a=='rename') for a in ARMS}
    assert audit['live']==audit['rename']
    audit = seal('verification',audit,record)
    libs = {}
    for a in ARMS:
        t,c = attempts[a],audit[a]
        libs[a] = dict(macros=c['installed'],cost=t['setup']+c['cost'],
                       decisions=t['decisions']+c['decisions'],
                       scalar=t['setup']*324+c['cost']*160)
    old = json.loads((ROOT/'bytecode_library.json').read_bytes())['live']
    libs['prior'] = dict(macros=old['macros'],cost=old['cost'],decisions=0,scalar=old['cost']*132)
    libs['cold'] = dict(macros=[],cost=0,decisions=0,scalar=0)
    return libs,attempts,audit


def train(plan,libs):
    out = {k:[] for k in plan['holdouts']}
    for k,j,n,s in cases(plan['holdouts']):
        x = np.vstack((grid(n),random_rows(n,128,s)))
        y = teacher(k,j,x)
        ops = {}
        for a,m in libs.items():
            rev = -1 if a=='rename' else 1
            op = fit(x[::rev],y[::rev],m['macros'],m['cost'])
            assert op['blocked'] and op['cost']+(m['cost']+3)//4<=600000
            assert op['code'] is None or np.array_equal(run(op['code'],x.T),y)
            ops[a] = op
        assert ops['live']==ops['rename']
        out[k].append(dict(ops=ops,corner=y[:2**n].tolist(),width=n,rows=len(y),
                           input_sha=sha256(x.tobytes()+y.tobytes()).hexdigest()))
        print(k,j,'fit',flush=True)
    return out


def grade(row,batches,k,j):
    programs = {r['code'] for r in row['ops'].values() if r['code'] is not None}
    hits = {p:{} for p in programs}
    interp = {}
    costs = {}
    for name,data in batches:
        costs[name] = len(data)
        interp[name] = 0
        for p in programs:
            hits[p][name] = 0
        for start in range(0,len(data),32768):
            x = data[start:start+32768].astype(np.int16)
            y = teacher(k,j,x)
            interp[name] += int(np.count_nonzero(interpolate(x,np.array(row['corner']))!=255*y.astype(np.int64)))
            for p in programs:
                hits[p][name] += int(np.count_nonzero(run(p,x.T)!=y))
    errors = {a:hits.get(f['code']) for a,f in row['ops'].items()}
    errors['analytic'] = interp
    return dict(errors=errors,lengths=costs)


def evaluate(plan,libs,rows,attempts):
    files = images()
    for k,j,n,s in cases(plan['holdouts']):
        batches = [('corners',grid(n))]+list(tests(n,s,files))
        r = rows[k][j]
        r.update(grade(r,batches,k,j))
    scores,pairs = {},{}
    for k,group in rows.items():
        totals = {}
        for a in ('analytic',*libs):
            v = sum(r['errors'][a] is not None and not any(r['errors'][a].values()) for r in group)
            charge = libs.get(a,libs['cold'])
            ops = [r['ops'][a] for r in group] if a!='analytic' else []
            costs = dict(fit_subtractions=charge['cost']+sum(t['cost'] for t in ops),
                         source_decisions=charge['decisions'],
                         calibration_rows=sum(r['rows'] for r in group)+(660 if a=='prior' else 0),
                         program_nodes=max(((t['code'] or '').count('-') for t in ops),default=0),
                         source_scalar_ops=charge['scalar'])
            assert all(costs[q]<=vmax for q,vmax in plan['caps'].items())
            totals[a] = dict(value=v,costs=costs)
        assert totals['live']==totals['rename']
        best = max(RIVALS,key=lambda a:totals[a]['value'])
        v = totals['live']['value']
        signal = v-totals['cold']['value']
        scores[k] = dict(arms=totals,best=best,signed=signal,capability=v>=3,
                         active=v-totals['passive']['value'])
        pairs[k] = dict(candidate=totals['live'],baseline=totals[best],
                        signal=max(0,signal),noise=0,valid=True,uncertainty=0)
        print(k,{a:t['value'] for a,t in totals.items()})
    comparison = {}
    x = grid(2,range(256))
    for a,t in attempts.items():
        if t['choice']:
            y = run(t['choice'][0],x.T)
            delta = abs(x.sum(axis=1)-255)
            comparison[a] = dict(direct=int(np.sum(y==255-delta)),reverse=int(np.sum(y==delta)))
    return dict(tasks=rows,scores=scores,diagnostic=comparison),dict(
        plan_sha256=PIN,trials=['decision-feedback'],rows=pairs)


def main(record):
    plan = preflight()
    start = process_time()
    libs,attempts,audit = study(record)
    t = process_time()
    rows = seal('programs',train(plan,libs),record)
    split = process_time()
    ledger,pairs = evaluate(plan,libs,rows,attempts)
    seal('ledger',ledger,record)
    seal('pairs',pairs,record)
    print('discovery CPU',t-start,'fit',split-t,'grading',process_time()-split,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
