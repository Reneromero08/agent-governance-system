"""Single ledger for anonymous program induction, intervention and frozen evaluation.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_bytecode.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, transfer of a learned language across anonymous image operators
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software program induction only, no hardware claim
"""
from hashlib import sha256
import json
from resource import getrusage, RUSAGE_SELF
from time import process_time
import sys
import numpy as np

from byte_induction import invent,fit,run,interpolate
from byte_examples import ROOT,source,grid,random_rows,cases,teacher,images,tests

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/035.plan.json'
PIN = 'e2ee0ff18f536c552b575b61e9f29f3cbed78d10844a6388de3f5bcb3947d160'
DOC = '48459642546e62206141fed8ce7178035bf3e95025fc9e6339ae8f12baefd3f1'


def pack(x):
    return (json.dumps(x,sort_keys=True,separators=(',',':'))+'\n').encode()


def seal(file,x,record):
    data = pack(x)
    path = ROOT/('bytecode_'+file+'.json')
    if record:
        with path.open('xb') as stream:
            stream.write(data)
    assert data==path.read_bytes()
    print(file,sha256(data).hexdigest(),flush=True)
    return json.loads(data)


def study(x,ys):
    live = invent(x,ys)
    rename = invent(x[::-1],[y[::-1] for y in ys[::-1]])
    assert live==rename and live['blocked']>0
    short = invent(x,[],True)
    return dict(live=live,rename=rename,short=short,cold=dict(macros=[],cost=0),
                **{'omit'+str(i):dict(live,macros=live['macros'][:i]+live['macros'][i+1:])
                   for i in range(len(live['macros']))})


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


def evaluate(plan,libs,rows):
    x,ys = source(grid(2,range(256)))
    for p in libs['live']['macros']:
        assert any(np.array_equal(run(p,x.T),y) for y in ys)
    files = images()
    for k,j,n,s in cases(plan['holdouts']):
        r = rows[k][j]
        r.update(grade(r,tests(n,s,files),k,j))
    scores,pairs = {},{}
    for k,sample in rows.items():
        totals = {}
        for a in sample[0]['errors']:
            wins = sum(r['errors'][a] is not None and not any(r['errors'][a].values()) for r in sample)
            uses = a not in ('analytic','cold')
            init = libs[a]['cost'] if uses else 0
            fit_cost = init+sum(r['ops'][a]['cost'] for r in sample) if a!='analytic' else 0
            size = max((r['ops'][a]['code'] or '').count('-') for r in sample) if a!='analytic' else 0
            costs = dict(fit_subtractions=fit_cost,source_tasks=5*int(uses),
                         calibration_rows=sum(r['rows'] for r in sample)+660*int(uses),
                         program_nodes=size)
            assert all(v<=plan['caps'][q] for q,v in costs.items())
            totals[a] = dict(value=wins,costs=costs)
        top = max(('cold','short','analytic'),key=lambda a:totals[a]['value'])
        v = totals['live']['value']
        signal = v-totals['cold']['value']
        scores[k] = dict(arms=totals,best=top,signed=signal,
                         capability=v>=3,specific=any(t['value']<v for a,t in totals.items()
                                                    if a.startswith('omit')))
        pairs[k] = dict(candidate=totals['live'],baseline=totals[top],signal=max(0,signal),
                        noise=0,valid=True,uncertainty=0)
        assert totals['live']==totals['rename']
        print(k,{a:t['value'] for a,t in totals.items()})
    return dict(tasks=rows,scores=scores),dict(plan_sha256=PIN,trials=['byte-language'],rows=pairs)


def main(record):
    assert __debug__ and sha256(PLAN.read_bytes()).hexdigest()==PIN
    assert sha256((ROOT/'BYTECODE_TEST.md').read_bytes()).hexdigest()==DOC
    start = process_time()
    plan = json.loads(PLAN.read_bytes())
    libs = seal('library',study(*source()),record)
    rows = seal('programs',train(plan,libs),record)
    split = process_time()
    ledger,pairs = evaluate(plan,libs,rows)
    seal('ledger',ledger,record)
    seal('pairs',pairs,record)
    print('fit CPU',split-start,'grading CPU',process_time()-split,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
