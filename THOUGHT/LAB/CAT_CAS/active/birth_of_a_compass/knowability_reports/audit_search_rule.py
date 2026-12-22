"""Seal search-rule invention, intervention and one cross-family census.

FRAME: readout
OFF-FRAME: offline program induction from byte traces
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_search_rule.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, inducing a beam priority from failed self-reconstruction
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
from feedback_service import cases,teacher as previous,closeness
from search_practice import evolve,confirm
from search_policy import solve,intermediates

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/037.plan.json'
PIN = '66c113a4fbac387a17e04a22db7f963d18974ad30ef53138720a28accbfa558b'
RIVALS = ('old','wide','small','corr','random','analytic','sham')
RETAIN = ['gain_97313','gap_97314']

def seal(name,obj,record):
    path = ROOT/('search_'+name+'.json')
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
       (ROOT/'SEARCH_RULE_TEST.md','4719b4268b4246a37fef7d4dc82aad59c58e4f27779f1d52ab1083ae87176fe2'),
       (ROOT/'feedback_service.py','1cbb82ac81cb0b72ab89a4ed4066d55cd196dc18ce4ad44989e8ff755526579d'),
       (ROOT/'feedback_verification.json','7403f0cae34c045571f1ddc1d09e57d1dce859d580ae74db62bdffa7d3c45042'),
       (ROOT/'byte_induction.py','c2861cbb4c3216c0a62d321d5b8084cbe02dadbb2f9e8892ce094ff836459133'),
       (ROOT/'byte_examples.py','ec5fc15ef4f628f26355a3a12b760310e1b6864e469c7e2f517237b57d18b5a8')]:
        assert sha256(path.read_bytes()).hexdigest()==pin
    return json.loads(PLAN.read_bytes())


def teacher(k,j,x):
    if not k.startswith('accumulation'):
        return previous(k,j,x)
    seed = 100*int(k.split('_')[1])+j
    a,b,c,*rest = x[:,np.random.default_rng(seed+10000000).permutation(x.shape[1])].T
    v = closeness(c,rest[0]) if j%2 else closeness(b,c)
    return np.minimum(255,closeness(a,b)+v)


def train(keys,rules,setup):
    library = json.loads((ROOT/'feedback_verification.json').read_bytes())['live']['installed']
    out = {k:[] for k in keys}
    for k,j,n,s in cases(keys):
        x = np.vstack((grid(n),random_rows(n,128,s)))
        y = teacher(k,j,x)
        ops = {}
        reduced = min(600000,(400000000-setup)//(4*len(y)))
        watch = {}
        for a,rule in rules.items():
            rev = -1 if a=='reverse' else 1
            limit = reduced if a in ('live','sham','reverse','cut') else 600000
            op = solve(x[::rev],y[::rev],library,rule,128 if a=='wide' else 64,
                       limit,s,watch if a in ('old','cut') else None)
            if a=='live':
                watch = intermediates(op['expression'],x,library)
            if a=='old':
                original = fit(x,y,library,0)
                assert original=={t:op[t] for t in original}
            assert op['cost']<=limit
            assert op['code'] is None or np.array_equal(run(op['code'],x.T),y)
            ops[a] = op
        assert ops['live']==ops['reverse']
        out[k].append(dict(ops=ops,corner=y[:2**n].tolist(),width=n,rows=len(y),reduced=reduced,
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


def success(row,a):
    err = row['errors'][a]
    return err is not None and not any(err.values())


def evaluate(plan,rules,rows,setup):
    files = images()
    for k,j,n,s in cases(rows):
        batches = [('corners',grid(n))]+list(tests(n,s,files))
        r = rows[k][j]
        r.update(grade(r,batches,k,j))
    scores,pairs = {},{}
    witness = False
    for k,group in rows.items():
        totals = {}
        for a in ('analytic',*rules):
            paid = a in ('live','reverse','sham')
            ops = [r['ops'][a] for r in group] if a!='analytic' else []
            scalar = sum(r['ops'][a]['cost']*r['rows'] for r in group if a!='analytic')
            costs = dict(fit_scalar_subtractions=scalar+(setup['scalar'] if paid else 0),
                         practice_calls=setup['calls'] if paid else 0,
                         rank_nodes=len(rules[a]) if paid else int(a!='analytic'),
                         calibration_rows=sum(r['rows'] for r in group)+(1280 if paid else 0),
                         program_nodes=max(((t['code'] or '').count('-') for t in ops),default=0))
            assert all(costs[q]<=vmax for q,vmax in plan['caps'].items())
            totals[a] = dict(value=sum(success(r,a) for r in group),costs=costs)
        assert totals['live']==totals['reverse']
        best = max(RIVALS,key=lambda a:totals[a]['value'])
        v = totals['live']['value']
        signal = v-totals['old']['value']
        matched = v-totals['cut']['value']
        rescues = [i for i,r in enumerate(group) if success(r,'live') and not success(r,'old')
                   and r['ops']['old']['drops']]
        scores[k] = dict(arms=totals,best=best,signed=signal,matched=matched,witnesses=rescues)
        if k in plan['holdouts']:
            witness |= bool(rescues)
            pairs[k] = dict(candidate=totals['live'],baseline=totals[best],
                            signal=max(0,signal),noise=0,valid=True,uncertainty=0)
        print(k,{a:t['value'] for a,t in totals.items()},flush=True)
    checks = dict(practice=setup['passed'],witness=witness,
                  retention=all(scores[k]['arms']['live']['value']==4 for k in RETAIN),
                  matched=all(scores[k]['matched']>=2 for k in pairs),
                  capability=all(p['candidate']['value']>=3 for p in pairs.values()),
                  advantage=all(p['candidate']['value']>p['baseline']['value']
                                and p['signal']>=2 for p in pairs.values()))
    for p in pairs.values():
        p['valid'] = all(v for k,v in checks.items() if k!='advantage')
    print(checks)
    return dict(tasks=rows,scores=scores,checks=checks),dict(
        plan_sha256=PIN,trials=['self-reconstruction'],rows=pairs)


def main(record):
    plan = preflight()
    start = process_time()
    choice = seal('choice',evolve(),record)
    setup = seal('setup',confirm(choice),record)
    rules = dict(live=choice['live'],reverse=choice['live'],old='e',cut='e',wide='e',
                 small='small',corr='corr',random='random',sham=choice['sham'])
    t = process_time()
    rows = seal('programs',train(plan['holdouts']+RETAIN,rules,setup['scalar']),record)
    split = process_time()
    ledger,pairs = evaluate(plan,rules,rows,setup)
    seal('ledger',ledger,record)
    seal('pairs',pairs,record)
    print('discovery CPU',t-start,'fit',split-t,'grading',process_time()-split,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
