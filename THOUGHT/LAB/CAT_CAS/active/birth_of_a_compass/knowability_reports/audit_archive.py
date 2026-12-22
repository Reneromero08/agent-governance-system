"""One sealed census of shared versus isolated priority searches.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_archive.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve complementary heuristics and recombine surviving computations
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from hashlib import sha256
import json
from resource import getrusage,RUSAGE_SELF
import sys
from time import process_time,monotonic
import numpy as np

from byte_examples import ROOT,grid,random_rows
from byte_induction import BASE,run
from archive_beam import coverage,menus,solve
from archive_tasks import panels,target,cross_trace,grade
from audit_vantage import envelope,transition,open_record,digest
from audit_graft import seal

KIND = 'compass.archive.v1'
PIN = '851114fd6bc78e462898e8e12a8b74a5e47f07e393f43f44ee73403e3e2f3af4'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/038.plan.json'
SOLO = [f's{i}' for i in range(41)]+['corr']
RIVALS = ('oracle','hand','remove','top','sham','cut','analytic')


def preflight():
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    for name,pin in {
        'ARCHIVE_TEST.md':'9c209569ed298da87efd92987abd94ed76ec65caf57ed5c73c36510fe22f4497',
        'search_choice.json':'af52aa1676f4fe5502334205f472f1b6f7093e3327f545a9bcb8ff943901ab41',
        'search_policy.py':'982b5c6231a349d881b2b73bddadd79e09dfb8dfeaa91efe969dbf5dac73f6a0',
        'feedback_verification.json':'7403f0cae34c045571f1ddc1d09e57d1dce859d580ae74db62bdffa7d3c45042',
        'byte_examples.py':'ec5fc15ef4f628f26355a3a12b760310e1b6864e469c7e2f517237b57d18b5a8',
        'byte_induction.py':'c2861cbb4c3216c0a62d321d5b8084cbe02dadbb2f9e8892ce094ff836459133'
    }.items():
        assert sha256((ROOT/name).read_bytes()).hexdigest()==pin
    return json.loads(PLAN.read_bytes())


def save(name,data,record):
    raw = (json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode()
    seal('archive_'+name+'.json',raw,record)
    return json.loads(raw)


def restore(record):
    slate = json.loads((ROOT/'search_choice.json').read_bytes())['slate']
    obj = coverage(slate)
    data = envelope(KIND,obj,[transition({},obj,'project',0)],'nominate partial computations')
    seal('archive.holo',data,record)
    installed = open_record((ROOT/'archive.holo').read_bytes(),digest(data),KIND)
    assert installed==obj
    options = menus(installed,slate)
    assert len(slate)==41 and all(len(set(v))==len(v) for v in options.values())
    return options,len(data)


def induce(plan,options):
    macro, = json.loads((ROOT/'feedback_verification.json').read_bytes())['live']['installed']
    tasks = {k:[] for k in plan['holdouts']}
    for k,j,s in panels(tasks):
        x = np.vstack((grid(5),random_rows(5,128,s)))
        y = target(k,j,s,x)
        ops = {}
        for a,rules in options.items():
            v = -1 if a=='reverse' else 1
            r = solve(x[::v],y[::v],rules,macro,a=='cut')
            assert r['peak']<=32 and r['cost']<=63882 and r['calls']<=73776
            if r['code']:
                assert r['code'].count('-')<=256 and np.array_equal(run(r['code'],x.T),y)
            ops[a] = r
        assert ops['live']==ops['reverse']
        trace = cross_trace(ops['live']['tree'],x,y,[BASE,macro])
        tasks[k].append(dict(ops=ops,trace=trace,corner=y[:32].tolist(),
                             pin=digest(x.tobytes()+y.tobytes())))
        print(k,j,'sealed fit ready',flush=True)
    return tasks


def report(tasks,plan,size):
    results,pairs = {},{}
    for k,group in tasks.items():
        totals = {}
        for a in [*group[0]['ops'],'analytic','oracle']:
            members = SOLO if a=='oracle' else [a]
            ops = [r['ops'][m] for r in group for m in members if m!='analytic']
            costs = dict(vector_subtractions=sum(t['cost'] for t in ops),
                         priority_calls=sum(t['calls'] for t in ops),
                         beam=max((t['peak'] for t in ops),default=0),
                         program_nodes=max(((t['code'] or '').count('-') for t in ops),default=0),
                         archive_bytes=size if a in ('live','reverse','cut') else 0,
                         calibration_rows=2560)
            assert all(costs[q]<=limit for q,limit in plan['caps'].items())
            count = sum(bool(set(members).intersection(r['hits'])) for r in group)
            totals[a] = dict(value=count,costs=costs)
        assert totals['live']==totals['reverse']
        best = max(RIVALS,key=lambda a:totals[a]['value'])
        wins = [i for i,r in enumerate(group) if 'live' in r['hits']
                and not set(r['hits']).intersection(SOLO)]
        witnesses = [i for i in wins if not {'cut','remove'}.intersection(group[i]['hits'])
                     and any(t['qualifies'] for t in group[i]['trace'])]
        delta = totals['live']['value']-totals['cut']['value']
        results[k] = dict(arms=totals,best=best,delta=delta,novel=wins,witnesses=witnesses)
        pairs[k] = dict(candidate=totals['live'],baseline=totals[best],signal=max(0,delta),
                        valid=bool(witnesses),noise=0,uncertainty=0)
        print(k,{a:totals[a]['value'] for a in ('live','corr',*RIVALS)},wins,witnesses)
    return results,dict(plan_sha256=PIN,trials=['shared-archive'],rows=pairs)


def main(record):
    plan = preflight()
    cpu,wall = process_time(),monotonic()
    options,size = restore(record)
    bundle = save('programs',dict(rules=options,tasks=induce(plan,options)),record)
    fit = process_time()-cpu
    tasks = bundle['tasks']
    grade(tasks)
    scores,pairs = report(tasks,plan,size)
    save('ledger',dict(scores=scores,tasks=tasks),record)
    save('pairs',pairs,record)
    print('setup and search CPU',fit,'total CPU',process_time()-cpu,'elapsed',monotonic()-wall,
          'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
