"""Run one failure-driven measurement and recovery census.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_relevance.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, synthesize contextual measurements after a failed scalar search
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from resource import getrusage,RUSAGE_SELF
import json
import sys
from time import monotonic,process_time
import numpy as np

from byte_examples import ROOT,grid,random_rows
from byte_induction import run
from archive_beam import solve
from relevance_tasks import panels,target,grade
from repair_tasks import libraries
from relevance_codes import discover,compile_codes,trace,LEVELS
from relevance_search import restart
from audit_vantage import envelope,transition,open_record,digest
from audit_graft import seal

KIND = 'compass.relevance.v1'
PIN = '615114da981a48c9e69646e37ee282d314c0f71313e779e53073fc9eb45e358b'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/041.plan.json'
OLD = ['s'+str(i) for i in range(41)]+['corr']
MODES = ['live','pooled','shuffled','full','fixed','wide','reverse']
RIVALS = ('oracle','pooled','shuffled','full','fixed','wide','analytic')


def preflight():
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    for name,pin in {
        'RELEVANCE_TEST.md':'fbf6f6886ca0ce840b75fd77ffc811927804fff75209b1468a91a13e1ad2ef37',
        'bytecode_library.json':'ed963b9408b41c8bee4a49005a59cb61001077fb8c87772d7fccee04474bf8a5',
        'archive_beam.py':'0177089be1baa4dd6d42b553308de722054e43a25be6eae37e75b287891da4e2',
        'search_practice.py':'65343bdedcd51bd3b1c575c6e65863166a6ce45c846da6c83dd84940f4b796e1',
        'search_choice.json':'af52aa1676f4fe5502334205f472f1b6f7093e3327f545a9bcb8ff943901ab41',
        'search_policy.py':'982b5c6231a349d881b2b73bddadd79e09dfb8dfeaa91efe969dbf5dac73f6a0',
        'feedback_verification.json':'7403f0cae34c045571f1ddc1d09e57d1dce859d580ae74db62bdffa7d3c45042',
        'byte_examples.py':'ec5fc15ef4f628f26355a3a12b760310e1b6864e469c7e2f517237b57d18b5a8',
        'byte_induction.py':'c2861cbb4c3216c0a62d321d5b8084cbe02dadbb2f9e8892ce094ff836459133'
    }.items():
        assert digest((ROOT/name).read_bytes())==pin
    return json.loads(PLAN.read_bytes())


def save(name,data,record):
    raw = (json.dumps(data,sort_keys=True,separators=(',',':'))+'\n').encode()
    seal('relevance_'+name+'.json',raw,record)
    return json.loads(raw)



def fit(x,y,rules,macro,s):
    ops = {a:solve(x,y,[rule],macro) for a,rule in zip(OLD,rules,strict=True)}
    old = ops['corr']
    assert old==solve(x[::-1],y[::-1],['corr'],macro)
    packet,witnesses,entries = '',[],{}
    if old['code']:
        ops.update({a:old for a in MODES})
    else:
        obj = discover(x,y)
        data = envelope(KIND,obj,[transition({},obj,'project',0)],'observe a failed substitution')
        packet = data.decode('ascii')
        installed = open_record(packet.encode('ascii'),digest(data),KIND)
        assert installed==obj==discover(x[::-1],y[::-1])
        for mode in MODES:
            v = -1 if mode=='reverse' else 1
            a,b = x[::v],y[::v]
            codes = {} if mode=='wide' else compile_codes(a,b,installed,mode,s)
            entries[mode] = len(codes)
            ops[mode] = restart(a,b,macro,codes,48 if mode=='wide' else 32)
            if mode=='live':
                witnesses = trace(ops[mode]['tree'],a,macro,codes,installed)
        assert ops['reverse']==ops['live']
    for r in ops.values():
        if r['code']:
            assert np.array_equal(run(r['code'],x.T),y)
    return dict(ops=ops,packet=packet,witnesses=witnesses,entries=entries,
                pin=digest(x.tobytes()+y.tobytes()))


def induce(plan):
    rules = [r['rule'] for r in json.loads((ROOT/'search_choice.json').read_bytes())['slate']]+['corr']
    h,diff = libraries()
    out = {k:[] for k in plan['holdouts']}
    for k,j,s in panels(out):
        x = np.vstack((grid(5,LEVELS),random_rows(5,128,s)))
        y = target(k,j,s,x)
        r = fit(x,y,rules,h if k.startswith('exposure') else diff,s)
        r['corner'] = y[((x==0)|(x==255)).all(axis=1)][:32].tolist()
        out[k].append(r)
        print(k,j,'fit',flush=True)
    return out


def charge(a,group):
    ops = []
    for t in group:
        if a=='oracle':
            ops.extend(t['ops'][m] for m in OLD)
        elif a!='analytic':
            ops.append(t['ops'][a])
            if a in MODES and not t['ops']['corr']['code']:
                ops.append(t['ops']['corr'])
    packets = [t['packet'] for t in group if t['packet'] and a in ('live','shuffled','reverse')]
    reads = [len(p['reads']) for raw in packets
             for p in json.loads(raw)['geometry']['coordinates']['programs']]
    return dict(vector_subtractions=sum(t['cost'] for t in ops),
                rank_evaluations=sum(t['calls'] for t in ops),
                beam=max((t['peak'] for t in ops),default=0),
                program_nodes=max(((t['code'] or '').count('-') for t in ops),default=0),
                context_tests=max(reads,default=int(a=='fixed')),
                packet_bytes=max(map(len,packets),default=0),calibration_rows=18432)


def census(plan,tasks):
    results,pairs = {},{}
    for k,g in tasks.items():
        totals = {}
        for a in OLD+MODES+['analytic','oracle']:
            costs = charge(a,g)
            assert all(costs[q]<=n for q,n in plan['caps'].items())
            if a=='oracle':
                value = sum(not set(OLD).isdisjoint(t['hits']) for t in g)
            elif a=='analytic':
                value = sum(not any(t['analytic']) for t in g)
            else:
                value = sum(a in t['hits'] for t in g)
            totals[a] = dict(value=value,costs=costs)
        best = max(RIVALS,key=lambda a:totals[a]['value'])
        new = [j for j,r in enumerate(g) if 'live' in r['hits'] and set(OLD).isdisjoint(r['hits'])]
        witnesses = [j for j in new if g[j]['witnesses'] and 'pooled' not in g[j]['hits']]
        repeated = [j for j in witnesses if len({tuple(w['path']) for w in g[j]['witnesses']})>1]
        delta = totals['live']['value']-totals['pooled']['value']
        results[k] = dict(arms=totals,best=best,novel=new,witnesses=witnesses,repeated=repeated,delta=delta)
        pairs[k] = dict(candidate=totals['live'],baseline=totals[best],signal=max(0,delta),
                        valid=bool(witnesses),noise=0,uncertainty=0)
        print(k,{a:totals[a]['value'] for a in ('corr','live',*RIVALS)},witnesses,repeated)
    return dict(results=results,tasks=tasks),dict(
        plan_sha256=PIN,trials=['context-induction'],rows=pairs)


def main(record):
    plan = preflight()
    cpu,wall = process_time(),monotonic()
    tasks = save('programs',induce(plan),record)
    t = process_time()
    grade(tasks)
    ledger,pairs = census(plan,tasks)
    save('ledger',ledger,record)
    save('pairs',pairs,record)
    print('search CPU',t-cpu,'total CPU',process_time()-cpu,
          'elapsed',monotonic()-wall,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
