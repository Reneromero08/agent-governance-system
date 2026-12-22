"""Preregistered selection and external census over every fixed-memory team.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_priority_memory.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, preserve evaluation diversity before future tasks
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
from collections import Counter
from resource import getrusage,RUSAGE_SELF
import json
import sys
from time import monotonic,process_time
import numpy as np

from byte_examples import ROOT,grid,random_rows
from byte_induction import run
from archive_beam import solve
from priority_memory import select,probe,totals,TEAMS,route
from priority_panels import panels,target,grade
from audit_vantage import envelope,transition,open_record,digest
from audit_graft import seal

KIND = 'compass.priority_memory.v1'
PIN = 'da356179f21b77ae9d11caea1a132ffb76375dea93d65f43ef775de2fb2bfe4e'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/039.plan.json'
RIVALS = ('coverage','top','sham','corr','error','analytic','q95')


def preflight():
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    for name,pin in {
        'PRIORITY_MEMORY_TEST.md':'a9e91a960ee2630cc619ea7eba440c689a275be5198347776dee68fe1d552f39',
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
    seal('priority_'+name+'.json',raw,record)
    return json.loads(raw)



def freeze(record):
    slate = json.loads((ROOT/'search_choice.json').read_bytes())['slate']
    selection = save('selection',select(slate),record)
    rules = selection['rules']
    sizes = {}
    for name,ids in selection['ids'].items():
        obj = dict(ids=ids,priorities=[rules[i] for i in ids])
        data = envelope(KIND,obj,[transition({},obj,'project',0)],'select unfinished computations')
        sizes[name] = len(data)
        if name=='live':
            seal('priority_memory.holo',data,record)
            data = (ROOT/'priority_memory.holo').read_bytes()
        restored = open_record(data,digest(data),KIND)
        assert obj==restored
        if name=='live':
            selection['ids'][name] = restored['ids']
            for i,p in zip(restored['ids'],restored['priorities'],strict=True):
                rules[i] = p
    validation = probe(rules,992000,False)
    validation.update(counts=totals(validation),sizes=sizes)
    return selection,save('validation',validation,record)


def induce(plan,rules):
    h, = json.loads((ROOT/'feedback_verification.json').read_bytes())['live']['installed']
    diff = json.loads((ROOT/'bytecode_library.json').read_bytes())['live']['macros'][2]
    tasks = {k:[] for k in plan['holdouts']}
    for k,j,s in panels(tasks):
        macro = h if k.startswith('exposure') else diff
        x = np.vstack((grid(5),random_rows(5,128,s)))
        y = target(k,j,s,x)
        ops = [solve(x,y,[rule],macro) for rule in rules]
        for r in ops:
            assert r['peak']<=32 and r['cost']<=63882 and r['calls']<=18444
            if r['code']:
                assert r['code'].count('-')<=256 and np.array_equal(run(r['code'],x.T),y)
        tasks[k].append(dict(ops=ops,routes=route(ops),corner=y[:32].tolist(),
                             pin=digest(x.tobytes()+y.tobytes())))
        print(k,j,'fit',flush=True)
    return tasks


def census(plan,sel,validation,tasks):
    probe_counts = {a:[bank['counts'][TEAMS.index(tuple(ids))] for bank in (sel,validation)]
                    for a,ids in sel['ids'].items() if len(ids)==4}
    confirmed = probe_counts['live'][1]-probe_counts['coverage'][1]>=64
    print('distinct nominations',probe_counts,'confirmed',confirmed,flush=True)
    results,pairs = {},{}
    for k,group in tasks.items():
        routes = [bytes.fromhex(r['routes']) for r in group]
        scores = [sum(t[i] in r['hits'] for r,t in zip(group,routes)) for i in range(len(TEAMS))]
        q = sorted(scores)[(95*len(scores)+99)//100-1]
        ids = dict(sel['ids'],analytic=[],q95=list(TEAMS[scores.index(q)]))
        arms = {}
        for a,members in ids.items():
            if len(members)==4:
                value = scores[TEAMS.index(tuple(members))]
            elif members:
                value = sum(members[0] in r['hits'] for r in group)
            else:
                value = sum(not any(r['analytic']) for r in group)
            ops = [r['ops'][m] for r in group for m in members]
            setup = [sel['train'],validation] if a in ('live','sham') else []
            size = validation['sizes'].get(a,0)
            if a=='q95':
                obj = dict(ids=members,priorities=[sel['rules'][i] for i in members])
                size = len(envelope(KIND,obj,[transition({},obj,'project',0)],'select unfinished computations'))
            costs = dict(vector_subtractions=sum(t['cost'] for t in ops)+sum(b['vectors'] for b in setup),
                         priority_calls=sum(t['calls'] for t in ops)+sum(b['calls'] for b in setup),
                         beam=max((t['peak'] for t in ops),default=0),
                         program_nodes=max(((t['code'] or '').count('-') for t in ops),default=0),
                         packet_bytes=size,calibration_rows=2560,
                         teams_examined=len(TEAMS) if setup or a=='q95' else 0)
            assert all(costs[q]<=limit for q,limit in plan['caps'].items())
            arms[a] = dict(value=value,costs=costs)
        best = max(RIVALS,key=lambda a:arms[a]['value'])
        i = TEAMS.index(tuple(ids['live']))
        witnesses = [[j,t[i]] for j,(r,t) in enumerate(zip(group,routes))
                     if t[i] in r['hits'] and set(ids['coverage']).isdisjoint(r['hits'])]
        delta = arms['live']['value']-arms['coverage']['value']
        results[k] = dict(arms=arms,ids=ids,best=best,delta=delta,witnesses=witnesses,
                          hist=dict(Counter(scores)),ceiling=max(scores),scores=scores,
                          union=sum(bool(t['hits']) for t in group))
        pairs[k] = dict(candidate=arms['live'],baseline=arms[best],signal=max(0,delta),
                        valid=bool(witnesses) and confirmed,noise=0,uncertainty=0)
        print(k,{a:t['value'] for a,t in arms.items()},witnesses,Counter(scores))
    return dict(results=results,probes=probe_counts,confirmed=confirmed,tasks=tasks),dict(
        plan_sha256=PIN,trials=['prospective-priorities'],rows=pairs)


def main(record):
    plan = preflight()
    cpu,wall = process_time(),monotonic()
    selection,validation = freeze(record)
    t1 = process_time()
    tasks = save('programs',induce(plan,selection['rules']),record)
    t2 = process_time()
    grade(tasks)
    ledger,pairs = census(plan,selection,validation,tasks)
    save('ledger',ledger,record)
    save('pairs',pairs,record)
    print('setup CPU',t1-cpu,'search',t2-t1,'total CPU',process_time()-cpu,
          'elapsed',monotonic()-wall,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
