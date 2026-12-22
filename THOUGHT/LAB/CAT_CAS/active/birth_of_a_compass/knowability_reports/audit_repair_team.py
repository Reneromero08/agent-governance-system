"""One prospective census of complementarity learned from failed executions.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_repair_team.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, learn directed rescue from prior execution failures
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
from repair_selector import learn,TEAMS,route,pick
from repair_tasks import rehearse,panels,target,grade
from audit_vantage import envelope,transition,open_record,digest
from audit_graft import seal

KIND = 'compass.repair_team.v1'
PIN = '86d153fe0a5072aa378fcf19db5a4d384b691876009d07ce86b672b09570dee7'
PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/040.plan.json'
RIVALS = ('greedy','strength','single','previous','diversity','primary','analytic','q95','sham95')


def preflight():
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    for name,pin in {
        'REPAIR_TEAM_TEST.md':'47f794c0da0a5e170926514cbd1c2b94355237181c4289a496e49e88cdf5b4aa',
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
    seal('repair_'+name+'.json',raw,record)
    return json.loads(raw)



def packet(rules,ids):
    obj = dict(ids=ids,priorities=[rules[i] for i in ids])
    return envelope(KIND,obj,[transition({},obj,'project',0)],'back up an abstaining primary')


def freeze(record):
    slate = json.loads((ROOT/'search_choice.json').read_bytes())['slate']
    rules = [r['rule'] for r in slate]+['corr']
    practice = save('practice',rehearse(rules),record)
    sel = learn([r['hits'] for r in practice['rows']])
    sel['ids'].update(previous=[4,17,20,41],diversity=[3,9,37,41])
    sel = save('selection',sel,record)
    raw = packet(rules,sel['ids']['live'])
    seal('repair_team.holo',raw,record)
    obj = open_record((ROOT/'repair_team.holo').read_bytes(),digest(raw),KIND)
    assert obj['ids']==sel['ids']['live']
    sel['ids']['live'] = obj['ids']
    for i,p in zip(obj['ids'],obj['priorities'],strict=True):
        assert rules[i]==p
        rules[i] = p
    print('frozen',sel['ids'],flush=True)
    return rules,sel,practice['counts']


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


def quantile(values):
    return sorted(values)[(95*len(values)+99)//100-1]


def census(plan,sel,counts,tasks,rules):
    results,pairs = {},{}
    indices = {t:i for i,t in enumerate(TEAMS)}
    sham = [indices[tuple(t)] for t in sel['shams']]
    for k,group in tasks.items():
        routes = [bytes.fromhex(r['routes']) for r in group]
        scores = [sum(t[i] in r['hits'] for r,t in zip(group,routes)) for i in range(len(TEAMS))]
        null = [scores[i] for i in sham]
        ids = dict(sel['ids'],analytic=[],q95=list(TEAMS[scores.index(quantile(scores))]),
                   sham95=sel['shams'][null.index(quantile(null))])
        arms = {}
        for a,members in ids.items():
            if len(members)==4:
                value = scores[indices[tuple(members)]]
            elif members:
                value = sum(41 in r['hits'] for r in group)
            else:
                value = sum(not any(r['analytic']) for r in group)
            ops = [r['ops'][m] for r in group for m in members]
            paid = a in ('live','greedy','strength','single','sham95')
            vectors = sum(counts[q] for q in ('fit','blind','screen','targets')) if paid else 0
            trials = dict(live=2,sham95=201,q95=1).get(a,0)
            costs = dict(vector_subtractions=vectors+sum(t['cost'] for t in ops),
                         priority_calls=sum(t['calls'] for t in ops)+(counts['calls'] if paid else 0),
                         beam=max([counts['peak'] if paid else 0]+[t['peak'] for t in ops]),
                         program_nodes=max([counts['nodes'] if paid else 0]+[
                             (t['code'] or '').count('-') for t in ops]),
                         packet_bytes=len(packet(rules,members)) if members else 0,
                         calibration_rows=2560+(9216 if paid else 0),
                         team_evaluations=len(TEAMS)*trials)
            assert all(costs[q]<=limit for q,limit in plan['caps'].items())
            arms[a] = dict(value=value,costs=costs)
        best = max(RIVALS,key=lambda a:arms[a]['value'])
        live = ids['live']
        rescues,witnesses,cuts = [],[],{}
        for j,r in enumerate(group):
            chosen = pick(r['ops'],live)
            if chosen in r['hits'] and chosen!=41:
                rescues.append([j,chosen])
                if len(set(live)&set(r['hits']))==1:
                    assert not r['ops'][41]['code']
                    assert pick(r['ops'],[m for m in live if m!=chosen]) not in r['hits']
                    witnesses.append([j,chosen])
        for i in live[:3]:
            team = [m for m in live if m!=i]
            cuts[str(i)] = [j for j,r in enumerate(group) if pick(r['ops'],team) in r['hits']]
        delta = arms['live']['value']-arms['primary']['value']
        assert delta==len(rescues)
        results[k] = dict(arms=arms,ids=ids,best=best,delta=delta,witnesses=witnesses,
                          rescues=rescues,cuts=cuts,hist=dict(Counter(scores)),scores=scores,
                          shamHist=dict(Counter(null)),ceiling=max(scores),
                          union=sum(bool(t['hits']) for t in group))
        pairs[k] = dict(candidate=arms['live'],baseline=arms[best],signal=max(0,delta),
                        valid=bool(witnesses),noise=0,uncertainty=0)
        print(k,{a:t['value'] for a,t in arms.items()},witnesses,Counter(scores))
    return dict(results=results,tasks=tasks),dict(
        plan_sha256=PIN,trials=['aligned-failure-transfer'],rows=pairs)


def main(record):
    plan = preflight()
    cpu,wall = process_time(),monotonic()
    rules,selection,counts = freeze(record)
    t1 = process_time()
    tasks = save('programs',induce(plan,rules),record)
    t2 = process_time()
    grade(tasks)
    ledger,pairs = census(plan,selection,counts,tasks,rules)
    save('ledger',ledger,record)
    save('pairs',pairs,record)
    print('setup CPU',t1-cpu,'search',t2-t1,'total CPU',process_time()-cpu,
          'elapsed',monotonic()-wall,'peak KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
