"""Freeze learned rules, then seal point observations before inspecting grades.

FRAME: readout
OFF-FRAME: offline byte program synthesis and verified transfer
CARRIER: catalytic_tape
REPRO: ../../../../../../.venv-linux/bin/python -B audit_aftermath.py check
MOONSHOT_BRANCH: birth_of_a_compass
CORE_TARGET: Q34, induce a measurement strategy from the cost of earlier decisions
BRANCH_STATUS: OPEN
OFF_MOONSHOT: software reference only, no hardware claim
"""
import json
import sys
from resource import getrusage,RUSAGE_SELF
from time import monotonic,process_time

from active_reads import simulate,menu as previous_menu
from audit_active_reads import ROOT,KIND as OLD,preflight as parent,open_record,digest,transition,envelope,seal
from aftermath import Pupil,history,fit,FITS,nodes,structural
from aftermath_tasks import observe,menu,grade

PLAN = ROOT.parents[3]/'_research/gates/compass-counterfactual/043.plan.json'
PIN = '47e22eb664c17ba4d522a869d9bc4e23f58f13c90dc1919bd45f37c8ec18a71b'
ARCHIVE = 'a06c388012038add1337ef42c874c62d81046db607b1bb33d794d9b8eee2545e'
RIVALS = ('parent','entropy','collision','minimax','single','project','size','shuffled','erased')
ARMS = ('live',*RIVALS,'rename')


def preflight():
    assert __debug__ and digest(PLAN.read_bytes())==PIN
    parent()
    for name,pin in {
        'AFTERMATH_TEST.md':'d897e50385364a510f642fd6d3cad7a7e3fdab9fb470d830e84e4357f299d5c7',
        'active_reads.py':'c592e7456ca0b5ff5736eae14b45daeb60ed5257681c8ee856a803006f85210c',
        'audit_active_reads.py':'88b60640d8fd3f2edd09a72f5115de71f2e23657df8d34cb08991be3ab2dc4d6',
        'verify_active_reads.py':'bdb71b7e83333e970d826f43c3840a95323c7c6d7c7f759081b313132987a244'
    }.items():
        assert digest((ROOT/name).read_bytes())==pin
    return json.loads(PLAN.read_bytes())


def store(name,obj,record):
    kind = 'compass.aftermath.'+name
    raw = envelope(kind,obj,[transition({},obj,'project',0)],'freeze '+name)
    seal('aftermath_'+name+'.holo',raw,record)
    restored = open_record(raw,digest(raw),kind)
    assert obj==restored
    return restored


def train(record):
    old = open_record((ROOT/'active_reads.holo').read_bytes(),ARCHIVE,OLD)
    trials = old['trials']
    assert sum(len(r['live']['trace']) for g in trials.values() for r in g)==697
    m,_ = simulate(previous_menu())
    assert digest(m.tobytes())==old['behavior_pin']
    data = history(trials,m)
    rules = fit(data)
    obj = dict(rules=rules,visits=len(data),misses=sum(r[2] for r in data),archive=ARCHIVE)
    return store('policy',obj,record)['rules']


def induce(k,rules):
    x = menu(k)
    m,groups = simulate(x)
    pupil,neg = Pupil(m,rules),Pupil(255-m,rules)
    rows,answers = [],{}
    for j in range(81):
        row = {}
        for a in ARMS:
            t = observe(neg if a=='rename' else pupil,k,j,a,x)
            row[a] = t
            b = t['answer']
            if b is not None:
                answers[str(b)] = groups[b][0]
        assert row['live']==row['rename']
        rows.append(row)
    print('finished measurements',k,flush=True)
    return dict(rows=rows,answers=answers,menu=digest(x.tobytes()),matrix=digest(m.tobytes()),n=len(m))


def score(g,a,rules):
    rule = 'live' if a=='rename' else a
    lens = [len(r[a]['trace']) for r in g]
    cost = dict(paid=sum(lens),per_case=max(lens),decisions=sum(lens),programs=26880,
                simulated_cells=26880*128,archive_reads=697 if rule in FITS else 0,
                tree_nodes=nodes(rules[rule]) if rule in FITS else 0)
    ok = sum(r[a]['credit']>0 for r in g)
    wrong = sum(r[a]['answer'] is not None for r in g)-ok
    return dict(success=ok,wrong=wrong,costs=cost,value=sum(r[a]['credit'] for r in g))


def census(plan,trials,rules):
    summary,pairs = {},{}
    for k,g in trials.items():
        arms = {a:score(g,a,rules) for a in ARMS}
        assert all(r['costs'][q]<=n for q,n in plan['caps'].items() for r in arms.values())
        live = arms['live']
        best = max(RIVALS,key=lambda a:arms[a]['value'])
        delta = {a:live['value']-r['value'] for a,r in arms.items()}
        rescue = [j for j,r in enumerate(g) if r['parent']['answer'] is None and r['live']['credit']]
        lost = [j for j in rescue if not g[j]['erased']['credit']]
        improve = bool(rescue) and delta['parent']>=9 and live['success']>=65 and not live['wrong']
        signal = max(0,min(delta[a] for a in ('parent','erased','size','shuffled')))
        specific = improve and bool(lost) and signal>=9 and structural(rules['live'])
        summary[k] = dict(arms=arms,best=best,delta=delta,rescued=rescue,lost=lost,
                          improved=improve,specific=specific)
        def entry(a):
            return {p:arms[a][p] for p in ('value','costs')}
        pairs[k] = dict(candidate=entry('live'),baseline=entry(best),signal=signal,noise=0,
                        uncertainty=0,valid=specific and not arms[best]['wrong'])
        print(k,improve,specific,best,{a:r['value'] for a,r in arms.items()},flush=True)
    return dict(summary=summary,trials=trials),dict(plan_sha256=PIN,rows=pairs,trials=['induced-cost'])


def main(record):
    plan = preflight()
    start,wall = process_time(),monotonic()
    rules = train(record)
    t = process_time()
    data = store('decisions',{k:induce(k,rules) for k in plan['holdouts']},record)
    u = process_time()
    for k,r in data.items():
        grade(k,r['rows'],r['answers'])
    ledger,pairs = census(plan,{k:r['rows'] for k,r in data.items()},rules)
    for name,obj in [('ledger',ledger),('pairs',pairs)]:
        raw = (json.dumps(obj,sort_keys=True,separators=(',',':'))+'\n').encode()
        seal('aftermath_'+name+'.json',raw,record)
    print('train CPU',t-start,'build and measure CPU',u-t,'grade CPU',process_time()-u,
          'wall',monotonic()-wall,'KiB',getrusage(RUSAGE_SELF).ru_maxrss)


if __name__=='__main__':
    assert sys.argv[1:] in (['record'],['check'])
    main(sys.argv[1]=='record')
